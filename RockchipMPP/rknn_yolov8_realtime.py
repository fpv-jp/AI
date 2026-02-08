#!/usr/bin/python3
"""
RK3588 NPU YOLOv8 Real-time Object Detection
Uses RKNNLite + OpenCV to run YOLOv8s on the built-in NPU (3 cores).

Post-processing ported from airockchip/rknn_model_zoo (pure NumPy, no PyTorch).

Usage:
    /usr/bin/python3 rknn_yolov8_realtime.py                          # USB camera auto-detect
    /usr/bin/python3 rknn_yolov8_realtime.py --camera /dev/video0     # HDMI RX
    /usr/bin/python3 rknn_yolov8_realtime.py --headless               # no display
    /usr/bin/python3 rknn_yolov8_realtime.py --model model/yolov8s.rknn
"""

import argparse
import glob
import os
import sys
import time

import cv2
import numpy as np
from rknnlite.api import RKNNLite

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
OBJ_THRESH = 0.25
NMS_THRESH = 0.45
IMG_SIZE = (640, 640)  # (width, height)

COCO_CLASSES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train",
    "truck", "boat", "traffic light", "fire hydrant", "stop sign",
    "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep",
    "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
    "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard",
    "sports ball", "kite", "baseball bat", "baseball glove", "skateboard",
    "surfboard", "tennis racket", "bottle", "wine glass", "cup", "fork",
    "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "couch", "potted plant", "bed", "dining table", "toilet", "tv",
    "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave",
    "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase",
    "scissors", "teddy bear", "hair drier", "toothbrush",
]

np.random.seed(42)
COLORS = np.random.randint(0, 255, size=(len(COCO_CLASSES), 3), dtype=np.uint8)


# ---------------------------------------------------------------------------
# Post-processing (ported from rknn_model_zoo, torch -> pure NumPy)
# ---------------------------------------------------------------------------
def dfl(position):
    """Distribution Focal Loss decode.

    Input:  [1, 64, H, W]  (NCHW)
    Output: [1, 4, H, W]   decoded distances from cell centres
    """
    n, c, h, w = position.shape
    p_num = 4
    mc = c // p_num  # 16 bins

    y = position.reshape(n, p_num, mc, h, w).astype(np.float32)

    # numerically-stable softmax over the 16-bin axis (axis=2)
    y_max = np.max(y, axis=2, keepdims=True)
    e_y = np.exp(y - y_max)
    y = e_y / np.sum(e_y, axis=2, keepdims=True)

    # weighted sum: expected value = sum(prob_i * i)
    acc = np.arange(mc, dtype=np.float32).reshape(1, 1, mc, 1, 1)
    y = (y * acc).sum(axis=2)
    return y


def box_process(position, img_size):
    """Decode DFL output into xyxy pixel coordinates."""
    grid_h, grid_w = position.shape[2], position.shape[3]
    col, row = np.meshgrid(np.arange(grid_w), np.arange(grid_h))
    col = col.reshape(1, 1, grid_h, grid_w).astype(np.float32)
    row = row.reshape(1, 1, grid_h, grid_w).astype(np.float32)
    grid = np.concatenate((col, row), axis=1)

    stride = np.array(
        [img_size[0] / grid_w, img_size[1] / grid_h], dtype=np.float32
    ).reshape(1, 2, 1, 1)

    position = dfl(position)

    # cell centre = (col+0.5, row+0.5) in grid coords
    box_xy = grid + 0.5 - position[:, 0:2, :, :]
    box_xy2 = grid + 0.5 + position[:, 2:4, :, :]
    xyxy = np.concatenate((box_xy * stride, box_xy2 * stride), axis=1)
    return xyxy


def filter_boxes(boxes, box_confidences, box_class_probs):
    """Keep only detections above OBJ_THRESH."""
    box_confidences = box_confidences.reshape(-1)
    class_max_score = np.max(box_class_probs, axis=-1)
    classes = np.argmax(box_class_probs, axis=-1)

    pos = np.where(class_max_score * box_confidences >= OBJ_THRESH)
    scores = (class_max_score * box_confidences)[pos]
    boxes = boxes[pos]
    classes = classes[pos]
    return boxes, classes, scores


def nms_boxes(boxes, scores):
    """Pure-NumPy NMS on (x1,y1,x2,y2) boxes."""
    x = boxes[:, 0]
    y = boxes[:, 1]
    w = boxes[:, 2] - boxes[:, 0]
    h = boxes[:, 3] - boxes[:, 1]

    areas = w * h
    order = scores.argsort()[::-1]

    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(x[i], x[order[1:]])
        yy1 = np.maximum(y[i], y[order[1:]])
        xx2 = np.minimum(x[i] + w[i], x[order[1:]] + w[order[1:]])
        yy2 = np.minimum(y[i] + h[i], y[order[1:]] + h[order[1:]])

        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        ovr = inter / (areas[i] + areas[order[1:]] - inter)
        inds = np.where(ovr <= NMS_THRESH)[0]
        order = order[inds + 1]

    return np.array(keep)


def _to_nchw(t):
    """Ensure tensor is NCHW.  RKNNLite on-device returns NHWC."""
    if t.ndim == 4:
        # Heuristic: if dim[3] > dim[1] it's likely NHWC
        # e.g. [1,80,80,64] is NHWC (H=80,W=80,C=64), not [1,64,80,80]
        # For boxes: NCHW [1,64,H,W]  vs NHWC [1,H,W,64]
        # For cls:   NCHW [1,80,H,W]  vs NHWC [1,H,W,80]
        # For sum:   NCHW [1,1,H,W]   vs NHWC [1,H,W,1]
        # Detection grid sizes: 80,40,20.  Channel sizes: 64,80,1.
        # If shape[1] is a known grid size (80,40,20) and shape[3] is a
        # known channel size (64,80,1), it's NHWC.
        n, d1, d2, d3 = t.shape
        grid_sizes = {80, 40, 20}
        chan_sizes = {64, 80, 1}
        if d1 in grid_sizes and d3 in chan_sizes and d1 == d2:
            t = t.transpose(0, 3, 1, 2)
    return t


def post_process(outputs, img_size=IMG_SIZE):
    """Full YOLOv8 post-processing on 9-tensor RKNN output.

    Returns (boxes_xyxy, classes, scores) or (None, None, None).
    """
    # Ensure all outputs are NCHW
    outputs = [_to_nchw(o) for o in outputs]

    boxes, scores_list, classes_conf = [], [], []
    n_branch = 3
    tensors_per_branch = len(outputs) // n_branch  # should be 3

    for i in range(n_branch):
        box_tensor = outputs[tensors_per_branch * i]          # [1,64,H,W]
        cls_tensor = outputs[tensors_per_branch * i + 1]      # [1,80,H,W]
        # outputs[tensors_per_branch * i + 2] is score_sum, unused in Python

        boxes.append(box_process(box_tensor, img_size))
        classes_conf.append(cls_tensor)
        scores_list.append(
            np.ones_like(cls_tensor[:, :1, :, :], dtype=np.float32)
        )

    def sp_flatten(t):
        ch = t.shape[1]
        return t.transpose(0, 2, 3, 1).reshape(-1, ch)

    boxes = np.concatenate([sp_flatten(b) for b in boxes])              # [8400,4]
    classes_conf = np.concatenate([sp_flatten(c) for c in classes_conf]) # [8400,80]
    scores_all = np.concatenate([sp_flatten(s) for s in scores_list])    # [8400,1]

    boxes, classes, scores = filter_boxes(boxes, scores_all, classes_conf)

    if len(boxes) == 0:
        return None, None, None

    # Per-class NMS
    nboxes, nclasses, nscores = [], [], []
    for c in set(classes):
        inds = np.where(classes == c)
        b = boxes[inds]
        s = scores[inds]
        keep = nms_boxes(b, s)
        if len(keep):
            nboxes.append(b[keep])
            nclasses.append(classes[inds][keep])
            nscores.append(s[keep])

    if not nboxes:
        return None, None, None

    return np.concatenate(nboxes), np.concatenate(nclasses), np.concatenate(nscores)


# ---------------------------------------------------------------------------
# Letterbox (aspect-ratio-preserving resize + pad)
# ---------------------------------------------------------------------------
def letterbox(img, target_size=IMG_SIZE, pad_color=(0, 0, 0)):
    """Resize *img* into *target_size* (w,h) with letterbox padding.

    Returns (padded_img, scale, (pad_x, pad_y)).
    """
    ih, iw = img.shape[:2]
    tw, th = target_size

    scale = min(tw / iw, th / ih)
    nw, nh = int(iw * scale), int(ih * scale)
    resized = cv2.resize(img, (nw, nh))

    padded = np.full((th, tw, 3), pad_color, dtype=np.uint8)
    pad_x = (tw - nw) // 2
    pad_y = (th - nh) // 2
    padded[pad_y : pad_y + nh, pad_x : pad_x + nw] = resized

    return padded, scale, (pad_x, pad_y)


# ---------------------------------------------------------------------------
# Drawing helpers
# ---------------------------------------------------------------------------
def draw_detections(frame, detections):
    for det in detections:
        x1, y1, x2, y2 = det["bbox"]
        cid = det["class_id"]
        color = tuple(int(c) for c in COLORS[cid % len(COLORS)])
        label = f"{det['class_name']}: {det['confidence']:.2f}"

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(frame, (x1, y1 - th - 10), (x1 + tw + 4, y1), color, -1)
        cv2.putText(
            frame, label, (x1 + 2, y1 - 5),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1,
        )


# ---------------------------------------------------------------------------
# Camera auto-detection
# ---------------------------------------------------------------------------
def find_usb_camera():
    """Return a /dev/videoN path for the first non-HDMI-RX camera."""
    candidates = sorted(glob.glob("/dev/video*"))
    for dev in candidates:
        # Try to identify HDMI RX by checking V4L2 device name
        name_path = None
        idx = dev.replace("/dev/video", "")
        if idx.isdigit():
            name_path = f"/sys/class/video4linux/video{idx}/name"
        if name_path and os.path.exists(name_path):
            with open(name_path) as f:
                devname = f.read().strip().lower()
            if "hdmi" in devname or "hdmirx" in devname:
                continue
        # Try opening
        cap = cv2.VideoCapture(dev)
        if cap.isOpened():
            cap.release()
            return dev
    return None


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="RK3588 NPU YOLOv8 real-time detection")
    parser.add_argument(
        "--model", default="model/yolov8s.rknn",
        help="Path to .rknn model (default: model/yolov8s.rknn)",
    )
    parser.add_argument(
        "--camera", default=None,
        help="Camera device (e.g. /dev/video0). Auto-detect if omitted.",
    )
    parser.add_argument(
        "--headless", action="store_true",
        help="No display — log detections to console.",
    )
    parser.add_argument(
        "--width", type=int, default=640,
        help="Capture width (default: 640)",
    )
    parser.add_argument(
        "--height", type=int, default=480,
        help="Capture height (default: 480)",
    )
    args = parser.parse_args()

    # -- Resolve model path (relative to script directory) --
    model_path = args.model
    if not os.path.isabs(model_path):
        model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), model_path)

    if not os.path.exists(model_path):
        print(f"ERROR: Model not found: {model_path}")
        print("Run  bash download_model.sh  first, then convert the ONNX to .rknn on an x86 PC.")
        sys.exit(1)

    # -- Init RKNNLite --
    print(f"Loading model: {model_path}")
    rknn = RKNNLite()
    ret = rknn.load_rknn(model_path)
    if ret != 0:
        print("ERROR: Failed to load RKNN model")
        sys.exit(1)

    print("Initialising NPU runtime (3 cores)...")
    ret = rknn.init_runtime(core_mask=RKNNLite.NPU_CORE_0_1_2)
    if ret != 0:
        print("ERROR: Failed to init runtime")
        sys.exit(1)
    print("NPU ready.")

    # -- Open camera --
    camera_dev = args.camera
    if camera_dev is None:
        camera_dev = find_usb_camera()
        if camera_dev is None:
            print("No USB camera found, falling back to /dev/video0 (HDMI RX)")
            camera_dev = "/dev/video0"
        else:
            print(f"Auto-detected camera: {camera_dev}")

    print(f"Opening camera: {camera_dev}")
    cap = cv2.VideoCapture(camera_dev)
    if not cap.isOpened():
        print(f"ERROR: Cannot open camera {camera_dev}")
        rknn.release()
        sys.exit(1)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"Camera resolution: {actual_w}x{actual_h}")

    # -- Main loop --
    print("Starting detection... Press 'q' to quit.")
    fps = 0.0
    frame_count = 0
    t_start = time.time()

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Camera read failed, retrying...")
                time.sleep(0.1)
                continue

            orig_h, orig_w = frame.shape[:2]

            # --- Preprocess ---
            img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            padded, scale, (pad_x, pad_y) = letterbox(img_rgb, IMG_SIZE)
            input_data = np.expand_dims(padded, axis=0)  # [1,640,640,3] uint8

            # --- NPU inference ---
            outputs = rknn.inference(inputs=[input_data])

            # --- Post-process ---
            boxes, classes, scores = post_process(outputs, IMG_SIZE)

            detections = []
            if boxes is not None:
                for i in range(len(boxes)):
                    x1, y1, x2, y2 = boxes[i]
                    # Map from letterbox coords back to original image
                    x1 = int(np.clip((x1 - pad_x) / scale, 0, orig_w))
                    y1 = int(np.clip((y1 - pad_y) / scale, 0, orig_h))
                    x2 = int(np.clip((x2 - pad_x) / scale, 0, orig_w))
                    y2 = int(np.clip((y2 - pad_y) / scale, 0, orig_h))
                    cid = int(classes[i])
                    detections.append({
                        "class_id": cid,
                        "class_name": COCO_CLASSES[cid] if cid < len(COCO_CLASSES) else f"class_{cid}",
                        "confidence": float(scores[i]),
                        "bbox": (x1, y1, x2, y2),
                    })

            # --- FPS ---
            frame_count += 1
            elapsed = time.time() - t_start
            if elapsed >= 1.0:
                fps = frame_count / elapsed
                frame_count = 0
                t_start = time.time()

            # --- Output ---
            if args.headless:
                if detections:
                    parts = [f"{d['class_name']}({d['confidence']:.2f})" for d in detections]
                    print(f"[FPS {fps:.1f}] {len(detections)} objects: {', '.join(parts)}")
            else:
                draw_detections(frame, detections)
                cv2.putText(
                    frame, f"FPS: {fps:.1f}  Objects: {len(detections)}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2,
                )
                cv2.imshow("RK3588 NPU YOLOv8", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

    except KeyboardInterrupt:
        print("\nInterrupted.")
    finally:
        cap.release()
        if not args.headless:
            cv2.destroyAllWindows()
        rknn.release()
        print("Done.")


if __name__ == "__main__":
    main()
