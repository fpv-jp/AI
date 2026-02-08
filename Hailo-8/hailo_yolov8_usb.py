#!/usr/bin/env python3
"""
Hailo YOLOv8 Object Detection with USB Camera
Uses hailort directly
"""

import cv2
import numpy as np
from hailo_platform import HEF, VDevice, HailoStreamInterface, InferVStreams, ConfigureParams, InputVStreamParams, OutputVStreamParams, FormatType

COCO_CLASSES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
    "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
    "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator",
    "book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush"
]

np.random.seed(42)
COLORS = np.random.randint(0, 255, size=(len(COCO_CLASSES), 3), dtype=np.uint8)

MODEL_PATH = "/usr/share/hailo-models/yolov8s_h8l.hef"
CONFIDENCE_THRESHOLD = 0.4


def draw_detections(frame, detections):
    for det in detections:
        x1, y1, x2, y2 = det['bbox']
        class_id = det['class_id']
        color = tuple(int(c) for c in COLORS[class_id % len(COLORS)])
        text = f"{det['class_name']}: {det['confidence']:.2f}"

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(frame, (x1, y1 - th - 10), (x1 + tw + 4, y1), color, -1)
        cv2.putText(frame, text, (x1 + 2, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    return frame


def main():
    print(f"Loading model: {MODEL_PATH}")
    hef = HEF(MODEL_PATH)

    input_info = hef.get_input_vstream_infos()[0]
    output_info = hef.get_output_vstream_infos()[0]
    input_shape = input_info.shape
    input_h, input_w = input_shape[0], input_shape[1]
    print(f"Input: {input_info.name} shape={input_shape}")
    print(f"Output: {output_info.name}")

    print("Opening camera...")
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Cannot open camera")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
    print(f"Camera: {int(cap.get(3))}x{int(cap.get(4))}")

    print("Initializing Hailo device...")
    with VDevice() as vdevice:
        configure_params = ConfigureParams.create_from_hef(hef, interface=HailoStreamInterface.PCIe)
        network_group = vdevice.configure(hef, configure_params)[0]
        network_group_params = network_group.create_params()

        input_params = InputVStreamParams.make(network_group, format_type=FormatType.UINT8)
        output_params = OutputVStreamParams.make(network_group, format_type=FormatType.FLOAT32)

        print("Starting detection... Press 'q' to quit")

        with InferVStreams(network_group, input_params, output_params) as pipeline:
            with network_group.activate(network_group_params):
                while True:
                    ret, frame = cap.read()
                    if not ret:
                        break

                    orig_h, orig_w = frame.shape[:2]

                    # Prepare input (letterbox)
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    scale = min(input_w / orig_w, input_h / orig_h)
                    new_w, new_h = int(orig_w * scale), int(orig_h * scale)
                    resized = cv2.resize(frame_rgb, (new_w, new_h))

                    padded = np.full((input_h, input_w, 3), 114, dtype=np.uint8)
                    pad_x = (input_w - new_w) // 2
                    pad_y = (input_h - new_h) // 2
                    padded[pad_y:pad_y+new_h, pad_x:pad_x+new_w] = resized

                    # Run inference
                    input_data = {input_info.name: np.expand_dims(padded, 0)}
                    results = pipeline.infer(input_data)

                    # Parse output: list[batch][class] -> array(N, 5) where 5 = [y1, x1, y2, x2, conf]
                    output_list = results[output_info.name][0]  # batch 0

                    detections = []
                    for class_id, class_detections in enumerate(output_list):
                        # class_detections is numpy array of shape (N, 5)
                        if len(class_detections) == 0:
                            continue

                        for det in class_detections:
                            y1, x1, y2, x2, conf = det
                            if conf > CONFIDENCE_THRESHOLD:
                                # Scale to original image
                                x1 = int((x1 - pad_x) / scale)
                                y1 = int((y1 - pad_y) / scale)
                                x2 = int((x2 - pad_x) / scale)
                                y2 = int((y2 - pad_y) / scale)
                                x1, y1 = max(0, x1), max(0, y1)
                                x2, y2 = min(orig_w, x2), min(orig_h, y2)
                                detections.append({
                                    'class_id': class_id,
                                    'class_name': COCO_CLASSES[class_id] if class_id < 80 else f"class_{class_id}",
                                    'confidence': float(conf),
                                    'bbox': (x1, y1, x2, y2)
                                })

                    detections.sort(key=lambda x: x['confidence'], reverse=True)

                    # Debug: print first detection
                    if detections:
                        d = detections[0]
                        print(f"Top detection: {d['class_name']} {d['confidence']:.2f} bbox={d['bbox']}")

                    frame = draw_detections(frame, detections)
                    cv2.putText(frame, f"Detections: {len(detections)}", (10, 30),
                               cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

                    cv2.imshow("Hailo YOLOv8", frame)
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        break

    cap.release()
    cv2.destroyAllWindows()
    print("Done.")


if __name__ == "__main__":
    main()
