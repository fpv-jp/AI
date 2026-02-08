#!/usr/bin/env python3
"""
Hailo YOLOv8 Test - Headless (no display)
Saves one frame with detections to file
"""

import cv2
import numpy as np

print("Step 1: Importing Hailo...")
try:
    from picamera2.devices.hailo import Hailo
    print("  OK")
except Exception as e:
    print(f"  FAILED: {e}")
    exit(1)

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

MODEL_PATH = "/usr/share/hailo-models/yolov8s_h8l.hef"
CONFIDENCE_THRESHOLD = 0.4

print("Step 2: Opening camera...")
try:
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("  FAILED: Cannot open camera")
        exit(1)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
    print("  OK")
except Exception as e:
    print(f"  FAILED: {e}")
    exit(1)

print("Step 3: Reading frame...")
try:
    ret, frame = cap.read()
    if not ret:
        print("  FAILED: Cannot read frame")
        exit(1)
    print(f"  OK - Frame shape: {frame.shape}")
except Exception as e:
    print(f"  FAILED: {e}")
    exit(1)

print("Step 4: Loading Hailo model...")
try:
    hailo = Hailo(MODEL_PATH)
    input_shape = hailo.get_input_shape()
    print(f"  OK - Input shape: {input_shape}")
except Exception as e:
    print(f"  FAILED: {e}")
    cap.release()
    exit(1)

print("Step 5: Preparing inference frame...")
try:
    orig_h, orig_w = frame.shape[:2]
    input_h, input_w = input_shape[0], input_shape[1]

    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    scale = min(input_w / orig_w, input_h / orig_h)

    new_w, new_h = int(orig_w * scale), int(orig_h * scale)
    resized = cv2.resize(frame_rgb, (new_w, new_h))

    inference_frame = np.full((input_h, input_w, 3), 114, dtype=np.uint8)
    pad_x = (input_w - new_w) // 2
    pad_y = (input_h - new_h) // 2
    inference_frame[pad_y:pad_y+new_h, pad_x:pad_x+new_w] = resized
    print(f"  OK - Inference frame: {inference_frame.shape}")
except Exception as e:
    print(f"  FAILED: {e}")
    cap.release()
    hailo.close()
    exit(1)

print("Step 6: Running inference...")
try:
    results = hailo.run(inference_frame)
    output_name = list(results.keys())[0]
    output = results[output_name][0]
    print(f"  OK - Output shape: {output.shape}")
except Exception as e:
    print(f"  FAILED: {e}")
    cap.release()
    hailo.close()
    exit(1)

print("Step 7: Extracting detections...")
try:
    detections = []
    for class_id in range(output.shape[0]):
        for det_idx in range(output.shape[2]):
            y1, x1, y2, x2, conf = output[class_id, :, det_idx]
            if conf > CONFIDENCE_THRESHOLD:
                x1 = int((x1 - pad_x) / scale)
                y1 = int((y1 - pad_y) / scale)
                x2 = int((x2 - pad_x) / scale)
                y2 = int((y2 - pad_y) / scale)
                x1 = max(0, min(x1, orig_w))
                y1 = max(0, min(y1, orig_h))
                x2 = max(0, min(x2, orig_w))
                y2 = max(0, min(y2, orig_h))
                detections.append({
                    'class_id': class_id,
                    'class_name': COCO_CLASSES[class_id],
                    'confidence': float(conf),
                    'bbox': (x1, y1, x2, y2)
                })
    print(f"  OK - Found {len(detections)} detections")
    for det in detections[:5]:
        print(f"    - {det['class_name']}: {det['confidence']:.2f}")
except Exception as e:
    print(f"  FAILED: {e}")
    cap.release()
    hailo.close()
    exit(1)

print("Step 8: Drawing and saving...")
try:
    for det in detections:
        x1, y1, x2, y2 = det['bbox']
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, f"{det['class_name']}: {det['confidence']:.2f}",
                   (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

    cv2.imwrite("/home/raspi/hailo_output.jpg", frame)
    print("  OK - Saved to /home/raspi/hailo_output.jpg")
except Exception as e:
    print(f"  FAILED: {e}")

cap.release()
hailo.close()
print("\nDone!")
