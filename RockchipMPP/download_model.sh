#!/bin/bash
# Download YOLOv8s RKNN model for RK3588
# Source: airockchip/rknn_model_zoo (optimized ONNX, pre-converted via rknn-toolkit2)

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
MODEL_DIR="${SCRIPT_DIR}/model"
MODEL_FILE="${MODEL_DIR}/yolov8s.rknn"

# rknn_model_zoo provides ONNX models; we use the Radxa-hosted pre-converted .rknn
# If you need YOLOv8s specifically, convert from ONNX on an x86 machine:
#   1. wget https://ftrg.zbox.filez.com/v2/delivery/data/95f00b0fc900458ba134f8b180b3f7a1/examples/yolov8/yolov8s.onnx
#   2. Use rknn-toolkit2: python convert.py yolov8s.onnx rk3588
#
# For quick start, we download the ONNX and attempt on-device conversion,
# or use a community pre-converted model.

ONNX_URL="https://ftrg.zbox.filez.com/v2/delivery/data/95f00b0fc900458ba134f8b180b3f7a1/examples/yolov8/yolov8s.onnx"
ONNX_FILE="${MODEL_DIR}/yolov8s.onnx"

mkdir -p "${MODEL_DIR}"

if [ -f "${MODEL_FILE}" ]; then
    echo "Model already exists: ${MODEL_FILE}"
    echo "Size: $(du -h "${MODEL_FILE}" | cut -f1)"
    exit 0
fi

# Check if ONNX already downloaded
if [ -f "${ONNX_FILE}" ]; then
    echo "ONNX model already downloaded: ${ONNX_FILE}"
else
    echo "Downloading YOLOv8s ONNX model from rknn_model_zoo..."
    echo "URL: ${ONNX_URL}"
    wget -O "${ONNX_FILE}" "${ONNX_URL}"
    echo "Downloaded: $(du -h "${ONNX_FILE}" | cut -f1)"
fi

# Attempt on-device conversion using rknn-toolkit-lite2
# Note: Full rknn-toolkit2 (x86 only) is preferred for conversion.
# rknn-toolkit-lite2 (on-device) does NOT support model conversion.
echo ""
echo "============================================"
echo "ONNX model downloaded to: ${ONNX_FILE}"
echo ""
echo "rknn-toolkit-lite2 (on-device) cannot convert models."
echo "To convert to .rknn, use rknn-toolkit2 on an x86 PC:"
echo ""
echo "  pip install rknn-toolkit2"
echo "  python3 -c \""
echo "from rknn.api import RKNN"
echo "rknn = RKNN()"
echo "rknn.config(mean_values=[[0,0,0]], std_values=[[255,255,255]], target_platform='rk3588')"
echo "rknn.load_onnx(model='yolov8s.onnx')"
echo "rknn.build(do_quantization=True, dataset='dataset.txt')"
echo "rknn.export_rknn('yolov8s.rknn')"
echo "\""
echo ""
echo "Then copy the .rknn file to: ${MODEL_FILE}"
echo ""
echo "Alternatively, clone rknn_model_zoo and use its conversion script:"
echo "  git clone https://github.com/airockchip/rknn_model_zoo"
echo "  cd rknn_model_zoo/examples/yolov8/python"
echo "  python convert.py ../model/yolov8s.onnx rk3588"
echo "============================================"
