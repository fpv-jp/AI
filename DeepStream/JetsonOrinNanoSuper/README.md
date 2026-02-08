# DeepStream + YOLOv8s (COCO 80クラス) on Jetson Orin Nano Super

RTX 3080 の YOLOv8s パイプラインを、Jetson Orin Nano Super + DeepStream 7.1 で再現する手順。

## 環境

- Jetson Orin Nano Super (Ubuntu 22.04)
- DeepStream 7.1
- CUDA 12.6
- TensorRT 10.3
- Python 3.10.12 (`/usr/bin/python3.10`)
- ELECOM 8MP USB カメラ (YUYV 640x480@30fps)

## 1. nvcc のインストール

```bash
sudo apt install cuda-nvcc-12-6
```

## 2. Python 仮想環境の作成と依存パッケージのインストール

pyenv の Python ではなく、システムの Python 3.10 を使う（ultralytics 互換性のため）：

```bash
/usr/bin/python3.10 -m venv ~/slam/DeepStream/JetsonOrinNanoSuper/venv
~/slam/DeepStream/JetsonOrinNanoSuper/venv/bin/pip install ultralytics onnx onnxslim onnxruntime
```

## 3. DeepStream-Yolo のクローンとビルド

```bash
cd ~/slam/DeepStream/JetsonOrinNanoSuper
git clone https://github.com/marcoslucianops/DeepStream-Yolo.git
```

カスタムパーサーライブラリのビルド（インクルードパスを明示指定）：

```bash
cd ~/slam/DeepStream/JetsonOrinNanoSuper/DeepStream-Yolo/nvdsinfer_custom_impl_Yolo
CUDA_VER=12.6 make -j$(nproc) \
  CFLAGS="-Wall -std=c++11 -shared -fPIC -Wno-error=deprecated-declarations \
  -I/opt/nvidia/deepstream/deepstream-7.1/sources/includes \
  -I/usr/local/cuda-12.6/include" \
  CUFLAGS="-I/opt/nvidia/deepstream/deepstream-7.1/sources/includes \
  -I/usr/local/cuda-12.6/include"
```

成果物: `libnvdsinfer_custom_impl_Yolo.so`

## 4. YOLOv8s モデルのエクスポート（DeepStream-Yolo 専用形式）

**重要**: ultralytics 標準の `model.export()` ではなく、DeepStream-Yolo 専用のエクスポートスクリプトを使う。これにより出力テンソルが `[batch, 8400, 6]` (x1, y1, x2, y2, score, class_id) 形式に変換される。

```bash
cd ~/slam/DeepStream/JetsonOrinNanoSuper
# YOLOv8s の重みをダウンロード（初回のみ）
wget https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov8s.pt

# DeepStream-Yolo 専用形式でエクスポート
~/slam/DeepStream/JetsonOrinNanoSuper/venv/bin/python3 \
  DeepStream-Yolo/utils/export_yoloV8.py \
  -w yolov8s.pt --simplify --batch 1
```

生成物:
- `yolov8s.onnx` - ONNX モデル
- `labels.txt` - COCO 80クラスのラベルファイル

## 5. nvinfer 設定ファイル

`ds_yolov8s.txt`（本リポジトリに含まれる）：

```ini
[property]
gpu-id=0
net-scale-factor=0.0039215697906911373
model-color-format=0
onnx-file=/home/orion/slam/DeepStream/JetsonOrinNanoSuper/yolov8s.onnx
labelfile-path=/home/orion/slam/DeepStream/JetsonOrinNanoSuper/labels.txt
batch-size=1
network-mode=2
num-detected-classes=80
interval=0
gie-unique-id=1
process-mode=1
network-type=0
cluster-mode=2
maintain-aspect-ratio=1
symmetric-padding=1
parse-bbox-func-name=NvDsInferParseYolo
custom-lib-path=/home/orion/slam/DeepStream/JetsonOrinNanoSuper/DeepStream-Yolo/nvdsinfer_custom_impl_Yolo/libnvdsinfer_custom_impl_Yolo.so
engine-create-func-name=NvDsInferYoloCudaEngineGet

[class-attrs-all]
nms-iou-threshold=0.45
pre-cluster-threshold=0.25
topk=300
```

## 6. パイプラインの実行

```bash
gst-launch-1.0 -e \
  v4l2src device=/dev/video0 ! \
  video/x-raw,format=YUY2,width=640,height=480,framerate=30/1 ! \
  videoconvert ! video/x-raw,format=NV12 ! \
  nvvideoconvert ! 'video/x-raw(memory:NVMM),format=NV12' ! \
  m.sink_0 nvstreammux name=m batch-size=1 width=640 height=480 ! \
  nvinfer config-file-path=/home/orion/slam/DeepStream/JetsonOrinNanoSuper/ds_yolov8s.txt ! \
  nvvideoconvert ! 'video/x-raw(memory:NVMM),format=RGBA' ! \
  nvdsosd ! \
  nveglglessink sync=false
```

- 初回実行時は TensorRT エンジンのビルドに数分かかる
- エンジンはキャッシュされ、2回目以降は即起動

## パイプライン対応表

| Raspi (Hailo H8L) | RTX 3080 (DeepStream 8.0) | Jetson Orin Nano Super (DeepStream 7.1) |
|---|---|---|
| `libcamerasrc` | `v4l2src` | `v4l2src` |
| `videoconvert ! videoscale` | `videoconvert ! nvvideoconvert` | `videoconvert ! nvvideoconvert` |
| `hailonet` (YOLOv8s HEF) | `nvstreammux ! nvinfer` (YOLOv8s TensorRT FP16) | `nvstreammux ! nvinfer` (YOLOv8s TensorRT FP16) |
| `hailofilter` (後処理) | `NvDsInferParseYolo` (カスタムパーサー) | `NvDsInferParseYolo` (カスタムパーサー) |
| `hailooverlay` | `nvdsosd` | `nvdsosd` |
| `autovideosink` | `nveglglessink` | `nveglglessink` |

## 注意事項

- `engine-create-func-name=NvDsInferYoloCudaEngineGet` は必須。これにより DeepStream-Yolo がエンジンビルド時に YOLO デコードレイヤーを追加し、出力テンソルを正しく設定する
- `model-engine-file` は指定しない（カスタムエンジンローダーが独自にキャッシュを管理する）
- TensorRT エンジンは GPU ごとに再ビルドが必要（RTX 3080 のエンジンは Jetson では使えない）
- SSH 接続時は `DISPLAY=:0` を先頭に付ける
- ONNX エクスポートには必ず DeepStream-Yolo の `export_yoloV8.py` を使う（ultralytics 標準エクスポートの出力形式 `[1, 84, 8400]` は非対応）
