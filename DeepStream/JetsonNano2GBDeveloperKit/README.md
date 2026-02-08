# Jetson Nano 2GB - DeepStream 物体認識

## 環境

- Jetson Nano 2GB Developer Kit
- JetPack R32.7.6 (L4T 32.7.6)
- DeepStream 6.0
- CUDA 10.2
- TensorRT 8.2.1
- USBカメラ (YUY2 640x480@30fps)

## モデル

DeepStream 6.0 内蔵の ResNet10 Primary Detector (Nano版) を使用。

検出クラス (4クラス):
- Car (車)
- Bicycle (自転車)
- Person (人)
- Roadsign (道路標識)

モデルファイルは `/opt/nvidia/deepstream/deepstream-6.0/samples/models/Primary_Detector_Nano/` にプリインストール済み。

## USBカメラの確認

```bash
ls /dev/video*
v4l2-ctl --list-devices
```

カメラが `/dev/video0` 以外の場合、`ds_app_config.txt` の `camera-v4l2-dev-node` を変更する。

## 実行方法

### 方法1: deepstream-app (推奨)

```bash
cd /home/jetson/slam/DeepStream/JetsonNano2GBDeveloperKit
deepstream-app -c ds_app_config.txt
```

### 方法2: gst-launch-1.0

```bash
gst-launch-1.0 -e \
  v4l2src device=/dev/video0 ! \
  video/x-raw,format=YUY2,width=640,height=480,framerate=30/1 ! \
  videoconvert ! video/x-raw,format=NV12 ! \
  nvvideoconvert ! 'video/x-raw(memory:NVMM),format=NV12' ! \
  m.sink_0 nvstreammux name=m batch-size=1 width=640 height=480 ! \
  nvinfer config-file-path=/home/jetson/slam/DeepStream/JetsonNano2GBDeveloperKit/ds_infer_primary_nano.txt ! \
  nvvideoconvert ! 'video/x-raw(memory:NVMM),format=RGBA' ! \
  nvdsosd ! \
  nvoverlaysink sync=false
```

## 初回実行時

初回はTensorRTエンジンのビルドが行われるため、起動まで数分かかる。
2回目以降はキャッシュされたエンジンを使用するため即座に起動する。

エンジンファイルは以下に生成される:
```
/opt/nvidia/deepstream/deepstream-6.0/samples/models/Primary_Detector_Nano/resnet10.caffemodel_b1_gpu0_fp16.engine
```

## RTX3080版との違い

| 項目 | RTX3080 | Jetson Nano 2GB |
|------|---------|-----------------|
| DeepStream | 8.0 | 6.0 |
| CUDA | 12.8 | 10.2 |
| モデル | YOLOv8s (80クラス) | ResNet10 (4クラス) |
| 検出対象 | COCO 80クラス全て | Car, Bicycle, Person, Roadsign |
| 精度モード | FP16 | FP16 |
| 表示 | nveglglessink | nvoverlaysink |

## ファイル構成

```
JetsonNano2GBDeveloperKit/
├── README.md                   # このファイル
├── ds_app_config.txt           # deepstream-app 用設定
├── ds_infer_primary_nano.txt   # 推論エンジン設定
└── labels.txt                  # 検出クラスラベル
```
