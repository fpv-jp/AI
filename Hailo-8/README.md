# Hailo-8 AI HAT + YOLOv8s (COCO 80クラス) on Raspberry Pi 5

Raspberry Pi 5 + Hailo-8 AI HAT で YOLOv8s をリアルタイム推論するパイプライン。

## 環境

- Raspberry Pi 5
- Hailo-8 AI HAT (26 TOPS)
- Raspberry Pi OS (64-bit, Bookworm)
- USB カメラ (YUYV 640x480@30fps)

## ファイル構成

```
Hailo-8/
├── hailo_yolov8_gstreamer.sh   # GStreamer パイプライン (hailonet + hailofilter)
├── hailo_yolov8_usb.py         # HailoRT Python API 直接利用版 (リアルタイム表示)
├── hailo_test_headless.py      # picamera2 Hailo API 版 (1フレーム保存)
└── README.md
```

## セットアップ

### 1. Hailo-8 AI HAT の取り付け

Raspberry Pi 5 の PCIe スロットに Hailo-8 AI HAT を接続する。

### 2. hailo-all パッケージのインストール

```bash
sudo apt update
sudo apt install hailo-all
sudo reboot
```

`hailo-all` メタパッケージにより以下が一括インストールされる:

| コンポーネント | 内容 |
|---|---|
| HailoRT | ランタイムライブラリ・ドライバ (`hailortcli`, `hailo_platform` Python) |
| TAPPAS | 後処理ライブラリ (`libyolo_hailortpp_post.so` 等) |
| GStreamer プラグイン | `hailonet`, `hailofilter`, `hailooverlay` |
| プリコンパイル済みモデル | `yolov8s_h8l.hef` 等 |
| picamera2 Hailo 統合 | `picamera2.devices.hailo.Hailo` API |

### 3. 動作確認

```bash
# Hailo デバイスの認識確認
hailortcli fw-control identify

# GStreamer プラグインの確認
gst-inspect-1.0 hailonet
```

## 主要ファイルのインストール先

`hailo-all` によりシステムにインストールされるファイル:

| ファイル | パス |
|---|---|
| `yolov8s_h8l.hef` | `/usr/share/hailo-models/yolov8s_h8l.hef` |
| `libyolo_hailortpp_post.so` | `/usr/lib/aarch64-linux-gnu/hailo/tappas/post_processes/libyolo_hailortpp_post.so` |

- **`yolov8s_h8l.hef`**: YOLOv8s を Hailo-8 用に量子化 (INT8) しコンパイルした推論モデル。Hailo Model Zoo のプリコンパイル済みバイナリ
- **`libyolo_hailortpp_post.so`**: YOLO 系モデルの後処理 (NMS・座標デコード) を行う C++ 共有ライブラリ。TAPPAS パッケージに含まれる

> 自前でモデルを変換する場合は Hailo Dataflow Compiler (DFC) を使用する。通常はプリコンパイル済みモデルで十分。

## 使い方

### GStreamer パイプライン (推奨)

```bash
bash hailo_yolov8_gstreamer.sh
```

カメラ映像をリアルタイムで検出・描画・表示する。`hailonet` → `hailofilter` → `hailooverlay` の GStreamer パイプラインで動作。

> カメラデバイスを変更する場合は `hailo_yolov8_gstreamer.sh` 内の `camera-name` を編集する。

### HailoRT Python API 版

```bash
python3 hailo_yolov8_usb.py
```

`hailo_platform` (HailoRT) を直接使用し、OpenCV でリアルタイム表示する。`q` キーで終了。

### ヘッドレステスト

```bash
python3 hailo_test_headless.py
```

1フレームをキャプチャして推論し、結果を `/home/raspi/hailo_output.jpg` に保存する。ディスプレイ不要。

## 3つのアプローチの比較

| | GStreamer (`hailo_yolov8_gstreamer.sh`) | HailoRT API (`hailo_yolov8_usb.py`) | picamera2 (`hailo_test_headless.py`) |
|---|---|---|---|
| API | GStreamer プラグイン | `hailo_platform` VDevice | `picamera2.devices.hailo` |
| 後処理 | C++ `.so` (GPU-like) | Python (NumPy) | Python (NumPy) |
| 表示 | `autovideosink` | OpenCV `imshow` | ファイル保存のみ |
| 用途 | リアルタイム表示 | カスタム処理 | ヘッドレステスト |

## 他プラットフォームとの比較

| | Hailo-8 (RPi 5) | RTX 3080 (DeepStream 8.0) | Jetson Orin Nano Super (DeepStream 7.1) | RK3588 NPU (Rock 5B) |
|---|---|---|---|---|
| モデル形式 | `.hef` | `.onnx` → TensorRT | `.onnx` → TensorRT | `.rknn` |
| 推論 API | `hailonet` / HailoRT | `nvinfer` | `nvinfer` | RKNNLite |
| 後処理 | `libyolo_hailortpp_post.so` | `libnvdsinfer_custom_impl_Yolo.so` | `libnvdsinfer_custom_impl_Yolo.so` | Python (NumPy) |
| 量子化 | INT8 | FP16 | FP16 | INT8 |

## 参考

- [Hailo Raspberry Pi 5 セットアップガイド](https://github.com/hailo-ai/hailo-rpi5-examples) - 公式サンプル集
- [Hailo Model Zoo](https://github.com/hailo-ai/hailo_model_zoo) - プリコンパイル済みモデル
- [Hailo TAPPAS](https://github.com/hailo-ai/tappas) - GStreamer 後処理ライブラリ
- [Hailo Dataflow Compiler](https://hailo.ai/developer-zone/) - カスタムモデル変換ツール (要アカウント)
