# RK3588 NPU YOLOv8 リアルタイム物体検出

Radxa Rock 5B (RK3588) の内蔵 NPU (3コア, 6 TOPS) で YOLOv8s をリアルタイム推論するパイプライン。

Raspberry Pi 5 + Hailo-8 AI HAT の GStreamer パイプライン (`../Hailo-8/hailo_yolov8_gstreamer.sh`) と同等の機能を、RKNNLite + OpenCV (Python) で実現する。

## ファイル構成

```
RockchipMPP/
├── rknn_yolov8_realtime.py   # メインスクリプト (RKNNLite + OpenCV)
├── download_model.sh          # モデルダウンロードスクリプト
├── model/
│   ├── yolov8s.onnx           # rknn_model_zoo 最適化済み ONNX (download_model.sh で取得)
│   └── yolov8s.rknn           # RK3588 用量子化モデル (x86 PC で変換)
└── README.md
```

## セットアップ

### 1. python3-opencv インストール

```bash
sudo apt install -y python3-opencv
```

> NumPy 1.24.2、RKNNLite 2.3.0 はプリインストール済み。

### 2. モデル取得

```bash
# ONNX モデルをダウンロード
bash download_model.sh
```

ダウンロードされるのは rknn_model_zoo の最適化済み ONNX ファイル。`.rknn` への変換は **x86 PC** (rknn-toolkit2) で行う必要がある:

```bash
# x86 PC 側
pip install rknn-toolkit2
git clone https://github.com/airockchip/rknn_model_zoo
cd rknn_model_zoo/examples/yolov8/python
python convert.py ../model/yolov8s.onnx rk3588
# 生成された yolov8s.rknn を Rock 5B へコピー
scp ../model/yolov8s.rknn rock@<ROCK5B_IP>:~/slam/RockchipMPP/model/
```

> RKNNLite (オンデバイス) はモデル変換非対応。変換は必ず x86 PC で実施すること。

## 使い方

```bash
# USB カメラ (自動検出)
/usr/bin/python3 rknn_yolov8_realtime.py

# HDMI RX 入力
/usr/bin/python3 rknn_yolov8_realtime.py --camera /dev/video0

# ヘッドレス (コンソール出力のみ)
/usr/bin/python3 rknn_yolov8_realtime.py --headless

# モデルパス指定
/usr/bin/python3 rknn_yolov8_realtime.py --model model/yolov8s.rknn

# キャプチャ解像度変更
/usr/bin/python3 rknn_yolov8_realtime.py --width 1280 --height 720
```

> **重要:** `/usr/bin/python3` (system Python 3.11) を使用すること。pyenv の Python 3.14 では RKNNLite が動作しない。

### コマンドライン引数

| 引数 | デフォルト | 説明 |
|------|-----------|------|
| `--model` | `model/yolov8s.rknn` | .rknn モデルファイルパス |
| `--camera` | 自動検出 | カメラデバイス (`/dev/videoN`) |
| `--headless` | off | ディスプレイなしモード |
| `--width` | 640 | キャプチャ幅 |
| `--height` | 480 | キャプチャ高さ |

### 操作

- `q` キー: 終了
- `Ctrl+C`: 終了 (ヘッドレスモード)

## 技術詳細

### アーキテクチャ

```
USB Camera / HDMI RX
        |
    OpenCV VideoCapture
        |
    前処理 (letterbox 640x640, BGR→RGB, uint8)
        |
    RKNNLite NPU 推論 (3コア並列)
        |
    9 出力テンソル (3スケール x 3テンソル)
        |
    後処理 (DFL + NMS, 純 NumPy)
        |
    cv2.imshow / コンソール出力
```

### NPU 出力フォーマット

YOLOv8 RKNN モデルは 9 テンソルを出力する (3スケール x 3種):

| スケール | ボックス回帰 | クラススコア | スコア合計 |
|---------|-------------|------------|-----------|
| 80x80 | `[1,80,80,64]` | `[1,80,80,80]` | `[1,80,80,1]` |
| 40x40 | `[1,40,40,64]` | `[1,40,40,80]` | `[1,40,40,1]` |
| 20x20 | `[1,20,20,64]` | `[1,20,20,80]` | `[1,20,20,1]` |

> RKNNLite on-device は NHWC 形式で出力。スクリプト内で自動判定し NCHW に変換する。

### DFL (Distribution Focal Loss) デコード

ボックス回帰の 64 チャネル = 4辺 x 16ビン。各辺について 16 離散値の確率分布を softmax → 期待値計算で距離に変換する。RKNN モデルは softmax を NPU グラフから除外しており (量子化精度の問題)、CPU 側の後処理で実行する。

### Hailo-8 との比較

| | Hailo-8 (RPi 5) | RK3588 NPU (Rock 5B) |
|---|---|---|
| API | GStreamer プラグイン | RKNNLite Python API |
| モデル形式 | `.hef` | `.rknn` |
| 後処理 | C++ 共有ライブラリ | Python (NumPy) |
| 推論性能 | ~30 FPS (8L) | ~38 FPS (INT8, 1コア) |
| パイプライン | `hailonet` → `hailofilter` → `hailooverlay` | Python ループ |

## 参考

- [airockchip/rknn_model_zoo](https://github.com/airockchip/rknn_model_zoo) - モデル変換・後処理リファレンス
- [rockchip-linux/rknn-toolkit2](https://github.com/rockchip-linux/rknn-toolkit2) - RKNN Toolkit (x86 変換ツール)
- [Radxa RKNN ドキュメント](https://docs.radxa.com/en/rock5/rock5b/app-development/rknn_toolkit_lite2) - Rock 5B RKNN セットアップ
