<!-- Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license -->

<div align="center">
  <p>
    <a href="https://www.ultralytics.com/vlm?utm_source=github&utm_medium=referral&utm_campaign=vlm-launch&utm_content=banner" target="_blank">
      <img width="100%" src="https://raw.githubusercontent.com/ultralytics/assets/main/yolov8/banner-yolov8.png" alt="Ultralytics VLM 横幅"></a>
  </p>

[中文](https://docs.ultralytics.com/zh/inference) | [한국어](https://docs.ultralytics.com/ko/inference) | [日本語](https://docs.ultralytics.com/ja/inference) | [Русский](https://docs.ultralytics.com/ru/inference) | [Deutsch](https://docs.ultralytics.com/de/inference) | [Français](https://docs.ultralytics.com/fr/inference) | [Español](https://docs.ultralytics.com/es/inference) | [Português](https://docs.ultralytics.com/pt/inference) | [Türkçe](https://docs.ultralytics.com/tr/inference) | [Tiếng Việt](https://docs.ultralytics.com/vi/inference) | [العربية](https://docs.ultralytics.com/ar/inference) <br>

</div>

# 🦀 Ultralytics YOLO Rust Inference

<div align="center">

[English](README.md) | [简体中文](README.zh-CN.md)

</div>

<div align="center">

[![Ultralytics Discord](https://img.shields.io/discord/1089800235347353640?logo=discord&logoColor=white&label=Discord&color=blue)](https://discord.com/invite/ultralytics)
[![Ultralytics Forums](https://img.shields.io/discourse/users?server=https%3A%2F%2Fcommunity.ultralytics.com&logo=discourse&label=Forums&color=blue)](https://community.ultralytics.com)
[![Ultralytics Reddit](https://img.shields.io/reddit/subreddit-subscribers/ultralytics?style=flat&logo=reddit&logoColor=white&label=Reddit&color=blue)](https://www.reddit.com/r/Ultralytics/)
[![codecov](https://codecov.io/github/ultralytics/inference/branch/main/graph/badge.svg)](https://app.codecov.io/github/ultralytics/inference)
[![CI](https://github.com/ultralytics/inference/actions/workflows/ci.yml/badge.svg)](https://github.com/ultralytics/inference/actions/workflows/ci.yml)
[![arXiv](https://img.shields.io/badge/arXiv-2606.03748-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2606.03748)

[![Crates.io](https://img.shields.io/crates/v/ultralytics-inference?logo=rust&logoColor=white&label=crates.io&color=CE422B)](https://crates.io/crates/ultralytics-inference)
[![docs.rs](https://img.shields.io/docsrs/ultralytics-inference?logo=docs.rs&logoColor=white&label=docs.rs&color=CE422B)](https://docs.rs/ultralytics-inference)
[![Downloads](https://img.shields.io/crates/d/ultralytics-inference?logo=rust&logoColor=white&label=downloads&color=CE422B)](https://crates.io/crates/ultralytics-inference)
[![MSRV](https://img.shields.io/crates/msrv/ultralytics-inference?logo=rust&logoColor=white&color=CE422B)](https://crates.io/crates/ultralytics-inference)
[![License](https://img.shields.io/crates/l/ultralytics-inference?label=license&color=blue)](https://github.com/ultralytics/inference/blob/main/LICENSE)
[![dependency status](https://deps.rs/repo/github/ultralytics/inference/status.svg)](https://deps.rs/repo/github/ultralytics/inference)

</div>

[Ultralytics](https://www.ultralytics.com) 基于多年计算机视觉与 AI 基础研究，打造业界领先的顶尖（SOTA）[YOLO 模型](https://www.ultralytics.com/yolo)。我们的模型持续更新以提升性能与灵活性，具有**快速**、**准确**、**易用**的特点。它们在[目标检测](https://docs.ultralytics.com/tasks/detect)、[实例分割](https://docs.ultralytics.com/tasks/segment)、[语义分割](https://docs.ultralytics.com/tasks/semantic)、[深度估计](https://docs.ultralytics.com/tasks/depth)、[图像分类](https://docs.ultralytics.com/tasks/classify)、[姿态估计](https://docs.ultralytics.com/tasks/pose)和[定向目标检测](https://docs.ultralytics.com/tasks/obb)任务中表现出色，并可在视频帧间[跟踪](https://docs.ultralytics.com/modes/track)已检测到的目标。

本库是用 Rust 编写的高性能 YOLO 推理库，基于 [ONNX Runtime](https://onnxruntime.ai) 为上述模型提供快速、安全、高效的接口。它可运行上述全部任务，支持图像、视频文件以及摄像头或网络流（RTSP、RTMP、UDP 和 HTTP），API 设计与 [Ultralytics Python 包](https://github.com/ultralytics/ultralytics)保持一致，且无需 Python 或 PyTorch 运行时。

详细文档请见 [Ultralytics 文档](https://docs.ultralytics.com/zh/inference)。如需支持，请通过 [GitHub Issues](https://github.com/ultralytics/inference/issues/new/choose) 反馈。欢迎加入 [Discord](https://discord.com/invite/ultralytics)、[Reddit](https://www.reddit.com/r/ultralytics/) 和 [Ultralytics 社区论坛](https://community.ultralytics.com)参与讨论！

如需商业用途，请通过 [Ultralytics 授权](https://www.ultralytics.com/license)申请企业许可证。

<a href="https://platform.ultralytics.com/ultralytics/yolo26" target="_blank">
  <img width="100%" src="https://raw.githubusercontent.com/ultralytics/assets/58d157eb23a8b0e12a5935a401e595f64be84f84/yolo/performance-comparison.png" alt="YOLO26 在 RTX PRO 6000 上的性能">
</a>

<div align="center">
  <a href="https://github.com/ultralytics"><img src="https://github.com/ultralytics/assets/raw/main/social/logo-social-github.png" width="2%" alt="Ultralytics GitHub"></a>
  <img src="https://github.com/ultralytics/assets/raw/main/social/logo-transparent.png" width="2%" alt="space">
  <a href="https://www.linkedin.com/company/ultralytics/"><img src="https://github.com/ultralytics/assets/raw/main/social/logo-social-linkedin.png" width="2%" alt="Ultralytics LinkedIn"></a>
  <img src="https://github.com/ultralytics/assets/raw/main/social/logo-transparent.png" width="2%" alt="space">
  <a href="https://twitter.com/ultralytics"><img src="https://github.com/ultralytics/assets/raw/main/social/logo-social-twitter.png" width="2%" alt="Ultralytics Twitter"></a>
  <img src="https://github.com/ultralytics/assets/raw/main/social/logo-transparent.png" width="2%" alt="space">
  <a href="https://www.youtube.com/ultralytics?sub_confirmation=1"><img src="https://github.com/ultralytics/assets/raw/main/social/logo-social-youtube.png" width="2%" alt="Ultralytics YouTube"></a>
  <img src="https://github.com/ultralytics/assets/raw/main/social/logo-transparent.png" width="2%" alt="space">
  <a href="https://www.tiktok.com/@ultralytics"><img src="https://github.com/ultralytics/assets/raw/main/social/logo-social-tiktok.png" width="2%" alt="Ultralytics TikTok"></a>
  <img src="https://github.com/ultralytics/assets/raw/main/social/logo-transparent.png" width="2%" alt="space">
  <a href="https://ultralytics.com/bilibili"><img src="https://github.com/ultralytics/assets/raw/main/social/logo-social-bilibili.png" width="2%" alt="Ultralytics BiliBili"></a>
  <img src="https://github.com/ultralytics/assets/raw/main/social/logo-transparent.png" width="2%" alt="space">
  <a href="https://discord.com/invite/ultralytics"><img src="https://github.com/ultralytics/assets/raw/main/social/logo-social-discord.png" width="2%" alt="Ultralytics Discord"></a>
</div>

## ✨ 功能

- 🚀 **高性能**：纯 Rust 实现，使用零成本抽象。
- 🎯 **兼容 Ultralytics API**：`Results`、`Boxes`、`Masks`、`Keypoints`、`Probs`、`Obb`、`SemanticMask` 和 `DepthMap` 类型与 Python API 形态保持一致。
- 🔧 **多后端支持**：通过 ONNX Runtime 支持 CPU、XNNPACK、CUDA、TensorRT、CoreML、OpenVINO 等后端。
- 📦 **双用途**：既可作为 Rust 项目的库，也可作为独立 CLI 应用。
- 🏷️ **自动读取元数据**：自动读取 ONNX 模型中的类别名称、任务类型和输入尺寸。
- ⬇️ **自动下载**：本地不存在时，自动下载支持的 YOLO26、YOLO11 和 YOLOv8 ONNX 模型（尺寸：n/s/m/l/x）。
- 🖼️ **多输入源**：支持图片、目录、glob 模式、视频文件、摄像头和流。
- 🎞️ **目标跟踪**：BoT-SORT、ByteTrack、OC-SORT、Deep OC-SORT、FastTrack、TrackTrack 和 Ultralytics Tracker（默认），支持相机运动补偿和 ReID，结果与 Ultralytics 一致（`track` 特性），也可在浏览器中使用。
- 🪶 **轻量运行时**：不需要 PyTorch、TensorFlow 或 Python 运行时。

## ✨ 模型

<a href="https://docs.ultralytics.com/tasks" target="_blank">
    <img width="100%" src="https://cdn.ul.run/i/c99d914c3958d0755b5a3d7204b6f24a.avif" alt="Ultralytics YOLO 支持的任务">
</a>
<br>
<br>

本库可运行 [YOLOv8](https://docs.ultralytics.com/models/yolov8)、[YOLO11](https://docs.ultralytics.com/models/yolo11) 和 [YOLO26](https://docs.ultralytics.com/models/yolo26) 的 ONNX 模型。这些模型涵盖[检测](https://docs.ultralytics.com/tasks/detect)、[分割](https://docs.ultralytics.com/tasks/segment)、[语义分割](https://docs.ultralytics.com/tasks/semantic)、单目[深度估计](https://docs.ultralytics.com/tasks/depth)（仅 YOLO26）、[分类](https://docs.ultralytics.com/tasks/classify)、[姿态估计](https://docs.ultralytics.com/tasks/pose)和 [OBB](https://docs.ultralytics.com/tasks/obb)，其中检测和分割在 [COCO](https://docs.ultralytics.com/datasets/detect/coco) 上预训练，语义分割在 [Cityscapes](https://docs.ultralytics.com/datasets/semantic/cityscapes) 上预训练，深度估计在广泛的多数据集混合上预训练（在 [NYU Depth V2](https://cs.nyu.edu/~fergus/datasets/nyu_depth_v2.html) 上评估），分类在 [ImageNet](https://docs.ultralytics.com/datasets/classify/imagenet) 上预训练，姿态估计在 [COCO-Pose](https://docs.ultralytics.com/datasets/pose/coco) 上预训练，OBB 在 [DOTAv1](https://docs.ultralytics.com/datasets/obb/dota-v2#dota-v10) 上预训练。所有[模型](https://docs.ultralytics.com/models)在首次使用时自动从最新的 Ultralytics [发布](https://github.com/ultralytics/assets/releases)下载。

[RT-DETR](https://docs.ultralytics.com/models/rtdetr) 检测模型也可以运行。没有可直接下载的 RT-DETR ONNX 文件，需要先自行导出（见下文）。导出之后，它与本库的其他模型一样加载和运行，并支持全部设备。

## 🚀 快速开始

### 前置条件

- [Rust 1.92+](https://rustup.rs/)（通过 rustup 安装）。
- YOLO ONNX 模型（从 Ultralytics 导出：`yolo export model=yolo26n.pt format=onnx`）。

### 系统依赖

从源码构建（包括 `cargo install`）会编译原生 crate，因此需要 C 编译器。在 Linux 上还需要 `pkg-config` 和 OpenSSL 开发头文件，HTTPS 模型/资源下载器会链接它们。macOS 和 Windows 使用系统自带的 TLS 后端，因此只需 C 工具链。

```bash
# Debian/Ubuntu
sudo apt install build-essential pkg-config libssl-dev

# Fedora/RHEL
sudo dnf install gcc gcc-c++ pkgconf-pkg-config openssl-devel

# Arch
sudo pacman -S base-devel openssl pkgconf

# macOS（Xcode Command Line Tools 提供 clang 编译器）
xcode-select --install

# Windows：从 Visual Studio Build Tools 安装
# “使用 C++ 的桌面开发”工作负载（https://visualstudio.microsoft.com/downloads/）
```

### 安装

```bash
# 从 crates.io 全局安装 CLI
cargo install ultralytics-inference

# 使用自定义 features 全局安装 CLI
# 最小构建（禁用默认 features）
cargo install ultralytics-inference --no-default-features

# 启用视频支持
cargo install ultralytics-inference --features video

# 启用多个加速后端
cargo install ultralytics-inference --features "cuda,tensorrt"
```

### 开发安装

```bash
# 直接从 git 仓库安装 CLI
cargo install --git https://github.com/ultralytics/inference.git ultralytics-inference

# 或克隆源码、构建并安装
git clone https://github.com/ultralytics/inference.git
cd inference
cargo build --release

# 从本地 checkout 安装
cargo install --path . --locked
```

`cargo install` 会把二进制文件安装到 Cargo 默认 bin 目录：

- macOS/Linux：`~/.cargo/bin`
- Windows：`%USERPROFILE%\.cargo\bin`

确认该目录已加入 `PATH` 后，可在任意位置运行：

```bash
ultralytics-inference help
```

### 将 YOLO 模型导出为 ONNX

以下示例使用 Ultralytics `>=8.4.142`。对于 detect、segment、pose 和 OBB，
`nms=None`（默认值）导出原始的一对多输出，由本库执行 NMS；
`nms=False` 在模型支持时选择无 NMS 的一对一检测头（例如 YOLO26）；
`nms=True` 将 NMS 嵌入 ONNX 图中。本库支持这三种输出布局。
semantic、depth 和 classify 使用 `nms=None`。现有的兼容 ONNX 文件
无需重新导出即可继续加载。

```bash
pip install -U "ultralytics[export-base]>=8.4.142"

# 使用 Ultralytics CLI（FP32，默认）
yolo export model=yolo26n.pt format=onnx

# FP16（半精度）——模型体积约小 50%
yolo export model=yolo26n.pt format=onnx quantize=16

# RT-DETR（仅检测）
yolo export model=rtdetr-l.pt format=onnx
```

```python
# 或使用 Python
from ultralytics import YOLO

model = YOLO("yolo26n.pt")
model.export(format="onnx")  # FP32 (默认)
model.export(format="onnx", quantize=16)  # FP16 (半精度)
```

```python
# RT-DETR 使用独立的类
from ultralytics import RTDETR

RTDETR("rtdetr-l.pt").export(format="onnx")
```

> **精度 / 量化：** Ultralytics ≥8.4 使用统一的 `quantize` 参数，取代已弃用的
> `half=True` / `int8=True` 标志。对于 ONNX，支持的取值为 `32`/`fp32`（FP32，默认）、
> `16`/`fp16`（FP16）和 `8`/`int8`（INT8——需通过 `data=` 提供校准数据集）。旧标志
> 仍可使用，但会触发弃用警告。详见
> [导出文档](https://docs.ultralytics.com/modes/export) 和
> [ONNX 集成指南](https://docs.ultralytics.com/integrations/onnx)。

### 运行推理

```bash
# 使用默认参数（自动下载 yolo26n.onnx 和示例图片）
ultralytics-inference predict

# 选择任务：自动下载对应任务的 nano 模型
ultralytics-inference predict --task segment  # 下载 yolo26n-seg.onnx
ultralytics-inference predict --task semantic # 下载 yolo26n-sem.onnx（仅 YOLO26）
ultralytics-inference predict --task depth    # 下载 yolo26n-depth.onnx（仅 YOLO26）
ultralytics-inference predict --task classify # 下载 yolo26n-cls.onnx
ultralytics-inference predict --task pose     # 下载 yolo26n-pose.onnx
ultralytics-inference predict --task obb      # 下载 yolo26n-obb.onnx

# 使用显式模型（任务从模型元数据读取）
ultralytics-inference predict --model yolo26n.onnx --source image.jpg

# 自动下载任意支持尺寸（n/s/m/l/x）的 YOLO26、YOLO11 和 YOLOv8 模型
ultralytics-inference predict --model yolo26l.onnx --source image.jpg
ultralytics-inference predict --model yolo11x-seg.onnx --source image.jpg
ultralytics-inference predict --model yolov8n.onnx --source image.jpg

# RT-DETR，使用上面导出的 ONNX 文件
ultralytics-inference predict --model rtdetr-l.onnx --source image.jpg

# 对图片目录运行推理
ultralytics-inference predict --model yolo26n.onnx --source assets/

# 自定义阈值
ultralytics-inference predict -m yolo26n.onnx -s image.jpg --conf 0.5 --iou 0.45

# 按类别 ID 过滤
ultralytics-inference predict --model yolo26n.onnx --source image.jpg --classes 0
ultralytics-inference predict --model yolo26n.onnx --source image.jpg --classes "0,1,2"

# 可视化并设置自定义图片尺寸
ultralytics-inference predict --model yolo26n.onnx --source video.mp4 --show --imgsz 1280

# 对大图、小目标和视频帧进行切片推理（窗口重叠 20%，结果合并）
ultralytics-inference predict --model yolo26n.onnx --source aerial.jpg --tile 640

# 场景文字识别：YOLO26-Text 检测文字，PaddleOCR 识别（自动下载 yolo26n-text.onnx 和 OCR 模型）
ultralytics-inference predict --ocr --source sign.jpg

# 使用 PaddleOCR 语言模型识别韩文、西里尔文、阿拉伯文等文字
ultralytics-inference predict --ocr korean_PP-OCRv5_mobile_rec --source sign.jpg

# 为视频输入保存单帧
ultralytics-inference predict --model yolo26n.onnx --source video.mp4 --save-frames

# 矩形推理
ultralytics-inference predict --model yolo26n.onnx --source image.jpg --rect

# 语义分割：将每张图片的 PNG 类别图写入 runs/semantic/predictN/results/
ultralytics-inference predict --task semantic --source cityscapes/ --save-json

# 深度估计：将彩色化的深度图叠加到原图并保存到 runs/depth/predictN/
ultralytics-inference predict --task depth --source image.jpg
```

### 示例输出

```bash
ultralytics-inference predict
```

```text
WARNING ⚠️ 'model' argument is missing. Using default '--model=yolo26n.onnx'.
WARNING ⚠️ 'source' argument is missing. Using default images: https://ultralytics.com/images/bus.jpg, https://ultralytics.com/images/zidane.jpg
Ultralytics Inference 0.0.71 🚀 Rust ONNX FP32 CPU
Using ONNX Runtime CPUExecutionProvider
YOLO26n summary: 80 classes, imgsz=(640, 640)

image 1/2 /home/ultralytics/inference/bus.jpg: 640x640 4 persons, 1 bus, 36.4ms
image 2/2 /home/ultralytics/inference/zidane.jpg: 640x640 2 persons, 1 tie, 28.6ms
Speed: 1.5ms preprocess, 32.5ms inference, 0.5ms postprocess per image at shape (1, 3, 640, 640)
Results saved to runs/detect/predict
💡 Learn more at https://docs.ultralytics.com/modes/predict
```

**使用 `--task`（自动下载匹配的 nano 模型）：**

```bash
ultralytics-inference predict --task segment
```

```text
WARNING ⚠️ 'model' argument is missing. Using default '--model=yolo26n-seg.onnx'.
WARNING ⚠️ 'source' argument is missing. Using default images: https://ultralytics.com/images/bus.jpg, https://ultralytics.com/images/zidane.jpg
Ultralytics Inference 0.0.71 🚀 Rust ONNX FP32 CPU
Using ONNX Runtime CPUExecutionProvider
YOLO26n-seg summary: 80 classes, imgsz=(640, 640)

image 1/2 /home/ultralytics/inference/bus.jpg: 640x640 3 persons, 1 bus, 48.2ms
image 2/2 /home/ultralytics/inference/zidane.jpg: 640x640 2 persons, 1 tie, 38.1ms
Speed: 1.6ms preprocess, 44.3ms inference, 1.2ms postprocess per image at shape (1, 3, 640, 640)
Results saved to runs/segment/predict
💡 Learn more at https://docs.ultralytics.com/modes/predict
```

## 📚 使用方式

### 作为 CLI 工具

```bash
# 显示帮助
ultralytics-inference help

# 显示版本
ultralytics-inference version

# 运行推理
ultralytics-inference predict --model yolo26n.onnx --source image.jpg

# 跟踪视频中的目标（`track` 和 `video` 特性）
ultralytics-inference track --model yolo26n.onnx --source video.mp4 --tracker ultralytics-tracker.yaml
```

`track` 接受所有 `predict` 选项以及 `--tracker`，即跟踪器名称（`botsort`、`bytetrack`、`ocsort`、`deepocsort`、`fasttrack`、`tracktrack`、`ultralytics-tracker`，可带或不带 `.yaml`）或包含 [Ultralytics 跟踪器配置](https://github.com/ultralytics/ultralytics/tree/main/ultralytics/cfg/trackers) 键的 YAML 文件。与 Ultralytics 一样，默认使用 `ultralytics-tracker.yaml`、`--conf 0.1`，并保存到 `runs/<task>/track`。`model: auto` 时 `with_reid: True` 会下载 `yolo26n-reid.onnx`（`ultralytics-tracker` 不会）。`gmc_method` 支持 `sparseOptFlow` 和 `none`。在图外运行 NMS 的检测模型上，`ultralytics-tracker` 还会像 Ultralytics 一样，把被重叠的相邻框经 NMS 移除的框还给最近出现过的 ID。分块推理不使用此功能。在视频中，`--conf` 决定哪些框可以开始或显示跟踪；对于检测模型，较弱的检测框仍会帮助跟踪器判断场景。

`ultralytics-tracker` 默认仅按运动匹配；模型以 `embed=1` 导出（`ultralytics>=8.4.234`）时，还会按检测器外观匹配，`embed=1` 会把最细的 Detect 特征图追加为最后一个输出。支持 ONNX 和 OpenVINO IR 模型：

```bash
yolo export model=yolo26n.pt format=onnx embed=1
```

```python
from ultralytics import YOLO

YOLO("yolo26n.pt").export(format="onnx", embed=1)  # 或 format="openvino"
```

`--help` 和 `--version` 也可作为标准别名使用。

**CLI 选项：**

| 选项                      | 简写 | 说明                                                                                                                                                                  | 默认值                                                          |
| ------------------------- | ---- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------- |
| `--model`                 | `-m` | ONNX 模型文件路径，或 OpenVINO `.xml` 文件或导出文件夹；若为已知 YOLOv8/YOLO11/YOLO26 名称则自动下载                                                                  | `yolo26n.onnx`                                                  |
| `--task`                  |      | 任务类型（`detect`、`segment`、`semantic`\*、`depth`\*、`classify`、`pose`、`obb`）；省略 `--model` 时选择 nano 模型                                                  | `detect`                                                        |
| `--source`                | `-s` | 输入源（图片、目录、glob、视频、摄像头索引或 URL）                                                                                                                    | 与任务相关的 Ultralytics URL 资源                               |
| `--conf`                  |      | 置信度阈值                                                                                                                                                            | `0.25`（`track` 为 `0.1`）                                      |
| `--iou`                   |      | NMS IoU 阈值                                                                                                                                                          | `0.5`                                                           |
| `--max-det`               |      | 最大检测数量                                                                                                                                                          | `1000`                                                          |
| `--imgsz`                 |      | 推理图片尺寸                                                                                                                                                          | 模型元数据                                                      |
| `--rect [<BOOL>]`         |      | 启用矩形推理（最小填充）                                                                                                                                              | `true`                                                          |
| `--tile [<TILE>]`         |      | 切片推理的窗口尺寸，窗口互相重叠；不带值的 `--tile` 使用 `--imgsz`                                                                                                    | 关闭                                                            |
| `--tile-overlap`          |      | 每个切片窗口与相邻窗口重叠的比例                                                                                                                                      | `0.2`                                                           |
| `--retina-masks [<BOOL>]` |      | 以原图尺寸生成分割掩码，而不是推理尺寸                                                                                                                                | `true`                                                          |
| `--ocr [<RECOGNIZER>]`    |      | 使用 PaddleOCR 识别每个框、旋转框或掩码中的文字；不带值时使用 PP-OCRv6，也可指定 PP-OCRv5 语言模型；省略 `--model` 时使用 `yolo26n-text.onnx`                         | 关闭                                                            |
| `--batch`                 |      | 推理 batch size                                                                                                                                                       | `1`                                                             |
| `--quantize`              |      | 推理精度：`8`、`16`、`32`、`int8`、`fp16`、`fp32`、`w8a8`、`w16a16`、`w32a32`、`w8a16` 或 `w8a32`                                                                     | 模型精度                                                        |
| `--save [<BOOL>]`         |      | 将标注结果保存到 runs/\<task\>/predict                                                                                                                                | `true`                                                          |
| `--save-frames`           |      | 为视频输入保存单帧（而不是视频文件）                                                                                                                                  | `false`                                                         |
| `--save-json`             |      | 保存语义分割类别图 PNG，便于外部评估                                                                                                                                  | `false`                                                         |
| `--show`                  |      | 在窗口中显示结果                                                                                                                                                      | `false`                                                         |
| `--show-labels [<BOOL>]`  |      | 在框标签中显示类别名称                                                                                                                                                | `true`                                                          |
| `--show-conf [<BOOL>]`    |      | 在框标签中显示置信度                                                                                                                                                  | `true`                                                          |
| `--show-boxes [<BOOL>]`   |      | 绘制框及其标签                                                                                                                                                        | `true`                                                          |
| `--line-width`            |      | 框线宽（像素），同时决定标签大小                                                                                                                                      | 按图片尺寸                                                      |
| `--device`                |      | 设备字符串，例如 cpu、cuda:0、coreml、directml:0、xpu、npu、tensorrt:0、rocm:0、migraphx:0、xnnpack；每个设备需要启用对应 feature，请求的设备未编译或加载失败时会报错 | 自动（选择可用的最佳提供方；未启用任何加速 feature 时为 `cpu`） |
| `--verbose [<BOOL>]`      |      | 显示详细输出                                                                                                                                                          | `true`                                                          |
| `--classes`               |      | 按类别 ID 过滤，例如 `0`、`"0,1,2"` 或 `"[0, 1, 2]"`                                                                                                                  | 所有类别                                                        |
| `--tracker`               |      | 仅 `track`：跟踪器名称或 YAML 文件                                                                                                                                    | `ultralytics-tracker.yaml`                                      |

`[<BOOL>]` 表示该标志的值是可选的：单独传入（`--rect`）即为 `true`，也可显式使用 `--rect false` 或 `--rect=false` 关闭。

旧版 `--half` 标志仍可向后兼容，会映射为 `--quantize 16`，并发出与 Ultralytics Python 相同的弃用警告。显式的 `--quantize` 值优先。

在 CPU 上，ONNX Runtime 会在创建推理会话时将 FP16 ONNX 图加宽为 FP32 权重，因此 FP16 导出模型在 CPU 上的速度与 FP32 相同。紧凑的 FP16 源文件保持不变。

**任务和模型解析：**

| 调用方式                                          | 使用模型               | 说明                                                     |
| ------------------------------------------------- | ---------------------- | -------------------------------------------------------- |
| `predict`                                         | `yolo26n.onnx`         | 默认检测模型，自动下载                                   |
| `predict --task segment`                          | `yolo26n-seg.onnx`     | nano 分割模型，自动下载                                  |
| `predict --task semantic`                         | `yolo26n-sem.onnx`\*   | nano 语义分割模型，自动下载（仅 YOLO26）                 |
| `predict --task depth`                            | `yolo26n-depth.onnx`\* | nano 深度估计模型，自动下载（仅 YOLO26）                 |
| `predict --task classify`                         | `yolo26n-cls.onnx`     | nano 分类模型，自动下载                                  |
| `predict --task pose`                             | `yolo26n-pose.onnx`    | nano 姿态模型，自动下载                                  |
| `predict --task obb`                              | `yolo26n-obb.onnx`     | nano OBB 模型，自动下载                                  |
| `predict --ocr`                                   | `yolo26n-text.onnx`\*  | nano YOLO26-Text 文字检测模型和 PaddleOCR 模型，自动下载 |
| `predict --model yolo26l-seg.onnx`                | `yolo26l-seg.onnx`     | 从模型元数据读取任务                                     |
| `predict --task segment --model yolo26l-seg.onnx` | `yolo26l-seg.onnx`     | `--task` 与元数据一致，正常执行                          |
| `predict --task segment --model yolo26n.onnx`     | error                  | `--task` 与模型元数据（`detect`）冲突，程序以错误退出。  |

\* `semantic`（语义分割）、`depth`（深度估计）和 `-text` 场景文字检测模型仅支持 YOLO26。

**可自动下载的模型：**

YOLOv8、YOLO11 和 YOLO26 ONNX 模型支持 **n / s / m / l / x** 尺寸，并覆盖标准任务变体。YOLO26 还包含用于语义分割的 `-sem`、用于深度估计的 `-depth`、用于跟踪外观特征的 `-reid`，以及 `--ocr` 使用的 `-text` 旋转框文字检测模型，文字由 PaddleOCR 的 `PP-OCRv6_medium_rec.onnx` 识别模型、其 PP-OCRv5 语言模型和 `PP-LCNet_x0_25_textline_ori.onnx` 方向分类模型识别（Apache-2.0）：

| 系列   | 变体                                                                                                                        |
| ------ | --------------------------------------------------------------------------------------------------------------------------- |
| YOLO26 | `yolo26{n,s,m,l,x}.onnx`、`yolo26{n,s,m,l,x}-seg.onnx`、`-sem`\*、`-depth`\*、`-cls`、`-pose`、`-obb`、`-text`\*、`-reid`\* |
| YOLO11 | `yolo11{n,s,m,l,x}.onnx`、`yolo11{n,s,m,l,x}-seg.onnx`、`-cls`、`-pose`、`-obb`                                             |
| YOLOv8 | `yolov8{n,s,m,l,x}.onnx`、`yolov8{n,s,m,l,x}-seg.onnx`、`-cls`、`-pose`、`-obb`                                             |

\* `-sem`（语义分割）、`-depth`（深度估计）、`-text`（场景文字）和 `-reid`（跟踪外观特征）仅支持 YOLO26。

**输入源选项：**

| 输入源类型 | 示例输入                        | 说明                                                      |
| ---------- | ------------------------------- | --------------------------------------------------------- |
| 图片       | `image.jpg`                     | 单张图片文件                                              |
| 目录       | `images/`                       | 图片目录                                                  |
| Glob       | `images/*.jpg`                  | 图片 glob 模式                                            |
| 视频       | `video.mp4`                     | 视频文件                                                  |
| 摄像头     | `0`,`1`                         | 摄像头索引（0 为默认）                                    |
| URL        | `https://example.com/image.jpg` | 远程图片 URL                                              |
| 流         | `rtsp://example.com/stream`     | RTSP(S)、RTMP(S)、UDP、RTP 或 HTTP 视频流（`video` 特性） |

支持的图片格式：`.bmp`、`.dng`、`.gif`、`.jp2`、`.jpeg`、`.jpg`、`.mpo`、`.png`、`.tif`、`.tiff` 和 `.webp`。

支持的视频格式（`video` 特性）：`.asf`、`.avi`、`.flv`、`.m4v`、`.mkv`、`.mov`、`.mp4`、`.mpeg`、`.mpg`、`.ts`、`.wmv` 和 `.webm`。

### 作为 Rust 库

添加到 `Cargo.toml`（二选一）：

```toml
# crates.io 稳定版本
[dependencies]
ultralytics-inference = "0.0.71"
```

```toml
# 开发版本（GitHub 上最新未发布代码）
[dependencies]
ultralytics-inference = { git = "https://github.com/ultralytics/inference.git" }
```

**基础用法：**

```rust
use ultralytics_inference::YOLOModel;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // 加载模型 - 自动读取元数据（类别、任务、imgsz）
    let mut model = YOLOModel::load("yolo26n.onnx")?;

    // 运行推理
    let results = model.predict("image.jpg")?;

    // 处理结果
    for result in &results {
        if let Some(ref boxes) = result.boxes {
            println!("Found {} detections", boxes.len());
            for i in 0..boxes.len() {
                let cls = boxes.cls()[i] as usize;
                let conf = boxes.conf()[i];
                let name = result.names.get(&cls).map(|s| s.as_str()).unwrap_or("unknown");
                println!("  {} {:.2}", name, conf);
            }
        }
    }

    Ok(())
}
```

**自定义配置：**

```rust
use ultralytics_inference::{YOLOModel, InferenceConfig};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let config = InferenceConfig::new()
        .with_confidence(0.5)
        .with_iou(0.45)
        .with_max_det(300);

    let mut model = YOLOModel::load_with_config("yolo26n.onnx", config)?;
    let results = model.predict("image.jpg")?;

    Ok(())
}
```

**访问检测数据：**

```rust
if let Some(ref boxes) = result.boxes {
    // 不同格式的边界框
    let xyxy = boxes.xyxy();      // [x1, y1, x2, y2]
    let xywh = boxes.xywh();      // [x_center, y_center, width, height]
    let xyxyn = boxes.xyxyn();    // 归一化 [0-1]
    let xywhn = boxes.xywhn();    // 归一化 [0-1]

    // 置信度和类别 ID
    let conf = boxes.conf();      // 置信度
    let cls = boxes.cls();        // 类别 ID
}

// 分割掩码轮廓，与 Ultralytics masks.xy 一致
if let Some(ref masks) = result.masks {
    let xy = masks.xy();          // 每个掩码一个 (点数, 2) 数组，单位为像素
    let xyn = masks.xyn();        // 归一化 [0-1]
}
```

**选择设备：**

```rust
use ultralytics_inference::{Device, InferenceConfig, YOLOModel};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // 选择设备（例如 CUDA、CoreML、CPU）
    let device = Device::Cuda(0);

    // 配置模型使用该设备
    let config = InferenceConfig::new().with_device(device);

    let mut model = YOLOModel::load_with_config("yolo26n.onnx", config)?;
    let results = model.predict("image.jpg")?;

    Ok(())
}
```

**类别颜色：**

检测框、掩码和标签使用 Ultralytics 调色板；若模型导出时带有 `colors` 元数据（每个类别一个 `#rrggbb`，例如在
Ultralytics Platform 中设置），则使用模型自己的类别颜色。这些颜色保存在 `Results::colors` 中。

**深度可视化：**

深度结果的渲染方式是将彩色化的深度图以 `alpha = 0.6` 叠加到原图上，使用 `jet` 配色和
`disparity` 归一化。这与 Ultralytics Python 的 `Annotator.depth_map` 默认行为一致，
因此 CLI 无需任何深度相关参数，`--save` 产出与 Python `plot()` 相同的图像。

可通过库接口显式指定配色、归一化方式与叠加不透明度（下面的 `Jet` + `Disparity` + `0.6` 即 CLI 默认值，可替换为其他变体）：

```rust
use ultralytics_inference::YOLOModel;
use ultralytics_inference::annotate::{annotate_image_with, load_image};
use ultralytics_inference::visualizer::color::{Colormap, DepthViz};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut model = YOLOModel::load("yolo26n-depth.onnx")?;
    let results = model.predict("image.jpg")?;

    // 原图分辨率下的逐像素深度（米）
    if let Some(depth) = &results[0].depth {
        println!("{:?} {:?}m", depth.data.shape(), depth.min_depth());
    }

    // 配色：inferno / jet / spectral / gray；归一化：disparity / metric。
    // 不透明度：0.6 叠加在原图上（CLI 默认），1.0 为完整彩色深度图。
    let image = load_image("image.jpg")?;
    let annotated = annotate_image_with(&image, &results[0], None, Colormap::Jet, DepthViz::Disparity, 0.6);
    annotated.save("depth.jpg")?;

    Ok(())
}
```

`disparity` 着色的是 `1/d` 而非 `d`，并裁剪到第 2 至第 98 百分位。取倒数后色彩范围会集中在近处
细节而非远处背景，因此近处呈暖色，且少量离群像素不会冲淡其余部分；`metric` 则直接对深度在其
最小值与最大值之间做线性着色。

**切片推理：**

大图中的小目标可以切分为互相重叠的窗口分别推理，再合并回一个结果，与 Python 的 `tile` 参数一致。像 `conf` 或 `imgsz` 一样在配置中设置 `tile` 后，每次 `predict` 调用都会切片推理。窗口默认重叠 20%（`with_tile_overlap`，CLI 为 `--tile-overlap`），框会映射回原图，并按类别去除重复结果。使用动态 batch 导出的模型时，`with_batch`（CLI 为 `--batch`）可在一次推理中运行多个窗口。检测、实例分割、语义分割、深度、分类、姿态和旋转框模型均受支持：

```rust
use ultralytics_inference::{InferenceConfig, YOLOModel};

// 640 像素窗口；with_tile(0) 使用推理尺寸
let config = InferenceConfig::new().with_tile(640);
let mut model = YOLOModel::load_with_config("yolo26n.onnx", config)?;
let results = model.predict("aerial.jpg")?;
```

**场景文字识别（OCR）：**

YOLO26-Text 检测模型以旋转框找到文字，`TextRecognizer` 使用 PaddleOCR PP-OCRv6 识别，与 Python 中 `recognizer="paddleocr"` 的 `solutions.OCR` 一致。也支持检测模型的框和分割模型的掩码，掩码按其轮廓的最小外接矩形裁剪识别，并保留轮廓作为多边形。每个裁剪区域都会转正，方向分类模型判断为倒置的文字会旋转 180 度后再次识别，结果按阅读顺序返回。识别模型与检测模型运行在同一设备上；未启用 `openvino` feature 时，原生 OpenVINO IR 检测模型的识别模型运行在 CPU 上：

```rust
use ultralytics_inference::YOLOModel;
use ultralytics_inference::ocr::{DEFAULT_ORIENTATION, DEFAULT_RECOGNIZER, TextRecognizer};

let mut detector = YOLOModel::load("yolo26n-text.onnx")?;
let mut ocr = TextRecognizer::new(&detector, DEFAULT_RECOGNIZER, DEFAULT_ORIENTATION)?;
let image = image::open("sign.jpg")?;
let result = detector.predict_image(&image, "sign.jpg".into())?.remove(0);
for text in ocr.read(&image, &result)? {
    println!("{} {:.2}", text.text, text.confidence);
}
```

PP-OCRv6 可识别中文、日文和拉丁字母语言。其他文字可将 PaddleOCR PP-OCRv5 语言模型作为识别模型，与 Python 中 `recognizer="korean_PP-OCRv5_mobile_rec"` 一致，使用 `--ocr korean_PP-OCRv5_mobile_rec` 或 `TextRecognizer::new(&detector, "korean_PP-OCRv5_mobile_rec", DEFAULT_ORIENTATION)`，首次使用时自动下载。OCR 不会自动判断语言，请按文字选择模型：

| 识别模型                         | 文字与示例语言                                                     |
| -------------------------------- | ------------------------------------------------------------------ |
| `korean_PP-OCRv5_mobile_rec`     | 韩文（Hangul）和拉丁字母                                           |
| `cyrillic_PP-OCRv5_mobile_rec`   | 西里尔文：俄语、乌克兰语、保加利亚语、塞尔维亚语、哈萨克语、蒙古语 |
| `eslav_PP-OCRv5_mobile_rec`      | 东斯拉夫西里尔文：俄语、乌克兰语、白俄罗斯语                       |
| `arabic_PP-OCRv5_mobile_rec`     | 阿拉伯字母：阿拉伯语、波斯语、乌尔都语、维吾尔语                   |
| `devanagari_PP-OCRv5_mobile_rec` | 天城文：印地语、马拉地语、尼泊尔语                                 |
| `th_PP-OCRv5_mobile_rec`         | 泰文                                                               |
| `el_PP-OCRv5_mobile_rec`         | 希腊文，包括带重音字母和词尾 `ς`                                   |
| `ta_PP-OCRv5_mobile_rec`         | 泰米尔文                                                           |
| `te_PP-OCRv5_mobile_rec`         | 泰卢固文                                                           |
| `latin_PP-OCRv5_mobile_rec`      | 拉丁字母语言，比 PP-OCRv6 更小更快                                 |
| `en_PP-OCRv5_mobile_rec`         | 英文，比 PP-OCRv6 更小更快                                         |

`predict --ocr` 和 `annotate_texts` 按 Python 的方式绘制文字，`--line-width`、`--show-labels` 和 `--show-conf` 同样适用。

**绘制：**

`annotate_image_with_options` 与 Ultralytics `Results.plot` 的绘制方式一致并接受其选项：`line_width`、`show_boxes`、
`show_labels` 和 `show_conf` 与同名 CLI 参数相同，关键点选项用于设置姿态样式。17 个关键点（COCO-Pose）的模型
绘制人体骨架，其他关键点布局为每个关键点使用一种调色板颜色且不连线，`skeleton` 可为自定义模型连接关键点，每条连线使用其
起始关键点的颜色：

```rust
use ultralytics_inference::annotate::{AnnotateOptions, annotate_image_with_options};

let options = AnnotateOptions {
    line_width: Some(3),
    show_conf: false,
    kpt_radius: 5,
    kpt_conf: 0.25,
    skeleton: Some(vec![[0, 1], [1, 2]]),
    ..Default::default()
};
let annotated = annotate_image_with_options(&image, &results[0], &options);
```

**跟踪**（`track` 特性）：

```rust
use ultralytics_inference::YOLOModel;

let mut model = YOLOModel::load("yolo26n.onnx")?;
for frame in ["frame1.jpg", "frame2.jpg"] {
    let results = model.track(frame, "ultralytics-tracker.yaml")?; // 跟踪结果在多次调用之间保留
    println!("{:?}", results[0].boxes.as_ref().and_then(|b| b.id()));
}
```

与 Ultralytics `model.track(persist=True)` 一样，跟踪器保存在模型中，直到更换跟踪器或调用 `model.reset_tracker()` 开始新视频。`model.track_image` 接受解码后的帧，例如 `SourceIterator` 读取的视频帧（参见 [track 示例](examples/track.rs)），`Tracker` 可跟踪你自己的 `Results`。

可复制并修改的可运行程序，请参见 [examples](examples/README.md) 目录。

## 🗂️ 项目结构

```text
inference/
├── src/
│   ├── lib.rs              # 库入口和公开导出
│   ├── main.rs             # CLI 应用
│   ├── model.rs            # YOLOModel - ONNX session 和推理
│   ├── model/tiling.rs     # 切片推理（tile、tile_overlap）
│   ├── ocr.rs              # 场景文字识别（YOLO26-Text + PaddleOCR）
│   ├── openvino.rs         # 原生 OpenVINO IR 运行时（openvino-native feature）
│   ├── results.rs          # Results, Boxes, Masks, Keypoints, Probs, Obb, SemanticMask, DepthMap
│   ├── preprocessing.rs    # 图片预处理（letterbox、scale-fill 拉伸缩放、normalize、SIMD）
│   ├── postprocessing.rs   # 所有任务的后处理（检测 NMS/decode、语义分割 argmax、深度 resize）
│   ├── metadata.rs         # ONNX 模型元数据解析
│   ├── source.rs           # 输入源处理（图片、视频、摄像头）
│   ├── task.rs             # Task 枚举（Detect, Segment, Semantic, Depth, Classify, Pose, Obb）
│   ├── inference.rs        # InferenceConfig
│   ├── batch.rs            # Batch 处理流程
│   ├── device.rs           # Device 枚举（CPU, CUDA, CoreML 等）
│   ├── cuda_inference.rs   # 融合 CUDA 预处理 kernel（cuda-preprocess feature）
│   ├── parallel.rs         # Rayon 并行抽象（wasm 上为顺序执行）
│   ├── download.rs         # 模型和资源下载
│   ├── annotate.rs         # 图片标注（边界框、实例 mask、关键点、语义叠加、深度色彩图）
│   ├── io.rs               # 结果保存（图片、视频）
│   ├── logging.rs          # 日志宏
│   ├── error.rs            # 错误类型
│   ├── utils.rs            # 工具函数（NMS、IoU）
│   ├── cli/                # CLI 模块
│   │   ├── mod.rs          # CLI 模块导出
│   │   ├── args.rs         # CLI 参数解析
│   │   └── predict.rs      # predict 和 track 命令实现
│   ├── tracker/            # 目标跟踪（track 特性），结构与 ultralytics/trackers 一致
│   │   ├── mod.rs          # Tracker 和共享的轨迹状态
│   │   ├── bot_sort.rs     # BoT-SORT 外观匹配
│   │   ├── byte_tracker.rs # ByteTrack，其他跟踪器在其基础上扩展
│   │   ├── oc_sort.rs      # OC-SORT
│   │   ├── deep_oc_sort.rs # Deep OC-SORT
│   │   ├── fast_tracker.rs # FastTrack
│   │   ├── track_tracker.rs # TrackTrack
│   │   ├── ultralytics_tracker.rs # Ultralytics Tracker
│   │   ├── config.rs       # TrackerType、TrackerConfig 和 YAML 配置
│   │   ├── kalman_filter.rs # 卡尔曼滤波器
│   │   ├── matching.rs     # 代价矩阵和 LAPJV 分配
│   │   ├── gmc.rs          # 稀疏光流相机运动补偿
│   │   └── reid.rs         # ReID 外观特征
│   └── visualizer/         # 实时可视化（minifb）
├── tests/
│   ├── integration_test.rs # 集成测试
│   └── README.md           # 测试指南
├── examples/               # 可运行的库示例
│   ├── basic.rs            # 加载模型、运行推理、打印检测结果
│   ├── config.rs           # 设置置信度、IoU、图片尺寸和设备
│   ├── tasks.rs            # 每个任务的结果概览，另含分割、语义分割、深度的原始数组
│   ├── ocr.rs              # 用 YOLO26-Text 检测场景文字并用 PaddleOCR 识别
│   ├── batch.rs            # 对目录或通配符匹配的图片进行缓冲批量推理
│   ├── tile.rs             # 对大图进行重叠分块推理
│   ├── annotate.rs         # 绘制边界框和标签，保存标注后的图片
│   ├── track.rs            # 跨视频帧跟踪目标
│   ├── video.rs            # 标注视频帧并编码为 MP4 文件
│   └── README.md           # 示例说明
├── assets/                 # 测试图片
│   ├── boats.jpg
│   ├── bus.jpg
│   └── zidane.jpg
├── crates/web/             # ultralytics-inference-web：wasm32 WebGPU 绑定
├── web/                    # @ultralytics/yolo npm 包（TypeScript 封装）
├── docs/                   # 补充指南
│   ├── CUDA.md             # NVIDIA CUDA 与 TensorRT 配置
│   ├── DGX.md              # DGX Spark (aarch64) 配置与基准测试
│   └── OPENVINO.md         # 原生 OpenVINO IR 模型
├── Cargo.toml              # Rust 依赖和 features
├── LICENSE                 # AGPL-3.0 License
├── README.md               # 英文 README
└── README.zh-CN.md         # 简体中文 README
```

## ⚡ 硬件加速

通过添加 features 启用硬件加速：

```bash
# NVIDIA GPU（CUDA）
cargo build --release --features cuda

# NVIDIA TensorRT
cargo build --release --features tensorrt

# NVIDIA GPU 预处理 + CUDA/TensorRT 零拷贝输入（最快；需要 CUDA toolkit）
cargo build --release --features cuda-preprocess

# Apple CoreML（macOS/iOS）
cargo build --release --features coreml

# Intel OpenVINO（xpu 为 Intel GPU，npu 为 Intel NPU；cpu 或不设置时在 CPU 上运行 OpenVINO）
cargo build --release --features openvino
ultralytics-inference predict --source bus.jpg --device xpu

# 原生 OpenVINO IR（.xml）模型，由 OpenVINO 运行时直接运行，不经过 ONNX Runtime
cargo build --release --features openvino-native

# 多个 features
cargo build --release --features "cuda,tensorrt"
```

> NVIDIA 安装、要求和 GPU 预处理快速路径见 [`docs/CUDA.md`](docs/CUDA.md)。

每个加速器 feature 都会链接包含该 provider 的预编译 ONNX Runtime。并非所有组合都有对应的预编译版本，请求不存在的组合会导致构建失败，并提示 `no builds available that satisfy the requested feature set`。若希望选用最接近的可用版本而不是直接报错，可在 `ort` 上启用 `lax-feature-matching`：

```toml
[dependencies]
ultralytics-inference = { version = "0.0.71", features = ["coreml", "xnnpack"] }
ort = { version = "=2.0.0-rc.15", features = ["lax-feature-matching"] }
```

所选版本中缺失的 provider 在运行时将不可用：默认设备会回退到 CPU，而需要该 provider 的 `--device` 会报错退出。在 `aarch64-unknown-linux-gnu` 上发布了面向 Jetson、Grace Hopper 和 DGX Spark 的 CUDA、TensorRT 和 NVRTX 版本；该平台上的其他 GPU feature 仍会遇到这种情况，请见 [`docs/DGX.md`](docs/DGX.md)。

> CUDA 与 TensorRT 二进制基于 CUDA 13 构建，且未发布 CUDA 12 版本。若需在 CUDA 12 上运行，请自行编译 ONNX Runtime，并通过 `ORT_LIB_PATH` 链接该构建。

> `openvino` 使用包含 OpenVINO provider 的预编译 ONNX Runtime（Linux x64 和 Windows x64）。该 provider 需要机器上已安装 OpenVINO 运行时，缺失时 `--device xpu` 或 `npu` 会停止并给出安装提示，而 `cpu` 会回退到普通 CPU。

**OpenVINO IR 模型：** 启用 `openvino-native` feature（可与 `openvino` 同时启用）后，`--model` 也可以直接使用 `yolo export format=openvino` 导出的 `.xml` 文件或导出文件夹，并通过 OpenVINO 运行时推理，而不经过 ONNX Runtime。所有任务（detect、segment、semantic、depth、classify、pose、obb）都可在 `cpu`、`xpu`（Intel GPU，第二块用 `xpu:1`）和 `npu` 上运行，即 Ultralytics 使用的 PyTorch 设备名，在 Rust 中用 `YOLOModel::load("yolo26n_openvino_model")` 加载。构建时不需要安装 OpenVINO，运行时会在首次打开模型时加载。设置和细节见 [`docs/OPENVINO.md`](docs/OPENVINO.md)。

```bash
yolo export model=yolo26n.pt format=openvino # FP32，可加 quantize=16、quantize=8、dynamic=True 或 batch=4
ultralytics-inference predict --model yolo26n_openvino_model --source bus.jpg --device xpu
```

**可用 Features：**

默认 features（除非传入 `--no-default-features`）：`annotate`、`visualize`。

| Feature           | 说明                                                                                                                    |
| ----------------- | ----------------------------------------------------------------------------------------------------------------------- |
| `annotate`        | 为 `--save` 提供图片标注（默认）                                                                                        |
| `visualize`       | 为 `--show` 提供实时窗口显示（默认）                                                                                    |
| `video`           | 视频文件解码/编码（需要 FFmpeg）                                                                                        |
| `track`           | 目标跟踪：`track` 命令和 `Tracker`                                                                                      |
| `cuda`            | NVIDIA CUDA 支持                                                                                                        |
| `tensorrt`        | NVIDIA TensorRT 优化（包含 `cuda`）                                                                                     |
| `cuda-preprocess` | GPU 预处理 + CUDA/TensorRT 零拷贝输入（包含 `cuda` + `tensorrt`；需要 CUDA toolkit；见 [`docs/CUDA.md`](docs/CUDA.md)） |
| `coreml`          | Apple CoreML（macOS/iOS）                                                                                               |
| `openvino`        | Intel OpenVINO（Linux 和 Windows x64）                                                                                  |
| `openvino-native` | 加载原生 OpenVINO IR（`.xml`）模型，见 [`docs/OPENVINO.md`](docs/OPENVINO.md)                                           |
| `onednn`          | Intel oneDNN                                                                                                            |
| `rocm`            | AMD ROCm（需自行构建 ONNX Runtime，官方未发布）                                                                         |
| `migraphx`        | AMD MIGraphX（Linux x64，`--device migraphx:0`）                                                                        |
| `directml`        | DirectML（Windows）                                                                                                     |
| `nnapi`           | Android Neural Networks API                                                                                             |
| `qnn`             | Qualcomm Neural Networks                                                                                                |
| `xnnpack`         | XNNPACK（跨平台）                                                                                                       |
| `acl`             | ARM Compute Library                                                                                                     |
| `tvm`             | Apache TVM                                                                                                              |
| `rknpu`           | Rockchip NPU                                                                                                            |
| `cann`            | Huawei CANN                                                                                                             |
| `webgpu`          | WebGPU                                                                                                                  |
| `azure`           | Azure                                                                                                                   |
| `nvidia`          | 便捷组合：CUDA + TensorRT                                                                                               |
| `amd`             | 便捷组合：ROCm + MIGraphX                                                                                               |
| `intel`           | 便捷组合：OpenVINO + oneDNN                                                                                             |
| `mobile`          | 便捷组合：NNAPI + CoreML + QNN                                                                                          |
| `all`             | 便捷组合：annotate + visualize + video + track                                                                          |

## 🌐 浏览器 / WebGPU（WASM）

[![npm version](https://img.shields.io/npm/v/@ultralytics/yolo?logo=npm&logoColor=white&label=npm&color=CB3837)](https://www.npmjs.com/package/@ultralytics/yolo)
[![npm downloads](https://img.shields.io/npm/dm/@ultralytics/yolo?logo=npm&logoColor=white&label=downloads&color=CB3837)](https://www.npmjs.com/package/@ultralytics/yolo)

同一套引擎可编译为 WebAssembly，在浏览器中通过 **WebGPU** 运行。预处理与后处理复用
共享的 Rust 代码并在 wasm 中执行，因此结果与原生路径一致；前向推理则运行在可插拔的
后端上：`.onnx` 模型使用官方 ONNX Runtime Web 构建（通过
[`ort-web`](https://ort.pyke.io/backends/web) 桥接），`.tflite` 模型使用
[**LiteRT.js**](https://developers.google.com/edge/litert/web)。

它以 [`@ultralytics/yolo`](web/README.zh-CN.md) npm 包形式发布：

```ts
import { YOLO } from "@ultralytics/yolo";

const model = await YOLO.load("/models/yolo26n.onnx");
const results = await model.predict("bus.jpg");
console.log(results.boxes); // [{ x1, y1, x2, y2, conf, cls, name, color }, ...]

// 跨摄像头或视频帧跟踪目标：每帧调用一次，id 会延续
const tracked = await model.track(video, { tracker: "ultralytics-tracker.yaml" });
console.log(tracked.boxes.map((box) => box.id)); // [1, 2, 3, ...]
```

通过 `{ device: "webgpu" | "cpu" }` 选择加速器（默认 `"auto"`），并读取
`model.device` 查看实际使用的设备。`model.track()` 可在 ONNX 和 LiteRT 的检测、分割、姿态和 OBB 模型上运行全部七种
跟踪器（默认 `ultralytics-tracker.yaml`），`model.resetTracker()` 用于开始新的视频；摄像头循环示例和全部选项详见
[目标跟踪](web/README.zh-CN.md#目标跟踪)。

后端会根据模型格式自动选择（优先使用扩展名，否则读取模型字节），因此切换后端只取决于
加载的模型。LiteRT.js（Google 的 Web 版 LiteRT）是可选项，且在 WebGPU 上
**比 ONNX Runtime Web 快 1.2 至 1.5 倍**：将 `YOLO.load` 指向 Ultralytics 导出的 `.tflite`
模型，并在安装本包的同时执行 `npm install @litertjs/core` 即可。详见
[LiteRT.js 章节](web/README.zh-CN.md#-litertjs-后端)。

浏览器绑定位于 [`crates/web`](crates/web)（`ultralytics-inference-web` cdylib），
JS/TS 封装与构建说明见 [`web/`](web/README.zh-CN.md)。需要支持 WebGPU 的浏览器以及安全
上下文（`https`/`localhost`）。

## 📦 依赖

本库的关键优势之一是使用 Rust/ONNX Runtime 技术栈，不需要 PyTorch、TensorFlow 或 Python 运行时。

### 核心依赖（始终包含）

| Crate               | 用途                    |
| ------------------- | ----------------------- |
| `ort`               | ONNX Runtime 绑定       |
| `ndarray`           | N 维数组                |
| `image`             | 图片加载/解码           |
| `fast_image_resize` | SIMD 优化 resize        |
| `half`              | FP16 支持               |
| `lru`               | 预处理 LUT 的 LRU cache |
| `wide`              | 快速预处理使用的 SIMD   |

### 可选依赖（用于 `annotate` feature）

| Crate          | 用途                                               |
| -------------- | -------------------------------------------------- |
| `imageproc`    | 绘制框和形状                                       |
| `ab_glyph`     | 文本渲染（Arial 字体，首次使用时下载）             |
| `harfrust`     | 文本整形（阿拉伯语连写、希伯来语点符、连字、字距） |
| `unicode-bidi` | 从右到左的标签顺序（Unicode 双向算法）             |

### 可选依赖（用于视频和可视化）

| Crate         | 用途                    |
| ------------- | ----------------------- |
| `minifb`      | 窗口创建和缓冲区显示    |
| `ffmpeg-next` | 视频解码/编码（ffmpeg） |

### 可选依赖（用于硬件加速）

| Crate      | Feature           | 用途                                               |
| ---------- | ----------------- | -------------------------------------------------- |
| `cudarc`   | `cuda-preprocess` | 用于融合 GPU 预处理的 CUDA 驱动 / NVRTC 绑定       |
| `openvino` | `openvino-native` | 用于原生 OpenVINO IR（`.xml`）的运行时动态链接绑定 |

### 视频支持（FFmpeg）

视频 features 需要系统安装 FFmpeg（6、7、8 或 9）：

```bash
# macOS
brew install ffmpeg

# Ubuntu/Debian
apt-get install -y ffmpeg libavutil-dev libavformat-dev libavfilter-dev libavdevice-dev libclang-dev

# 使用视频支持构建
cargo build --release --features video
```

视频文件和流会使用所有 CPU 核心解码（FFmpeg `threads=auto`），摄像头使用切片线程以保持低延迟。解码中的帧会占用额外内存，
1080p 到 4K 视频的峰值内存大约增加 10% 到 35%。

在 JetPack 7 的 Jetson 上，NVIDIA 的 `ffmpeg` 软件包（`8.0.1-nvidia1`）会替换 FFmpeg 的 `pkg-config` 文件，但不提供
`libswscale` 的文件，因此构建会把 FFmpeg 8 与 Ubuntu 的 FFmpeg 6.1 `libswscale` 混在一起；它额外的
`AV_PIX_FMT_NVBUFSURFACE` 像素格式也会导致 `ffmpeg-next` 编译失败。请将 FFmpeg 构建到独立的前缀目录并让构建指向它（如需用
`--save` 保存视频，请安装 `libx264-dev` 并加上 `--enable-gpl --enable-libx264`）：

```bash
./configure --prefix=$HOME/ffmpeg --enable-shared --disable-programs --disable-doc
make -j$(nproc) && make install
export PKG_CONFIG_PATH=$HOME/ffmpeg/lib/pkgconfig
export LD_LIBRARY_PATH=$HOME/ffmpeg/lib:$LD_LIBRARY_PATH
cargo build --release --features video
```

如需构建不含标注和可视化支持的更小二进制：

```bash
cargo build --release --no-default-features
```

## 🧪 测试

```bash
# 运行全部测试
cargo test

# 运行并显示输出
cargo test -- --nocapture

# 运行指定测试
cargo test test_boxes_xyxy
```

## 📊 性能

Apple M4 MacBook Pro（10 核 CPU，ONNX Runtime 1.28，release 构建，100 张图像取平均）上的基准：

### YOLO26n 检测模型（640x640）

| 设备                          | 精度 | 模型大小 | 预处理 | 推理    | 后处理 | 总耗时  |
| ----------------------------- | ---- | -------- | ------ | ------- | ------ | ------- |
| CPU                           | FP32 | 9.9 MB   | ~0.3ms | ~17.7ms | ~0.3ms | ~18.3ms |
| CPU                           | FP16 | 5.0 MB   | ~0.3ms | ~19.3ms | ~0.3ms | ~19.9ms |
| CoreML（`--features coreml`） | FP32 | 9.9 MB   | ~0.3ms | ~4.7ms  | ~0.3ms | ~5.3ms  |
| CoreML（`--features coreml`） | FP16 | 5.0 MB   | ~0.3ms | ~1.5ms  | ~0.3ms | ~2.1ms  |

**关键结论：**

- **FP16 模型体积约小 50%**（5.0 MB vs 9.9 MB）。
- **FP32 在 CPU 上略快**（~17.7ms vs ~19.3ms）：CPU 执行提供程序会把 FP16 权重扩展为 FP32，因此 FP16 只节省磁盘空间，不节省计算。
- **CoreML 推理在 FP32 下比 CPU 快约 4 倍，在 FP16 下快约 13 倍**（端到端约 3.5 倍和 9.5 倍）；在 Apple Silicon 上，FP16 导出配合 CoreML 是最快的选择。
- CPU 推理建议使用 **FP32**，CoreML 和 GPU 推理建议使用 **FP16**（通常能带来速度提升）。

### 线程优化

算子内线程数默认为 `num_threads: 0`，本 crate 在创建 session 时将其解析为 `available_parallelism()`。YOLO26n FP32 在不同线程数下的推理耗时：

| 线程数     | 1       | 2       | 4       | 6       | 8       | 0（自动，10 核） |
| ---------- | ------- | ------- | ------- | ------- | ------- | ---------------- |
| 推理（M4） | ~20.8ms | ~16.7ms | ~15.3ms | ~16.6ms | ~17.2ms | ~17.7ms          |

在 Apple M4 上 4 线程（每个性能核一个）最快；对这么小的模型再加入较慢的能效核反而会变慢。可通过 `InferenceConfig::new().with_threads(4)` 设置。

## 🔮 路线图

### 已完成

- [x] 检测、分割、语义分割、深度估计、分类、姿态和 OBB 推理。
- [x] ONNX 模型元数据解析（自动检测类别、任务和 imgsz）。
- [x] 硬件加速支持（CUDA、TensorRT、CoreML、OpenVINO、XNNPACK）。
- [x] 兼容 Ultralytics 的 Results API（`Boxes`、`Masks`、`Keypoints`、`Probs`、`Obb`、`SemanticMask`、`DepthMap`）。
- [x] 多输入源（图片、目录、glob、URL）。
- [x] 视频文件支持和摄像头/网络流。
- [x] 图片标注和可视化。
- [x] FP16 半精度推理。
- [x] Batch 推理支持。
- [x] 矩形推理支持和优化。
- [x] 类别过滤支持。
- [x] 自动下载所有 YOLO26、YOLO11 和 YOLOv8 ONNX 模型（所有 n/s/m/l/x 尺寸、所有任务）。
- [x] 使用 YOLO26-Text 和 PaddleOCR 进行场景文字识别（`--ocr`）。
- [x] 支持所有 Ultralytics 跟踪器的目标跟踪（`track`），原生与浏览器均可使用。
- [x] `--task` CLI 参数：省略 `--model` 时选择并自动下载匹配的 nano 模型；任务和模型元数据冲突时退出并报错。
- [x] 通过 WebGPU 的 WebAssembly（WASM）浏览器推理（npm [`@ultralytics/yolo`](https://www.npmjs.com/package/@ultralytics/yolo)）。

### 进行中

- [ ] Python 绑定（PyO3）。

## 💡 贡献

Ultralytics 依靠社区协作持续发展，我们重视每一份贡献。无论是报告 bug、提出功能建议，还是提交代码改动，都欢迎参与。

- **报告问题**：[打开 issue](https://github.com/ultralytics/inference/issues)。
- **功能请求**：[提交想法](https://github.com/ultralytics/inference/issues)。
- **Pull Request**：请先阅读[贡献指南](https://docs.ultralytics.com/help/contributing)。
- **反馈**：填写 [Ultralytics 调查问卷](https://www.ultralytics.com/survey?utm_source=github&utm_medium=social&utm_campaign=Survey)。

感谢所有贡献者！你们的努力让 Ultralytics 工具持续变得更好。

[![Ultralytics 开源贡献者](https://raw.githubusercontent.com/ultralytics/assets/main/im/image-contributors.png)](https://github.com/ultralytics/ultralytics/graphs/contributors)

## 📄 许可证

Ultralytics 提供两种许可方式：

- **AGPL-3.0 许可证**：经 [OSI 批准](https://opensource.org/license/agpl-3.0)的开源许可证，适合学生、研究者和爱好者，鼓励开放协作和知识共享。完整详情请参阅 [LICENSE](https://github.com/ultralytics/inference/blob/main/LICENSE) 文件。
- **Ultralytics 企业许可证**：面向商业使用，允许将 Ultralytics 软件和 AI 模型集成到商业产品与服务中，而无需遵循 AGPL-3.0 的开源要求。如需商业部署，请通过 [Ultralytics Licensing](https://www.ultralytics.com/license) 联系我们。

## 📮 联系方式

- **GitHub Issues**：[bug 报告和功能请求](https://github.com/ultralytics/inference/issues)。
- **Discord**：[加入社区](https://discord.com/invite/ultralytics)。
- **文档**：[docs.ultralytics.com](https://docs.ultralytics.com)。

<br>
<div align="center">
  <a href="https://github.com/ultralytics"><img src="https://github.com/ultralytics/assets/raw/main/social/logo-social-github.png" width="3%" alt="Ultralytics GitHub"></a>
  <img src="https://github.com/ultralytics/assets/raw/main/social/logo-transparent.png" width="3%" alt="space">
  <a href="https://www.linkedin.com/company/ultralytics/"><img src="https://github.com/ultralytics/assets/raw/main/social/logo-social-linkedin.png" width="3%" alt="Ultralytics LinkedIn"></a>
  <img src="https://github.com/ultralytics/assets/raw/main/social/logo-transparent.png" width="3%" alt="space">
  <a href="https://x.com/ultralytics"><img src="https://github.com/ultralytics/assets/raw/main/social/logo-social-twitter.png" width="3%" alt="Ultralytics Twitter"></a>
  <img src="https://github.com/ultralytics/assets/raw/main/social/logo-transparent.png" width="3%" alt="space">
  <a href="https://www.youtube.com/ultralytics?sub_confirmation=1"><img src="https://github.com/ultralytics/assets/raw/main/social/logo-social-youtube.png" width="3%" alt="Ultralytics YouTube"></a>
  <img src="https://github.com/ultralytics/assets/raw/main/social/logo-transparent.png" width="3%" alt="space">
  <a href="https://www.tiktok.com/@ultralytics"><img src="https://github.com/ultralytics/assets/raw/main/social/logo-social-tiktok.png" width="3%" alt="Ultralytics TikTok"></a>
  <img src="https://github.com/ultralytics/assets/raw/main/social/logo-transparent.png" width="3%" alt="space">
  <a href="https://ultralytics.com/bilibili"><img src="https://github.com/ultralytics/assets/raw/main/social/logo-social-bilibili.png" width="3%" alt="Ultralytics BiliBili"></a>
  <img src="https://github.com/ultralytics/assets/raw/main/social/logo-transparent.png" width="3%" alt="space">
  <a href="https://discord.com/invite/ultralytics"><img src="https://github.com/ultralytics/assets/raw/main/social/logo-social-discord.png" width="3%" alt="Ultralytics Discord"></a>
</div>
