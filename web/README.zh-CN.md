<!-- Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license -->

<div align="center">
  <p>
    <a href="https://www.ultralytics.com/vlm?utm_source=github&utm_medium=referral&utm_campaign=vlm-launch&utm_content=banner" target="_blank">
      <img width="100%" src="https://raw.githubusercontent.com/ultralytics/assets/main/yolov8/banner-yolov8.png" alt="Ultralytics VLM 横幅"></a>
  </p>

[中文](https://docs.ultralytics.com/zh) | [한국어](https://docs.ultralytics.com/ko) | [日本語](https://docs.ultralytics.com/ja) | [Русский](https://docs.ultralytics.com/ru) | [Deutsch](https://docs.ultralytics.com/de) | [Français](https://docs.ultralytics.com/fr) | [Español](https://docs.ultralytics.com/es) | [Português](https://docs.ultralytics.com/pt) | [Türkçe](https://docs.ultralytics.com/tr) | [Tiếng Việt](https://docs.ultralytics.com/vi) | [العربية](https://docs.ultralytics.com/ar) <br>

</div>

# Ultralytics YOLO npm Inference

<div align="center">

[English](README.md) | [简体中文](README.zh-CN.md)

</div>

<div align="center">

[![npm version](https://img.shields.io/npm/v/@ultralytics/yolo?logo=npm&logoColor=white&label=npm&color=CB3837)](https://www.npmjs.com/package/@ultralytics/yolo)
[![npm downloads](https://img.shields.io/npm/dm/@ultralytics/yolo?logo=npm&logoColor=white&label=downloads&color=CB3837)](https://www.npmjs.com/package/@ultralytics/yolo)
[![CI](https://github.com/ultralytics/inference/actions/workflows/ci.yml/badge.svg)](https://github.com/ultralytics/inference/actions/workflows/ci.yml)
[![License](https://img.shields.io/npm/l/@ultralytics/yolo?label=license&color=blue)](https://github.com/ultralytics/inference/blob/main/LICENSE)
[![arXiv](https://img.shields.io/badge/arXiv-2606.03748-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2606.03748)

[![Ultralytics Discord](https://img.shields.io/discord/1089800235347353640?logo=discord&logoColor=white&label=Discord&color=blue)](https://discord.com/invite/ultralytics)
[![Ultralytics Forums](https://img.shields.io/discourse/users?server=https%3A%2F%2Fcommunity.ultralytics.com&logo=discourse&label=Forums&color=blue)](https://community.ultralytics.com)
[![Ultralytics Reddit](https://img.shields.io/reddit/subreddit-subscribers/ultralytics?style=flat&logo=reddit&logoColor=white&label=Reddit&color=blue)](https://www.reddit.com/r/Ultralytics/)

</div>

直接在浏览器中运行 [Ultralytics](https://www.ultralytics.com) YOLO 模型，无需服务器，也无需 Python。本库基于 **WebGPU**（并自动回退到 CPU/wasm），支持[目标检测](https://docs.ultralytics.com/tasks/detect)、[实例分割](https://docs.ultralytics.com/tasks/segment)、[语义分割](https://docs.ultralytics.com/tasks/semantic)、[深度估计](https://docs.ultralytics.com/tasks/depth)、[图像分类](https://docs.ultralytics.com/tasks/classify)、[姿态估计](https://docs.ultralytics.com/tasks/pose)和[定向目标检测](https://docs.ultralytics.com/tasks/obb)，并可在视频帧间[跟踪](https://docs.ultralytics.com/modes/track)已检测到的目标，接口是一个小巧的 TypeScript API，内置的 `annotate()` 可直接把结果绘制到 canvas 上。

```ts
import { YOLO, annotate } from "@ultralytics/yolo";

const model = await YOLO.load("/models/yolo26n.onnx");
const results = await model.predict("bus.jpg");
await annotate(document.querySelector("canvas"), "bus.jpg", results);
```

本包**仅为库**（不含 CLI，CLI 属于原生 Rust crate）。底层引擎是编译为 WebAssembly 的
`ultralytics-inference` Rust crate。推理通过
[`ort-web`](https://ort.pyke.io/backends/web) 运行在
[ONNX Runtime Web](https://onnxruntime.ai/docs/tutorials/web/) 上，所有前处理/后处理、
配色和姿态骨架都来自同一份共享 Rust 代码，因此结果和视觉效果与原生及 Python 路径保持一致。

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

## 📦 安装

```bash
npm install @ultralytics/yolo
# 或
pnpm add @ultralytics/yolo
yarn add @ultralytics/yolo
bun add @ultralytics/yolo
```

本包以 ES module 形式发布并自带 TypeScript 类型，可用于任意现代打包工具（Vite、webpack、
esbuild、Bun），也可直接通过 [esm.sh](https://esm.sh/@ultralytics/yolo) 等 CDN 使用。

## 🚀 快速开始

```ts
import { YOLO, annotate } from "@ultralytics/yolo";

// 首次使用时加载模型并初始化 WebGPU + ONNX Runtime Web。
const model = await YOLO.load("/models/yolo26n.onnx");

const results = await model.predict("bus.jpg");
for (const box of results.boxes) {
  console.log(box.name, box.conf.toFixed(2), [box.x1, box.y1, box.x2, box.y2]);
}

// 一次调用即可把框、OBB、姿态和标签绘制到 canvas（无需自己写 canvas 代码）。
await annotate(document.querySelector("canvas"), "bus.jpg", results);
```

`predict()` 接受 URL/路径、`Blob`/`File`、原始编码图片字节（`Uint8Array`/`ArrayBuffer`）、
`ImageData`、`HTMLImageElement`、`HTMLCanvasElement`、`HTMLVideoElement`、`OffscreenCanvas` 或 `ImageBitmap`。

```ts
const results = await model.predict(canvas, { conf: 0.25, iou: 0.5 });
console.log(model.device); // "webgpu" 或 "cpu"
```

传入 `classes: [0, 2]` 可只保留这些类别 ID。

`YOLO.load` 同样接受 `Blob`/`File`，因此可以加载用户拖入或选择的模型。后端根据字节内容自动检测，
所以同一个调用可同时处理 `.onnx` 和 `.tflite`：

```ts
const model = await YOLO.load(fileInput.files[0]); // 拖入/选择的 .onnx 或 .tflite
```

### 摄像头 / 视频

可绘制的输入源（`<video>`、canvas、`ImageBitmap`、`ImageData`）走原始像素快速路径，无需重新编码，
因此渲染循环很流畅：

```ts
const model = await YOLO.load("/models/yolo26n.onnx");
async function frame() {
  const results = await model.predict(video); // <video> 元素
  await annotate(canvas, video, results);
  requestAnimationFrame(frame);
}
```

### 目标跟踪

`track()` 像 Ultralytics 的 `model.track(persist=True)` 一样跨视频帧跟踪目标。每次调用处理一帧，输入形式与 `predict()`
相同；跟踪器在多次调用之间保存在模型中，因此每个被跟踪的框都会获得一个跨帧延续的 `id`。它适用于 ONNX 和 LiteRT
的检测、分割、姿态和 OBB 模型，可用于摄像头、视频或任何其他帧来源：

```ts
const model = await YOLO.load("/models/yolo26n.onnx");
video.srcObject = await navigator.mediaDevices.getUserMedia({ video: true }); // 或 video.src = "clip.mp4"
await video.play();

async function frame() {
  const image = await createImageBitmap(video); // 绘制的正是被跟踪的那一帧
  const results = await model.track(image, { tracker: "ultralytics-tracker.yaml" });
  console.log(results.boxes.map((box) => box.id));
  await annotate(canvas, image, results); // 标签显示为 "id:1 person 87%"
  image.close();
  requestAnimationFrame(frame);
}
frame();
```

- `tracker` 可选 `botsort.yaml`、`bytetrack.yaml`、`ocsort.yaml`、`deepocsort.yaml`、`fasttrack.yaml`、
  `tracktrack.yaml` 或 `ultralytics-tracker.yaml`（默认），均使用 Ultralytics 的默认设置。切换到其他跟踪器会开始新的轨迹。
- 其他选项与 `predict()` 相同，但 `conf` 与 Ultralytics 一样默认为 `0.1`，使低置信度的框也能维持已有轨迹。新轨迹需要框的
  置信度高于跟踪器的 `new_track_thresh`：`0.25`，`deepocsort.yaml` 为 `0.3`，`ultralytics-tracker.yaml` 为 `0.55`，`tracktrack.yaml` 为 `0.7`。
- 只返回属于某条轨迹的框；与 Ultralytics 一样，没有可显示轨迹的帧会保留其框但不带 `id`（`ultralytics-tracker.yaml` 在轨迹确认前不返回框，高置信度的框在第一帧即可确认）。`obb` 同样带有 `id`，分割掩码和姿态关键点跟随保留的框。
- `model.resetTracker()` 会清除所有轨迹。处理新视频前，以及在互不相关的图片之间请调用它：单张图片也可以跟踪，但单独使用时
  只会把目标编号为 `1..N`（`ultralytics-tracker.yaml` 对单张图片只返回置信度最高的框，因为较弱的框需要多帧才能确认）。
- 语义分割、深度和分类模型没有可跟踪的目标，返回与 `predict()` 相同的结果。
- `botsort.yaml`、`tracktrack.yaml` 和 `ultralytics-tracker.yaml`（默认）用稀疏光流估计相机运动，在 wasm 中每帧增加约 6 到 9 ms。
  其他跟踪器增加不到 0.1 ms，因此实时摄像头最轻量的选择是 `bytetrack.yaml`。
- 模型以 `embed=1` 导出（`ultralytics>=8.4.234`，`YOLO("yolo26n.pt").export(format="onnx", embed=1)`，支持 ONNX 或 LiteRT）时，`ultralytics-tracker.yaml` 还会按检测器外观匹配；否则仅按运动匹配。
- ReID 外观匹配只在原生 crate 中运行，在 Ultralytics 中也默认关闭。自定义跟踪器 YAML 文件同样只支持原生 crate。

## ✨ 模型

<a href="https://docs.ultralytics.com/tasks" target="_blank">
    <img width="100%" src="https://cdn.ul.run/i/c99d914c3958d0755b5a3d7204b6f24a.avif" alt="Ultralytics YOLO 支持的任务">
</a>
<br>
<br>

可运行 [Ultralytics YOLOv8](https://docs.ultralytics.com/models/yolov8)、
[Ultralytics YOLO11](https://docs.ultralytics.com/models/yolo11) 和
[Ultralytics YOLO26](https://docs.ultralytics.com/models/yolo26) 的 ONNX 导出模型，覆盖
[检测](https://docs.ultralytics.com/tasks/detect)、
[分割](https://docs.ultralytics.com/tasks/segment)、
[语义分割](https://docs.ultralytics.com/tasks/semantic)、
[深度估计](https://docs.ultralytics.com/tasks/depth)、
[分类](https://docs.ultralytics.com/tasks/classify)、
[姿态](https://docs.ultralytics.com/tasks/pose)和
[OBB](https://docs.ultralytics.com/tasks/obb)。

`YOLO.load` 接受 URL 或路径，浏览器会像加载其他静态资源一样获取它。请从 [Ultralytics assets release](https://github.com/ultralytics/assets/releases) 下载所需权重（与原生 crate 和 Python 使用的是同一份文件），并部署在**同源**位置，或放在启用了 CORS 的源之后：

```ts
await YOLO.load("/models/yolo26n.onnx");
```

GitHub release 资源不会返回 `Access-Control-Allow-Origin`，因此浏览器无法直接从 release URL 获取它们。该 URL 适用于不受 CORS 限制的原生 crate 和 Python，但在这里不适用。

## 📐 结果结构

`predict()` 和 `track()` 返回的 `Results` 对象，其字段名与 Rust/Ultralytics 的 `Results` API 一一对应，`id` 由 `track()` 设置：

| 字段               | 类型                                                                  | 任务                  |
| ------------------ | --------------------------------------------------------------------- | --------------------- |
| `task`             | `string`                                                              | 全部                  |
| `width` / `height` | `number`                                                              | 全部                  |
| `boxes`            | `{ x1, y1, x2, y2, id?, conf, cls, name, color }[]`                   | detect、segment、pose |
| `obb`              | `{ x, y, w, h, angle, id?, conf, cls, name, color }[]`                | obb                   |
| `keypoints`        | `{ points: [x, y, conf][], color }[]`                                 | pose                  |
| `probs`            | `{ top1, top5, top1conf, top5conf, name, top5names, color }` 或不存在 | classify              |
| `masks`            | `Uint8Array`（RGBA 叠加层，`width*height*4`）                         | segment、semantic     |
| `semantic_mask`    | `Uint16Array`（每像素的类别 id，`width*height`）                      | semantic              |
| `depth`            | `Uint8Array`（不透明的彩色深度图，`width*height*4`）                  | depth                 |
| `depth_range`      | `[min, max]`，单位为米                                                | depth                 |
| `speed`            | `{ preprocess, inference, postprocess }`，单位 ms                     | 全部                  |

`model.task` 返回模型的任务类型（`"detect"`、`"segment"`、`"semantic"`、`"depth"`、`"classify"`、`"pose"` 或
`"obb"`），`model.names` 是类别 id 到名称的映射（相当于 Python 中的 `model.names`），不再使用模型时可调用
`model.free()` 释放底层的 wasm 和推理引擎资源。每个检测结果都带有其类别的 `color`（模型 `colors` 元数据中的颜色，
否则为 Ultralytics 调色板颜色），`annotate()` 绘制 `masks` 叠加层和姿态骨架时，使用的每条肢体/关键点配色与原生渲染器完全一致。

对于 `depth` 任务，`predict(img, { colormap, depthViz })` 用于选择配色方案（默认 `"jet"`，
另有 `"inferno"`、`"spectral"`、`"gray"`）和归一化方式（默认 `"disparity"`，另有 `"metric"`）；
`annotate()` 会以 `depthAlpha`（默认 `0.6`，设为 `1` 则显示原始深度图）把返回的深度图叠加到画面上：

```ts
const results = await model.predict(img, { colormap: "spectral", depthViz: "metric" });
await annotate(canvas, img, results, { depthAlpha: 0.6 });
```

对于 pose 任务，`annotate()` 接受 Ultralytics `plot()` 的关键点选项：`keypointRadius`（默认 `5`）、
`keypointThreshold`、`keypointLines`、`keypointColor`，以及用于连接自定义布局关键点的 `skeleton`：

```ts
await annotate(canvas, img, results, { keypointRadius: 4, skeleton: [[0, 1]] });
```

`annotate()` 还接受 `lineWidth` 和 `font` 用于设置框线宽度和标签字体，以及 `labels: false` 或
`keypoints: false` 用于隐藏标签或关键点。

阿拉伯语、希伯来语等从右到左的类别名在所有浏览器（包括 Safari）中都会从右到左绘制。这需要引擎的 wasm，
因此如果 `annotate()` 运行在未加载模型的线程中（例如模型在 worker 中运行而绘制在主线程），请传入与 `YOLO.load` 相同的 `wasmUrl`。

## ⚙️ 环境要求与注意事项

- **WebGPU**（Chrome/Edge，或启用了 WebGPU 的 Firefox）配合**安全上下文**（`https://` 或
  `http://localhost`）可获得快速路径。在没有 WebGPU 的环境（较旧的浏览器、部分手机）中，
  `YOLO.load` 会自动回退到通用的 **CPU/wasm** 构建，随处可用。可通过
  `YOLO.load("/models/yolo26n.onnx", { device: "webgpu" | "cpu" })` 指定设备（默认 `"auto"`）。若 WebGPU
  无法启用，加载会回退到 CPU；`model.device` 会报告实际使用的设备。
- **Worker**：LiteRT 图像输入和计时支持 worker 环境，但仍须满足 LiteRT 自身的 worker 资源加载要求。
  ONNX Runtime Web 加载器需要浏览器窗口。
- **RT-DETR**：支持检测任务。RT-DETR 的 `.onnx` 可以像其他模型一样在 WebGPU 上运行。
  无法完全委托给 WebGPU 的 LiteRT 模型会在 CPU/wasm 上运行，`model.device` 会报告实际使用的设备。
  官方没有发布 RT-DETR 的 ONNX 或 LiteRT 模型，需要自行导出。
- **模型格式**：请使用 Ultralytics `>=8.4.142` 导出为 ONNX，以便元数据（任务、类别名称、`imgsz`）被嵌入模型：

  ```python
  from ultralytics import YOLO

  YOLO("yolo26n.pt").export(format="onnx")  # FP32 (默认)
  YOLO("yolo26n.pt").export(format="onnx", quantize=16)  # FP16 (体积约小 50%)
  ```

  对于 detect、segment、pose 和 OBB，`nms=None`（默认值）导出原始输出，由 Rust 执行 NMS；
  `nms=False` 在模型支持时选择无 NMS 检测头（例如 YOLO26）；`nms=True` 将 NMS 嵌入 ONNX 图中。
  semantic、depth 和 classify 使用 `nms=None`。现有的兼容 ONNX 文件无需重新导出。

  > Ultralytics ≥8.4 使用 `quantize` 参数，取代已弃用的 `half=True` / `int8=True` 标志。
  > 对于 ONNX，支持的取值为 `32`/`fp32`（默认）、`16`/`fp16` 和 `8`/`int8`；旧标志
  > 仍可使用，但会触发弃用警告。

  在 GPU 上导出的 FP16 模型的输入和输出为 float16。`YOLO.load` 会在图的输入输出处将其转换为 float32，
  因此它们与在 CPU 上导出的 FP16 模型一样可以运行。

- **运行时资源**：首次加载时，`ort-web` 会从 `cdn.pyke.io` 获取 ONNX Runtime Web 的 wasm 包
  （约 25 MB，之后由浏览器缓存）。如果你设置了 Content-Security-Policy，请在
  `script-src`/`connect-src` 中放行该源。若想完全避开 CDN，可自行托管运行时并指向它：

  ```ts
  const model = await YOLO.load("/models/yolo26n.onnx", { ortBaseUrl: "/ort/" });
  ```

  该目录需包含 ONNX Runtime Web 的入口脚本（`ort.webgpu.min.js`，以及 CPU 回退所需的
  `ort.wasm.min.js`），以及 `ort-wasm-simd-threaded.jsep.{mjs,wasm}`（WebGPU）和
  `ort-wasm-simd-threaded.{mjs,wasm}`（CPU）二进制文件。如果打包工具没有提供本包自带的
  `ultralytics_inference_web_bg.wasm`，可通过 `wasmUrl` 传入其 URL。

- **仅限原生**：场景文字识别（`--ocr`、`TextRecognizer`）和切片推理（`--tile`）属于
  [Rust crate](https://github.com/ultralytics/inference)，本包不包含。
- **遥测**：`ort-web` 可以在首次创建会话时向 pyke 上报页面域名。本包已将其关闭，不会发送任何数据。
  上报内容见 [ort-web 文档](https://ort.pyke.io/backends/web)。

## ⚡ LiteRT.js 后端

这是一个可选的推理引擎，通过 [**LiteRT.js**](https://developers.google.com/edge/litert/web)
（Google 面向 Web 的 LiteRT）运行 Ultralytics 导出的 **`.tflite`** 模型，其检测和分割
**在 WebGPU 上比 ONNX Runtime Web 快 1.2 至 1.5 倍，在 CPU 上快 1.6 至 2 倍**（见下方基准测试）。只有推理引擎发生变化，前处理、后处理、绘制和 `Results`
结构仍是同一份共享 Rust 代码，因此输出与 `ort` 路径一致。

后端根据文件扩展名选择，无扩展名时回退到嗅探 `TFL3` 魔数：`.tflite` 使用 LiteRT.js，`.onnx` 使用 ONNX Runtime Web。LiteRT.js 的
wasm 默认从 CDN 加载，因此唯一需要做的就是让 `@litertjs/core` 能被解析（连同它的
`@litertjs/wasm-utils` 依赖，npm 会自动安装，下面的 import map 中也显式列出）。

**使用 npm（配合打包工具）：**

```bash
npm install @ultralytics/yolo @litertjs/core
```

```ts
import { YOLO, annotate } from "@ultralytics/yolo";

const model = await YOLO.load("/models/yolo26n.tflite"); // .tflite -> LiteRT.js
const results = await model.predict("bus.jpg");
await annotate(document.querySelector("canvas"), "bus.jpg", results);
```

**无需构建步骤（CDN）：** 把模块映射到 CDN，然后使用与上面完全相同的代码：

```html
<script type="importmap">
  {
    "imports": {
      "@ultralytics/yolo": "https://esm.sh/@ultralytics/yolo",
      "@litertjs/core": "https://esm.sh/@litertjs/core",
      "@litertjs/wasm-utils": "https://esm.sh/@litertjs/wasm-utils"
    }
  }
</script>
```

对于摄像头或视频，每帧传入 `<video>` 元素即可：

```ts
const results = await model.predict(video);
await annotate(canvas, video, results);
```

wasm 默认从 jsDelivr CDN 加载；向 `YOLO.load` 传入 `litertWasmUrl: "/litert/"` 可自行托管
（复制 `node_modules/@litertjs/core/wasm/` 即可）。

注意事项：

- **模型**：使用 Ultralytics 导出为 `.tflite`（WebGPU 需要 float32）。模型从单个文件加载，
  元数据（任务、类别名称、`imgsz`、stride）直接从 `.tflite` 中读取，与 `.onnx` 路径相同，
  无需额外的附属文件。
- **现有模型兼容性**：带内嵌元数据的单文件 LiteRT 导出自
  [v8.4.83](https://github.com/ultralytics/ultralytics/releases/tag/v8.4.83) 起提供。更早的版本
  会导出旧版 TFLite 格式，无法在这里加载。
- **无 NMS 模型**：较新的 YOLO26 LiteRT 导出使用兼容 GPU 的算子。旧版导出可能包含无法完全委托给
  WebGPU 的算子，此时模型会在 CPU/wasm 上运行。也可以导出一对多检测头，由 Rust 执行 NMS：

  ```bash
  yolo export model=yolo26n.pt format=litert nms=None
  ```

- **支持的任务**：detect、segment、semantic、depth、classify、pose 和 obb 均已支持。
- **跨源隔离**：LiteRT 的多线程 wasm 需要 `SharedArrayBuffer`，因此请以
  `Cross-Origin-Opener-Policy: same-origin` 和 `Cross-Origin-Embedder-Policy: require-corp`
  提供服务。这会拦截默认 CDN 上的 wasm，因此还需传入同源的 `litertWasmUrl`。

## 🏎️ 基准测试

每张图像的平均推理时间（毫秒，越低越好），取自 `results.speed.inference`，对比 LiteRT.js（`.tflite`）与 ONNX Runtime
Web（`.onnx`）：

| 模型    | 任务    | WebGPU LiteRT (ms) | WebGPU ONNX (ms) | CPU LiteRT (ms) | CPU ONNX (ms) |
| ------- | ------- | -----------------: | ---------------: | --------------: | ------------: |
| YOLO11n | detect  |            **9.6** |             14.7 |        **26.7** |          45.8 |
| YOLO11n | segment |           **13.8** |             19.8 |        **37.9** |          66.0 |
| YOLO26n | detect  |            **9.3** |             14.0 |        **24.2** |          38.5 |
| YOLO26n | segment |           **13.8** |             19.7 |        **36.6** |          62.7 |
| YOLO26x | detect  |          **151.2** |            176.4 |       **560.3** |        1138.6 |
| YOLO26x | segment |          **187.1** |            285.5 |       **910.5** |        1698.7 |

测试环境：Apple M4、Chrome 153、`@ultralytics/yolo` 0.0.48（ONNX Runtime Web 1.27、LiteRT.js 2.5.3）。模型为使用
Ultralytics 8.4.163 导出的 FP32 640×640 模型（`nms=None`），预热后循环使用 COCO128 的 128 张图像（WebGPU 计时 128 次，CPU
计时 50 次）。较新的无 NMS LiteRT 导出（`nms=False`）也可以在 WebGPU 上运行。

## 🔨 从源码构建

本包使用 [`wasm-pack`](https://github.com/wasm-bindgen/wasm-pack) 从 Rust crate 构建 wasm：

```bash
npm run build # wasm-pack build + tsc
```

构建完成后，在 `localhost`（安全上下文）上以上述两个跨源隔离响应头提供服务，然后用支持 WebGPU 的
浏览器打开。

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
