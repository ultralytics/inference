<!-- Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license -->

<div align="center">
  <p>
    <a href="https://www.ultralytics.com/vlm?utm_source=github&utm_medium=referral&utm_campaign=vlm-launch&utm_content=banner" target="_blank">
      <img width="100%" src="https://raw.githubusercontent.com/ultralytics/assets/main/yolov8/banner-yolov8.png" alt="Ultralytics VLM banner"></a>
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

Run [Ultralytics](https://www.ultralytics.com) YOLO models directly in the browser, with no server and no Python. It runs on **WebGPU** (with an automatic CPU/wasm fallback) and covers [object detection](https://docs.ultralytics.com/tasks/detect), [instance segmentation](https://docs.ultralytics.com/tasks/segment), [semantic segmentation](https://docs.ultralytics.com/tasks/semantic), [depth estimation](https://docs.ultralytics.com/tasks/depth), [image classification](https://docs.ultralytics.com/tasks/classify), [pose estimation](https://docs.ultralytics.com/tasks/pose), and [oriented object detection](https://docs.ultralytics.com/tasks/obb), and can [track](https://docs.ultralytics.com/modes/track) detected objects across video frames, behind a small TypeScript API with a built-in `annotate()` that draws results straight to a canvas.

```ts
import { YOLO, annotate } from "@ultralytics/yolo";

const model = await YOLO.load("/models/yolo26n.onnx");
const results = await model.predict("bus.jpg");
await annotate(document.querySelector("canvas"), "bus.jpg", results);
```

It is a **library only** (no CLI; that is the native Rust crate). Under the hood
the engine is the `ultralytics-inference` Rust crate compiled to WebAssembly.
Inference runs on [ONNX Runtime Web](https://onnxruntime.ai/docs/tutorials/web/)
via [`ort-web`](https://ort.pyke.io/backends/web), and all pre/postprocessing,
colors, and the pose skeleton come from that shared Rust code, so results and
visuals match the native and Python paths.

Request an Enterprise License for commercial use at [Ultralytics Licensing](https://www.ultralytics.com/license).

<a href="https://platform.ultralytics.com/ultralytics/yolo26" target="_blank">
  <img width="100%" src="https://raw.githubusercontent.com/ultralytics/assets/58d157eb23a8b0e12a5935a401e595f64be84f84/yolo/performance-comparison.png" alt="YOLO26 accuracy vs RTX PRO 6000 latency">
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

## 📦 Install

```bash
npm install @ultralytics/yolo
# or
pnpm add @ultralytics/yolo
yarn add @ultralytics/yolo
bun add @ultralytics/yolo
```

It ships as an ES module with TypeScript types and works in any modern bundler
(Vite, webpack, esbuild, Bun) or directly via a CDN such as
[esm.sh](https://esm.sh/@ultralytics/yolo).

## 🚀 Quick Start

```ts
import { YOLO, annotate } from "@ultralytics/yolo";

// Loads the model and initializes WebGPU + ONNX Runtime Web on first use.
const model = await YOLO.load("/models/yolo26n.onnx");

const results = await model.predict("bus.jpg");
for (const box of results.boxes) {
  console.log(box.name, box.conf.toFixed(2), [box.x1, box.y1, box.x2, box.y2]);
}

// Draw boxes, OBB, pose, and labels onto a canvas in one call (no canvas code).
await annotate(document.querySelector("canvas"), "bus.jpg", results);
```

`predict()` accepts a URL/path, a `Blob`/`File`, raw encoded image bytes
(`Uint8Array`/`ArrayBuffer`), `ImageData`, an `HTMLImageElement`,
`HTMLCanvasElement`, `HTMLVideoElement`, an `OffscreenCanvas`, or an `ImageBitmap`.

```ts
const results = await model.predict(canvas, { conf: 0.25, iou: 0.5 });
console.log(model.device); // "webgpu" or "cpu"
```

Pass `classes: [0, 2]` to keep only those class ids.

`YOLO.load` also takes a `Blob`/`File`, so you can load a model the user drops or
picks. The backend is detected from the bytes, so the same call handles `.onnx`
and `.tflite`:

```ts
const model = await YOLO.load(fileInput.files[0]); // a dropped/picked .onnx or .tflite
```

### Webcam / Video

Drawable sources (`<video>`, canvas, `ImageBitmap`, `ImageData`) take a
raw-pixel fast path with no re-encoding, so a render loop is smooth:

```ts
const model = await YOLO.load("/models/yolo26n.onnx");
async function frame() {
  const results = await model.predict(video); // <video> element
  await annotate(canvas, video, results);
  requestAnimationFrame(frame);
}
```

### Tracking

`track()` follows objects across video frames like Ultralytics `model.track(persist=True)`. Each call takes one frame,
in any form `predict()` accepts, and the tracker lives in the model between calls, so every tracked box gets an `id` that
carries over from frame to frame. It works for ONNX and LiteRT detection, segmentation, pose and OBB models, on a
webcam, a video or any other frame source:

```ts
const model = await YOLO.load("/models/yolo26n.onnx");
video.srcObject = await navigator.mediaDevices.getUserMedia({ video: true }); // or video.src = "clip.mp4"
await video.play();

async function frame() {
  const image = await createImageBitmap(video); // draw the same frame that was tracked
  const results = await model.track(image, { tracker: "ultralytics-tracker.yaml" });
  console.log(results.boxes.map((box) => box.id));
  await annotate(canvas, image, results); // labels read "id:1 person 87%"
  image.close();
  requestAnimationFrame(frame);
}
frame();
```

- `tracker` is `botsort.yaml`, `bytetrack.yaml`, `ocsort.yaml`, `deepocsort.yaml`, `fasttrack.yaml`, `tracktrack.yaml` or
  `ultralytics-tracker.yaml` (default), each with its Ultralytics default settings. Switching to another tracker starts new tracks.
- The other options are those of `predict()`, except that `conf` defaults to `0.1` as in Ultralytics, so low-confidence
  boxes can keep a track alive. A new track needs a box above the tracker's `new_track_thresh`: `0.25`, or `0.3` for
  `deepocsort.yaml`, `0.55` for `ultralytics-tracker.yaml` and `0.7` for `tracktrack.yaml`.
- Only boxes that belong to a track are returned, except that a frame with no track to show keeps its boxes without
  `id`, as in Ultralytics (`ultralytics-tracker.yaml` returns none until a track is confirmed, which a strong box is on its first frame). `obb` gets `id` the same way, and segmentation masks and pose
  keypoints follow the kept boxes.
- `model.resetTracker()` forgets every track. Call it before a new video, and between unrelated images: a single image
  works too, but on its own it only numbers the objects `1..N` (`ultralytics-tracker.yaml` returns only its strongest
  boxes for a single image, since weaker ones need several frames to be confirmed).
- Semantic segmentation, depth and classification models have nothing to track and return what `predict()` returns.
- `botsort.yaml`, `tracktrack.yaml` and `ultralytics-tracker.yaml` estimate camera motion with sparse optical flow, which adds about 6
  to 9 ms per frame in wasm. The other trackers add under 0.1 ms, so `bytetrack.yaml` is the lightest choice for a live
  webcam.
- `ultralytics-tracker.yaml` also matches by detector appearance when the ONNX or LiteRT model was exported with
  `embed=1` (`ultralytics>=8.4.234`, `YOLO("yolo26n.pt").export(format="onnx", embed=1)`); without it, it matches by motion alone.
- ReID appearance matching runs only in the native crate, and is off by default in Ultralytics too. Custom tracker YAML
  files are native only as well.

## ✨ Models

<a href="https://docs.ultralytics.com/tasks" target="_blank">
    <img width="100%" src="https://cdn.ul.run/i/c99d914c3958d0755b5a3d7204b6f24a.avif" alt="Ultralytics YOLO supported tasks">
</a>
<br>
<br>

Runs [Ultralytics YOLOv8](https://docs.ultralytics.com/models/yolov8),
[Ultralytics YOLO11](https://docs.ultralytics.com/models/yolo11), and
[Ultralytics YOLO26](https://docs.ultralytics.com/models/yolo26) ONNX exports for
[detection](https://docs.ultralytics.com/tasks/detect),
[segmentation](https://docs.ultralytics.com/tasks/segment),
[semantic segmentation](https://docs.ultralytics.com/tasks/semantic),
[depth estimation](https://docs.ultralytics.com/tasks/depth),
[classification](https://docs.ultralytics.com/tasks/classify),
[pose](https://docs.ultralytics.com/tasks/pose), and
[OBB](https://docs.ultralytics.com/tasks/obb).

`YOLO.load` takes a URL or path, which the browser fetches like any other asset. Download the weights you want from the [Ultralytics assets release](https://github.com/ultralytics/assets/releases) (the same files the native crate and Python use) and host them **same-origin**, or behind a CORS-enabled origin:

```ts
await YOLO.load("/models/yolo26n.onnx");
```

GitHub release assets send no `Access-Control-Allow-Origin`, so a browser cannot fetch them from the release URL directly. That URL works for the native crate and Python, which are not subject to CORS, but not here.

## 📐 Results Shape

`predict()` and `track()` resolve to a `Results` object whose field names match the
Rust/Ultralytics `Results` API one-to-one, with `id` set by `track()`:

| Field              | Type                                                                   | Tasks                 |
| ------------------ | ---------------------------------------------------------------------- | --------------------- |
| `task`             | `string`                                                               | all                   |
| `width` / `height` | `number`                                                               | all                   |
| `boxes`            | `{ x1, y1, x2, y2, id?, conf, cls, name, color }[]`                    | detect, segment, pose |
| `obb`              | `{ x, y, w, h, angle, id?, conf, cls, name, color }[]`                 | obb                   |
| `keypoints`        | `{ points: [x, y, conf][], color }[]`                                  | pose                  |
| `probs`            | `{ top1, top5, top1conf, top5conf, name, top5names, color }` or absent | classify              |
| `masks`            | `Uint8Array` (RGBA overlay, `width*height*4`)                          | segment, semantic     |
| `semantic_mask`    | `Uint16Array` (class id per pixel, `width*height`)                     | semantic              |
| `depth`            | `Uint8Array` (opaque colorized depth map, `width*height*4`)            | depth                 |
| `depth_range`      | `[min, max]` in meters                                                 | depth                 |
| `speed`            | `{ preprocess, inference, postprocess }` ms                            | all                   |

`model.task` reports the model's task (`"detect"`, `"segment"`, `"semantic"`, `"depth"`, `"classify"`, `"pose"`, or
`"obb"`), `model.names` is the class id to name map (like `model.names` in Python), and `model.free()` releases the
underlying wasm and engine resources when you are done with the model. Every detection carries its class `color` (the
model's `colors` metadata entry, else the Ultralytics palette), and `annotate()` draws the `masks` overlay and the pose
skeleton with the same per-limb/keypoint colors as the native renderer.

For the `depth` task, `predict(img, { colormap, depthViz })` picks the colormap
(`"jet"` default, `"inferno"`, `"spectral"`, `"gray"`) and normalization
(`"disparity"` default, `"metric"`); `annotate()` blends the returned map over the
frame at `depthAlpha` (default `0.6`, `1` shows the raw map):

```ts
const results = await model.predict(img, { colormap: "spectral", depthViz: "metric" });
await annotate(canvas, img, results, { depthAlpha: 0.6 });
```

For pose, `annotate()` takes the Ultralytics `plot()` keypoint options: `keypointRadius` (default `5`),
`keypointThreshold`, `keypointLines`, `keypointColor`, and `skeleton` to connect the keypoints of a custom layout:

```ts
await annotate(canvas, img, results, { keypointRadius: 4, skeleton: [[0, 1]] });
```

`annotate()` also takes `lineWidth` and `font` to set the box width and label font, and `labels: false` or
`keypoints: false` to hide labels or keypoints.

Arabic, Hebrew and other right-to-left class names are drawn right to left in every browser, Safari included. They use
the engine's wasm, so if `annotate()` runs where no model was loaded (for example on the main thread while a worker runs
the model), pass the same `wasmUrl` you gave `YOLO.load`.

## ⚙️ Requirements & Notes

- **WebGPU** (Chrome/Edge, or Firefox with WebGPU enabled) from a **secure
  context** (`https://` or `http://localhost`) gives the fast path. Without
  WebGPU (older browsers, some phones), `YOLO.load` automatically falls back to a
  portable **CPU/wasm** build that runs everywhere. Pick the device with
  `YOLO.load("/models/yolo26n.onnx", { device: "webgpu" | "cpu" })` (default `"auto"`). If
  WebGPU cannot engage, the load falls back to CPU; `model.device` reports what
  actually ran.
- **Workers**: LiteRT image inputs and timing support worker globals; LiteRT's own worker asset
  loading requirements still apply. The ONNX Runtime Web loader requires a browser window.
- **RT-DETR**: supported for detection. An RT-DETR `.onnx` runs on WebGPU like any other
  model. LiteRT models that cannot be fully delegated to WebGPU run on CPU/wasm;
  `model.device` reports the selected device. Export an RT-DETR model yourself, since
  no ONNX or LiteRT model is published.
- **Model format**: export your model to ONNX with Ultralytics `>=8.4.142` so the metadata
  (task, class names, `imgsz`) is embedded:

  ```python
  from ultralytics import YOLO

  YOLO("yolo26n.pt").export(format="onnx")  # FP32 (default)
  YOLO("yolo26n.pt").export(format="onnx", quantize=16)  # FP16 (~50% smaller)
  ```

  For detect, segment, pose, and OBB, `nms=None` (the default) exports raw outputs
  for NMS in Rust; `nms=False` selects the NMS-free head when available (e.g. YOLO26);
  `nms=True` embeds NMS in the ONNX graph. Use `nms=None` for semantic, depth, and classify.
  Existing compatible ONNX files do not need re-exporting.

  > Ultralytics ≥8.4 uses the `quantize` argument instead of the deprecated
  > `half=True` / `int8=True` flags. For ONNX the supported values are
  > `32`/`fp32` (default), `16`/`fp16`, and `8`/`int8`; the old flags still work
  > but emit a deprecation warning.

  FP16 exports made on a GPU have float16 inputs and outputs. `YOLO.load` casts them to float32 at the graph edges,
  so they run like FP16 exports made on a CPU.

- **Runtime assets**: on first load, `ort-web` fetches the ONNX Runtime Web wasm
  bundle (~25 MB, browser-cached afterward) from `cdn.pyke.io`. If you set a
  Content-Security-Policy, allow that origin in `script-src`/`connect-src`. To
  avoid the CDN entirely, self-host the runtime and point to it:

  ```ts
  const model = await YOLO.load("/models/yolo26n.onnx", { ortBaseUrl: "/ort/" });
  ```

  The folder must contain the ONNX Runtime Web entry scripts (`ort.webgpu.min.js`
  and `ort.wasm.min.js` for the CPU fallback) plus the
  `ort-wasm-simd-threaded.jsep.{mjs,wasm}` (WebGPU) and
  `ort-wasm-simd-threaded.{mjs,wasm}` (CPU) binaries. If your bundler does not serve this package's
  own `ultralytics_inference_web_bg.wasm`, pass its URL as `wasmUrl`.

- **Native only**: scene text OCR (`--ocr`, `TextRecognizer`) and tiled inference (`--tile`) are in the
  [Rust crate](https://github.com/ultralytics/inference) and not in this package.
- **Telemetry**: `ort-web` can report the page domain to pyke on first session
  creation. This package turns that off, so nothing is sent. See the
  [ort-web docs](https://ort.pyke.io/backends/web) for what it would send.

## ⚡ LiteRT.js backend

An alternative inference engine that runs an Ultralytics **`.tflite`** export
through [**LiteRT.js**](https://developers.google.com/edge/litert/web) (Google's
LiteRT for Web), which runs detection and segmentation **1.2 to 1.5× faster than ONNX Runtime Web
on WebGPU and 1.6 to 2× faster on CPU** (see Benchmarks below).
Only the inference engine changes; the preprocessing, postprocessing, drawing,
and `Results` shape are the same shared Rust code, so output matches the `ort`
path.

The backend is picked from the file extension, falling back to sniffing the `TFL3`
magic bytes: a `.tflite` runs on LiteRT.js, a `.onnx` on ONNX Runtime Web. The LiteRT.js wasm loads from a CDN by default, so
the only setup is making `@litertjs/core` resolve (along with its `@litertjs/wasm-utils`
dependency, which npm installs automatically and the import map below lists explicitly).

**With npm (a bundler):**

```bash
npm install @ultralytics/yolo @litertjs/core
```

```ts
import { YOLO, annotate } from "@ultralytics/yolo";

const model = await YOLO.load("/models/yolo26n.tflite"); // .tflite -> LiteRT.js
const results = await model.predict("bus.jpg");
await annotate(document.querySelector("canvas"), "bus.jpg", results);
```

**Without a build step (CDN):** map the modules to a CDN, then use the exact same
code as above:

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

For webcam or video, pass the `<video>` element each frame:

```ts
const results = await model.predict(video);
await annotate(canvas, video, results);
```

The wasm loads from the jsDelivr CDN by default; pass `litertWasmUrl: "/litert/"` to
`YOLO.load` to self-host it (copy `node_modules/@litertjs/core/wasm/`).

Notes:

- **Model**: export with Ultralytics to `.tflite` (float32 for WebGPU). It loads
  from the single file. The metadata (task, class names, `imgsz`, stride) is read
  straight from the `.tflite`, the same as the `.onnx` path. No sidecar.
- **Existing model compatibility**: the single-file LiteRT export (with
  embedded metadata) ships in
  [v8.4.83](https://github.com/ultralytics/ultralytics/releases/tag/v8.4.83) and
  later. Earlier versions emit the legacy TFLite format and won't load here.
- **NMS-free models**: recent YOLO26 LiteRT exports use GPU-compatible operators. Older
  exports contain operations that may prevent full WebGPU delegation; those run on CPU/wasm.
  Alternatively, export the one-to-many head to run NMS in Rust:

  ```bash
  yolo export model=yolo26n.pt format=litert nms=None
  ```

- **Tasks**: detect, segment, semantic, depth, classify, pose, and obb are all supported.
- **Cross-origin isolation**: LiteRT's threaded wasm wants `SharedArrayBuffer`,
  so serve with `Cross-Origin-Opener-Policy: same-origin` and
  `Cross-Origin-Embedder-Policy: require-corp`. That blocks the default CDN wasm, so
  pass a same-origin `litertWasmUrl` too.

## 🏎️ Benchmarks

Mean inference time per image (ms, lower is better) reported by `results.speed.inference`, LiteRT.js (`.tflite`) vs
ONNX Runtime Web (`.onnx`):

| Model   | Task    | WebGPU LiteRT (ms) | WebGPU ONNX (ms) | CPU LiteRT (ms) | CPU ONNX (ms) |
| ------- | ------- | -----------------: | ---------------: | --------------: | ------------: |
| YOLO11n | detect  |            **9.6** |             14.7 |        **26.7** |          45.8 |
| YOLO11n | segment |           **13.8** |             19.8 |        **37.9** |          66.0 |
| YOLO26n | detect  |            **9.3** |             14.0 |        **24.2** |          38.5 |
| YOLO26n | segment |           **13.8** |             19.7 |        **36.6** |          62.7 |
| YOLO26x | detect  |          **151.2** |            176.4 |       **560.3** |        1138.6 |
| YOLO26x | segment |          **187.1** |            285.5 |       **910.5** |        1698.7 |

Apple M4, Chrome 153, `@ultralytics/yolo` 0.0.48 (ONNX Runtime Web 1.27, LiteRT.js 2.5.3). FP32 640×640 models
exported with Ultralytics 8.4.163 (`nms=None`), cycling through the 128 COCO128 images after warmup (128 timed runs on
WebGPU, 50 on CPU). Recent NMS-free LiteRT exports (`nms=False`) can also run on WebGPU.

## 🔨 Building From Source

This package builds the wasm from the Rust crate with
[`wasm-pack`](https://github.com/wasm-bindgen/wasm-pack):

```bash
npm run build # wasm-pack build + tsc
```

Serve the built package over `localhost` (a secure context) with the two
cross-origin isolation headers above, then open it in a WebGPU browser.

## 💡 Contribute

Ultralytics thrives on community collaboration, and we deeply value your contributions! Whether it's reporting bugs,
suggesting features, or submitting code changes, your involvement is crucial.

- **Report Issues**: Found a bug? [Open an issue](https://github.com/ultralytics/inference/issues)
- **Feature Requests**: Have an idea? [Share it](https://github.com/ultralytics/inference/issues)
- **Pull Requests**: Read our [Contributing Guide](https://docs.ultralytics.com/help/contributing) first
- **Feedback**: Take our [Survey](https://www.ultralytics.com/survey?utm_source=github&utm_medium=social&utm_campaign=Survey)

A heartfelt thank you 🙏 goes out to all our contributors! Your efforts help make Ultralytics tools better for everyone.

[![Ultralytics open-source contributors](https://raw.githubusercontent.com/ultralytics/assets/main/im/image-contributors.png)](https://github.com/ultralytics/ultralytics/graphs/contributors)

## 📄 License

Ultralytics offers two licensing options to suit different needs:

- **AGPL-3.0 License**: This [OSI-approved](https://opensource.org/license/agpl-3.0) open-source license is perfect for students, researchers, and enthusiasts. It encourages open collaboration and knowledge sharing. See the [LICENSE](https://github.com/ultralytics/inference/blob/main/LICENSE) file for full details.
- **Ultralytics Enterprise License**: Designed for commercial use, this license allows for the seamless integration of Ultralytics software and AI models into commercial products and services, bypassing the open-source requirements of AGPL-3.0. If your use case involves commercial deployment, please contact us via [Ultralytics Licensing](https://www.ultralytics.com/license).

## 📮 Contact

- **GitHub Issues**: [Bug reports and feature requests](https://github.com/ultralytics/inference/issues)
- **Discord**: [Join our community](https://discord.com/invite/ultralytics)
- **Documentation**: [docs.ultralytics.com](https://docs.ultralytics.com)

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
