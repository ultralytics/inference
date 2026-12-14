// Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

//! Browser/WebAssembly bindings for `ultralytics-inference`.
//!
//! Reuses the core crate's preprocessing/postprocessing so browser results match
//! the native path, and offers two ways to run a model:
//!
//! - [`YoloModel`] runs an ONNX model end to end in wasm on WebGPU via ONNX
//!   Runtime Web (bridged by [`ort-web`](https://ort.pyke.io/backends/web)):
//!   preprocess, inference, and postprocess all happen in Rust.
//! - [`YoloPipeline`] runs only the Rust preprocess/postprocess for a `.tflite`
//!   model whose inference happens in JavaScript (LiteRT.js), which has no Rust
//!   binding to drive from wasm.
//!
//! The published npm package wraps both behind a small `YOLO` class that picks
//! the path from the model file. The whole crate is gated to `wasm32`; elsewhere
//! it compiles to an empty library.
#![cfg(target_arch = "wasm32")]

use std::cell::RefCell;
use std::collections::HashMap;
use std::io::Cursor;
use std::sync::Arc;

use image::ImageReader;
use js_sys::{Float32Array, Uint32Array};
use ndarray::{Array3, ArrayViewMut2, ShapeBuilder, s};
use ort::AsPointer;
use ort::environment::Environment;
use ort::session::{RunOptions, Session};
use ort::value::{Tensor, TensorElementType, ValueType};
use ort_web::sync_outputs;
use serde::Serialize;
use wasm_bindgen::prelude::*;

use ultralytics_inference::metadata::ModelMetadata;
use ultralytics_inference::postprocessing::{
    filter_semantic_classes, postprocess_semantic_mask, postprocess_with_head,
    postprocess_with_head_masks, sample_features,
};
use ultralytics_inference::preprocessing::{
    PreprocessResult, calculate_rect_size, preprocess_for_task,
};
use ultralytics_inference::results::{Results, Speed};
use ultralytics_inference::utils::decode_image;
use ultralytics_inference::visualizer::color::{COLORS, Color};
use ultralytics_inference::visualizer::skeleton::{
    KPT_COLOR_INDICES, LIMB_COLOR_INDICES, SKELETON,
};
use ultralytics_inference::{InferenceConfig, Task, Tracker, TrackerConfig};

use payload::{InstanceMask, JsResults};

mod onnx_meta;
mod payload;
mod tflite_meta;

/// The device (accelerator) a model load asks for, mirroring the native
/// [`Device`](ultralytics_inference::Device) concept for the browser.
///
/// `WebGpu` needs the accelerated ONNX Runtime build (jsep); `Cpu` is the
/// portable wasm fallback that runs everywhere.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Device {
    WebGpu,
    Cpu,
}

impl Device {
    /// Parse the JS device string; anything unrecognized is the CPU fallback.
    fn parse(s: &str) -> Self {
        if s == "webgpu" {
            Self::WebGpu
        } else {
            Self::Cpu
        }
    }

    /// Lowercase label reported via [`YoloModel::device`], matching the native
    /// `Device` display style (`"cpu"`, `"coreml"`, ...).
    fn label(self) -> &'static str {
        match self {
            Self::WebGpu => "webgpu",
            Self::Cpu => "cpu",
        }
    }
}

/// High-resolution timestamp in milliseconds (`performance.now()`), for the
/// per-stage `speed` breakdown. Falls back to 0 if unavailable.
fn now_ms() -> f64 {
    js_sys::Reflect::get(&js_sys::global(), &JsValue::from_str("performance"))
        .ok()
        .and_then(|p| p.dyn_into::<web_sys::Performance>().ok())
        .map_or(0.0, |p| p.now())
}

/// ONNX Runtime Web sessions share runtime state during creation and execution.
static ORT_LOCK: futures_util::lock::Mutex<()> = futures_util::lock::Mutex::new(());

thread_local! {
    /// Backend choice and its shared initialization, including while it is in flight.
    static BACKEND: RefCell<Option<(bool, Option<String>, js_sys::Promise)>> = const { RefCell::new(None) };
    /// The ONNX Runtime environment built once the backend is installed. Every session on
    /// the page is created under it.
    static ENV: RefCell<Option<Environment>> = const { RefCell::new(None) };
}

/// Install the ort-web backend for this page, or verify a later load matches the
/// one already installed.
///
/// Loads either the WebGPU build (`webgpu = true`) or the portable CPU/wasm build
/// (`webgpu = false`, the universal fallback for browsers without WebGPU). The
/// build is fetched from `cdn.pyke.io` unless `ort_base_url` is given to
/// self-host it. The ONNX Runtime is process-global and installed once: the first
/// load wins, and a later load requesting a different backend or runtime source is
/// rejected (reload the page to switch) instead of silently ignored.
///
/// # Errors
/// Returns a JS error if the backend fails to initialize, or if it was already
/// initialized with a different `webgpu`/`ort_base_url`.
async fn ensure_backend(ort_base_url: Option<String>, webgpu: bool) -> Result<(), JsError> {
    let requested = (webgpu, ort_base_url.filter(|s| !s.is_empty()));

    let active = BACKEND.with(|b| b.borrow().clone());
    let init = if let Some((active_gpu, active_url, init)) = active {
        if (active_gpu, &active_url) != (requested.0, &requested.1) {
            let label = |w: bool| if w { "WebGPU" } else { "CPU (wasm)" };
            let detail = if active_gpu == requested.0 {
                format!(
                    "runtime source cannot change (already loaded from {})",
                    active_url.as_deref().unwrap_or("the default CDN")
                )
            } else {
                format!(
                    "backend {} cannot change to {}",
                    label(active_gpu),
                    label(requested.0)
                )
            };
            return Err(JsError::new(&format!(
                "the ONNX Runtime is initialized once per page and shared by every model: \
                 {detail}. Load all models with the same options, or reload the page to switch."
            )));
        }
        init
    } else {
        let args = requested.clone();
        let init = wasm_bindgen_futures::future_to_promise(async move {
            let result = initialize_backend(args).await;
            if result.is_err() {
                BACKEND.with(|b| *b.borrow_mut() = None);
            }
            result.map(|()| JsValue::UNDEFINED).map_err(JsValue::from)
        });
        BACKEND.with(|b| *b.borrow_mut() = Some((requested.0, requested.1, init.clone())));
        init
    };

    wasm_bindgen_futures::JsFuture::from(init)
        .await
        .map(|_| ())
        .map_err(|e| JsError::new(&String::from(js_sys::Error::from(e).message())))
}

/// Load the shared ONNX Runtime and create its environment.
async fn initialize_backend(requested: (bool, Option<String>)) -> Result<(), JsError> {
    let webgpu = requested.0;
    let api = match &requested.1 {
        // Self-hosted: pick the entrypoint + binary for the chosen build. The
        // wrapper (.mjs) name defaults to the binary with `.wasm` -> `.mjs`.
        Some(base) => {
            let (script, binary) = if webgpu {
                ("ort.webgpu.min.js", "ort-wasm-simd-threaded.jsep.wasm")
            } else {
                ("ort.wasm.min.js", "ort-wasm-simd-threaded.wasm")
            };
            let dist = ort_web::Dist::new(base.clone())
                .with_script_name(script)
                .with_binary_name(binary);
            ort_web::api(dist).await
        }
        None => {
            let feature = if webgpu {
                ort_web::FEATURE_WEBGPU
            } else {
                ort_web::FEATURE_NONE
            };
            ort_web::api(feature).await
        }
    }
    .map_err(err_ctx("failed to initialize ort-web backend"))?;
    ort::set_api(api);
    // `ort-web` reports the page's hostname to pyke on session creation unless this is off.
    let env = ort::init()
        .with_telemetry(false)
        .build()
        .map_err(err_ctx("failed to create the ONNX Runtime environment"))?;
    ENV.with(|e| *e.borrow_mut() = Some(env));
    Ok(())
}

/// Parse Ultralytics `key: value` metadata `text` into [`ModelMetadata`], shared
/// by the ONNX and `.tflite` readers. Returns `missing` as a JS error when the
/// model carries no metadata (empty/absent text).
fn metadata_from_text(text: Option<String>, missing: &str) -> Result<ModelMetadata, JsError> {
    let text = text
        .filter(|t| !t.is_empty())
        .ok_or_else(|| JsError::new(missing))?;
    ModelMetadata::from_yaml_str(&text).map_err(err_ctx("failed to parse model metadata"))
}

/// Parse the Ultralytics metadata embedded in an ONNX model's `metadata_props`.
///
/// `ort-web` does not implement ONNX session metadata retrieval, so we read the
/// `metadata_props` (key/value pairs such as `task`, `names`, `imgsz`) straight
/// from the model protobuf and rebuild the `key: value` text the shared parser
/// consumes.
fn build_metadata(model_bytes: &[u8]) -> Result<ModelMetadata, JsError> {
    let props = onnx_meta::parse_metadata_props(model_bytes);
    let text = props
        .iter()
        .map(|(k, v)| format!("{k}: {v}"))
        .collect::<Vec<_>>()
        .join("\n");
    metadata_from_text(
        Some(text),
        "no metadata found in ONNX model. Export it with Ultralytics \
         (`model.export(format='onnx')`) so the task, class names, and imgsz are embedded.",
    )
}

/// Parse the Ultralytics metadata embedded in a single-file `.tflite`.
///
/// LiteRT exports append a small zip holding `metadata.json` to the model bytes,
/// so, like the ONNX path's [`build_metadata`], the browser reads the task, class
/// names, and `imgsz` straight from the model file.
fn build_tflite_metadata(model_bytes: &[u8]) -> Result<ModelMetadata, JsError> {
    metadata_from_text(
        tflite_meta::metadata_text(model_bytes),
        "no Ultralytics metadata found in the .tflite model. Export it with Ultralytics \
         (`model.export(format='litert')`) so the task, class names, and imgsz are embedded.",
    )
}

/// Build the NCHW f32 input tensor for `dynimg`. Classification center-crops, models that
/// stretch their input scale-fill, every other model letterboxes. Shared by the ONNX and
/// LiteRT paths.
fn preprocess_image(
    dynimg: &image::DynamicImage,
    imgsz: (usize, usize),
    stride: u32,
    task: Task,
    rect: bool,
    scale_fill: bool,
) -> PreprocessResult {
    // Rectangular inference pads only up to the stride instead of to a square, so a 16:9
    // frame skips ~40% of its pixels. Only a letterboxing model that left its height and
    // width dynamic can accept the resulting shape; see `YoloModel::rect`.
    let target = if rect && task != Task::Classify && !scale_fill {
        calculate_rect_size(dynimg.width(), dynimg.height(), imgsz, stride)
    } else {
        imgsz
    };
    preprocess_for_task(dynimg, target, task, scale_fill, None)
}

/// Build the `Results.orig_img` array: full RGB HWC pixels when `need_pixels` is true
/// (tracking GMC reads the frame), or a zero-channel shape carrier otherwise so
/// postprocessing still sees `(height, width)` without allocating or copying pixel data.
fn into_orig_img(dynimg: image::DynamicImage, need_pixels: bool) -> Array3<u8> {
    if !need_pixels {
        return Array3::zeros((dynimg.height() as usize, dynimg.width() as usize, 0));
    }
    let rgb = dynimg.into_rgb8();
    let (width, height) = rgb.dimensions();
    Array3::from_shape_vec((height as usize, width as usize, 3), rgb.into_raw())
        .expect("rgb buffer is height*width*3")
}

/// Wrap a raw `width * height * 4` RGBA buffer (e.g. a canvas/webcam `ImageData`)
/// as a `DynamicImage`, erroring when the buffer size disagrees with the dimensions.
fn rgba_to_image(rgba: Vec<u8>, width: u32, height: u32) -> Result<image::DynamicImage, JsError> {
    let expected = (width as usize) * (height as usize) * 4;
    if rgba.len() != expected {
        return Err(JsError::new(&format!(
            "rgba buffer is {} bytes, expected {expected} for {width}x{height}",
            rgba.len()
        )));
    }
    image::RgbaImage::from_raw(width, height, rgba)
        .map(image::DynamicImage::ImageRgba8)
        .ok_or_else(|| JsError::new("failed to build image from rgba buffer"))
}

/// Build the shared `InferenceConfig` from the JS thresholds and class filter,
/// keeping the Rust defaults for any threshold left unset, with the tracking confidence
/// default when tracking.
fn make_config(
    conf: Option<f32>,
    iou: Option<f32>,
    classes: Option<Vec<u32>>,
    track: bool,
) -> InferenceConfig {
    let mut config = InferenceConfig::new();
    if let Some(conf) = conf.or_else(|| track.then_some(InferenceConfig::DEFAULT_TRACK_CONF)) {
        config = config.with_confidence(conf);
    }
    if let Some(iou) = iou {
        config = config.with_iou(iou);
    }
    // An empty list keeps every class, as the CLI does.
    if let Some(classes) = classes.filter(|c| !c.is_empty()) {
        config = config.with_classes(classes.into_iter().map(|c| c as usize).collect());
    }
    config
}

/// A loaded ONNX model that runs end to end in wasm (preprocess, inference on
/// ONNX Runtime Web, and postprocess), for the `.onnx` path.
///
/// Created via [`YoloModel::load_bytes`]; run with [`YoloModel::predict`]. The
/// TypeScript `YOLO` class wraps this for ONNX models, and [`YoloPipeline`] for
/// `.tflite` ones.
#[wasm_bindgen]
pub struct YoloModel {
    session: Session,
    metadata: ModelMetadata,
    output_names: Vec<String>,
    /// Network input size as `(height, width)`.
    imgsz: (usize, usize),
    /// Whether the export left height/width dynamic, so rectangular inference can
    /// feed a per-frame shape instead of padding every frame to a square.
    rect: bool,
    /// Active device label (`"webgpu"` or `"cpu"`).
    device: &'static str,
    /// The tracker of the latest `predict` with one, and its name.
    tracker: Option<(String, Tracker)>,
}

#[wasm_bindgen]
impl YoloModel {
    /// Load a model from raw ONNX bytes (fetched by the JS wrapper).
    ///
    /// Initializes the accelerated backend on first use, reads the embedded
    /// Ultralytics metadata from the model bytes, then commits an ONNX Runtime
    /// session on the requested execution provider.
    ///
    /// `device` is `"webgpu"` or `"cpu"` (the browser picks the GPU adapter
    /// automatically). WebGPU is registered with `error_on_failure`, so if the
    /// session cannot commit on it the load falls back to CPU and
    /// [`device`](Self::device) reports what actually ran.
    ///
    /// # Errors
    /// Returns a JS error if the backend cannot start, the bytes are not a valid
    /// model, or the model lacks Ultralytics metadata.
    pub async fn load_bytes(
        bytes: Vec<u8>,
        ort_base_url: Option<String>,
        device: String,
    ) -> Result<YoloModel, JsError> {
        let want = Device::parse(&device);
        ensure_backend(ort_base_url, want == Device::WebGpu).await?;
        let metadata = build_metadata(&bytes)?;
        let bytes = onnx_meta::with_f32_io(&bytes).unwrap_or(bytes);
        if want != Device::Cpu
            && let Ok(session) = Self::commit(&bytes, want).await
        {
            return Self::from_session(session, metadata, want);
        }
        let session = Self::commit(&bytes, Device::Cpu).await?;
        Self::from_session(session, metadata, Device::Cpu)
    }

    /// The model's task (`"detect"`, `"segment"`, `"semantic"`, `"depth"`,
    /// `"classify"`, `"pose"`, or `"obb"`).
    #[wasm_bindgen(getter)]
    #[must_use]
    pub fn task(&self) -> String {
        self.metadata.task.as_str().to_owned()
    }

    /// The active device: `"webgpu"` or `"cpu"` (the fallback when WebGPU is
    /// unavailable). Mirrors the native `Device` display.
    #[wasm_bindgen(getter)]
    #[must_use]
    pub fn device(&self) -> String {
        self.device.to_string()
    }

    /// Class id -> name map (like Ultralytics `model.names`), as a JS object.
    ///
    /// # Errors
    /// Returns a JS error only if serialization fails (not expected).
    #[wasm_bindgen(getter)]
    pub fn names(&self) -> Result<JsValue, JsError> {
        names_to_js(&self.metadata.names)
    }

    /// Run inference on a single encoded image (JPEG or PNG bytes).
    ///
    /// `conf` and `iou` are the confidence and NMS IoU thresholds (omit them for the
    /// Ultralytics defaults 0.25 / 0.5); `classes` optionally keeps only
    /// the given class ids (for semantic, other pixels become background).
    /// `tracker` (`"ultralytics-tracker.yaml"`, `"botsort.yaml"`, ...) tracks the detections across
    /// calls like Ultralytics `model.track(persist=True)`, starting anew when it changes.
    /// Returns a plain JS object whose shape mirrors the Ultralytics `Results` API.
    ///
    /// # Errors
    /// Returns a JS error if the image cannot be decoded, the tracker is unknown or
    /// inference fails.
    #[allow(clippy::too_many_arguments)]
    pub async fn predict(
        &mut self,
        image: Vec<u8>,
        conf: Option<f32>,
        iou: Option<f32>,
        classes: Option<Vec<u32>>,
        colormap: String,
        depth_viz: String,
        tracker: Option<String>,
    ) -> Result<JsValue, JsError> {
        let dynimg = decode_image(ImageReader::new(Cursor::new(image)))
            .map_err(err_ctx("failed to decode image"))?;
        self.run(dynimg, conf, iou, classes, &colormap, &depth_viz, tracker)
            .await
    }

    /// Run inference on raw `RGBA` pixels (e.g. a canvas/webcam `ImageData`).
    ///
    /// Skips image encoding/decoding entirely, so it is the fast path for live
    /// video. `rgba` is `width * height * 4` bytes, row-major.
    ///
    /// # Errors
    /// Returns a JS error if the buffer size is wrong or inference fails.
    #[allow(clippy::too_many_arguments)]
    pub async fn predict_rgba(
        &mut self,
        rgba: Vec<u8>,
        width: u32,
        height: u32,
        conf: Option<f32>,
        iou: Option<f32>,
        classes: Option<Vec<u32>>,
        colormap: String,
        depth_viz: String,
        tracker: Option<String>,
    ) -> Result<JsValue, JsError> {
        self.run(
            rgba_to_image(rgba, width, height)?,
            conf,
            iou,
            classes,
            &colormap,
            &depth_viz,
            tracker,
        )
        .await
    }

    /// Forget the tracks, so the next frame starts a new video.
    pub fn reset_tracker(&mut self) {
        self.tracker = None;
    }
}

/// Append the WebGPU execution provider to `builder`, failing if it cannot be registered.
///
/// `ort-web` 0.5.0 only recognizes the short provider name `WebGPU`, while `ort` 2.0.0-rc.15
/// sends `WebGpuExecutionProvider`, so `ort::ep::WebGPU` is rejected and every load would fall
/// back to the CPU. Appending by the short name works until `ort-web` accepts both.
#[allow(unsafe_code)]
fn append_webgpu(builder: &ort::session::builder::SessionBuilder) -> Result<(), JsError> {
    // SAFETY: `builder` owns a valid session options object for the whole call, and no
    // provider options are passed.
    let status = unsafe {
        (ort::api().SessionOptionsAppendExecutionProvider)(
            builder.ptr().cast_mut(),
            c"WebGPU".as_ptr(),
            std::ptr::null(),
            std::ptr::null(),
            0,
        )
    };
    unsafe { ort::Error::result_from_status(status) }.map_err(map_ort)
}

impl YoloModel {
    /// Commit an ONNX Runtime session from model bytes on `device`.
    ///
    /// WebGPU is registered with `error_on_failure`, so a missing or broken
    /// adapter surfaces as an error (which [`load_bytes`](Self::load_bytes)
    /// catches to fall back to CPU) instead of a silent downgrade we would
    /// mislabel.
    async fn commit(bytes: &[u8], device: Device) -> Result<Session, JsError> {
        let _guard = ORT_LOCK.lock().await;
        let env = ENV
            .with(|e| e.borrow().clone())
            .ok_or_else(|| JsError::new("the ONNX Runtime backend is not initialized"))?;
        let mut builder = Session::builder(&env).map_err(map_ort)?;
        if device == Device::WebGpu {
            append_webgpu(&builder)?;
        }
        builder
            .commit_from_memory(bytes)
            .await
            .map_err(err_ctx("failed to load model from bytes"))
    }

    /// Finish constructing a model from a committed session and its parsed
    /// metadata by resolving the input size and output names.
    fn from_session(
        session: Session,
        metadata: ModelMetadata,
        device: Device,
    ) -> Result<Self, JsError> {
        // The height and width the export pinned, whatever the batch dimension does.
        // ONNX Runtime rejects every other size, so this outranks the metadata, which can
        // disagree with the export (a 224 classify model can carry `imgsz: 640`). Matches
        // the native `YOLOModel::load_with_config` resolution.
        let fixed_imgsz = session.inputs().first().and_then(|i| match i.dtype() {
            ValueType::Tensor { shape, .. } if shape.len() == 4 && shape[2] > 0 && shape[3] > 0 =>
            {
                #[allow(clippy::cast_sign_loss)]
                Some((shape[2] as usize, shape[3] as usize))
            }
            _ => None,
        });
        let imgsz = fixed_imgsz.unwrap_or_else(|| metadata.imgsz_or_default());
        // A pinned height/width can only ever take `imgsz`, so rect applies exactly when
        // the export left them dynamic - the same invariant as the native `rect_enabled`.
        let rect = fixed_imgsz.is_none() && !metadata.scale_fill();
        let output_names = session
            .outputs()
            .iter()
            .map(|o| o.name().to_string())
            .collect();
        Ok(Self {
            session,
            metadata,
            output_names,
            imgsz,
            rect,
            device: device.label(),
            tracker: None,
        })
    }

    /// Returns `true` when the ONNX has `ArgMax` + `Cast(uint8)` baked in, so the only
    /// output is a `[B, H, W] uint8` class map. Lets `run` skip f32 logits extraction
    /// and use the dedicated semantic-mask postprocessor (matches native model.rs).
    fn semantic_baked(&self) -> bool {
        let outputs = self.session.outputs();
        outputs.len() == 1
            && matches!(
                outputs[0].dtype(),
                ValueType::Tensor { ty: TensorElementType::Uint8, shape, .. }
                    if shape.len() == 3
            )
    }

    /// Core async predict: decode -> preprocess -> `run_async` -> sync -> postprocess.
    ///
    /// The three timed stages mirror the Ultralytics `speed` breakdown:
    /// `preprocess` = letterbox/normalize; `inference` = `run_async` + cross-context
    /// output sync; `postprocess` = decoding, overlay construction, and serialization.
    /// Image download and decoding happen before this and are not counted here.
    #[allow(clippy::too_many_arguments)]
    async fn run(
        &mut self,
        dynimg: image::DynamicImage,
        conf: Option<f32>,
        iou: Option<f32>,
        classes: Option<Vec<u32>>,
        colormap: &str,
        depth_viz: &str,
        tracker: Option<String>,
    ) -> Result<JsValue, JsError> {
        let t_pre = now_ms();

        // Resolve the output dtype path before borrowing the session for inference.
        let semantic_baked = self.semantic_baked();
        let need_orig_img = tracker.is_some() && !semantic_baked;
        // Convert to RGB once when tracking needs the pixel buffer; otherwise preprocess
        // borrows RGB8/RGBA8 directly and skips allocating a full-frame RGB copy.
        let dynimg = if need_orig_img {
            image::DynamicImage::ImageRgb8(dynimg.into_rgb8())
        } else {
            dynimg
        };
        let mut pre = preprocess_image(
            &dynimg,
            self.imgsz,
            self.metadata.stride,
            self.metadata.task,
            self.rect,
            self.metadata.scale_fill(),
        );
        let orig_img = into_orig_img(dynimg, need_orig_img);

        // The tensor actually fed to the model, which `rect` makes differ from `imgsz`.
        // `build_instance_masks` turns this into prototype-space crop coordinates.
        let tensor_shape = pre.tensor.shape();
        let inference_shape = (tensor_shape[2] as u32, tensor_shape[3] as u32);

        // Upload the NCHW f32 tensor into the ORT (WebGPU) context and run. Postprocessing
        // reads only the letterbox geometry from `pre`, so the tensor moves instead of cloning.
        let pre_ms = now_ms() - t_pre;
        let guard = ORT_LOCK.lock().await;
        let t_inf = now_ms();
        let input = Tensor::from_array(std::mem::take(&mut pre.tensor)).map_err(map_ort)?;
        let run_options = RunOptions::new().map_err(map_ort)?;
        let mut outputs = self
            .session
            .run_async(ort::inputs![input], &run_options)
            .await
            .map_err(err_ctx("inference failed"))?;
        // Outputs live in the ONNX Runtime wasm context; copy them back to Rust.
        sync_outputs(&mut outputs)
            .await
            .map_err(err_ctx("failed to sync outputs"))?;
        drop(guard);

        let t_post = now_ms();
        let config = make_config(conf, iou, classes, tracker.is_some());
        let tracker = load_tracker(&mut self.tracker, tracker)?;
        // Postprocess is timed after it returns (below), the same as the `YoloPipeline`
        // path: building the `Speed` here would only measure the setup above it.
        let speed = Speed::new(pre_ms, t_post - t_inf, 0.0);

        // Baked-argmax semantic models output a single `[B, H, W] uint8` class map
        // (ArgMax + Cast folded into the graph).
        let (results, overlay) = if semantic_baked {
            let name = &self.output_names[0];
            let (shape, data) = outputs[name.as_str()]
                .try_extract_tensor::<u8>()
                .map_err(|e| JsError::new(&format!("failed to extract output '{name}': {e}")))?;
            let shape: Vec<usize> = shape.iter().map(|&d| d as usize).collect();
            let results = postprocess_semantic_mask(
                data,
                &shape,
                Arc::clone(&self.metadata.names),
                orig_img,
                String::new(),
                speed,
                inference_shape,
            );
            let mut results = filter_semantic_classes(results, &config);
            results.colors = Arc::clone(&self.metadata.colors);
            (results, Vec::new())
        } else {
            // Borrow each output's data directly (no copy) and feed it to the shared
            // f32 postprocessor while `outputs` is still alive.
            let mut views: Vec<(&[f32], Vec<usize>)> = Vec::with_capacity(self.output_names.len());
            for name in &self.output_names {
                let (shape, data) =
                    outputs[name.as_str()]
                        .try_extract_tensor::<f32>()
                        .map_err(|e| {
                            JsError::new(&format!("failed to extract output '{name}': {e}"))
                        })?;
                views.push((data, shape.iter().map(|&d| d as usize).collect()));
            }
            let frame = (&pre, orig_img, speed, inference_shape);
            decode_views(&self.metadata, tracker, views, &config, frame)?
        };
        results_to_js(
            &results,
            self.metadata.task,
            colormap,
            depth_viz,
            overlay,
            t_post,
        )
    }
}

/// Per-frame state carried from `preprocess_rgba` to the matching `postprocess`.
struct PendingFrame {
    /// Letterbox geometry (scale/padding/orig_shape) for coordinate scaling.
    pre: PreprocessResult,
    /// Original frame; converted to RGB HWC only when `postprocess` runs a tracker.
    dynimg: image::DynamicImage,
    /// Preprocess time in ms, for the `speed` breakdown.
    pre_ms: f64,
}

/// A metadata-only YOLO pre/post pipeline for use with an **external** inference
/// engine (e.g. LiteRT.js running a `.tflite` model in JavaScript).
///
/// Unlike [`YoloModel`], it holds no ONNX Runtime session: JavaScript loads and
/// runs the model, while this struct reuses the shared Rust preprocessing and
/// postprocessing so results match every other path. Per frame the flow is
/// [`preprocess_rgba`](Self::preprocess_rgba) → (JS engine inference) →
/// [`postprocess`](Self::postprocess). It assumes a single prediction in flight
/// at a time (as the webcam render loop does).
#[wasm_bindgen]
pub struct YoloPipeline {
    metadata: ModelMetadata,
    imgsz: (usize, usize),
    pending: Option<PendingFrame>,
    /// The tracker of the latest `postprocess` with one, and its name.
    tracker: Option<(String, Tracker)>,
}

#[wasm_bindgen]
impl YoloPipeline {
    /// Build a pipeline from a single-file `.tflite` model, reading the
    /// Ultralytics metadata (task, class names, `imgsz`, ...) embedded in the
    /// model bytes, the same way [`YoloModel::load_bytes`] reads it from an ONNX
    /// model, so the ONNX and LiteRT paths load identically from one file.
    ///
    /// # Errors
    /// Returns a JS error if the model carries no Ultralytics metadata or it
    /// cannot be parsed.
    #[wasm_bindgen(constructor)]
    pub fn new(tflite: &[u8]) -> Result<YoloPipeline, JsError> {
        let metadata = build_tflite_metadata(tflite)?;
        let imgsz = metadata.imgsz_or_default();
        Ok(Self {
            metadata,
            imgsz,
            pending: None,
            tracker: None,
        })
    }

    /// The model's task (`"detect"`, `"segment"`, ...).
    #[wasm_bindgen(getter)]
    #[must_use]
    pub fn task(&self) -> String {
        self.metadata.task.as_str().to_owned()
    }

    /// Class id -> name map (like `model.names`), as a JS object.
    ///
    /// # Errors
    /// Returns a JS error only if serialization fails (not expected).
    #[wasm_bindgen(getter)]
    pub fn names(&self) -> Result<JsValue, JsError> {
        names_to_js(&self.metadata.names)
    }

    /// The model input shape as `[1, 3, H, W]` (NCHW), for sizing the engine's
    /// input tensor. Ultralytics LiteRT exports (`ai_edge_torch`) keep the native
    /// NCHW layout, matching the ONNX path.
    #[wasm_bindgen(getter, js_name = inputShape)]
    #[must_use]
    pub fn input_shape(&self) -> Vec<u32> {
        vec![1, 3, self.imgsz.0 as u32, self.imgsz.1 as u32]
    }

    /// Adopt the input shape the engine reports for the compiled model.
    ///
    /// Without it the size comes from the metadata, which the graph itself never has to
    /// agree with, and [`input_shape`](Self::input_shape) is what the caller sizes its
    /// input tensor from - so a stale `imgsz` would feed the model a tensor it rejects.
    /// The ONNX path reads the same fact off its session; this is the LiteRT equivalent,
    /// which only the JS engine can see.
    ///
    /// Expects NCHW `[N, 3, H, W]`, what `ai_edge_torch` emits, with the signed dimensions
    /// the engine reports. Any other rank or layout (a channels-last `[N, H, W, 3]`) and any
    /// non-positive axis, which is how a dynamic dimension is reported, is ignored and leaves
    /// the metadata size in place.
    #[wasm_bindgen(js_name = setInputShape)]
    pub fn set_input_shape(&mut self, shape: Vec<i32>) {
        if let [_, 3, h, w] = shape[..]
            && h > 0
            && w > 0
        {
            self.imgsz = (h as usize, w as usize);
        }
    }

    /// Preprocess raw RGBA pixels (e.g. a webcam `ImageData`) into the NCHW f32
    /// input tensor an Ultralytics LiteRT/TFLite model expects, normalized to
    /// `[0, 1]`, the same preprocessing as the ONNX path.
    ///
    /// Returns the tensor as a `Float32Array` (shape `[1, 3, H, W]`); the
    /// letterbox geometry and original image are stashed for the matching
    /// [`postprocess`](Self::postprocess) call.
    ///
    /// # Errors
    /// Returns a JS error if the buffer size is not `width * height * 4`.
    pub fn preprocess_rgba(
        &mut self,
        rgba: Vec<u8>,
        width: u32,
        height: u32,
    ) -> Result<Float32Array, JsError> {
        let t0 = now_ms();
        let dynimg = rgba_to_image(rgba, width, height)?;

        // `rect: false` - the engine allocated its input tensor from `inputShape`, so the
        // shape has to stay put across frames.
        let pre = preprocess_image(
            &dynimg,
            self.imgsz,
            self.metadata.stride,
            self.metadata.task,
            false,
            self.metadata.scale_fill(),
        );
        let data = pre
            .tensor
            .as_slice()
            .ok_or_else(|| JsError::new("preprocessed tensor is not contiguous"))?;
        let out = Float32Array::from(data);

        self.pending = Some(PendingFrame {
            pre,
            dynimg,
            pre_ms: now_ms() - t0,
        });
        Ok(out)
    }

    /// Postprocess an external engine's raw outputs into the standard `Results`.
    ///
    /// `outputs` are the model's output tensors (one for most tasks; two for
    /// segmentation: detection head + mask prototypes), with one entry of dims per
    /// output in `shapes`. `inference_ms`
    /// is the time the JS engine reported, used only for the `speed` breakdown.
    /// `tracker` tracks the detections as in [`YoloModel::predict`].
    /// Consumes the frame stashed by the preceding
    /// [`preprocess_rgba`](Self::preprocess_rgba).
    ///
    /// # Errors
    /// Returns a JS error if called before `preprocess_rgba`, if `shapes` does not
    /// have one entry per output, if the tracker is unknown, or on serialization failure.
    #[allow(clippy::too_many_arguments)]
    pub fn postprocess(
        &mut self,
        outputs: Vec<Float32Array>,
        shapes: Vec<Uint32Array>,
        inference_ms: f64,
        conf: Option<f32>,
        iou: Option<f32>,
        classes: Option<Vec<u32>>,
        colormap: String,
        depth_viz: String,
        tracker: Option<String>,
    ) -> Result<JsValue, JsError> {
        let t_post = now_ms();
        let pending = self
            .pending
            .take()
            .ok_or_else(|| JsError::new("postprocess called before preprocess_rgba"))?;

        let mut bufs: Vec<Vec<f32>> = outputs.iter().map(|a| a.to_vec()).collect();
        if bufs.is_empty() {
            return Err(JsError::new(
                "external engine returned no output tensors (the model may have failed to run)",
            ));
        }
        if shapes.len() != bufs.len() {
            return Err(JsError::new(&format!(
                "expected {} output shapes, got {}",
                bufs.len(),
                shapes.len()
            )));
        }
        let mut shape_vecs: Vec<Vec<usize>> = shapes
            .iter()
            .map(|s| s.to_vec().into_iter().map(|d| d as usize).collect())
            .collect();

        // Order so the detection head (rank 3, e.g. [1, C, 8400]) is first and the
        // segmentation prototype tensor (rank 4) second, matching the shared
        // postprocessor regardless of the engine's output order.
        if bufs.len() == 2 && shape_vecs[0].len() == 4 {
            bufs.swap(0, 1);
            shape_vecs.swap(0, 1);
        }

        // Ultralytics LiteRT exports (`ai_edge_torch`) emit box (and pose keypoint)
        // coordinates normalized to [0, 1]; the shared postprocess expects
        // model-input pixels. Scale them on the detection head in place.
        //
        // DETR-style decoders are the exception: they already emit normalized boxes on every
        // backend, and the shared postprocess denormalizes them itself, so scaling here
        // would apply the input size twice and collapse every box onto the image bounds.
        if !self.metadata.is_detr() {
            denormalize_head(
                &mut bufs[0],
                &shape_vecs[0],
                self.imgsz,
                self.metadata.task,
                self.metadata.kpt_shape,
            );
        }

        let views: Vec<(&[f32], Vec<usize>)> = bufs
            .iter()
            .zip(&shape_vecs)
            .map(|(b, s)| (b.as_slice(), s.clone()))
            .collect();

        let config = make_config(conf, iou, classes, tracker.is_some());
        let tracker = load_tracker(&mut self.tracker, tracker)?;
        let orig_img = into_orig_img(pending.dynimg, tracker.is_some());
        let inference_shape = (self.imgsz.0 as u32, self.imgsz.1 as u32);
        // Postprocess time is unknown until the call returns, so pass 0 here and
        // stamp the real duration onto the result afterwards (as the native path does).
        let speed = Speed::new(pending.pre_ms, inference_ms, 0.0);
        let frame = (&pending.pre, orig_img, speed, inference_shape);
        let (results, overlay) = decode_views(&self.metadata, tracker, views, &config, frame)?;
        results_to_js(
            &results,
            self.metadata.task,
            &colormap,
            &depth_viz,
            overlay,
            t_post,
        )
    }

    /// Forget the tracks, so the next frame starts a new video.
    pub fn reset_tracker(&mut self) {
        self.tracker = None;
    }
}

/// The tracker named `tracker`, if any, kept in `slot` so it carries over between frames like
/// the native `YOLOModel::track`, and loaded anew when the name changes.
fn load_tracker(
    slot: &mut Option<(String, Tracker)>,
    tracker: Option<String>,
) -> Result<Option<&mut Tracker>, JsError> {
    let Some(name) = tracker else {
        return Ok(None);
    };
    if slot.as_ref().is_none_or(|(n, _)| *n != name) {
        let config = TrackerConfig::load(&name).map_err(err_ctx("failed to load tracker"))?;
        *slot = Some((name, Tracker::without_reid(config)));
    }
    Ok(slot.as_mut().map(|(_, t)| t))
}

/// Decode the f32 head `views` of one frame (its letterbox geometry, image, speed and
/// inference shape) with the shared postprocessor and track the result. Instance masks draw
/// into the returned overlay as they decode, or wait for tracking to pick the rows to draw.
/// Shared by [`YoloModel::run`] and [`YoloPipeline::postprocess`].
fn decode_views(
    m: &ModelMetadata,
    tracker: Option<&mut Tracker>,
    mut views: Vec<(&[f32], Vec<usize>)>,
    config: &InferenceConfig,
    (pre, orig_img, speed, inference_shape): (&PreprocessResult, Array3<u8>, Speed, (u32, u32)),
) -> Result<(Results, Vec<u8>), JsError> {
    // The last `embed` outputs are feature maps, finest first; only a tracker that matches them reads one.
    let features = views.split_off(views.len().saturating_sub(m.embed));
    let settings =
        (tracker.as_ref()).map(|t| t.detector_settings(config.confidence_threshold, m, false));
    let feature = features
        .into_iter()
        .next()
        .filter(|_| settings.is_some_and(|s| s.2));
    // NMS keeps every class while `Ultralytics Tracker` matches detection features, which then
    // tracks only `classes`, as the native `YOLOModel::track` does.
    let lifted = (config.classes.clone())
        .filter(|_| feature.is_some() && m.task == Task::Detect)
        .map(|c| (c, config.max_det));
    let recover = settings.map(|(conf, ..)| InferenceConfig {
        confidence_threshold: conf,
        classes: config.classes.clone().filter(|_| lifted.is_none()),
        max_det: lifted.as_ref().map_or(config.max_det, |_| usize::MAX),
        ..config.clone()
    });
    let config = recover.as_ref().unwrap_or(config);
    let loose = settings
        .and_then(|s| s.1)
        .map(|iou| loose_results(views.clone(), m, pre, config, iou, inference_shape));
    let (tracking, mut masks, mut overlay) = (tracker.is_some(), Vec::new(), Vec::new());
    let mut results = postprocess_with_head_masks(
        views,
        m.task,
        pre,
        config,
        Arc::clone(&m.names),
        orig_img,
        String::new(),
        speed,
        inference_shape,
        m.end2end,
        m.kpt_shape,
        m.is_detr(),
        &mut |mask, box_data| {
            let mask = InstanceMask::new(mask, box_data, &m.colors);
            if tracking {
                masks.push(mask.into_owned());
            } else {
                mask.draw(&mut overlay);
            }
        },
    );
    results.colors = Arc::clone(&m.colors);
    if let Some((data, shape)) = feature {
        results.feats = sample_features(data, &shape, &results, pre);
    }
    if let Some(t) = tracker {
        t.set_classes(lifted);
        overlay = track(t, &mut results, loose.as_ref(), &masks)?;
    }
    Ok((results, overlay))
}

/// The detections of `views` after an NMS at `iou`, which `TrackTrack` recovers boxes from.
fn loose_results(
    views: Vec<(&[f32], Vec<usize>)>,
    m: &ModelMetadata,
    pre: &PreprocessResult,
    config: &InferenceConfig,
    iou: f32,
    inference_shape: (u32, u32),
) -> Results {
    let config = config.clone().with_iou(iou);
    let (names, img) = (Arc::clone(&m.names), Array3::zeros((0, 0, 3)));
    postprocess_with_head(
        views,
        m.task,
        pre,
        &config,
        names,
        img,
        String::new(),
        Speed::default(),
        inference_shape,
        m.end2end,
        m.kpt_shape,
        m.is_detr(),
    )
}

/// Track `results` and its `loose` result with `tracker`, then composite the instance masks of
/// the rows it keeps.
fn track(
    tracker: &mut Tracker,
    results: &mut Results,
    loose: Option<&Results>,
    masks: &[InstanceMask],
) -> Result<Vec<u8>, JsError> {
    let rows = (tracker.update(results, loose)).map_err(err_ctx("tracking failed"))?;
    let mut overlay = Vec::new();
    match rows {
        Some(rows) => rows
            .iter()
            .filter_map(|&i| masks.get(i))
            .for_each(|m| m.draw(&mut overlay)),
        None => masks.iter().for_each(|m| m.draw(&mut overlay)),
    }
    Ok(overlay)
}

/// Scale a normalized detection head's coordinates to model-input pixels in place.
///
/// Some LiteRT exports emit box (and pose keypoint) coordinates normalized to
/// `[0, 1]`, while the shared postprocess expects model-input pixels. Handles both
/// `[1, C, N]` and `[1, N, C]` layouts; a max-coordinate guard makes it a no-op for
/// pixel-coordinate exports and for box-less tasks (semantic/classify). The OBB
/// angle and keypoint confidence channels are left untouched.
fn denormalize_head(
    buf: &mut [f32],
    shape: &[usize],
    imgsz: (usize, usize),
    task: Task,
    kpt_shape: Option<(usize, usize)>,
) {
    if !task.has_boxes() {
        return;
    }
    if shape.len() != 3 {
        return;
    }
    let (d1, d2) = (shape[1], shape[2]);
    // Channel-major [1, C, N] when C <= N (e.g. [1, 84, 8400]); else [1, N, C]. Either way
    // view it as `[C, N]`, so channel `c` is `view.row(c)`.
    let (c_count, n) = if d1 <= d2 { (d1, d2) } else { (d2, d1) };
    if c_count < 4 || n == 0 {
        return;
    }
    let Ok(mut view) = ArrayViewMut2::from_shape((c_count, n).set_f(d1 > d2), buf) else {
        return;
    };

    // Only scale when coords look normalized, so a pixel-coord export is untouched.
    if view.slice(s![..4, ..]).iter().any(|v| v.abs() > 2.0) {
        return;
    }

    // cx, w scale by width; cy, h scale by height. imgsz is (height, width).
    let (w, h) = (imgsz.1 as f32, imgsz.0 as f32);
    let mut scale = |c: usize, m: f32| view.row_mut(c).map_inplace(|v| *v *= m);
    for (c, m) in [w, h, w, h].into_iter().enumerate() {
        scale(c, m);
    }

    // Pose: keypoint x/y (confidence untouched). The keypoint block follows the
    // box + class channels: it occupies the last `nkpt * ndim` channels.
    if task == Task::Pose
        && let Some((nkpt, ndim)) = kpt_shape
        && ndim >= 2
    {
        let start = c_count.saturating_sub(nkpt * ndim);
        for k in 0..nkpt {
            let xc = start + k * ndim;
            if xc + 1 < c_count {
                scale(xc, w);
                scale(xc + 1, h);
            }
        }
    }
}

/// Map any `ort::Error<M>` (the marker `M` records the originating operation) to
/// a JS error.
fn map_ort<M>(e: ort::Error<M>) -> JsError {
    JsError::new(&format!("ort error: {e}"))
}

/// Build a `.map_err` closure that prefixes any displayable error with `context`,
/// so call sites read `.map_err(err_ctx("inference failed"))`.
fn err_ctx<E: std::fmt::Display>(context: &'static str) -> impl FnOnce(E) -> JsError {
    move |e| JsError::new(&format!("{context}: {e}"))
}

/// Serialize a value to a `JsValue`, mapping a failure to a JS error naming `what`.
fn to_js<T: Serialize>(value: &T, what: &str) -> Result<JsValue, JsError> {
    serde_wasm_bindgen::to_value(value)
        .map_err(|e| JsError::new(&format!("failed to serialize {what}: {e}")))
}

/// Include overlay construction and serialization in the browser's postprocess time.
fn results_to_js(
    results: &Results,
    task: Task,
    colormap: &str,
    depth_viz: &str,
    overlay: Vec<u8>,
    t_post: f64,
) -> Result<JsValue, JsError> {
    let value = to_js(
        &JsResults::from_results(
            results,
            task,
            colormap.parse().unwrap_or_default(),
            depth_viz.parse().unwrap_or_default(),
            overlay,
        ),
        "results",
    )?;
    let speed = js_sys::Reflect::get(&value, &JsValue::from_str("speed"))
        .map_err(|_| JsError::new("failed to read results speed"))?;
    js_sys::Reflect::set(
        &speed,
        &JsValue::from_str("postprocess"),
        &JsValue::from_f64(now_ms() - t_post),
    )
    .map_err(|_| JsError::new("failed to update results speed"))?;
    Ok(value)
}

/// The class id -> name map as a plain JS object (`{"0": "person", ...}`), which is
/// the documented `Record<number, string>` and indexes as `names[0]`. Serializing the
/// map as-is would hand JS a `Map`, whose entries are unreachable by property access.
fn names_to_js(names: &HashMap<usize, String>) -> Result<JsValue, JsError> {
    let by_id: HashMap<String, &str> = names
        .iter()
        .map(|(id, name)| (id.to_string(), name.as_str()))
        .collect();
    by_id
        .serialize(&serde_wasm_bindgen::Serializer::new().serialize_maps_as_objects(true))
        .map_err(|e| JsError::new(&format!("failed to serialize names: {e}")))
}

/// The Ultralytics pose drawing scheme: skeleton connectivity plus the per-limb
/// and per-keypoint palette colors. Lets the JS annotator draw pose exactly like
/// the native renderer without duplicating any palette.
#[derive(Serialize)]
struct PoseScheme {
    /// Keypoint index pairs connected by limbs.
    skeleton: Vec<[usize; 2]>,
    /// Hex color per keypoint (length 17).
    keypoint_colors: Vec<String>,
    /// Hex color per limb (length 19, aligned with `skeleton`).
    limb_colors: Vec<String>,
    /// The 20-color Ultralytics class palette, one color per keypoint for layouts other than
    /// COCO-Pose.
    palette: Vec<String>,
}

/// Return the Ultralytics pose skeleton + keypoint/limb colors (constant). The
/// JS annotator calls this once to color pose overlays from the shared palette.
///
/// # Errors
/// Returns a JS error only if serialization fails (not expected).
#[wasm_bindgen]
pub fn pose_palette() -> Result<JsValue, JsError> {
    let scheme = PoseScheme {
        skeleton: SKELETON.to_vec(),
        keypoint_colors: KPT_COLOR_INDICES
            .iter()
            .map(|&i| Color::from_pose_index(i).to_hex())
            .collect(),
        limb_colors: LIMB_COLOR_INDICES
            .iter()
            .map(|&i| Color::from_pose_index(i).to_hex())
            .collect(),
        palette: (0..COLORS.len())
            .map(|i| Color::from_index(i).to_hex())
            .collect(),
    };
    to_js(&scheme, "pose palette")
}

/// Split a label into runs in left-to-right display order (Unicode bidi algorithm), each wrapped
/// in a left-to-right or right-to-left override so canvas draws it in its resolved direction. The
/// JS annotator draws runs one by one because Safari's canvas does not pair brackets in
/// right-to-left text. Explicit embeddings, overrides and isolates are dropped, since the
/// resolved levels already carry them.
#[wasm_bindgen]
pub fn bidi_runs(text: &str) -> Vec<String> {
    use unicode_bidi::BidiClass::{FSI, LRE, LRI, LRO, PDF, PDI, RLE, RLI, RLO};
    let bidi = unicode_bidi::BidiInfo::new(text, None);
    let mut out = Vec::new();
    for para in &bidi.paragraphs {
        let (levels, runs) = bidi.visual_runs(para, para.range.clone());
        for run in runs {
            let mut s = String::from(if levels[run.start].is_rtl() {
                '\u{202E}'
            } else {
                '\u{202D}'
            });
            for (i, c) in text[run.clone()].char_indices() {
                let class = bidi.original_classes[run.start + i];
                if !matches!(class, LRE | RLE | LRO | RLO | PDF | LRI | RLI | FSI | PDI) {
                    s.push(c);
                }
            }
            s.push('\u{202C}');
            out.push(s);
        }
    }
    out
}

/// Install a panic hook that logs Rust panics to the browser console.
#[wasm_bindgen(start)]
pub fn start() {
    console_error_panic_hook::set_once();
}
