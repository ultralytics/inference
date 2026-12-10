// Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

//! YOLO model loading and inference.
//!
//! This module provides the main `YOLOModel` struct for loading ONNX models
//! and running inference.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use half::f16;
use image::{DynamicImage, GenericImageView};
use ndarray::Array3;
// `model` is native-only, so rayon is used directly rather than via `crate::parallel`
// (which exists to give the wasm-shared pipeline sequential shims).
use ort::session::Session;
use ort::value::TensorElementType;
use ort::value::TensorRef;
use ort::value::ValueType;
use rayon::iter::{
    IndexedParallelIterator, IntoParallelIterator, IntoParallelRefIterator, ParallelIterator,
};
use rayon::slice::ParallelSliceMut;

use crate::download::{default_images, download_image, try_download_model};
use crate::error::{InferenceError, Result};
use crate::inference::{InferenceConfig, Quantization};
use crate::metadata::ModelMetadata;
use crate::postprocessing::postprocess_with_head;
use crate::preprocessing::{
    calculate_rect_size, image_to_array, preprocess_for_task, stride_imgsz,
};
use crate::results::{Results, Speed};
use crate::task::Task;
use crate::{verbose, warn};

mod tiling;

/// Serializes the tests that build an ORT session: providers compile into one shared
/// cache, and two sessions building it at once collide there.
#[cfg(test)]
pub(crate) static SESSION_BUILD_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Finalize a CUDA/`TensorRT` EP builder, binding it to the `cuda-preprocess`
/// compute stream when one is supplied.
///
/// SAFETY: `with_compute_stream` requires the `CudaStreamHandle` to outlive
/// every `Session` bound to it; `load_with_config` guarantees this.
#[cfg(any(feature = "cuda", feature = "tensorrt"))]
macro_rules! bind_compute_stream {
    ($ep:expr, $compute_stream:expr) => {
        match $compute_stream {
            Some(s) => unsafe { $ep.with_compute_stream(s).build() },
            None => $ep.build(),
        }
    };
}

/// The engine that runs a loaded model.
enum Backend {
    /// ONNX Runtime session for `.onnx` files.
    Ort(Session),
    /// Native `OpenVINO` IR model for `.xml` files. The `Mutex` keeps the model `Sync`; it is
    /// only reached through `&mut self`, so it never blocks.
    #[cfg(feature = "openvino-native")]
    OpenVino(std::sync::Mutex<crate::openvino::OvSession>),
}

impl Backend {
    /// The ONNX Runtime session, for the paths that only an ONNX model reaches.
    #[allow(clippy::missing_const_for_fn)]
    fn ort(&self) -> &Session {
        match self {
            Self::Ort(session) => session,
            #[cfg(feature = "openvino-native")]
            Self::OpenVino(_) => unreachable!("an OpenVINO model has no ONNX Runtime session"),
        }
    }

    #[allow(clippy::missing_const_for_fn)]
    fn ort_mut(&mut self) -> &mut Session {
        match self {
            Self::Ort(session) => session,
            #[cfg(feature = "openvino-native")]
            Self::OpenVino(_) => unreachable!("an OpenVINO model has no ONNX Runtime session"),
        }
    }
}

/// The configured intra-op thread count, or every available core when it is 0.
fn intra_threads(config: &InferenceConfig) -> usize {
    if config.num_threads > 0 {
        config.num_threads
    } else {
        std::thread::available_parallelism().map_or(4, std::num::NonZero::get)
    }
}

/// The ONNX Runtime environment every model in this process shares. ONNX Runtime allows one
/// environment per process, so the first load builds it and later loads clone the handle.
fn ort_environment() -> Result<ort::environment::Environment> {
    static ENV: std::sync::Mutex<Option<ort::environment::Environment>> =
        std::sync::Mutex::new(None);
    let mut env = ENV
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if env.is_none() {
        *env = Some(ort::init().build().map_err(|e| {
            InferenceError::ModelLoadError(format!(
                "Failed to create the ONNX Runtime environment: {e}"
            ))
        })?);
    }
    Ok(env.clone().expect("environment was just built"))
}

/// Fixed device I/O a `TensorRT` or CUDA graph replays; `binding` and `input` drop before `_allocator`.
#[cfg(feature = "cuda-preprocess")]
struct GraphIo {
    binding: ort::session::IoBinding,
    /// Fixed device input bound into `binding`.
    input: ort::value::Tensor<f32>,
    /// Device address, host copy and shape of each output, in `output_names` order.
    outputs: Vec<(u64, Vec<f32>, Vec<usize>)>,
    /// Thread that captured the graph; ONNX Runtime keeps one per thread.
    thread: std::thread::ThreadId,
    _allocator: ort::memory::Allocator,
}

/// The output that holds the finest detector feature map of an export with `features`.
const FEATURES: &str = "features";

/// Written during a CUDA graph capture (CUDA's global mode), read around every other GPU call.
#[cfg(feature = "cuda-preprocess")]
static GPU_WORK: std::sync::RwLock<()> = std::sync::RwLock::new(());

/// The model's [`GraphIo`], if it replays a CUDA graph.
#[cfg(feature = "cuda-preprocess")]
fn graph_mut(graph: &mut Option<std::sync::Mutex<GraphIo>>) -> Option<&mut GraphIo> {
    graph.as_mut().map(|g| {
        g.get_mut()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    })
}

/// Share [`GPU_WORK`] with every GPU call but a graph capture.
#[cfg(feature = "cuda-preprocess")]
fn gpu_work() -> std::sync::RwLockReadGuard<'static, ()> {
    GPU_WORK
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// YOLO model for inference.
///
/// This struct wraps an ONNX Runtime session and provides methods for
/// running inference on images, videos, and other sources.
///
/// # Example
///
/// ```no_run
/// use ultralytics_inference::YOLOModel;
///
/// let mut model = YOLOModel::load("yolo26n.onnx").unwrap();
/// let results = model.predict("image.jpg").unwrap();
/// println!("Found {} detections", results.len());
/// ```
#[allow(clippy::struct_excessive_bools)]
pub struct YOLOModel {
    /// Bindings and their input must drop before the session and its CUDA stream.
    #[cfg(feature = "cuda-preprocess")]
    graph_io: Option<std::sync::Mutex<GraphIo>>,
    /// Runtime-owned device input, reused while its inference shape stays the same.
    #[cfg(feature = "cuda-preprocess")]
    cuda_input: Option<ort::value::Tensor<f32>>,
    /// Inference engine: an ONNX Runtime session, or a native `OpenVINO` IR model.
    backend: Backend,
    /// Model metadata (task, classes, etc.).
    metadata: ModelMetadata,
    /// Input tensor name.
    input_name: String,
    /// Output tensor names.
    output_names: Vec<String>,
    /// Inference configuration.
    config: InferenceConfig,
    /// Whether model has been warmed up.
    warmed_up: bool,
    /// Whether model expects FP16 input.
    fp16_input: bool,
    /// Execution provider used for inference
    execution_provider: String,
    /// Whether the model accepts dynamic input shapes.
    is_dynamic: bool,
    /// Fast-path GPU preprocessor (`cuda-preprocess` feature only).
    ///
    /// Populated at load time when the user hasn't opted out and the device
    /// is CUDA/TensorRT. When `Some`, [`Self::predict_image`] routes through
    /// a fused CUDA kernel + zero-copy device input. `None` means the
    /// standard CPU preprocess path runs.
    #[cfg(feature = "cuda-preprocess")]
    cuda_preprocessor: Option<crate::cuda_inference::CudaPreprocessor>,
    /// The tracker of [`Self::track`], with the tracker name or YAML it was loaded from.
    #[cfg(feature = "track")]
    tracker: Option<(String, crate::tracker::Tracker)>,
    /// The confidence [`Self::track`] uses in place of the configured one: the Ultralytics track
    /// default for a model from [`Self::load`], which has no config to keep.
    #[cfg(feature = "track")]
    track_conf: Option<f32>,
    /// While a tracker asks for it, the NMS `IoU` of a second postprocess of each image, whose
    /// result follows the image's own one ([`crate::tracker::Tracker::loose_iou`]).
    pub(crate) loose_iou: Option<f32>,
    /// While a tracker matches detector features, whether a `features` output is sampled for each
    /// result ([`crate::tracker::Tracker::uses_features`]).
    pub(crate) track_features: bool,
}

#[allow(
    clippy::too_many_lines,
    clippy::missing_errors_doc,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap
)]
impl YOLOModel {
    /// Load a YOLO model from an ONNX file.
    ///
    /// The model metadata (class names, task type, input size) is automatically
    /// extracted from the ONNX model's custom metadata properties.
    ///
    /// # Arguments
    ///
    /// * `path` - Path to the ONNX model file.
    ///
    /// # Errors
    ///
    /// Returns an error if the model file doesn't exist or can't be loaded.
    ///
    /// # Example
    ///
    /// ```no_run
    /// use ultralytics_inference::YOLOModel;
    ///
    /// let model = YOLOModel::load("yolo26n.onnx")?;
    /// # Ok::<(), ultralytics_inference::InferenceError>(())
    /// ```
    pub fn load<P: AsRef<Path>>(path: P) -> Result<Self> {
        let model = Self::load_with_config(path, InferenceConfig::default())?;
        #[cfg(feature = "track")]
        let model = Self {
            track_conf: Some(InferenceConfig::DEFAULT_TRACK_CONF),
            ..model
        };
        Ok(model)
    }

    /// Load a YOLO model with custom configuration.
    ///
    /// # Arguments
    ///
    /// * `path` - Path to the ONNX model file.
    /// * `config` - Custom inference configuration.
    ///
    /// # Errors
    ///
    /// Returns an error if the model file doesn't exist or can't be loaded.
    pub fn load_with_config<P: AsRef<Path>>(path: P, config: InferenceConfig) -> Result<Self> {
        Self::load_session(path.as_ref(), config, true)
    }

    /// [`Self::load_with_config`], trying a CUDA graph when `graph` allows one.
    fn load_session(path: &Path, mut config: InferenceConfig, graph: bool) -> Result<Self> {
        #[cfg(feature = "cuda-preprocess")]
        let gpu = gpu_work();
        #[cfg(not(feature = "cuda-preprocess"))]
        let _ = graph;
        config.normalize_precision();
        // A CUDA graph load that turns out not to fit reloads with this, without the graph.
        #[cfg(feature = "cuda-preprocess")]
        let retry_config = config.clone();

        // Check if file exists, attempt auto-download if not
        let path = if path.exists() {
            std::borrow::Cow::Borrowed(path)
        } else {
            // Try to download the model if it's a known downloadable model
            std::borrow::Cow::Owned(try_download_model(path)?)
        };
        let path = path.as_ref();

        if path.is_dir() || path.extension().is_some_and(|e| e == "xml") {
            #[cfg(feature = "openvino-native")]
            return Self::load_openvino(path, config);
            #[cfg(not(feature = "openvino-native"))]
            return Err(InferenceError::ModelLoadError(format!(
                "{} is an OpenVINO model; build with the `openvino-native` feature to load it",
                path.display()
            )));
        }

        // Establish a shared cudarc stream up-front when the cuda-preprocess
        // fast path is eligible. The TRT/CUDA EPs below bind to this stream
        // via `with_compute_stream`, so the preprocess kernel and ORT see
        // each other's enqueued ops without an explicit synchronize.
        //
        // The handle is consumed by `CudaPreprocessor::finalize` further down
        // (after metadata is known) or dropped silently if the fast path
        // can't engage. Either way it outlives EP construction.
        #[cfg(feature = "cuda-preprocess")]
        let cuda_pre_stream: Option<crate::cuda_inference::CudaStreamHandle> = {
            let device_eligible = matches!(
                config.device,
                None | Some(crate::Device::Cuda(_) | crate::Device::TensorRt(_))
            );
            // Open the context on the device the session will run on. Defaulting to 0 here
            // would hand a GPU-0 pointer to a session executing on another GPU.
            let device_index = match config.device {
                Some(crate::Device::Cuda(i) | crate::Device::TensorRt(i)) => i,
                _ => 0,
            };
            if config.cuda_preprocess && device_eligible {
                match crate::cuda_inference::CudaStreamHandle::open(device_index) {
                    Ok(h) => Some(h),
                    Err(e) => {
                        warn!("cuda-preprocess: stream init failed ({e:?}); using CPU preprocess");
                        None
                    }
                }
            } else {
                None
            }
        };
        #[cfg(any(feature = "cuda", feature = "tensorrt"))]
        let cuda_pre_stream_ptr: Option<*mut ()> = {
            #[cfg(feature = "cuda-preprocess")]
            {
                cuda_pre_stream
                    .as_ref()
                    .map(crate::cuda_inference::CudaStreamHandle::raw_stream_ptr)
            }
            #[cfg(not(feature = "cuda-preprocess"))]
            {
                None
            }
        };

        // The decoder head picks the TensorRT handling below. The metadata sits at the end of an
        // ONNX file, so only its last MiB is searched.
        #[cfg(feature = "tensorrt")]
        let (deformable, rtdetr) = {
            use std::io::{Read, Seek, SeekFrom};
            let mut tail = Vec::new();
            if matches!(config.device, None | Some(crate::Device::TensorRt(_)))
                && let Ok(mut file) = std::fs::File::open(path)
            {
                let _ = file
                    .seek(SeekFrom::End(0))
                    .and_then(|len| file.seek(SeekFrom::Start(len.saturating_sub(1 << 20))))
                    .and_then(|_| file.read_to_end(&mut tail));
            }
            let has_head = |head: &[u8]| tail.windows(head.len()).any(|w| w == head);
            // TensorRT 10.13+, every TensorRT this CUDA 13 build can load, miscompiles the fused
            // deformable attention of this decoder head at every precision and optimization level,
            // so its models skip TensorRT.
            let deformable = has_head(b"DEIMDecoder");
            // TensorRT optimization level 5 breaks RT-DETR FP16, so RT-DETR builds at level 3.
            let rtdetr = config.quantize == Some(Quantization::Fp16) && has_head(b"RTDETRDecoder");
            (deformable, rtdetr)
        };
        #[cfg(feature = "tensorrt")]
        if deformable {
            warn!("TensorRT miscompiles this model's decoder head; skipping TensorRT");
            if let Some(crate::Device::TensorRt(i)) = config.device {
                config.device = Some(crate::Device::Cuda(i));
            }
        }

        // Tried on TensorRT and CUDA with the GPU preprocess; `graph_capturable` confirms it
        // below. A TensorRT model found unfit is marked in its engine cache, so later loads skip
        // the attempt.
        #[cfg(feature = "cuda-preprocess")]
        let graph_marker = Self::trt_cache_dir(path, config.quantize, rtdetr).join("no_cuda_graph");
        #[cfg(feature = "cuda-preprocess")]
        let trt_graph = graph
            && cuda_pre_stream.is_some()
            && !deformable
            && matches!(config.device, None | Some(crate::Device::TensorRt(_)))
            && !graph_marker.exists();
        // ONNX Runtime refuses a CUDA EP graph when TensorRT, registered ahead of it on the
        // default device, takes the nodes, so the CUDA EP captures only when it runs the model.
        #[cfg(feature = "cuda-preprocess")]
        let cuda_ep_graph = graph
            && cuda_pre_stream.is_some()
            && match config.device {
                Some(crate::Device::Cuda(_)) => true,
                None => deformable,
                _ => false,
            };
        #[cfg(all(feature = "tensorrt", not(feature = "cuda-preprocess")))]
        let trt_graph = false;
        #[cfg(all(feature = "cuda", not(feature = "cuda-preprocess")))]
        let cuda_ep_graph = false;

        let num_threads = intra_threads(&config);

        // Create ONNX Runtime session with optimizations
        let mut session_builder = Session::builder(&ort_environment()?).map_err(|e| {
            InferenceError::ModelLoadError(format!("Failed to create session builder: {e}"))
        })?;

        // Collect execution providers based on features and device config, as
        // `(provider, name)` pairs in preference order.
        #[allow(unused_mut)]
        let mut eps: Vec<(ort::ep::ExecutionProviderDispatch, &str)> = Vec::new();

        if let Some(device) = &config.device {
            // User requested specific device
            match device {
                // OpenVINO runs on the CPU when built in, and falls back to the plain CPU below.
                #[cfg(feature = "openvino")]
                crate::Device::Cpu => eps.push((
                    Self::build_openvino_ep(path, "CPU"),
                    "OpenVINOExecutionProvider",
                )),
                #[cfg(not(feature = "openvino"))]
                crate::Device::Cpu => {}
                #[cfg(feature = "cuda")]
                crate::Device::Cuda(i) => eps.push((
                    Self::build_cuda_ep(
                        *i as i32,
                        cuda_ep_graph,
                        cuda_pre_stream_ptr,
                        config.cuda_memory_limit,
                    ),
                    "CUDAExecutionProvider",
                )),
                #[cfg(feature = "coreml")]
                crate::Device::CoreMl => {
                    if !matches!(Self::macos_version(), Some((major, _)) if major >= 11) {
                        return Err(InferenceError::ModelLoadError(
                            "CoreML requires macOS 11+; use --device cpu.".to_string(),
                        ));
                    }
                    eps.push((Self::build_coreml_ep(path), "CoreMLExecutionProvider"));
                }
                #[cfg(feature = "tensorrt")]
                crate::Device::TensorRt(i) => eps.push((
                    Self::build_tensorrt_ep(
                        path,
                        *i as i32,
                        config.quantize,
                        rtdetr,
                        trt_graph,
                        cuda_pre_stream_ptr,
                    ),
                    "TensorRTExecutionProvider",
                )),
                #[cfg(feature = "rocm")]
                crate::Device::Rocm(i) => eps.push((
                    ort::ep::ROCm::default().with_device_id(*i as i32).build(),
                    "ROCmExecutionProvider",
                )),
                #[cfg(feature = "migraphx")]
                crate::Device::MiGraphX(i) => eps.push((
                    ort::ep::MIGraphX::default()
                        .with_device_id(*i as i32)
                        .build(),
                    "MIGraphXExecutionProvider",
                )),
                #[cfg(feature = "directml")]
                crate::Device::DirectMl(i) => eps.push((
                    ort::ep::DirectML::default()
                        .with_device_id(*i as i32)
                        .build(),
                    "DirectMLExecutionProvider",
                )),
                #[cfg(feature = "openvino")]
                crate::Device::Xpu(_) | crate::Device::Npu => eps.push((
                    Self::build_openvino_ep(path, &device.openvino_name().unwrap_or_default()),
                    "OpenVINOExecutionProvider",
                )),
                #[cfg(feature = "xnnpack")]
                crate::Device::Xnnpack => eps.push((
                    ort::ep::XNNPACK::default().build(),
                    "XNNPACKExecutionProvider",
                )),
                // A device whose feature this build lacks must not run on the CPU instead.
                #[allow(unreachable_patterns)]
                _ => {
                    return Err(InferenceError::ModelLoadError(format!(
                        "Device '{device}' is not supported by this build; enable its feature or use --device cpu."
                    )));
                }
            }
        } else {
            // Default: Register all available providers in preference order
            #[cfg(feature = "tensorrt")]
            if !deformable {
                eps.push((
                    Self::build_tensorrt_ep(
                        path,
                        0,
                        config.quantize,
                        rtdetr,
                        trt_graph,
                        cuda_pre_stream_ptr,
                    ),
                    "TensorRTExecutionProvider",
                ));
            }

            #[cfg(feature = "cuda")]
            eps.push((
                Self::build_cuda_ep(
                    0,
                    cuda_ep_graph,
                    cuda_pre_stream_ptr,
                    config.cuda_memory_limit,
                ),
                "CUDAExecutionProvider",
            ));

            #[cfg(feature = "coreml")]
            if matches!(Self::macos_version(), Some((major, _)) if major >= 11) {
                eps.push((Self::build_coreml_ep(path), "CoreMLExecutionProvider"));
            }

            #[cfg(feature = "rocm")]
            eps.push((ort::ep::ROCm::default().build(), "ROCmExecutionProvider"));

            #[cfg(feature = "migraphx")]
            eps.push((
                ort::ep::MIGraphX::default().build(),
                "MIGraphXExecutionProvider",
            ));

            #[cfg(feature = "directml")]
            eps.push((
                ort::ep::DirectML::default().build(),
                "DirectMLExecutionProvider",
            ));

            #[cfg(feature = "openvino")]
            eps.push((
                Self::build_openvino_ep(path, "CPU"),
                "OpenVINOExecutionProvider",
            ));

            #[cfg(feature = "xnnpack")]
            eps.push((
                ort::ep::XNNPACK::default().build(),
                "XNNPACKExecutionProvider",
            ));
        }

        // Each provider registers on its own, so the session is named after the first one
        // that actually registered (CPU when none did). A requested device other than the CPU
        // must not silently run on the CPU instead, so its failure is an error; the default and
        // CPU devices skip to the next provider, and fails only when the cuda-preprocess stream is bound and no GPU
        // provider registered, since a CPU fallback would panic at `bind_input` (#251).
        #[cfg(feature = "cuda-preprocess")]
        let gpu_stream = cuda_pre_stream.is_some();
        #[cfg(not(feature = "cuda-preprocess"))]
        let gpu_stream = false;
        let mut provider_name = "CPUExecutionProvider";
        // XNNPACK runs its own threadpool whatever its priority, so this is a "registered
        // at all" check rather than "is primary": in the auto path it is registered last
        // and still executes the subgraphs the providers ahead of it decline.
        let mut uses_xnnpack = false;
        let is_gpu =
            |name: &str| matches!(name, "CUDAExecutionProvider" | "TensorRTExecutionProvider");
        let load_error = |name: &str, e: ort::Error| {
            let hint = if is_gpu(name) {
                "\nHint: the downloaded ONNX Runtime is built against CUDA 13, so it needs \
                         a CUDA 13 runtime and cuDNN 9 (plus TensorRT 10 for TensorRT) installed \
                         and on the library path. On CUDA 12, compile ONNX Runtime for it and \
                         link that build with `ORT_LIB_PATH`. To run on the CPU instead, select \
                         the CPU device (`--device cpu`)."
            } else if name == "OpenVINOExecutionProvider" {
                "\nHint: the openvino feature needs the OpenVINO runtime installed and on \
                         the library path (for example `pip install openvino`, then add the \
                         `openvino/libs` folder to `LD_LIBRARY_PATH`, or install the OpenVINO \
                         package for your system). See https://docs.openvino.ai/2026/get-started/install-openvino.html"
            } else {
                ""
            };
            InferenceError::ModelLoadError(format!("{name} failed to load: {e}{hint}"))
        };
        let mut gpu_error = None;
        for (ep, name) in eps {
            match ep.register(&mut session_builder) {
                Ok(()) => {
                    if provider_name == "CPUExecutionProvider" {
                        provider_name = name;
                    }
                    uses_xnnpack |= name == "XNNPACKExecutionProvider";
                }
                Err(e) if !matches!(config.device, None | Some(crate::Device::Cpu)) => {
                    return Err(load_error(name, e));
                }
                Err(e) => {
                    warn!("{name} is unavailable, trying the next provider: {e}");
                    if is_gpu(name) {
                        gpu_error = Some(load_error(name, e));
                    }
                }
            }
        }
        if gpu_stream
            && !is_gpu(provider_name)
            && let Some(e) = gpu_error
        {
            return Err(e);
        }

        // `All` (ORT_ENABLE_ALL), not `Level3` (ORT_ENABLE_LAYOUT), reaches ONNX Runtime's
        // Level 4 pass, where `FuseFp16InitializerToFp32NodeTransformer` folds FP16
        // initializers into FP32 ones; without it an FP16 graph runs with a Cast around
        // every node. That pass only rewrites CPU-EP nodes, so other providers stay at
        // `Level3`, which also avoids an XNNPACK layout-fusion bug (onnxruntime#28540).
        let optimization_level = if provider_name == "CPUExecutionProvider" {
            ort::session::builder::GraphOptimizationLevel::All
        } else {
            ort::session::builder::GraphOptimizationLevel::Level3
        };

        if uses_xnnpack {
            session_builder = session_builder.with_intra_op_spinning(false).map_err(|e| {
                InferenceError::ModelLoadError(format!("Failed to disable intra-op spinning: {e}"))
            })?;
        }

        session_builder = session_builder
            .with_optimization_level(optimization_level)
            .map_err(|e| {
                InferenceError::ModelLoadError(format!("Failed to set optimization level: {e}"))
            })?
            .with_intra_threads(num_threads)
            .map_err(|e| {
                InferenceError::ModelLoadError(format!("Failed to set intra-op thread count: {e}"))
            })?
            .with_inter_threads(1)
            .map_err(|e| {
                InferenceError::ModelLoadError(format!("Failed to set inter-op thread count: {e}"))
            })?
            .with_memory_pattern(true)
            .map_err(|e| {
                InferenceError::ModelLoadError(format!("Failed to enable memory pattern: {e}"))
            })?;

        #[cfg(feature = "cuda-preprocess")]
        let cuda_graph = match provider_name {
            "TensorRTExecutionProvider" => trt_graph,
            "CUDAExecutionProvider" => cuda_ep_graph,
            _ => false,
        };

        let session = match session_builder.commit_from_file(path) {
            Ok(session) => session,
            // ONNX Runtime refuses a CUDA graph unless the provider runs the whole model.
            #[cfg(feature = "cuda-preprocess")]
            Err(e) if cuda_graph => {
                crate::info!("Loading without a CUDA graph: {e}");
                if provider_name == "TensorRTExecutionProvider"
                    && e.to_string().contains("graph nodes have not been assigned")
                {
                    let _ = std::fs::write(&graph_marker, "");
                }
                drop(gpu);
                return Self::load_session(path, retry_config, false);
            }
            Err(e) => {
                return Err(InferenceError::ModelLoadError(format!(
                    "Failed to load model: {e}"
                )));
            }
        };

        // Extract metadata from model
        let metadata = Self::extract_metadata(&session)?;

        // A captured CUDA graph replays every run, so any other model reloads without one.
        #[cfg(feature = "cuda-preprocess")]
        if cuda_graph && !Self::graph_capturable(&session, metadata.task) {
            if provider_name == "TensorRTExecutionProvider" {
                let _ = std::fs::write(&graph_marker, "");
            }
            drop((session, gpu));
            return Self::load_session(path, retry_config, false);
        }

        // Get input/output names and detect input type
        let input_info = session.inputs().first();
        let input_name = input_info.map_or_else(|| "images".to_string(), |i| i.name().to_string());

        // Check if model input tensor expects FP16 (rare most models use FP32 input even with half weights)
        let fp16_input = input_info.is_some_and(|i| {
            matches!(
                i.dtype(),
                ValueType::Tensor {
                    ty: TensorElementType::Float16,
                    ..
                }
            )
        });

        // Check for a dynamic spatial input shape, i.e. `[N, 3, -1, -1]`.
        // ort 2.0 reports a dynamic/unknown dim as -1 or 0. Only the height and width
        // matter: a dynamic batch (`[-1, 3, 640, 640]`) still pins the spatial size, and
        // ONNX Runtime rejects any other height/width.
        let is_dynamic = input_info.is_some_and(|i| {
            matches!(i.dtype(), ValueType::Tensor { shape, .. }
                if shape.len() == 4 && (shape[2] <= 0 || shape[3] <= 0))
        });

        let output_names: Vec<String> = session
            .outputs()
            .iter()
            .map(|o| o.name().to_string())
            .collect();

        // The height and width the export pinned, whatever the batch dimension does.
        let fixed_imgsz = input_info.and_then(|i| match i.dtype() {
            ValueType::Tensor { shape, .. } if shape.len() == 4 && shape[2] > 0 && shape[3] > 0 =>
            {
                #[allow(clippy::cast_sign_loss)]
                Some((shape[2] as usize, shape[3] as usize))
            }
            _ => None,
        });

        let resolved_imgsz = fixed_imgsz
            .or_else(|| config.imgsz.map(|sz| stride_imgsz(sz, metadata.stride)))
            .unwrap_or_else(|| metadata.imgsz_or_default());
        if let Some(requested) = config.imgsz {
            warn_imgsz(requested, resolved_imgsz, metadata.stride);
        }

        let quantize = if provider_name == "TensorRTExecutionProvider" {
            Some(if config.quantize == Some(Quantization::Fp16) {
                Quantization::Fp16
            } else {
                Quantization::Fp32
            })
        } else if fp16_input {
            Some(Quantization::Fp16)
        } else if provider_name == "CPUExecutionProvider"
            && metadata.quantize == Some(Quantization::Fp16)
        {
            // ONNX Runtime widens FP16 weights to FP32 on the CPU EP, so an FP16
            // export runs at FP32 there whatever the model metadata claims.
            Some(Quantization::Fp32)
        } else {
            metadata.quantize
        };
        // `quantize` is a request, not a guarantee: the ONNX file carries its own precision
        // and each provider supports a different subset, so say so instead of running silently.
        let effective = quantize.unwrap_or(Quantization::Fp32);
        if let Some(requested) = config.quantize
            && requested != effective
        {
            crate::warn!(
                "'quantize={requested}' is unavailable for this model on {provider_name}; \
                 running at 'quantize={effective}'."
            );
        }
        let config = InferenceConfig {
            imgsz: Some(resolved_imgsz),
            quantize,
            ..config
        };

        // Ensure metadata reflects the resolved size
        let mut metadata = metadata;
        metadata.imgsz = Some(resolved_imgsz);

        // Finalize the GPU preprocessor using the model metadata.
        // The handle MUST be consumed (not dropped) once `with_compute_stream`
        // has been wired into the EPs above - dropping the last `Arc<CudaStream>`
        // would invalidate the raw pointer held by ORT. So if the stream was
        // opened we always finalize the preprocessor; `predict_image`'s runtime gate
        // keeps it unused for Classify / fp16-input models.
        #[cfg(feature = "cuda-preprocess")]
        let cuda_preprocessor = if let Some(handle) = cuda_pre_stream {
            match crate::cuda_inference::CudaPreprocessor::finalize(handle, metadata.scale_fill()) {
                Ok(p) => Some(p),
                Err(e) => {
                    return Err(InferenceError::ModelLoadError(format!(
                        "cuda-preprocess: finalize failed ({e:?}) but stream was already \
                         bound to EPs; cannot safely drop the stream. Disable the \
                         `cuda-preprocess` feature or set with_cuda_preprocess(false)."
                    )));
                }
            }
        } else {
            None
        };

        let mut model = Self {
            backend: Backend::Ort(session),
            metadata,
            input_name,
            output_names,
            config,
            warmed_up: false,
            #[cfg(feature = "track")]
            tracker: None,
            #[cfg(feature = "track")]
            track_conf: None,
            loose_iou: None,
            track_features: false,
            fp16_input,
            execution_provider: provider_name.to_string(),
            is_dynamic,
            #[cfg(feature = "cuda-preprocess")]
            cuda_preprocessor,
            #[cfg(feature = "cuda-preprocess")]
            graph_io: None,
            #[cfg(feature = "cuda-preprocess")]
            cuda_input: None,
        };
        // Warmup inference to trigger JIT compilation and memory allocation. A graph model
        // captures here, and reloads without the graph if that fails.
        #[cfg(feature = "cuda-preprocess")]
        {
            drop(gpu);
            if cuda_graph
                && let Err(e) = model.build_graph_io().and_then(|graph| {
                    model.graph_io = Some(std::sync::Mutex::new(graph));
                    model.warmup()
                })
            {
                crate::info!("Loading without a CUDA graph: {e}");
                drop(model);
                return Self::load_session(path, retry_config, false);
            }
        }
        model.warmup()?;

        Ok(model)
    }

    /// Load a native `OpenVINO` IR model from its `.xml` file or export folder, reading the
    /// metadata the exporter wrote to `metadata.yaml` beside it.
    #[cfg(feature = "openvino-native")]
    fn load_openvino(path: &Path, config: InferenceConfig) -> Result<Self> {
        let xml = crate::openvino::resolve_xml(path)?;
        let yaml = std::fs::read_to_string(xml.with_file_name("metadata.yaml")).map_err(|e| {
            InferenceError::ModelLoadError(format!(
                "OpenVINO models need metadata.yaml beside the .xml: {e}"
            ))
        })?;
        let mut metadata = ModelMetadata::from_yaml_str(&yaml)?;
        let (h, w) = config.imgsz.map_or_else(
            || metadata.imgsz_or_default(),
            |sz| stride_imgsz(sz, metadata.stride),
        );
        #[allow(clippy::cast_possible_wrap)]
        let static_input = [config.batch.unwrap_or(1) as i64, 3, h as i64, w as i64];
        let ov = crate::openvino::OvSession::load(
            &xml,
            config.device.as_ref(),
            static_input,
            metadata.task == Task::Depth,
            config.num_threads,
        )?;
        let dims = ov.input_dims();
        #[allow(clippy::cast_sign_loss, clippy::cast_possible_truncation)]
        let imgsz = (dims[2] as usize, dims[3] as usize);
        if let Some(requested) = config.imgsz {
            warn_imgsz(requested, imgsz, metadata.stride);
        }
        metadata.imgsz = Some(imgsz);
        // The export fixed the precision, so a requested one that differs cannot apply.
        let quantize = metadata.quantize;
        if let Some(requested) = config.quantize
            && requested != quantize.unwrap_or(Quantization::Fp32)
        {
            warn!(
                "'quantize={requested}' is unavailable for an OpenVINO model; \
                 it runs at the precision it was exported with."
            );
        }
        let mut model = Self {
            backend: Backend::OpenVino(std::sync::Mutex::new(ov)),
            input_name: String::new(),
            output_names: Vec::new(),
            config: InferenceConfig {
                imgsz: Some(imgsz),
                quantize,
                ..config
            },
            metadata,
            warmed_up: false,
            #[cfg(feature = "track")]
            tracker: None,
            #[cfg(feature = "track")]
            track_conf: None,
            loose_iou: None,
            track_features: false,
            fp16_input: false,
            execution_provider: "OpenVINO".to_owned(),
            is_dynamic: false,
            #[cfg(feature = "cuda-preprocess")]
            cuda_preprocessor: None,
            #[cfg(feature = "cuda-preprocess")]
            graph_io: None,
            #[cfg(feature = "cuda-preprocess")]
            cuda_input: None,
        };
        model.warmup()?;
        Ok(model)
    }

    /// Build the CUDA execution provider.
    ///
    /// TF32 is enabled. TF32 is a reduced-precision format available on
    /// NVIDIA Tensor cores (Ampere and newer) that accelerates FP32
    /// `MatMul` and `Conv` ops by truncating the mantissa to 10 bits before
    /// multiplying, while keeping FP32 range for accumulation. It typically
    /// gives a significant speedup on FP32 models with accuracy loss well
    /// below detection-threshold sensitivity. On GPUs without TF32
    /// hardware (pre-Ampere), the flag is a silent no-op cuDNN falls
    /// back to standard FP32.
    ///
    /// `compute_stream` (when `Some`) binds the EP to an external cudarc stream
    /// for the `cuda-preprocess` fast path; see [`bind_compute_stream`].
    ///
    /// `mem_limit` (when `Some`) caps the EP's memory arena at that many bytes
    /// so the GPU can be shared with other processes. The arena keeps ONNX
    /// Runtime's default extend strategy, which reuses its chunks better than
    /// an exact-size one and so peaks lower under the same cap.
    #[cfg(feature = "cuda")]
    #[allow(unsafe_code)]
    fn build_cuda_ep(
        device_id: i32,
        cuda_graph: bool,
        compute_stream: Option<*mut ()>,
        mem_limit: Option<usize>,
    ) -> ort::ep::ExecutionProviderDispatch {
        let mut ep = ort::ep::CUDA::default()
            .with_device_id(device_id)
            .with_tf32(true)
            .with_cuda_graph(cuda_graph);

        if let Some(size) = mem_limit.filter(|&size| size > 0) {
            ep = ep.with_memory_limit(size);
        }

        bind_compute_stream!(ep, compute_stream)
    }

    /// `<model_dir>/.trt_cache/<model_stem>_{fp16,fp32}/` (`_fp16_o3/` for RT-DETR), where the
    /// `TensorRT` engine and timing caches live.
    #[cfg(feature = "tensorrt")]
    fn trt_cache_dir(
        model_path: &Path,
        quantize: Option<Quantization>,
        rtdetr: bool,
    ) -> std::path::PathBuf {
        let stem = model_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("model");
        let parent = model_path.parent().unwrap_or_else(|| Path::new("."));
        let suffix = if quantize == Some(Quantization::Fp16) {
            "fp16"
        } else {
            "fp32"
        };
        let level = if rtdetr { "_o3" } else { "" };
        parent
            .join(".trt_cache")
            .join(format!("{stem}_{suffix}{level}"))
    }

    /// Build the `TensorRT` execution provider with engine + timing caches enabled.
    ///
    /// FP16 is enabled for `quantize=16`. On Ada and
    /// newer GPUs this is ~2x faster than FP32 with negligible accuracy delta
    /// for YOLO detection. Engine and timing caches are written under
    /// `<model_dir>/.trt_cache/<model_stem>_{fp16,fp32}/` (`_fp16_o3/` for RT-DETR) so
    /// subsequent loads skip the multi-minute TRT engine compile.
    ///
    /// `compute_stream` (when `Some`) binds the EP to an external cudarc stream
    /// for the `cuda-preprocess` fast path; see [`bind_compute_stream`].
    #[cfg(feature = "tensorrt")]
    #[allow(unsafe_code)]
    fn build_tensorrt_ep(
        model_path: &Path,
        device_id: i32,
        quantize: Option<Quantization>,
        rtdetr: bool,
        cuda_graph: bool,
        compute_stream: Option<*mut ()>,
    ) -> ort::ep::ExecutionProviderDispatch {
        let fp16 = quantize == Some(Quantization::Fp16);
        let cache_dir = Self::trt_cache_dir(model_path, quantize, rtdetr);
        let mut ep = ort::ep::TensorRT::default()
            .with_device_id(device_id)
            .with_fp16(fp16)
            .with_cuda_graph(cuda_graph)
            .with_max_workspace_size(4 * 1024 * 1024 * 1024)
            .with_builder_optimization_level(if rtdetr { 3 } else { 5 });
        if crate::io::is_writable_dir(&cache_dir) {
            let cache_str = cache_dir.to_string_lossy().into_owned();
            ep = ep
                .with_engine_cache(true)
                .with_engine_cache_path(cache_str.clone())
                .with_timing_cache(true)
                .with_timing_cache_path(cache_str);
        }

        bind_compute_stream!(ep, compute_stream)
    }

    /// Read the running macOS `(major, minor)` version from `sw_vers`, or `None` if unavailable.
    #[cfg(feature = "coreml")]
    fn macos_version() -> Option<(u32, u32)> {
        let out = std::process::Command::new("sw_vers")
            .arg("-productVersion")
            .output()
            .ok()?;
        let s = std::str::from_utf8(&out.stdout).ok()?.trim();
        let mut p = s.split('.');
        Some((
            p.next()?.parse().ok()?,
            p.next().unwrap_or("0").parse().ok()?,
        ))
    }

    /// Build the `CoreML` execution provider, tuned for the model at `model_path`.
    #[cfg(feature = "coreml")]
    fn build_coreml_ep(model_path: &Path) -> ort::ep::ExecutionProviderDispatch {
        use ort::ep::coreml::{ModelFormat, SpecializationStrategy};

        // MLProgram with static input shapes and FastPrediction avoids the ORT CoreML EP
        // input-rename bug: the rename ("images" -> "graph_input_cast_0") only occurs when
        // CoreML inserts a dynamic FP32->FP16 cast, which static-shape specialization skips.
        let mut ep = ort::ep::CoreML::default()
            .with_model_format(ModelFormat::MLProgram)
            .with_specialization_strategy(SpecializationStrategy::FastPrediction)
            .with_static_input_shapes(true);

        if let Some(cache_base) = dirs::cache_dir() {
            let fnv1a = |bytes: &[u8]| {
                bytes.iter().fold(14_695_981_039_346_656_037u64, |h, &b| {
                    h.wrapping_mul(1_099_511_628_211) ^ u64::from(b)
                })
            };
            let canonical = model_path
                .canonicalize()
                .unwrap_or_else(|_| model_path.to_path_buf());
            let ort_build = fnv1a(ort::info().as_bytes());
            let stem = canonical
                .file_stem()
                .map_or_else(|| "model".to_owned(), |s| s.to_string_lossy().into_owned());
            let hash = fnv1a(canonical.as_os_str().as_encoded_bytes());
            let cache_dir = cache_base
                .join("ultralytics-inference")
                .join("coreml")
                .join(format!("{stem}_{hash:016x}_{ort_build:016x}_mlprogram"));
            if crate::io::is_writable_dir(&cache_dir) {
                ep = ep.with_model_cache_dir(cache_dir.to_string_lossy());
            }
        }
        ep.build()
    }

    /// Build the `OpenVINO` execution provider for `device_type` (`CPU`, `GPU` or `NPU`) with a
    /// compiled-model cache, mirroring the `TensorRT` engine cache.
    ///
    /// The cache (`.ov_cache/`) lets repeat NPU loads skip about a second of compilation. Every GPU
    /// gets none: a GPU model loaded from the cache drops end2end detections, and the GPU driver
    /// keeps its own kernel cache, so reloads are fast without it. Precision, streams, and thread
    /// count are intentionally left to `OpenVINO`'s defaults, which already pick the optimal
    /// low-latency configuration for a single-stream batch-1 workload (GPU runs FP16, one stream,
    /// auto thread scheduling). Forcing those knobs was measured to be a no-op at best and a
    /// regression on hybrid CPUs at worst.
    ///
    /// The cache is only passed once its directory is writable.
    #[cfg(feature = "openvino")]
    fn build_openvino_ep(
        model_path: &Path,
        device_type: &str,
    ) -> ort::ep::ExecutionProviderDispatch {
        let mut ep = ort::ep::OpenVINO::default().with_device_type(device_type);
        if let Some(cache_dir) = crate::io::ov_cache_dir(model_path, device_type) {
            ep = ep.with_cache_dir(cache_dir.to_string_lossy());
        }
        ep.build()
    }

    /// Distribute the elapsed wall time since `start` evenly across the images of `batch`
    /// and stamp it onto every result's `speed.postprocess`. Shared by both batch builders.
    fn apply_postprocess_time(mut batch: Vec<Vec<Results>>, start: Instant) -> Vec<Vec<Results>> {
        #[allow(clippy::cast_precision_loss)]
        let ms = start.elapsed().as_secs_f64() * 1000.0 / batch.len() as f64;
        for res in batch.iter_mut().flatten() {
            res.speed.postprocess = Some(ms);
        }
        batch
    }

    /// Concatenate per-image input tensor views along the batch axis into a 4D array.
    ///
    /// `label` names the precision in error messages (e.g. "FP32"). Shared tail for
    /// the FP32 and FP16 batch builders.
    fn concat_views<T: Copy + Send + Sync + Default>(
        arrays: &[ndarray::ArrayView4<'_, T>],
        label: &str,
    ) -> Result<ndarray::Array4<T>> {
        // The preprocessor hands back one contiguous `[1, 3, H, W]` block per image, all
        // the same shape, so the batch is just those blocks laid end to end. Copy them in
        // parallel: `ndarray::concatenate` clones element by element on one thread, which
        // costs more than the forward pass itself on a batched GPU run.
        if let Some((first, rest)) = arrays.split_first()
            && rest.iter().all(|a| a.shape() == first.shape())
            && let Some(slices) = arrays
                .iter()
                .map(|a| a.as_slice())
                .collect::<Option<Vec<_>>>()
        {
            let per_image = first.len();
            let (_, c, h, w) = first.dim();
            let mut buf = vec![T::default(); per_image * arrays.len()];
            buf.par_chunks_mut(per_image)
                .zip(slices)
                .for_each(|(dst, src)| dst.copy_from_slice(src));
            return ndarray::Array4::from_shape_vec((arrays.len(), c, h, w), buf).map_err(|e| {
                InferenceError::InferenceError(format!("Failed to build {label} batch: {e}"))
            });
        }

        Err(InferenceError::InferenceError(format!(
            "Failed to build {label} batch: the images have different tensor shapes"
        )))
    }

    /// Run one forward pass over the per-image input tensors `tensor` picks, joined along
    /// the batch axis. A batch of one is the common case (single image, video, webcam) and
    /// there is nothing to join: `concatenate` would allocate and copy the whole NCHW tensor
    /// to reproduce the one already preprocessed, so that one is fed instead.
    ///
    /// Associated fn (not method) so callers can split-borrow other fields of `YOLOModel`.
    fn run_batch<'s, T>(
        session: &'s mut Session,
        input_name: &str,
        preprocessed: &[crate::preprocessing::PreprocessResult],
        tensor: impl Fn(&crate::preprocessing::PreprocessResult) -> &ndarray::Array4<T>,
        label: &str,
    ) -> Result<(ort::session::SessionOutputs<'s>, f64)>
    where
        T: ort::value::PrimitiveTensorElementType
            + std::fmt::Debug
            + Copy
            + Send
            + Sync
            + Default
            + 'static,
    {
        if let [single] = preprocessed {
            return Self::run_input(session, input_name, tensor(single));
        }
        let views: Vec<_> = preprocessed.iter().map(|r| tensor(r).view()).collect();
        Self::run_input(session, input_name, &Self::concat_views(&views, label)?)
    }

    /// Build per-image results from a batched f32 model output, decoding each image's slice
    /// with the model's head. Shared by the CPU and `cuda-preprocess` paths; every image in
    /// the batch ran at the same `inference_shape`.
    #[allow(clippy::too_many_arguments)]
    fn postprocess_batch_results(
        outputs: &[(&[f32], Vec<usize>)],
        metadata: &ModelMetadata,
        config: &InferenceConfig,
        preprocessed: &[crate::preprocessing::PreprocessResult],
        image_arrays: Vec<Array3<u8>>,
        paths: &[String],
        speed: &Speed,
        inference_shape: (u32, u32),
        loose_iou: Option<f32>,
        features: Option<&(&[f32], Vec<usize>)>,
    ) -> Vec<Vec<Results>> {
        let start_postprocess = Instant::now();
        let decode_one = |(i, (orig_img, pre)): (
            usize,
            (Array3<u8>, &crate::preprocessing::PreprocessResult),
        )| {
            let post = |config: &InferenceConfig, orig_img| {
                let mut results = postprocess_with_head(
                    Self::slice_batch_output(outputs, i),
                    metadata.task,
                    pre,
                    config,
                    Arc::clone(&metadata.names),
                    orig_img,
                    paths.get(i).cloned().unwrap_or_default(),
                    speed.clone(),
                    inference_shape,
                    metadata.end2end,
                    metadata.kpt_shape,
                    metadata.is_detr(),
                );
                results.colors = Arc::clone(&metadata.colors);
                results
            };
            let loose =
                loose_iou.map(|iou| post(&config.clone().with_iou(iou), Array3::zeros((0, 0, 3))));
            let mut main = post(config, orig_img);
            if let Some(f) = features {
                let (data, shape) = &Self::slice_batch_output(std::slice::from_ref(f), i)[0];
                main.feats = crate::postprocessing::sample_features(data, shape, &main, pre);
            }
            std::iter::once(main).chain(loose).collect()
        };
        // Each image decodes independently, so a multi-image batch fans out across cores while
        // a single image runs inline without waking the thread pool.
        let batch_results = if image_arrays.len() == 1 {
            image_arrays
                .into_iter()
                .zip(preprocessed)
                .enumerate()
                .map(decode_one)
                .collect()
        } else {
            image_arrays
                .into_par_iter()
                .zip(preprocessed)
                .enumerate()
                .map(decode_one)
                .collect()
        };
        Self::apply_postprocess_time(batch_results, start_postprocess)
    }

    /// Build per-image semantic-mask results from a batched `uint8` model output (a model
    /// with ArgMax+Cast baked into the ONNX graph), slicing out each image's class map.
    fn semantic_mask_batch_results(
        outputs: &[(&[u8], Vec<usize>)],
        metadata: &ModelMetadata,
        image_arrays: Vec<Array3<u8>>,
        paths: &[String],
        speed: &Speed,
        inference_shape: (u32, u32),
        config: &InferenceConfig,
    ) -> Vec<Vec<Results>> {
        let start_postprocess = Instant::now();
        let batch_results = image_arrays
            .into_par_iter()
            .enumerate()
            .map(|(i, orig_img)| {
                let (data, shape) = &Self::slice_batch_output(outputs, i)[0];
                let mut results = crate::postprocessing::postprocess_semantic_mask(
                    data,
                    &shape[1..],
                    Arc::clone(&metadata.names),
                    orig_img,
                    paths.get(i).cloned().unwrap_or_default(),
                    speed.clone(),
                    inference_shape,
                );
                results.colors = Arc::clone(&metadata.colors);
                vec![crate::postprocessing::filter_semantic_classes(
                    results, config,
                )]
            })
            .collect();
        Self::apply_postprocess_time(batch_results, start_postprocess)
    }

    /// Build per-image results from one run's outputs, shared by the CPU and `cuda-preprocess`
    /// paths. When `semantic_u8`, the model has ArgMax+Cast(uint8) baked in and its only output
    /// is a class map; otherwise every output is an f32 (or f16) head.
    ///
    /// Outputs are borrowed straight from the ORT-owned buffers, which avoids a ~40 ms memcpy
    /// for large semantic segmentation outputs; only an f16 output is converted into an owned
    /// f32 copy.
    #[allow(clippy::too_many_arguments)]
    fn postprocess_outputs(
        outputs: &ort::session::SessionOutputs<'_>,
        output_names: &[String],
        semantic_u8: bool,
        metadata: &ModelMetadata,
        config: &InferenceConfig,
        preprocessed: &[crate::preprocessing::PreprocessResult],
        image_arrays: Vec<Array3<u8>>,
        paths: &[String],
        speed: &Speed,
        inference_shape: (u32, u32),
        loose_iou: Option<f32>,
        sample_features: bool,
    ) -> Result<Vec<Vec<Results>>> {
        let output = |name: &String| {
            outputs
                .get(name.as_str())
                .ok_or_else(|| InferenceError::InferenceError(format!("Output '{name}' not found")))
        };
        if semantic_u8 {
            let views = output_names
                .iter()
                .map(|name| {
                    let (shape, data) = output(name)?.try_extract_tensor::<u8>().map_err(|e| {
                        InferenceError::InferenceError(format!(
                            "Failed to extract uint8 output: {e}"
                        ))
                    })?;
                    Ok((data, shape_to_usize(shape)))
                })
                .collect::<Result<Vec<_>>>()?;
            return Ok(Self::semantic_mask_batch_results(
                &views,
                metadata,
                image_arrays,
                paths,
                speed,
                inference_shape,
                config,
            ));
        }
        let extract = |name: &String| {
            let output = output(name)?;
            if let Ok((shape, data)) = output.try_extract_tensor::<f32>() {
                return Ok((std::borrow::Cow::Borrowed(data), shape_to_usize(shape)));
            }
            let (shape, data) = output.try_extract_tensor::<f16>().map_err(|e| {
                InferenceError::InferenceError(format!("Failed to extract output: {e}"))
            })?;
            let converted = half::slice::HalfFloatSliceExt::to_f32_vec(data);
            Ok((std::borrow::Cow::Owned(converted), shape_to_usize(shape)))
        };
        // The `features` output is read only for a tracker that matches it.
        let (features, heads): (Vec<_>, Vec<_>) = output_names.iter().partition(|n| *n == FEATURES);
        let bufs = heads.into_iter().map(extract).collect::<Result<Vec<_>>>()?;
        let feature_buf = features
            .into_iter()
            .filter(|_| sample_features)
            .map(extract)
            .next()
            .transpose()?;
        let views: Vec<(&[f32], Vec<usize>)> =
            bufs.iter().map(|(b, s)| (b.as_ref(), s.clone())).collect();
        let feature_view = feature_buf.as_ref().map(|(b, s)| (b.as_ref(), s.clone()));
        Ok(Self::postprocess_batch_results(
            &views,
            metadata,
            config,
            preprocessed,
            image_arrays,
            paths,
            speed,
            inference_shape,
            loose_iou,
            feature_view.as_ref(),
        ))
    }

    /// Slice image `i` out of each batched output, keeping the full rank with a batch of one
    /// (which is what `postprocess` expects).
    ///
    /// The per-image stride comes from the output's own leading dimension, not the caller's
    /// image count, so a model with a pinned batch slices correctly.
    fn slice_batch_output<'a, T>(
        outputs: &[(&'a [T], Vec<usize>)],
        i: usize,
    ) -> Vec<(&'a [T], Vec<usize>)> {
        outputs
            .iter()
            .map(|(data, shape)| {
                let batch = if shape[0] > 0 { shape[0] } else { 1 };
                let per_image = data.len() / batch;
                let mut img_shape = shape.clone();
                img_shape[0] = 1;
                (&data[i * per_image..(i + 1) * per_image], img_shape)
            })
            .collect()
    }

    /// Returns true when the ONNX has `ArgMax` + `Cast(uint8)` baked in, so the only output is
    /// a `[B, H, W] uint8` class map. Lets us skip f32 logits extraction + CPU argmax for semantic segmentation.
    fn has_semantic_mask_output(&self) -> bool {
        #[cfg(feature = "openvino-native")]
        if let Backend::OpenVino(ov) = &self.backend {
            return ov
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .mask_output();
        }
        let outs = self.backend.ort().outputs();
        outs.len() == 1
            && matches!(
                outs[0].dtype(),
                ValueType::Tensor { ty: ort::value::TensorElementType::Uint8, shape, .. }
                    if shape.len() == 3
            )
    }

    /// Batch size the export pinned on the model input, or `None` when it is dynamic.
    /// Authoritative over a configured batch, the way the pinned height/width is.
    fn fixed_batch(session: &Session) -> Option<usize> {
        match session.inputs().first()?.dtype() {
            ValueType::Tensor { shape, .. } => Self::pinned_batch(shape),
            _ => None,
        }
    }

    /// The batch axis of an `[N, C, H, W]` input shape when it is not dynamic.
    #[allow(clippy::cast_sign_loss)]
    fn pinned_batch(shape: &[i64]) -> Option<usize> {
        (shape.len() == 4 && shape[0] > 0).then(|| shape[0] as usize)
    }

    /// [`Self::fixed_batch`] of whichever engine runs this model.
    fn model_fixed_batch(&self) -> Option<usize> {
        match &self.backend {
            Backend::Ort(session) => Self::fixed_batch(session),
            #[cfg(feature = "openvino-native")]
            Backend::OpenVino(ov) => Self::pinned_batch(
                ov.lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .input_dims(),
            ),
        }
    }

    /// Forward passes a native `OpenVINO` model runs at load.
    #[cfg(feature = "openvino-native")]
    const OPENVINO_WARMUP_RUNS: usize = 5;

    /// Maximum allowed image dimension to prevent OOM during warmup.
    const MAX_IMGSZ: usize = 8192;

    /// Warm up the model by running inference with a dummy input.
    ///
    /// This pre-allocates memory and optimizes the execution graph for faster
    /// subsequent inferences. Warmup is automatically called on first predict.
    pub fn warmup(&mut self) -> Result<()> {
        if self.warmed_up {
            return Ok(());
        }

        let target_size = self.imgsz();

        // Sanity check to prevent huge allocations from invalid imgsz
        if target_size.0 > Self::MAX_IMGSZ || target_size.1 > Self::MAX_IMGSZ {
            return Err(InferenceError::ConfigError(format!(
                "Image size {}x{} exceeds maximum allowed {}x{}",
                target_size.0,
                target_size.1,
                Self::MAX_IMGSZ,
                Self::MAX_IMGSZ
            )));
        }

        #[cfg(feature = "cuda-preprocess")]
        if let Some(graph) = graph_mut(&mut self.graph_io) {
            Self::capture_graph(self.backend.ort_mut(), graph)?;
            self.warmed_up = true;
            return Ok(());
        }

        // Match whatever the export pinned on the batch axis, exactly as the height and
        // width are matched above: a `[8, 3, 640, 640]` model rejects a batch-1 warmup and
        // would fail the whole `load`. A dynamic batch takes the configured size.
        let batch = self
            .model_fixed_batch()
            .unwrap_or_else(|| self.config.batch.unwrap_or(1));

        let warmup_result = match &mut self.backend {
            Backend::Ort(session) => Self::run_warmup(
                session,
                &self.input_name,
                self.fp16_input,
                target_size,
                batch,
            ),
            #[cfg(feature = "openvino-native")]
            // The first runs after compile are slow while oneDNN builds its primitives, so a
            // few of them keep that cost out of the first real image.
            Backend::OpenVino(ov) => {
                let ov = ov
                    .get_mut()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                let dummy = ndarray::Array4::zeros((batch, 3, target_size.0, target_size.1));
                (0..Self::OPENVINO_WARMUP_RUNS).try_for_each(|_| ov.run([&dummy]).map(drop))
            }
        };

        if let Err(e) = warmup_result {
            let msg = e.to_string();
            if !is_benign_coreml_warmup_error(&self.execution_provider, &msg) {
                return Err(e);
            }
        }

        self.warmed_up = true;
        Ok(())
    }

    /// Extract metadata from the ONNX model session.
    pub(crate) fn extract_metadata(session: &Session) -> Result<ModelMetadata> {
        // Get metadata from the model
        let model_metadata = session.metadata().map_err(|e| {
            InferenceError::ModelLoadError(format!("Failed to get model metadata: {e}"))
        })?;

        // Ultralytics stores metadata under individual keys
        // Try to get each key separately and build a YAML string
        // List of all Ultralytics metadata keys
        let keys = [
            "description",
            "author",
            "date",
            "version",
            "license",
            "docs",
            "stride",
            "task",
            "head",
            "batch",
            "imgsz",
            "names",
            "colors",
            "quantize",
            "half",
            "channels",
            "args",
            "end2end",
            "scale_fill",
            "kpt_shape",
        ];

        let metadata_yaml: Vec<_> = keys
            .iter()
            .filter_map(|key| {
                model_metadata
                    .custom(key)
                    .filter(|value| !value.is_empty())
                    .map(|value| format!("{key}: {value}"))
            })
            .collect();
        if !metadata_yaml.is_empty() {
            return ModelMetadata::from_yaml_str(&metadata_yaml.join("\n"));
        }

        // Also try getting metadata from a single combined key
        for key in &["", "metadata", "model_metadata"] {
            if let Some(value) = model_metadata.custom(key)
                && !value.is_empty()
            {
                return ModelMetadata::from_yaml_str(&value);
            }
        }
        Ok(ModelMetadata::default())
    }

    /// Returns the execution provider used for inference.
    #[must_use]
    pub fn execution_provider(&self) -> &str {
        &self.execution_provider
    }

    /// Load a helper ONNX model, such as an OCR recognizer, on this model's device. Its input
    /// shape changes from call to call, so CUDA and `TensorRT` run it on CUDA, `OpenVINO`
    /// (also a native IR model with the `openvino` feature) on its CPU or GPU (the NPU needs
    /// static shapes), and everything else on the CPU.
    ///
    /// # Errors
    ///
    /// Returns an error if the file is missing and not downloadable, or fails to load.
    pub(crate) fn companion_session(&self, path: &Path) -> Result<Session> {
        let path = if path.exists() {
            path.to_path_buf()
        } else {
            try_download_model(path)?
        };
        let load_error = |e: &dyn std::fmt::Display| {
            InferenceError::ModelLoadError(format!("Failed to load {}: {e}", path.display()))
        };
        let mut builder = Session::builder(&ort_environment()?).map_err(|e| load_error(&e))?;
        let ep: Option<ort::ep::ExecutionProviderDispatch> = match self.execution_provider.as_str()
        {
            #[cfg(feature = "cuda")]
            "CUDAExecutionProvider" | "TensorRTExecutionProvider" => {
                let id = match self.config.device {
                    Some(crate::Device::Cuda(i) | crate::Device::TensorRt(i)) => i as i32,
                    _ => 0,
                };
                Some(Self::build_cuda_ep(
                    id,
                    false,
                    None,
                    self.config.cuda_memory_limit,
                ))
            }
            #[cfg(feature = "openvino")]
            "OpenVINOExecutionProvider" | "OpenVINO" => {
                let device = match &self.config.device {
                    Some(d @ crate::Device::Xpu(_)) => d.openvino_name().unwrap_or_default(),
                    _ => "CPU".to_owned(),
                };
                Some(Self::build_openvino_ep(&path, &device))
            }
            _ => None,
        };
        if let Some(ep) = ep {
            ep.register(&mut builder).map_err(|e| load_error(&e))?;
        }
        builder
            .with_intra_threads(intra_threads(&self.config))
            .map_err(|e| load_error(&e))?
            .commit_from_file(&path)
            .map_err(|e| load_error(&e))
    }

    /// Run inference on an image file.
    ///
    /// # Arguments
    ///
    /// * `path` - Path to the image file.
    ///
    /// # Returns
    ///
    /// Vector of Results (one per image in batch).
    ///
    /// # Errors
    ///
    /// Returns an error if the image can't be loaded or inference fails.
    pub fn predict<P: AsRef<Path>>(&mut self, path: P) -> Result<Vec<Results>> {
        let path = path.as_ref();

        // Warmup first to fail fast before loading/decoding the image
        self.warmup()?;

        // Decode the image from its contents
        let img = crate::source::open_image(path).map_err(|e| {
            InferenceError::ImageError(format!("Failed to load image {}: {e}", path.display()))
        })?;

        self.predict_image(&img, path.to_string_lossy().to_string())
    }

    /// Run inference on an image file and track its objects across calls, like Ultralytics
    /// `model.track(source, tracker=..., persist=True)`.
    ///
    /// `tracker` is a tracker name (`ultralytics-tracker`, `botsort.yaml`, ...) or a YAML file with the keys
    /// of the Ultralytics tracker configs. Tracks carry over between calls until `tracker`
    /// changes or [`Self::reset_tracker`] is called, as before a new video. A model from
    /// [`Self::load`] tracks at [`InferenceConfig::DEFAULT_TRACK_CONF`] like Ultralytics, since
    /// trackers need the low-score detections, and one from [`Self::load_with_config`] at its
    /// configured confidence.
    ///
    /// # Errors
    ///
    /// Returns an error if the image can't be loaded, inference fails, or the tracker or its
    /// `ReID` model can't be loaded.
    #[cfg(feature = "track")]
    pub fn track<P: AsRef<Path>>(&mut self, path: P, tracker: &str) -> Result<Vec<Results>> {
        self.tracked(tracker, |model| model.predict(path))
    }

    /// [`Self::track`] on a `DynamicImage`, such as a video frame.
    ///
    /// # Errors
    ///
    /// Returns an error if inference fails, or the tracker or its `ReID` model can't be loaded.
    #[cfg(feature = "track")]
    pub fn track_image(
        &mut self,
        image: &DynamicImage,
        path: String,
        tracker: &str,
    ) -> Result<Vec<Results>> {
        self.tracked(tracker, |model| model.predict_image(image, path))
    }

    /// Forget the tracks of [`Self::track`], to start a new video.
    #[cfg(feature = "track")]
    pub fn reset_tracker(&mut self) {
        self.tracker = None;
    }

    /// Run `predict` with the confidence trackers need and track its results with `tracker`.
    #[cfg(feature = "track")]
    fn tracked(
        &mut self,
        tracker: &str,
        predict: impl FnOnce(&mut Self) -> Result<Vec<Results>>,
    ) -> Result<Vec<Results>> {
        use crate::tracker::{Tracker, TrackerConfig};
        if self
            .tracker
            .as_ref()
            .is_none_or(|(name, _)| name != tracker)
        {
            let new = Tracker::new(TrackerConfig::load(tracker)?, self)?;
            self.tracker = Some((tracker.to_owned(), new));
        }
        let conf = self.config.confidence_threshold;
        if let Some(track_conf) = self.track_conf {
            self.config.confidence_threshold = track_conf;
        }
        // Ultralytics Tracker also takes the faint detections it recovers tracks from, on detection.
        if let Some(conf) = (self.tracker.as_ref())
            .filter(|_| self.task() == Task::Detect)
            .map(|(_, t)| t.detector_conf(self.config.confidence_threshold))
        {
            self.config.confidence_threshold = conf;
        }
        self.loose_iou = (self.tracker.as_ref()).and_then(|(_, t)| t.loose_iou(&self.metadata));
        self.track_features = (self.tracker.as_ref()).is_some_and(|(_, t)| t.uses_features())
            && self.config.tile.is_none();
        let results = predict(self);
        (self.config.confidence_threshold, self.loose_iou) = (conf, None);
        self.track_features = false;
        let mut results = results?;
        let loose = results.drain(1..).next();
        if let (Some((_, t)), Some(result)) = (&mut self.tracker, results.first_mut()) {
            t.update(result, loose.as_ref())?;
        }
        Ok(results)
    }

    /// Detect at the confidence `tracker` asks for ([`crate::tracker::Tracker::detector_conf`]), for
    /// the CLI, which runs the tracker beside `predict`.
    #[cfg(feature = "track")]
    pub(crate) fn track_conf_for(&mut self, tracker: &crate::tracker::Tracker) {
        if self.task() == Task::Detect {
            self.config.confidence_threshold =
                tracker.detector_conf(self.config.confidence_threshold);
        }
    }

    /// Run inference on a `DynamicImage`.
    ///
    /// # Arguments
    ///
    /// * `image` - The image to run inference on.
    /// * `path` - Optional path/identifier for the image.
    ///
    /// # Returns
    ///
    /// Vector of Results.
    pub fn predict_image(&mut self, image: &DynamicImage, path: String) -> Result<Vec<Results>> {
        let results = if self.config.tile.is_some() {
            self.predict_tiled(image, path)?
        } else {
            self.predict_internal(&[image], &[path])?
                .pop()
                .unwrap_or_default()
        };
        Self::log_first_result(&results);
        Ok(results)
    }

    /// Whether rectangular inference applies: requested in the config and supported by
    /// the model. Fixed-shape models must letterbox to their own input size, and models that
    /// stretch their input fill a square one, so neither leaves a rectangle to trim.
    fn rect_enabled(&self) -> bool {
        self.config.rect
            && self.is_dynamic
            && !self.metadata.scale_fill()
            && self.metadata.task != Task::Classify
    }

    /// Log the standard `image 1/1 ...` verbose line for the first result (no-op when
    /// empty), shared by both the CPU and cuda-preprocess arms of [`Self::predict_image`].
    fn log_first_result(results: &[Results]) {
        if let Some(result) = results.first() {
            let shape = result.inference_shape();
            verbose!(
                "image 1/1 {}: {}x{} {}, {:.1}ms",
                result.path,
                shape.0,
                shape.1,
                result.detection_summary(),
                result.speed.inference.unwrap_or(0.0)
            );
        }
    }

    /// Memory descriptor on the preprocessor's GPU: device memory, or pinned host memory for
    /// outputs so they copy back as one DMA instead of a staged copy.
    #[cfg(feature = "cuda-preprocess")]
    fn cuda_memory(&self, pinned: bool) -> Result<ort::memory::MemoryInfo<'static>> {
        use ort::memory::{AllocationDevice, AllocatorType, MemoryInfo, MemoryType};

        let device_id = self
            .cuda_preprocessor
            .as_ref()
            .expect("cuda_memory invariant: cuda_preprocessor.is_some()")
            .device_id();
        let (device, mem_type) = if pinned {
            (AllocationDevice::CUDA_PINNED, MemoryType::CPUOutput)
        } else {
            (AllocationDevice::CUDA, MemoryType::Default)
        };
        #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
        MemoryInfo::new(device, device_id as i32, AllocatorType::Device, mem_type)
            .map_err(|e| InferenceError::InferenceError(format!("cuda meminfo: {e}")))
    }

    /// Allocate the input on the session's GPU and reuse it until its shape changes.
    #[cfg(feature = "cuda-preprocess")]
    fn prepare_cuda_input(&mut self, shape: &[i64]) -> Result<()> {
        use ort::memory::Allocator;
        use ort::value::Tensor;

        if self.cuda_input.as_ref().is_some_and(|input| {
            input
                .dtype()
                .tensor_shape()
                .is_some_and(|current| current.iter().copied().eq(shape.iter().copied()))
        }) {
            return Ok(());
        }
        let allocator = Allocator::new(self.backend.ort(), self.cuda_memory(false)?)
            .map_err(|e| InferenceError::InferenceError(format!("input allocator: {e}")))?;
        let shape = shape_to_usize(shape);
        let input = Tensor::<f32>::new(&allocator, shape)
            .map_err(|e| InferenceError::InferenceError(format!("device input: {e}")))?;
        self.cuda_input = Some(input);
        Ok(())
    }

    /// Bind the runtime-owned GPU input and every output to host memory.
    #[cfg(feature = "cuda-preprocess")]
    fn device_binding(&self) -> Result<ort::session::IoBinding> {
        let err =
            |what: &str, e: ort::Error| InferenceError::InferenceError(format!("{what}: {e}"));
        let input = self
            .cuda_input
            .as_ref()
            .expect("device_binding invariant: cuda_input.is_some()");
        let cpu_mem = self.cuda_memory(true)?;
        let mut binding = self
            .backend
            .ort()
            .create_binding()
            .map_err(|e| err("create_binding", e))?;
        binding
            .bind_input(&self.input_name, input)
            .map_err(|e| err("bind_input", e))?;
        for n in &self.output_names {
            binding
                .bind_output_to_device(n, &cpu_mem)
                .map_err(|e| err("bind_output", e))?;
        }
        Ok(binding)
    }

    /// Whether a task's preprocessing is a letterbox, so [`Self::predict_cuda_pre`]
    /// can run it. Classify uses center-crop (not letterbox), so it's excluded. Semantic
    /// is included: `predict_cuda_pre` handles both its f32-logits and baked-in
    /// `ArgMax` (u8) output forms. Depth is included too: it is a plain stretch + f32
    /// input with a single f32 output, post-processed through the shared pipeline like
    /// every other task.
    #[cfg(feature = "cuda-preprocess")]
    const fn cuda_pre_task(task: Task) -> bool {
        matches!(
            task,
            Task::Detect | Task::Segment | Task::Semantic | Task::Depth | Task::Pose | Task::Obb
        )
    }

    /// Whether the model can replay one CUDA graph: a GPU-path task with static f32 I/O
    /// (batch 1 for semantic models, which only take the GPU path one image at a time).
    #[cfg(feature = "cuda-preprocess")]
    fn graph_capturable(session: &Session, task: Task) -> bool {
        use ort::value::{TensorElementType, ValueType};

        let static_f32 = |dtype: &ValueType| {
            matches!(dtype, ValueType::Tensor { ty: TensorElementType::Float32, shape, .. }
                if shape.iter().all(|&d| d > 0))
        };
        Self::cuda_pre_task(task)
            && session.inputs().iter().all(|i| {
                static_f32(i.dtype())
                    && (task != Task::Semantic
                        || i.dtype().tensor_shape().is_some_and(|s| s[0] == 1))
            })
            && session.outputs().iter().all(|o| static_f32(o.dtype()))
    }

    /// Capture the CUDA graph on this thread: the first run is a regular one and the second
    /// captures the graph later calls replay.
    #[cfg(feature = "cuda-preprocess")]
    fn capture_graph(session: &mut Session, graph: &mut GraphIo) -> Result<()> {
        let _capture = GPU_WORK
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for _ in 0..2 {
            session
                .run_binding(&graph.binding)
                .map_err(|e| InferenceError::InferenceError(format!("graph capture: {e}")))?;
        }
        graph.thread = std::thread::current().id();
        Ok(())
    }

    /// Bind the fixed device I/O every graph replay uses; see [`GraphIo`].
    #[cfg(feature = "cuda-preprocess")]
    #[allow(unsafe_code)]
    fn build_graph_io(&mut self) -> Result<GraphIo> {
        use ort::memory::Allocator;
        use ort::value::Tensor;

        let _gpu = gpu_work();
        let err =
            |what: &str, e: ort::Error| InferenceError::ModelLoadError(format!("{what}: {e}"));
        let shape = |dtype: &ort::value::ValueType| {
            dtype.tensor_shape().map(|s| s.to_vec()).unwrap_or_default()
        };
        // Bind fixed device tensors for both input and outputs so a graph replay keeps stable
        // addresses independent of `self.cuda_input` and skips host output copies.
        let mut binding = self
            .backend
            .ort()
            .create_binding()
            .map_err(|e| err("create_binding", e))?;
        let allocator = Allocator::new(self.backend.ort(), self.cuda_memory(false)?)
            .map_err(|e| err("allocator", e))?;
        let input_shape = shape_to_usize(&shape(self.backend.ort().inputs()[0].dtype()));
        let mut input = Tensor::<f32>::new(&allocator, input_shape.clone())
            .map_err(|e| err("graph input", e))?;
        // Graph warmup bypasses preprocessing, so initialize its dummy input here.
        unsafe {
            self.cuda_preprocessor
                .as_ref()
                .expect("graph has a CUDA preprocessor")
                .zero_input(input.data_ptr_mut() as u64, input_shape.iter().product())?;
        }
        binding
            .bind_input(&self.input_name, &input)
            .map_err(|e| err("bind_input", e))?;
        let mut outputs = Vec::with_capacity(self.output_names.len());
        for (name, output) in self.output_names.iter().zip(self.backend.ort().outputs()) {
            let dims = shape_to_usize(&shape(output.dtype()));
            let tensor =
                Tensor::<f32>::new(&allocator, dims.clone()).map_err(|e| err("graph output", e))?;
            let ptr = tensor.data_ptr() as u64;
            binding
                .bind_output(name, tensor)
                .map_err(|e| err("bind_output", e))?;
            outputs.push((ptr, vec![0.0; dims.iter().product()], dims));
        }
        Ok(GraphIo {
            binding,
            input,
            outputs,
            thread: std::thread::current().id(),
            _allocator: allocator,
        })
    }

    /// Run a CUDA/TensorRT graph or `IoBinding` forward pass on the calling thread, reading
    /// back graph outputs and synchronizing the stream on error so direct-host kernels cannot
    /// outlive borrowed frame buffers.
    #[cfg(feature = "cuda-preprocess")]
    fn run_cuda_binding<'a>(
        backend: &'a mut Backend,
        graph_io: &mut Option<std::sync::Mutex<GraphIo>>,
        binding: Option<&'a ort::session::IoBinding>,
        pre: &crate::cuda_inference::CudaPreprocessor,
        n_images_f: f64,
    ) -> Result<(Option<ort::session::SessionOutputs<'a>>, f64)> {
        let start_inference = Instant::now();
        let res = if let Some(graph) = graph_mut(graph_io) {
            backend
                .ort_mut()
                .run_binding(&graph.binding)
                .map_err(|e| InferenceError::InferenceError(format!("run_binding: {e}")))
                .and_then(|_| {
                    pre.read_back(
                        graph
                            .outputs
                            .iter_mut()
                            .map(|(ptr, host, _)| (*ptr, host.as_mut_slice())),
                    )?;
                    Ok(None)
                })
        } else {
            let binding = binding.expect("non-graph run created an IoBinding above");
            backend
                .ort_mut()
                .run_binding(binding)
                .map_err(|e| InferenceError::InferenceError(format!("run_binding: {e}")))
                .and_then(|outputs| {
                    binding.synchronize_outputs().map_err(|e| {
                        InferenceError::InferenceError(format!("sync_outputs: {e}"))
                    })?;
                    Ok(Some(outputs))
                })
        };
        if res.is_err() {
            let _ = pre.synchronize();
        }
        let inference_time = start_inference.elapsed().as_secs_f64() * 1000.0 / n_images_f;
        res.map(|outputs| (outputs, inference_time))
    }

    /// CUDA-preprocess fast path of [`Self::predict_internal`]. The fused letterbox+normalize
    /// kernel writes every image straight into its slot of the device-side `[N, 3, H, W]`
    /// input, so a batch costs no host tensor allocation and no concatenation. The run binds
    /// that buffer with [`Self::device_binding`], or replays the CUDA graph of a batch-1
    /// static model, then post-processes with the shared pipeline.
    #[cfg(feature = "cuda-preprocess")]
    #[allow(unsafe_code)]
    #[allow(clippy::cast_precision_loss)]
    fn predict_cuda_pre(
        &mut self,
        images: &[&DynamicImage],
        paths: &[String],
    ) -> Result<Vec<Vec<Results>>> {
        // A thread other than the capturing one has no graph yet, so it captures its own.
        if let Some(graph) = graph_mut(&mut self.graph_io)
            && graph.thread != std::thread::current().id()
        {
            Self::capture_graph(self.backend.ort_mut(), graph)?;
        }
        let _gpu = gpu_work();
        // Computed before `run_binding` borrows the session: true when the ONNX bakes in
        // ArgMax+Cast(u8) so the single output is a uint8 class map.
        let semantic_u8 = self.has_semantic_mask_output();
        let n_images_f = images.len() as f64;
        let start_preprocess = Instant::now();

        let target = self.batch_target(images);
        let input_ptr = if let Some(graph) = graph_mut(&mut self.graph_io) {
            graph.input.data_ptr_mut() as u64
        } else {
            self.prepare_cuda_input(&[images.len() as i64, 3, target.0 as i64, target.1 as i64])?;
            self.cuda_input
                .as_mut()
                .expect("predict_cuda_pre invariant: cuda_input.is_some()")
                .data_ptr_mut() as u64
        };

        let pre = self
            .cuda_preprocessor
            .as_mut()
            .expect("predict_cuda_pre invariant: cuda_preprocessor.is_some()");
        // RGB8 and RGBA8 frames feed the GPU kernel directly (3 or 4 channels) without a host
        // copy before launch; only unusual pixel formats convert up front.
        let convert_unusual = |image: &DynamicImage| {
            (image.as_rgb8().is_none() && image.as_rgba8().is_none()).then(|| image.to_rgb8())
        };
        let converted: Vec<Option<image::RgbImage>> = if images.len() == 1 {
            vec![convert_unusual(images[0])]
        } else {
            images.par_iter().map(|i| convert_unusual(i)).collect()
        };
        let geoms = {
            let views: Vec<(&[u8], (u32, u32), u32)> = images
                .iter()
                .zip(&converted)
                .map(|(image, conv)| {
                    conv.as_ref().or_else(|| image.as_rgb8()).map_or_else(
                        || {
                            let rgba = image
                                .as_rgba8()
                                .expect("non-RGB8/RGBA8 images were converted above");
                            let (w, h) = rgba.dimensions();
                            (rgba.as_raw().as_slice(), (h, w), 4)
                        },
                        |rgb| {
                            let (w, h) = rgb.dimensions();
                            (rgb.as_raw().as_slice(), (h, w), 3)
                        },
                    )
                })
                .collect();
            // `cuda_input`, `images`, and `converted` stay alive until inference completes.
            match unsafe { pre.preprocess_batch(&views, target, input_ptr) } {
                Ok(geoms) => geoms,
                Err(e) => {
                    let _ = pre.synchronize();
                    return Err(e);
                }
            }
        };
        let preprocess_time = start_preprocess.elapsed().as_secs_f64() * 1000.0 / n_images_f;

        let (dst_h, dst_w) = target;
        let binding = if self.graph_io.is_none() {
            match self.device_binding() {
                Ok(b) => Some(b),
                Err(e) => {
                    if let Some(pre) = self.cuda_preprocessor.as_ref() {
                        let _ = pre.synchronize();
                    }
                    return Err(e);
                }
            }
        } else {
            None
        };

        // Copy RGB8/RGBA8 frames for `Results.orig_img`. Large frames (>= 4 MB, e.g. 1080p/4K)
        // and multi-image batches overlap with GPU inference via `rayon::in_place_scope` (keeping
        // GPU work on the calling thread for CUDA graph affinity); smaller single frames copy
        // inline while the async upload/kernel is already in flight, avoiding thread-pool wakeup.
        let copy_bytes: usize = images
            .iter()
            .zip(&converted)
            .filter(|(_, c)| c.is_none())
            .map(|(img, _)| {
                let (w, h) = img.dimensions();
                (w as usize) * (h as usize) * 3
            })
            .sum();
        let copy_frames = || {
            let copy_one = |(image, conv): (&&DynamicImage, &Option<image::RgbImage>)| {
                conv.is_none().then(|| image.to_rgb8())
            };
            if images.len() == 1 {
                vec![copy_one((&images[0], &converted[0]))]
            } else {
                images.par_iter().zip(&converted).map(copy_one).collect()
            }
        };
        let overlap_copy = images.len() > 1 || copy_bytes >= 4 * 1024 * 1024;
        let mut copied_rgb = if overlap_copy {
            Vec::new()
        } else {
            copy_frames()
        };

        let pre = self
            .cuda_preprocessor
            .as_ref()
            .expect("predict_cuda_pre invariant: cuda_preprocessor.is_some()");
        let (outputs, inference_time) = if overlap_copy {
            let mut out = Ok((None, 0.0));
            rayon::in_place_scope(|s| {
                s.spawn(|_| copied_rgb = copy_frames());
                out = Self::run_cuda_binding(
                    &mut self.backend,
                    &mut self.graph_io,
                    binding.as_ref(),
                    pre,
                    n_images_f,
                );
            });
            out?
        } else {
            Self::run_cuda_binding(
                &mut self.backend,
                &mut self.graph_io,
                binding.as_ref(),
                pre,
                n_images_f,
            )?
        };

        // Postprocess reads only orig_shape, scale, padding and stretched: the input tensor
        // never left the device, so it stays empty.
        let mut preprocessed = Vec::with_capacity(images.len());
        let mut image_arrays = Vec::with_capacity(images.len());
        for ((conv, copied), (geom, scale)) in converted.into_iter().zip(copied_rgb).zip(&geoms) {
            let rgb = conv
                .or(copied)
                .expect("every image was either converted up front or copied in parallel");
            let (w, h) = rgb.dimensions();
            preprocessed.push(crate::preprocessing::PreprocessResult {
                tensor: ndarray::Array4::<f32>::zeros((0, 0, 0, 0)),
                tensor_f16: None,
                orig_shape: (h, w),
                scale: *scale,
                padding: (geom.pad_top as f32, geom.pad_left as f32),
                stretched: self.metadata.scale_fill(),
            });
            image_arrays.push(
                Array3::from_shape_vec((h as usize, w as usize, 3), rgb.into_raw())
                    .map_err(|e| InferenceError::InferenceError(format!("Array3 from rgb: {e}")))?,
            );
        }

        let speed = Speed::new(preprocess_time, inference_time, 0.0);
        let inference_shape = (dst_h as u32, dst_w as u32);
        let Some(outputs) = &outputs else {
            // The graph run left every output in `graph_io`'s host copies.
            let (features, views): (Vec<_>, Vec<_>) = graph_mut(&mut self.graph_io)
                .into_iter()
                .flat_map(|g| &g.outputs)
                .zip(&self.output_names)
                .map(|((_, d, s), name)| (name == FEATURES, (d.as_slice(), s.clone())))
                .partition(|(is_features, _)| *is_features);
            let views: Vec<_> = views.into_iter().map(|(_, v)| v).collect();
            let feature_view =
                (features.into_iter().next().filter(|_| self.track_features)).map(|(_, v)| v);
            return Ok(Self::postprocess_batch_results(
                &views,
                &self.metadata,
                &self.config,
                &preprocessed,
                image_arrays,
                paths,
                &speed,
                inference_shape,
                self.loose_iou,
                feature_view.as_ref(),
            ));
        };
        Self::postprocess_outputs(
            outputs,
            &self.output_names,
            semantic_u8,
            &self.metadata,
            &self.config,
            &preprocessed,
            image_arrays,
            paths,
            &speed,
            inference_shape,
            self.loose_iou,
            self.track_features,
        )
    }

    /// Run inference on the default Ultralytics sample images.
    ///
    /// Downloads default `bus.jpg` and `zidane.jpg` if not present, then runs inference on both.
    ///
    /// # Errors
    ///
    /// Returns an error if the download or inference fails.
    pub fn predict_default(&mut self) -> Result<Vec<Results>> {
        let mut all_results = Vec::new();
        for url in default_images(self.task()) {
            let path = download_image(url)?;
            let results = self.predict(&path)?;
            if let Some(result) = results.into_iter().next() {
                all_results.push(result);
            }
        }
        Ok(all_results)
    }

    /// One letterbox target for a whole batch, shared by the CPU and CUDA paths so both feed
    /// the model identical pixels: `rect` applies only when every image shares a shape, since
    /// a mixed batch cannot share one padded target.
    fn batch_target(&self, images: &[&DynamicImage]) -> (usize, usize) {
        let imgsz = self.imgsz();
        let (w, h) = images[0].dimensions();
        if !self.rect_enabled() {
            imgsz
        } else if images.iter().all(|i| i.dimensions() == (w, h)) {
            calculate_rect_size(w, h, imgsz, self.metadata.stride)
        } else {
            warn!(
                "Batch contains images of different sizes. Rectangular inference disabled for this batch (falling back to square padding)."
            );
            imgsz
        }
    }

    /// Run inference on a batch of `DynamicImage`s.
    ///
    /// # Arguments
    ///
    /// * `images` - A slice of images to run inference on.
    /// * `paths` - A slice of optional paths/identifiers for the images.
    ///
    /// # Returns
    ///
    /// Vector of Vectors of Results (one vector of results per image).
    ///
    /// # Errors
    ///
    /// Returns an error if inference fails.
    pub fn predict_batch(
        &mut self,
        images: &[DynamicImage],
        paths: &[String],
    ) -> Result<Vec<Vec<Results>>> {
        if self.config.tile.is_some() {
            return images
                .iter()
                .enumerate()
                .map(|(i, image)| {
                    self.predict_tiled(image, paths.get(i).cloned().unwrap_or_default())
                })
                .collect();
        }
        // Create vector of references
        let image_refs: Vec<&DynamicImage> = images.iter().collect();
        self.predict_internal(&image_refs, paths)
    }

    /// Internal method to run inference on a batch of image references.
    fn predict_internal(
        &mut self,
        images: &[&DynamicImage],
        paths: &[String],
    ) -> Result<Vec<Vec<Results>>> {
        if images.is_empty() {
            return Ok(Vec::new());
        }

        // A model pinned to one batch size runs exactly that many images at a time: a larger
        // request goes in chunks, and a short chunk is padded with its last image.
        if let Some(fixed) = self.model_fixed_batch()
            && images.len() != fixed
        {
            let mut results = Vec::with_capacity(images.len());
            for start in (0..images.len()).step_by(fixed) {
                let end = (start + fixed).min(images.len());
                let mut chunk = images[start..end].to_vec();
                chunk.resize(fixed, images[end - 1]);
                let chunk_paths = &paths[start.min(paths.len())..end.min(paths.len())];
                let mut chunk_results = self.predict_internal(&chunk, chunk_paths)?;
                chunk_results.truncate(end - start);
                results.extend(chunk_results);
            }
            return Ok(results);
        }

        // Fast path: GPU preprocess + zero-copy device input, one device slot per image, for
        // the tasks in `cuda_pre_task` with f32 input (the kernel writes f32, not f16). The
        // CLI takes it too, because `BatchProcessor` always calls `predict_batch`, and so
        // does every image of a CUDA graph model, which is pinned to batch 1 and chunked
        // above. Semantic models take it one image at a time.
        #[cfg(feature = "cuda-preprocess")]
        if self.cuda_preprocessor.is_some()
            && !self.fp16_input
            && Self::cuda_pre_task(self.metadata.task)
            && (images.len() == 1 || self.metadata.task != Task::Semantic)
        {
            return self.predict_cuda_pre(images, paths);
        }

        let start_preprocess = Instant::now();
        let target = self.batch_target(images);

        // Each image letterboxes independently, so a multi-image batch fans out across cores.
        // Non-RGB8 images convert once and reuse the RGB buffer for `Results.orig_img` instead
        // of converting a second time in `image_to_array`.
        let (task, scale_fill) = (self.metadata.task, self.metadata.scale_fill());
        let quantize = self.fp16_input.then_some(Quantization::Fp16);
        let prep_one = |image: &DynamicImage| {
            if image.as_rgb8().is_some() {
                (
                    preprocess_for_task(image, target, task, scale_fill, quantize),
                    None,
                )
            } else {
                let rgb = DynamicImage::ImageRgb8(image.to_rgb8());
                let pre = preprocess_for_task(&rgb, target, task, scale_fill, quantize);
                (pre, Some(rgb.into_rgb8()))
            }
        };
        let (preprocessed_results, owned_rgbs): (Vec<_>, Vec<_>) = if images.len() == 1 {
            let (pre, rgb) = prep_one(images[0]);
            (vec![pre], vec![rgb])
        } else {
            images.par_iter().map(|i| prep_one(i)).unzip()
        };
        #[allow(clippy::cast_precision_loss)]
        let preprocess_time =
            start_preprocess.elapsed().as_secs_f64() * 1000.0 / images.len() as f64;

        let to_array = |(image, rgb): (&&DynamicImage, Option<image::RgbImage>)| {
            rgb.map_or_else(
                || image_to_array(image),
                |rgb| {
                    let (w, h) = rgb.dimensions();
                    Array3::from_shape_vec((h as usize, w as usize, 3), rgb.into_raw())
                        .expect("rgb buffer matches dimensions")
                },
            )
        };
        let image_arrays: Vec<Array3<u8>> = if images.len() == 1 {
            vec![to_array((
                &images[0],
                owned_rgbs.into_iter().next().flatten(),
            ))]
        } else {
            images
                .par_iter()
                .zip(rayon::iter::IntoParallelIterator::into_par_iter(owned_rgbs))
                .map(to_array)
                .collect()
        };
        // Every image of a batch ran at the tensor shape the model was fed.
        let tensor_shape = preprocessed_results[0].tensor.shape();
        let inference_shape = (tensor_shape[2] as u32, tensor_shape[3] as u32);

        // Resolve the output dtype path before the session is mutably borrowed below.
        let semantic_mask_output = self.has_semantic_mask_output();

        // A native OpenVINO model takes f32 input and hands back owned tensors.
        #[cfg(feature = "openvino-native")]
        if let Backend::OpenVino(ov) = &mut self.backend {
            let ov = ov
                .get_mut()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let start = Instant::now();
            let tensors = ov.run(preprocessed_results.iter().map(|p| &p.tensor))?;
            #[allow(clippy::cast_precision_loss)]
            let speed = Speed::new(
                preprocess_time,
                start.elapsed().as_secs_f64() * 1000.0 / images.len() as f64,
                0.0,
            );
            if semantic_mask_output {
                let bufs = tensors
                    .iter()
                    .map(crate::openvino::view)
                    .collect::<Result<Vec<_>>>()?;
                return Ok(Self::semantic_mask_batch_results(
                    &bufs,
                    &self.metadata,
                    image_arrays,
                    paths,
                    &speed,
                    inference_shape,
                    &self.config,
                ));
            }
            let bufs = tensors
                .iter()
                .map(crate::openvino::view)
                .collect::<Result<Vec<_>>>()?;
            // IR outputs are unnamed: past the head outputs, the last one is `features`.
            let heads = if self.metadata.task == Task::Segment {
                2
            } else {
                1
            };
            let (bufs, features) = bufs.split_at(heads.min(bufs.len()));
            return Ok(Self::postprocess_batch_results(
                bufs,
                &self.metadata,
                &self.config,
                &preprocessed_results,
                image_arrays,
                paths,
                &speed,
                inference_shape,
                self.loose_iou,
                features.last().filter(|_| self.track_features),
            ));
        }

        // One forward pass, whatever the input precision: the batch tensor only lives
        // long enough to be uploaded, while the outputs outlive it.
        let session = self.backend.ort_mut();
        let (outputs, inference_ms_total) = if self.fp16_input {
            Self::run_batch(
                session,
                &self.input_name,
                &preprocessed_results,
                |r| r.tensor_f16.as_ref().expect("fp16 tensor"),
                "FP16",
            )?
        } else {
            Self::run_batch(
                session,
                &self.input_name,
                &preprocessed_results,
                |r| &r.tensor,
                "FP32",
            )?
        };
        #[allow(clippy::cast_precision_loss)]
        let speed = Speed::new(
            preprocess_time,
            inference_ms_total / images.len() as f64,
            0.0,
        );

        // A baked-in ArgMax+Cast(uint8) graph returns the class map directly.
        debug_assert!(!semantic_mask_output || self.metadata.task == Task::Semantic);
        Self::postprocess_outputs(
            &outputs,
            &self.output_names,
            semantic_mask_output,
            &self.metadata,
            &self.config,
            &preprocessed_results,
            image_arrays,
            paths,
            &speed,
            inference_shape,
            self.loose_iou,
            self.track_features,
        )
    }

    /// Run a single forward pass for warmup, discarding outputs.
    fn run_warmup(
        session: &mut Session,
        input_name: &str,
        fp16_input: bool,
        size: (usize, usize),
        batch: usize,
    ) -> Result<()> {
        let (h, w) = size;
        if fp16_input {
            let dummy = ndarray::Array4::<f16>::zeros((batch, 3, h, w));
            Self::run_input(session, input_name, &dummy)?;
        } else {
            let dummy = ndarray::Array4::<f32>::zeros((batch, 3, h, w));
            Self::run_input(session, input_name, &dummy)?;
        }
        Ok(())
    }

    /// Associated fn (not method) so callers can split-borrow other fields of `YOLOModel`.
    fn run_timed<'s>(
        session: &'s mut Session,
        inputs: Vec<(
            std::borrow::Cow<'_, str>,
            ort::session::SessionInputValue<'_>,
        )>,
    ) -> Result<(ort::session::SessionOutputs<'s>, f64)> {
        #[cfg(feature = "cuda-preprocess")]
        let _gpu = gpu_work();
        let t = Instant::now();
        let outputs = session
            .run(inputs)
            .map_err(|e| InferenceError::InferenceError(format!("Inference failed: {e}")))?;
        Ok((outputs, t.elapsed().as_secs_f64() * 1000.0))
    }

    /// Feed an input tensor of either precision and run timed inference.
    ///
    /// Associated fn (not method) so callers can split-borrow other fields of `YOLOModel`.
    fn run_input<
        's,
        T: ort::value::PrimitiveTensorElementType + std::fmt::Debug + Clone + 'static,
    >(
        session: &'s mut Session,
        input_name: &str,
        input: &ndarray::Array4<T>,
    ) -> Result<(ort::session::SessionOutputs<'s>, f64)> {
        let input_contiguous = input.as_standard_layout();
        let input_tensor = TensorRef::from_array_view(input_contiguous.view()).map_err(|e| {
            InferenceError::InferenceError(format!("Failed to create input tensor: {e}"))
        })?;
        Self::run_timed(session, ort::inputs![input_name => input_tensor])
    }

    /// Get the model's task type as detected from ONNX metadata.
    ///
    /// The task is parsed automatically when the model is loaded. Use
    /// [`set_task`](Self::set_task) to override it at runtime if needed.
    ///
    /// # Example
    ///
    /// ```no_run
    /// use ultralytics_inference::{Task, YOLOModel};
    /// let model = YOLOModel::load("yolo26n-seg.onnx")?;
    /// assert_eq!(model.task(), Task::Segment);
    /// # Ok::<(), ultralytics_inference::InferenceError>(())
    /// ```
    #[must_use]
    pub const fn task(&self) -> Task {
        self.metadata.task
    }

    /// Get the model's class names.
    #[must_use]
    pub fn names(&self) -> &HashMap<usize, String> {
        self.metadata.names.as_ref()
    }

    /// Get the number of classes.
    #[must_use]
    pub fn num_classes(&self) -> usize {
        self.metadata.num_classes()
    }

    /// Get the model's input size.
    #[must_use]
    pub fn imgsz(&self) -> (usize, usize) {
        self.config
            .imgsz
            .unwrap_or_else(|| self.metadata.imgsz_or_default())
    }

    /// Get the model's stride.
    #[must_use]
    pub const fn stride(&self) -> u32 {
        self.metadata.stride
    }

    /// Get the resolved model precision.
    #[must_use]
    pub const fn quantize(&self) -> Option<Quantization> {
        self.config.quantize
    }

    /// Get the model metadata.
    ///
    /// Example:
    ///
    /// ```no_run
    /// use ultralytics_inference::YOLOModel;
    /// let mut model = YOLOModel::load("yolo26n.onnx")?;
    /// println!("Model name: {}", model.metadata().model_name());
    /// # Ok::<(), ultralytics_inference::InferenceError>(())
    /// ```
    #[must_use]
    pub const fn metadata(&self) -> &ModelMetadata {
        &self.metadata
    }

    /// Override the task type read from model metadata.
    ///
    /// Use this when you want to force a specific post-processing path without
    /// reloading the model. The model architecture must actually match the target
    /// task; overriding to a mismatched task will produce empty or incorrect
    /// results.
    ///
    /// # Example
    ///
    /// ```no_run
    /// use ultralytics_inference::{Task, YOLOModel};
    /// let mut model = YOLOModel::load("yolo26n-seg.onnx")?;
    /// // confirm the task before overriding
    /// assert_eq!(model.task(), Task::Segment);
    /// model.set_task(Task::Segment); // no-op here, but illustrates the API
    /// # Ok::<(), ultralytics_inference::InferenceError>(())
    /// ```
    pub const fn set_task(&mut self, task: crate::task::Task) {
        self.metadata.task = task;
    }
}

#[allow(clippy::missing_fields_in_debug)]
impl std::fmt::Debug for YOLOModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("YOLOModel")
            .field("task", &self.metadata.task)
            .field("num_classes", &self.metadata.num_classes())
            .field("imgsz", &self.metadata.imgsz)
            .field("stride", &self.metadata.stride)
            .finish()
    }
}

/// Returns true if `err` is the benign `GatherElements` out-of-range error that `CoreML` produces
/// on all-zeros dummy input (issue #148). All other errors, including `graph_input_cast_0`,
/// must propagate so callers see real failures.
fn is_benign_coreml_warmup_error(provider: &str, msg: &str) -> bool {
    provider == "CoreMLExecutionProvider"
        && msg.contains("GatherElements")
        && msg.contains("Out of range")
}

/// Warn when a model runs at `used` instead of the `requested` size: rounded up to the stride
/// (worded like Python's `check_imgsz`), or pinned by a fixed input shape.
fn warn_imgsz(requested: (usize, usize), used: (usize, usize), stride: u32) {
    if used == requested {
        return;
    }
    if used == stride_imgsz(requested, stride) {
        warn!(
            "imgsz=[{}, {}] must be multiple of max stride {stride}, updating to [{}, {}]",
            requested.0, requested.1, used.0, used.1
        );
    } else {
        warn!("imgsz={requested:?} ignored: this model has a fixed input shape of {used:?}.");
    }
}

/// Convert an ONNX Runtime tensor shape (`i64` dims) to `usize` for indexing.
#[allow(clippy::cast_sign_loss, clippy::cast_possible_truncation)]
fn shape_to_usize(shape: &[i64]) -> Vec<usize> {
    shape.iter().map(|&d| d as usize).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use tempfile::NamedTempFile;

    #[cfg(feature = "openvino-native")]
    #[test]
    fn test_openvino_model_load_errors() {
        let dir = tempfile::tempdir().unwrap();
        let err = YOLOModel::load(dir.path()).err().unwrap().to_string();
        assert!(err.contains("exactly one .xml"), "{err}");
        std::fs::write(dir.path().join("m.xml"), "").unwrap();
        std::fs::write(dir.path().join("m.bin"), "").unwrap();
        let err = YOLOModel::load(dir.path()).err().unwrap().to_string();
        assert!(err.contains("metadata.yaml"), "{err}");
    }

    #[cfg(not(feature = "openvino-native"))]
    #[test]
    fn test_openvino_model_needs_the_feature() {
        let dir = tempfile::tempdir().unwrap();
        let err = YOLOModel::load(dir.path()).err().unwrap().to_string();
        assert!(err.contains("`openvino-native` feature"), "{err}");
    }

    #[test]
    fn test_stride_imgsz_rounds_up_to_stride() {
        assert_eq!(stride_imgsz((640, 640), 32), (640, 640));
        assert_eq!(stride_imgsz((650, 641), 32), (672, 672));
        assert_eq!(stride_imgsz((480, 650), 32), (480, 672));
        assert_eq!(stride_imgsz((0, 1), 32), (32, 32));
    }

    #[test]
    fn test_model_not_found() {
        let result = YOLOModel::load("nonexistent.onnx");
        assert!(result.is_err());
        assert!(matches!(
            result.unwrap_err(),
            InferenceError::ModelLoadError(_)
        ));
    }

    #[test]
    fn test_model_load_invalid_file() {
        // Create a temporary file with garbage data
        let mut file = NamedTempFile::new().unwrap();
        writeln!(file, "garbage").unwrap();
        let path = file.path();

        let result = YOLOModel::load(path);
        // ONNX Runtime should fail to load this
        assert!(result.is_err());
    }

    #[test]
    fn test_model_accessors_with_dummy() {
        let _guard = SESSION_BUILD_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        // The accessors need a real instance (YOLOModel wraps an ORT session and can't be
        // mocked), so this only asserts when yolo26n.onnx is present or downloadable.
        if let Ok(model) = YOLOModel::load("yolo26n.onnx") {
            assert_eq!(model.task(), Task::Detect);
            assert!(model.num_classes() > 0);
            assert_eq!(model.stride(), 32);
            assert_eq!(model.imgsz(), (640, 640)); // Default for yolo26n
            assert!(!model.names().is_empty());
            // Test Debug impl
            let debug_str = format!("{model:?}");
            assert!(debug_str.contains("YOLOModel"));
            assert!(debug_str.contains("task"));
            assert!(debug_str.contains("num_classes"));
        }
    }

    #[cfg(feature = "cuda-preprocess")]
    #[test]
    #[ignore = "requires NVIDIA GPU; run on GPU CI"]
    fn test_cuda_input_reuses_and_changes_shape() {
        let _guard = SESSION_BUILD_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut model = YOLOModel::load_with_config(
            "yolo26n.onnx",
            InferenceConfig::new().with_device(crate::Device::Cuda(0)),
        )
        .expect("CUDA model should load");
        let first = [1, 3, 640, 640];
        model.prepare_cuda_input(&first).expect("input allocation");
        let ptr = model.cuda_input.as_ref().unwrap().data_ptr();
        model.prepare_cuda_input(&first).expect("input reuse");
        assert_eq!(ptr, model.cuda_input.as_ref().unwrap().data_ptr());
        let resized = [1, 3, 384, 640];
        model.prepare_cuda_input(&resized).expect("input resize");
        assert!(
            model
                .cuda_input
                .as_ref()
                .unwrap()
                .dtype()
                .tensor_shape()
                .unwrap()
                .iter()
                .copied()
                .eq(resized)
        );
        let results = model
            .predict("assets/bus.jpg")
            .expect("prediction after resize");
        assert!(
            results[0]
                .boxes
                .as_ref()
                .is_some_and(|boxes| !boxes.is_empty())
        );
    }

    // Only the `CoreML` GatherElements warmup error may be swallowed; everything else must
    // reach the caller.
    #[test]
    fn test_warmup_error_suppression() {
        const GATHER: &str = "GatherElements op: Out of range value in index tensor";
        let cases = [
            // Issue #148, PR #149: out-of-range on an all-zeros dummy input is benign during
            // `CoreML` warmup (the DFL head gathers invalid indices for zero activations).
            ("CoreMLExecutionProvider", GATHER, true),
            // The same error on CPU/CUDA is a real bug and must not be hidden.
            ("CPUExecutionProvider", GATHER, false),
            ("CUDAExecutionProvider", GATHER, false),
            // graph_input_cast_0 is a real `CoreML` misconfiguration (MLProgram adds a cast node
            // that renames the ONNX input). The `NeuralNetwork` format prevents it, but it must
            // never be silently swallowed if it somehow reappears.
            (
                "CoreMLExecutionProvider",
                "Feature graph_input_cast_0 is required but not specified",
                false,
            ),
            // Any unrecognized `CoreML` error must propagate.
            (
                "CoreMLExecutionProvider",
                "Some unexpected `CoreML` error",
                false,
            ),
        ];
        for (provider, msg, benign) in cases {
            assert_eq!(
                is_benign_coreml_warmup_error(provider, msg),
                benign,
                "{provider}: {msg}"
            );
        }
    }

    #[cfg(all(feature = "coreml", target_os = "macos"))]
    #[test]
    fn test_macos_version_parses_on_macos() {
        let version = YOLOModel::macos_version();
        assert!(
            version.is_some(),
            "macos_version() must return Some on macOS"
        );
        let (major, _minor) = version.unwrap();
        assert!(major >= 10, "macOS major version should be >= 10");
    }

    #[test]
    fn test_apply_postprocess_time_stamps_all_results() {
        let names = Arc::new(HashMap::new());
        let result = || {
            vec![Results::new(
                Array3::zeros((4, 4, 3)),
                String::new(),
                Arc::clone(&names),
                Speed::new(0.0, 0.0, 0.0),
                (4, 4),
            )]
        };
        let batch = YOLOModel::apply_postprocess_time(vec![result(), result()], Instant::now());
        for img in &batch {
            for r in img {
                assert!(r.speed.postprocess.is_some());
            }
        }
    }

    #[test]
    fn test_concat_f32_and_f16_batch() {
        let img = image::DynamicImage::new_rgb8(64, 48);
        // FP16 preprocessing keeps both tensors, so one pair feeds both concat paths.
        let pair = || {
            [
                crate::preprocessing::preprocess_image_with_precision(
                    &img,
                    (64, 64),
                    32,
                    Some(Quantization::Fp16),
                ),
                crate::preprocessing::preprocess_image_with_precision(
                    &img,
                    (64, 64),
                    32,
                    Some(Quantization::Fp16),
                ),
            ]
        };
        // two images stacked on the batch axis
        let pair = pair();
        let f32_views: Vec<_> = pair.iter().map(|r| r.tensor.view()).collect();
        let f16_views: Vec<_> = pair
            .iter()
            .map(|r| r.tensor_f16.as_ref().unwrap().view())
            .collect();
        assert_eq!(
            YOLOModel::concat_views(&f32_views, "FP32").unwrap().dim().0,
            2
        );
        assert_eq!(
            YOLOModel::concat_views(&f16_views, "FP16").unwrap().dim().0,
            2
        );
    }

    #[test]
    fn test_concat_views_shape_mismatch_errors() {
        let a = ndarray::Array4::<f32>::zeros((1, 3, 4, 4));
        let b = ndarray::Array4::<f32>::zeros((1, 3, 5, 5));
        let views = [a.view(), b.view()];
        assert!(YOLOModel::concat_views(&views, "FP32").is_err());
    }

    #[test]
    fn test_semantic_mask_batch_results_builds_per_image() {
        // Baked-in ArgMax semantic output: one 2x2 uint8 class map for one image, with a
        // `classes` filter that keeps only class 1 so class-0 pixels become IGNORE.
        let names = Arc::new(HashMap::from([
            (0usize, "bg".to_string()),
            (1, "road".to_string()),
        ]));
        let data: Vec<u8> = vec![0, 1, 1, 0];
        let outputs: Vec<(&[u8], Vec<usize>)> = vec![(data.as_slice(), vec![1, 2, 2])];

        let image_arrays = vec![Array3::<u8>::zeros((2, 2, 3))];
        let paths = vec!["frame.jpg".to_string()];

        let batch = YOLOModel::semantic_mask_batch_results(
            &outputs,
            &ModelMetadata {
                names,
                ..ModelMetadata::default()
            },
            image_arrays,
            &paths,
            &Speed::new(1.0, 10.0, 0.0),
            (32, 32),
            &InferenceConfig::new().with_classes(vec![1]),
        );
        assert_eq!(batch.len(), 1);
        let results = &batch[0][0];
        let sm = results
            .semantic_mask
            .as_ref()
            .expect("semantic mask present");
        let ignore = crate::results::SemanticMask::IGNORE;
        assert_eq!(sm.data.as_slice().unwrap(), [ignore, 1, 1, ignore]);
        assert!(results.speed.postprocess.is_some());
    }
}
