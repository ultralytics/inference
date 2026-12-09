// Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

//! Internal GPU preprocess for the `cuda-preprocess` feature.
//!
//! Implements a fused CUDA kernel that performs bilinear letterbox-resize +
//! `/255` normalize + HWC→CHW packing in a single launch, writing directly
//! into the device-side input buffer that ONNX Runtime's TRT/CUDA EP reads
//! in place.
//!
//! The whole module is `pub(crate)` - public API consumers reach this path
//! through [`crate::YOLOModel`] + [`crate::InferenceConfig`]'s
//! `with_cuda_preprocess` flag.

#![allow(unsafe_code)]
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_possible_wrap,
    // `pub(crate)` here documents intent (these types are crate-internal API
    // for `model.rs`); the module just happens to be private too.
    clippy::redundant_pub_crate
)]

use std::sync::Arc;

use cudarc::driver::{
    CudaContext, CudaEvent, CudaFunction, CudaSlice, CudaStream, DevicePtr, LaunchConfig,
    PinnedHostSlice, PushKernelArg,
};
use cudarc::nvrtc::compile_ptx_with_opts;

use rayon::prelude::{IndexedParallelIterator, ParallelIterator, ParallelSliceMut};

use crate::error::{InferenceError, Result};
use crate::preprocessing::LetterboxGeometry;

/// CUDA preprocess kernel source (NVRTC-compiled once per `CudaPreprocessor`).
///
/// Reads RGB (`src_ch = 3`) or RGBA (`src_ch = 4`) HWC u8 input, writes RGB CHW f32 in `[0,1]`
/// with letterbox padding.
const KERNEL_SRC: &str = r#"
extern "C" __global__ void preprocess(
    const unsigned char* __restrict__ src,
    int src_h, int src_w, int src_ch,
    float* __restrict__ dst,
    int dst_h, int dst_w,
    float scale_x, float scale_y,
    int valid_w, int valid_h,
    int pad_x, int pad_y)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= dst_w || y >= dst_h) return;

    int rx = x - pad_x;
    int ry = y - pad_y;

    float r, g, b;
    if (rx < 0 || ry < 0 || rx >= valid_w || ry >= valid_h) {
        r = g = b = 114.0f / 255.0f;
    } else {
        // Half-pixel convention: src = (dst + 0.5) * (src / resized) - 0.5, matching the
        // CPU letterbox in preprocessing.rs and cv2's `INTER_LINEAR`. The ratios are
        // per-axis and derived from the *rounded* resized extents, so a uniform
        // 1 / letterbox-scale is not equivalent on the padded axis.
        float fx = fminf(fmaxf(fmaf((float)rx + 0.5f, scale_x, -0.5f), 0.f), (float)(src_w - 1));
        float fy = fminf(fmaxf(fmaf((float)ry + 0.5f, scale_y, -0.5f), 0.f), (float)(src_h - 1));

        int x0 = (int)fx;
        int y0 = (int)fy;
        int x1 = min(x0 + 1, src_w - 1);
        int y1 = min(y0 + 1, src_h - 1);
        float dx = fx - (float)x0;
        float dy = fy - (float)y0;

        int row0 = y0 * src_w;
        int row1 = y1 * src_w;
        const unsigned char* p00 = src + (row0 + x0) * src_ch;
        const unsigned char* p01 = src + (row0 + x1) * src_ch;
        const unsigned char* p10 = src + (row1 + x0) * src_ch;
        const unsigned char* p11 = src + (row1 + x1) * src_ch;

        float inv255 = 1.0f / 255.0f;
        float y0w = (1.f - dy) * inv255;
        float y1w = dy * inv255;
        float w00 = (1.f - dx) * y0w;
        float w01 = dx * y0w;
        float w10 = (1.f - dx) * y1w;
        float w11 = dx * y1w;

        r = fmaf(w00, __ldg(p00),     fmaf(w01, __ldg(p01),     fmaf(w10, __ldg(p10),     w11 * __ldg(p11))));
        g = fmaf(w00, __ldg(p00 + 1), fmaf(w01, __ldg(p01 + 1), fmaf(w10, __ldg(p10 + 1), w11 * __ldg(p11 + 1))));
        b = fmaf(w00, __ldg(p00 + 2), fmaf(w01, __ldg(p01 + 2), fmaf(w10, __ldg(p10 + 2), w11 * __ldg(p11 + 2))));
    }

    int hw = dst_h * dst_w;
    int idx = y * dst_w + x;
    dst[idx] = r;
    dst[hw + idx] = g;
    dst[2 * hw + idx] = b;
}
"#;

/// Phase-1 of the fast-path init: a cudarc context + stream created before
/// the ORT session is built, so the raw stream pointer can be handed to the
/// TRT/CUDA EPs via `with_compute_stream`. Phase-2 ([`CudaPreprocessor::finalize`])
/// happens after the session is committed and the model's input size is known.
pub(crate) struct CudaStreamHandle {
    ctx: Arc<CudaContext>,
    stream: Arc<CudaStream>,
    device_id: usize,
}

impl CudaStreamHandle {
    /// Open a CUDA context on `device_id` and take its default stream.
    pub(crate) fn open(device_id: usize) -> Result<Self> {
        let ctx = CudaContext::new(device_id).map_err(|e| {
            InferenceError::ModelLoadError(format!("cudarc CudaContext::new({device_id}): {e:?}"))
        })?;
        // A real (non-blocking) stream, never `default_stream()`: that one carries a NULL
        // `CUstream`, and ORT reads a null `user_compute_stream` as "none given" and runs
        // the session on a stream of its own. The preprocess kernels would then be
        // unordered against inference, which reads the input buffer before they land.
        let stream = ctx.new_stream().map_err(|e| {
            InferenceError::ModelLoadError(format!("cudarc new_stream({device_id}): {e:?}"))
        })?;
        Ok(Self {
            ctx,
            stream,
            device_id,
        })
    }

    /// Raw cudarc stream pointer, suitable for `ort`'s `with_compute_stream`.
    /// The handle (and therefore the stream) must outlive every session that
    /// binds to it.
    pub(crate) fn raw_stream_ptr(&self) -> *mut () {
        self.stream.cu_stream().cast()
    }
}

/// Fused GPU preprocess: holds the cudarc stream, compiled kernel, and scratch buffers.
///
/// Built in two phases at model load time: [`CudaStreamHandle::open`] runs
/// *before* the ORT session is constructed (so the stream can be plumbed
/// into the TRT/CUDA EPs), then [`Self::finalize`] uses the committed model's metadata.
/// Per-frame work happens in [`Self::preprocess`].
pub(crate) struct CudaPreprocessor {
    /// Kept alive so the stream below outlives every session bound to it.
    _ctx: Arc<CudaContext>,
    stream: Arc<CudaStream>,
    kernel: CudaFunction,

    /// Persistent device buffer for the raw u8 source frame; grown on demand
    /// when frame size changes between calls.
    frame_dev: CudaSlice<u8>,
    frame_dev_capacity: usize,
    /// Pinned staging copy of the source frame(s), the same capacity as `frame_dev`, so the
    /// upload runs as an async DMA the caller overlaps with host work. `None` on an
    /// integrated GPU (DGX Spark, Jetson), where the pageable copy or direct host read is cheaper.
    frame_host: Option<PinnedHostSlice<u8>>,
    /// Coherent unified-memory GPUs with hardware host page tables (DGX Spark, Grace-Blackwell,
    /// Jetson Thor) can read host pixel buffers straight from the preprocess kernel with no H2D
    /// copy at all.
    direct_host: bool,
    /// Recorded after each staged upload; `frame_host` is rewritten only once it completes.
    uploaded: CudaEvent,

    /// Fill the input by stretching each axis instead of letterboxing, for models that stretch
    /// their input.
    stretch: bool,
    /// CUDA device the context, stream and buffers live on.
    device_id: usize,
}

impl CudaPreprocessor {
    /// Phase-2 init: NVRTC-compile the preprocess kernel and reuse the
    /// context+stream from [`CudaStreamHandle::open`].
    pub(crate) fn finalize(handle: CudaStreamHandle, stretch: bool) -> Result<Self> {
        use cudarc::driver::sys::CUdevice_attribute;

        let CudaStreamHandle {
            ctx,
            stream,
            device_id,
        } = handle;

        let ptx = compile_ptx_with_opts(KERNEL_SRC, cudarc::nvrtc::CompileOptions::default())
            .map_err(|e| InferenceError::ModelLoadError(format!("NVRTC compile: {e:?}")))?;
        let module = ctx
            .load_module(ptx)
            .map_err(|e| InferenceError::ModelLoadError(format!("load_module: {e:?}")))?;
        let kernel = module
            .load_function("preprocess")
            .map_err(|e| InferenceError::ModelLoadError(format!("load_function: {e:?}")))?;

        let frame_dev = stream
            .alloc_zeros::<u8>(1)
            .map_err(|e| InferenceError::ModelLoadError(format!("alloc frame_dev: {e:?}")))?;
        let load_err = |e: cudarc::driver::DriverError| {
            InferenceError::ModelLoadError(format!("frame staging: {e:?}"))
        };
        let integrated = ctx
            .attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_INTEGRATED)
            .map_err(load_err)?;
        let direct_host = integrated != 0
            && ctx
                .attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS)
                .unwrap_or(0)
                != 0
            && ctx
                .attribute(
                    CUdevice_attribute::CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS_USES_HOST_PAGE_TABLES,
                )
                .unwrap_or(0)
                != 0;
        let frame_host = if integrated == 0 {
            Some(unsafe { ctx.alloc_pinned::<u8>(1) }.map_err(load_err)?)
        } else {
            None
        };
        let uploaded = ctx.new_event(None).map_err(load_err)?;

        Ok(Self {
            _ctx: ctx,
            stream,
            kernel,
            frame_dev,
            frame_dev_capacity: 1,
            frame_host,
            direct_host,
            uploaded,
            stretch,
            device_id,
        })
    }

    /// CUDA device the input buffer lives on. The `MemoryInfo` describing that buffer to
    /// ONNX Runtime must name this device, not device 0, or a session running on another
    /// GPU is handed a pointer it cannot read.
    pub(crate) const fn device_id(&self) -> usize {
        self.device_id
    }

    /// Wait for every queued operation on the shared preprocess/inference stream to finish.
    pub(crate) fn synchronize(&self) -> Result<()> {
        self.stream
            .synchronize()
            .map_err(|e| InferenceError::InferenceError(format!("cuda sync: {e:?}")))
    }

    /// Initialize the graph's dummy input on the shared inference stream.
    ///
    /// # Safety
    /// `ptr` must address `elements` f32 values on this CUDA context until the shared stream completes.
    pub(crate) unsafe fn zero_input(&self, ptr: u64, elements: usize) -> Result<()> {
        self.stream
            .context()
            .bind_to_thread()
            .map_err(|e| InferenceError::InferenceError(format!("CUDA context: {e:?}")))?;
        // The caller owns a device allocation of `elements` f32 values on this context.
        unsafe {
            cudarc::driver::result::memset_d8_async(
                ptr,
                0,
                elements * std::mem::size_of::<f32>(),
                self.stream.cu_stream(),
            )
        }
        .map_err(|e| InferenceError::InferenceError(format!("zero input: {e:?}")))
    }

    /// Queue a copy from each device address into its host buffer, then wait once.
    pub(crate) fn read_back<'a>(
        &self,
        outputs: impl IntoIterator<Item = (u64, &'a mut [f32])>,
    ) -> Result<()> {
        let err =
            |e: cudarc::driver::DriverError| InferenceError::InferenceError(format!("dtoh: {e:?}"));
        for (src, host) in outputs {
            unsafe {
                cudarc::driver::result::memcpy_dtoh_async(host, src, self.stream.cu_stream())
            }
            .map_err(err)?;
        }
        self.stream.synchronize().map_err(err)
    }

    /// Stage and asynchronously copy `frames` into `frame_dev`, returning its device pointer.
    fn upload_batch(
        &mut self,
        frames: &[(&[u8], (u32, u32), u32)],
        offsets: &[usize],
        total_bytes: usize,
    ) -> Result<u64> {
        let err =
            |e: cudarc::driver::DriverError| InferenceError::InferenceError(format!("htod: {e:?}"));
        if self.frame_host.is_some() {
            // The previous batch's async DMA may still be reading the staging buffer.
            self.uploaded.synchronize().map_err(err)?;
        }
        if self.frame_dev_capacity < total_bytes {
            self.frame_dev = self.stream.alloc_zeros::<u8>(total_bytes).map_err(err)?;
            if let Some(host) = &mut self.frame_host {
                *host = unsafe { self.stream.context().alloc_pinned::<u8>(total_bytes) }
                    .map_err(err)?;
            }
            self.frame_dev_capacity = total_bytes;
        }
        let (dev_ptr, _record) = self.frame_dev.device_ptr(&self.stream);
        if let Some(host) = &mut self.frame_host {
            let staging = &mut host.as_mut_slice().map_err(err)?[..total_bytes];
            if frames.len() > 1 && frames.iter().all(|(p, _, _)| p.len() == frames[0].0.len()) {
                staging
                    .par_chunks_mut(frames[0].0.len())
                    .zip(frames)
                    .for_each(|(dst_chunk, (src, _, _))| dst_chunk.copy_from_slice(src));
            } else {
                for (&(src, _, _), &off) in frames.iter().zip(offsets) {
                    staging[off..off + src.len()].copy_from_slice(src);
                }
            }
            unsafe {
                cudarc::driver::result::memcpy_htod_async(dev_ptr, staging, self.stream.cu_stream())
            }
            .map_err(err)?;
            self.uploaded.record(&self.stream).map_err(err)?;
        } else {
            for (&(src, _, _), &off) in frames.iter().zip(offsets) {
                unsafe {
                    cudarc::driver::result::memcpy_htod_async(
                        dev_ptr + off as u64,
                        src,
                        self.stream.cu_stream(),
                    )
                }
                .map_err(err)?;
            }
        }
        Ok(dev_ptr)
    }

    /// Upload (or directly reference on coherent unified-memory GPUs) a batch of RGB/RGBA frames
    /// and launch the fused preprocess kernel for each slot into `input_ptr`, returning every
    /// frame's letterbox geometry and scale.
    ///
    /// Each entry of `frames` is `(pixels, (src_h, src_w), channels)` with `channels` in `3..=4`.
    /// On discrete GPUs, the whole batch is staged into pinned memory and uploaded in one async
    /// DMA so multi-image batches never stall mid-batch on per-slot event syncs.
    ///
    /// # Safety
    /// - `input_ptr` must address at least `frames.len() * 3 * dst.0 * dst.1` f32 values on this
    ///   CUDA context until the queued work on the shared stream completes.
    /// - Every `pixels` slice must remain valid and unmodified until the queued work on the shared
    ///   stream completes (required when `direct_host` reads host memory straight from the kernel).
    pub(crate) unsafe fn preprocess_batch(
        &mut self,
        frames: &[(&[u8], (u32, u32), u32)],
        dst: (usize, usize),
        input_ptr: u64,
    ) -> Result<Vec<(LetterboxGeometry, (f32, f32))>> {
        let mut total_bytes = 0usize;
        let mut offsets = Vec::with_capacity(frames.len());
        for &(pixels, (src_h, src_w), ch) in frames {
            if !matches!(ch, 3 | 4) {
                return Err(InferenceError::InferenceError(format!(
                    "cuda preprocess expects 3 (RGB) or 4 (RGBA) channels, got {ch}"
                )));
            }
            let needed = (src_h as usize) * (src_w as usize) * (ch as usize);
            if pixels.len() != needed {
                return Err(InferenceError::InferenceError(format!(
                    "frame buffer length {} != src_h * src_w * {ch} = {needed}",
                    pixels.len()
                )));
            }
            offsets.push(total_bytes);
            total_bytes += needed;
        }

        let base_dev_ptr = if self.direct_host {
            0u64
        } else {
            self.upload_batch(frames, &offsets, total_bytes)?
        };

        let (dst_h, dst_w) = dst;
        // 32x8 block gives full 32-thread warp coalescing on the 3 contiguous CHW output planes.
        let block_dim = (32u32, 8u32, 1u32);
        let launch_cfg = LaunchConfig {
            grid_dim: (
                (dst_w as u32).div_ceil(block_dim.0),
                (dst_h as u32).div_ceil(block_dim.1),
                1u32,
            ),
            block_dim,
            shared_mem_bytes: 0,
        };
        let slot_bytes = 3 * dst_h * dst_w * std::mem::size_of::<f32>();

        let mut geoms = Vec::with_capacity(frames.len());
        for (slot, (&(src, (src_h, src_w), ch), &off)) in frames.iter().zip(&offsets).enumerate() {
            let (geom, scale) =
                LetterboxGeometry::compute(src_w, src_h, (dst_h, dst_w), self.stretch);
            let (resized_w, resized_h) = (geom.new_w as i32, geom.new_h as i32);
            let (pad_x, pad_y) = (geom.pad_left as i32, geom.pad_top as i32);
            let scale_x = src_w as f32 / geom.new_w as f32;
            let scale_y = src_h as f32 / geom.new_h as f32;
            let src_ptr = if self.direct_host {
                src.as_ptr() as u64
            } else {
                base_dev_ptr + off as u64
            };
            let slot_ptr = input_ptr + (slot * slot_bytes) as u64;

            unsafe {
                self.stream
                    .launch_builder(&self.kernel)
                    .arg(&src_ptr)
                    .arg(&(src_h as i32))
                    .arg(&(src_w as i32))
                    .arg(&(ch as i32))
                    .arg(&slot_ptr)
                    .arg(&(dst_h as i32))
                    .arg(&(dst_w as i32))
                    .arg(&scale_x)
                    .arg(&scale_y)
                    .arg(&resized_w)
                    .arg(&resized_h)
                    .arg(&pad_x)
                    .arg(&pad_y)
                    .launch(launch_cfg)
                    .map_err(|e| InferenceError::InferenceError(format!("kernel launch: {e:?}")))?;
            }
            geoms.push((geom, scale));
        }

        Ok(geoms)
    }

    #[cfg(test)]
    unsafe fn preprocess(
        &mut self,
        frame_hwc: &[u8],
        src: (u32, u32),
        dst: (usize, usize),
        input_ptr: u64,
        slot: usize,
    ) -> Result<(LetterboxGeometry, (f32, f32))> {
        let slot_bytes = 3 * dst.0 * dst.1 * std::mem::size_of::<f32>();
        let slot_ptr = input_ptr + (slot * slot_bytes) as u64;
        let mut geoms = unsafe { self.preprocess_batch(&[(frame_hwc, src, 3)], dst, slot_ptr)? };
        Ok(geoms.pop().expect("single frame produces one geometry"))
    }
}

impl Drop for CudaPreprocessor {
    fn drop(&mut self) {
        // Ensure any in-flight async upload finishes before `PinnedHostSlice` frees.
        let _ = self.uploaded.synchronize();
    }
}

#[cfg(test)]
mod tests {
    // Runs only on an NVIDIA GPU: the whole module is `cuda-preprocess`-gated,
    // so these compile and execute exclusively on the GPU CI runner.
    // Each test keeps its CUDA input allocation alive through the queued work.
    use super::*;

    /// Padded background emitted by the kernel (`114/255`).
    const PAD: f32 = 114.0 / 255.0;
    /// Tolerance for GPU-computed float comparisons.
    const EPS: f32 = 1e-4;

    /// Open device 0 and build a letterboxing preprocessor targeting `dst_h` x `dst_w`.
    fn preprocessor(dst_h: usize, dst_w: usize) -> (CudaPreprocessor, CudaSlice<f32>, u64) {
        preprocessor_with(dst_h, dst_w, false)
    }

    /// Open device 0 and build a preprocessor targeting `dst_h` x `dst_w`, scale-filling
    /// the target when `stretch` is set.
    fn preprocessor_with(
        dst_h: usize,
        dst_w: usize,
        stretch: bool,
    ) -> (CudaPreprocessor, CudaSlice<f32>, u64) {
        let handle = CudaStreamHandle::open(0).expect("open CUDA device 0");
        let pre = CudaPreprocessor::finalize(handle, stretch).expect("finalize preprocessor");
        let input = pre.stream.alloc_zeros::<f32>(3 * dst_h * dst_w).unwrap();
        let ptr = {
            let (ptr, _guard) = input.device_ptr(&pre.stream);
            ptr
        };
        (pre, input, ptr)
    }

    /// Build an HWC RGB buffer filled with a single solid color.
    fn solid(height: usize, width: usize, red: u8, green: u8, blue: u8) -> Vec<u8> {
        let mut buf = Vec::with_capacity(height * width * 3);
        for _ in 0..height * width {
            buf.extend_from_slice(&[red, green, blue]);
        }
        buf
    }

    /// Copy the device input buffer back to the host as flat CHW f32 planes.
    fn readback(pre: &CudaPreprocessor, input: &CudaSlice<f32>) -> Vec<f32> {
        pre.stream.clone_dtoh(input).expect("device to host copy")
    }

    #[test]
    fn stream_handle_open() {
        let handle = CudaStreamHandle::open(0).expect("open CUDA device 0");
        // This pointer is what `with_compute_stream` hands ORT. A null one (which is what
        // `default_stream()` would give) reads as "no stream supplied", so ORT runs the
        // session on its own stream and the preprocess kernels stop being ordered against
        // inference. Assert it is real, or that regression passes unnoticed.
        assert!(
            !handle.raw_stream_ptr().is_null(),
            "the preprocess stream must be a real stream, not CUDA's null default"
        );
    }

    #[test]
    fn preprocess_square_geometry() {
        let (mut pre, input, ptr) = preprocessor(640, 640);
        let (src_h, src_w) = (480u32, 640u32);
        let frame = solid(src_h as usize, src_w as usize, 200, 100, 50);

        let (geom, scale) = unsafe { pre.preprocess(&frame, (src_h, src_w), (640, 640), ptr, 0) }
            .expect("preprocess");

        // 640/640 = 1.0 is the binding axis; the 480-tall image is centered.
        assert!(
            (scale.0 - 1.0).abs() < EPS && (scale.1 - 1.0).abs() < EPS,
            "scale = {scale:?}"
        );
        assert_eq!(geom.pad_left, 0);
        assert_eq!(geom.pad_top, 80);

        let host = readback(&pre, &input);
        assert!(
            host.iter().all(|&v| (0.0..=1.0).contains(&v)),
            "every output value must be normalized into [0, 1]"
        );
    }

    #[test]
    fn preprocess_non_square_target() {
        let (mut pre, _input, ptr) = preprocessor(384, 640);

        // 640x640 into 384x640: scale 0.6 fills the width, pads the height to 0.
        let frame = solid(640, 640, 10, 20, 30);
        let (geom, _) =
            unsafe { pre.preprocess(&frame, (640, 640), (384, 640), ptr, 0) }.expect("preprocess");
        pre.synchronize().expect("sync");

        assert_eq!(geom.pad_top, 0);
        assert!(
            geom.pad_left > 0,
            "expected horizontal padding, got {}",
            geom.pad_left
        );
    }

    #[test]
    fn preprocess_stretch_fills_target() {
        // RT-DETR scale-fill: a 480x640 source covers the whole 640x640 target, so there
        // is no padding and each axis reports its own gain.
        let (mut pre, input, ptr) = preprocessor_with(640, 640, true);
        let frame = solid(480, 640, 200, 100, 50);

        let (geom, scale) =
            unsafe { pre.preprocess(&frame, (480, 640), (640, 640), ptr, 0) }.expect("preprocess");

        assert_eq!((geom.pad_left, geom.pad_top), (0, 0));
        assert!(
            (scale.0 - 640.0 / 480.0).abs() < EPS && (scale.1 - 1.0).abs() < EPS,
            "scale = {scale:?}"
        );

        // No padding means no pixel keeps the letterbox fill value.
        let host = readback(&pre, &input);
        assert!(
            host.iter().all(|&v| (v - PAD).abs() > EPS),
            "a scale-filled tensor must not contain letterbox padding"
        );
    }

    #[test]
    fn preprocess_padding_value() {
        let (dst, src_h, src_w) = (128usize, 64u32, 32u32);
        let (mut pre, input, ptr) = preprocessor(dst, dst);
        let frame = solid(src_h as usize, src_w as usize, 255, 255, 255);

        let (geom, _) = unsafe { pre.preprocess(&frame, (src_h, src_w), (dst, dst), ptr, 0) }
            .expect("preprocess");
        assert!(
            geom.pad_left > 0,
            "expected horizontal padding, got {}",
            geom.pad_left
        );

        // The top-left pixel is outside the resized image, so it is background.
        let host = readback(&pre, &input);
        let hw = dst * dst;
        for plane in 0..3 {
            let v = host[plane * hw];
            assert!(
                (v - PAD).abs() < EPS,
                "padding plane {plane} = {v}, want {PAD}"
            );
        }
    }

    #[test]
    fn preprocess_center_normalize() {
        let dst = 64usize;
        let (mut pre, input, ptr) = preprocessor(dst, dst);
        // Square input, no letterbox: every pixel is R=255, G=0, B=0.
        let frame = solid(dst, dst, 255, 0, 0);
        unsafe { pre.preprocess(&frame, (dst as u32, dst as u32), (dst, dst), ptr, 0) }
            .expect("preprocess");

        let host = readback(&pre, &input);
        let hw = dst * dst;
        let idx = (dst / 2) * dst + dst / 2;
        assert!((host[idx] - 1.0).abs() < EPS, "R plane = {}", host[idx]);
        assert!(host[hw + idx].abs() < EPS, "G plane = {}", host[hw + idx]);
        assert!(
            host[2 * hw + idx].abs() < EPS,
            "B plane = {}",
            host[2 * hw + idx]
        );
    }

    #[test]
    fn preprocess_rejects_wrong_len() {
        let (mut pre, _input, ptr) = preprocessor(64, 64);
        let bad = vec![0u8; 10]; // != 64 * 64 * 3
        let result = unsafe { pre.preprocess(&bad, (64, 64), (64, 64), ptr, 0) };
        assert!(
            matches!(result, Err(InferenceError::InferenceError(_))),
            "wrong-length frame must be rejected"
        );
    }

    #[test]
    fn preprocess_frame_buffer_growth() {
        let (mut pre, _input, ptr) = preprocessor(128, 128);
        // First a small frame, then a larger one to force `frame_dev` to grow.
        let small = solid(32, 32, 1, 2, 3);
        unsafe { pre.preprocess(&small, (32, 32), (128, 128), ptr, 0) }.expect("small frame");
        let large = solid(256, 256, 4, 5, 6);
        unsafe { pre.preprocess(&large, (256, 256), (128, 128), ptr, 0) }
            .expect("large frame after buffer growth");
        pre.synchronize().expect("sync");
    }

    #[test]
    fn preprocess_rgba_matches_rgb() {
        let dst = 64usize;
        let (mut pre, input, ptr) = preprocessor(dst, dst);
        let mut rgba = Vec::with_capacity(dst * dst * 4);
        for y in 0..dst {
            for x in 0..dst {
                rgba.extend_from_slice(&[x as u8, y as u8, (x + y) as u8, 128]);
            }
        }
        unsafe {
            pre.preprocess_batch(&[(&rgba, (dst as u32, dst as u32), 4)], (dst, dst), ptr)
                .expect("rgba preprocess");
        }
        let got = readback(&pre, &input);
        let rgb: Vec<u8> = rgba
            .as_chunks::<4>()
            .0
            .iter()
            .flat_map(|p| [p[0], p[1], p[2]])
            .collect();
        unsafe { pre.preprocess(&rgb, (dst as u32, dst as u32), (dst, dst), ptr, 0) }
            .expect("rgb preprocess");
        let want = readback(&pre, &input);
        assert_eq!(got, want);
    }

    #[test]
    fn preprocess_matches_cpu_letterbox() {
        // The GPU kernel and the CPU letterbox must produce the same tensor, otherwise
        // `--device cuda` silently infers on different pixels than `--device cpu`. A
        // gradient (not a solid color) is required: a flat image hides both the
        // half-pixel offset and the per-axis resampling ratio.
        //
        // Both source shapes letterbox into the same rect target, but 271x481 rounds the
        // padded axis (`round(271 * scale) != 271 * scale`) while 270x480 divides exactly.
        // Only the rounding case distinguishes the CPU's `src / resized` ratio from a
        // uniform `1 / letterbox-scale`, so it must stay in the list.
        let sources = [(271usize, 481usize), (270, 480), (481, 271)];
        let dst = (192usize, 320usize);
        let n = 3 * dst.0 * dst.1;
        let handle = CudaStreamHandle::open(0).expect("open CUDA device 0");
        let mut pre = CudaPreprocessor::finalize(handle, false).expect("finalize preprocessor");
        let input = pre.stream.alloc_zeros::<f32>(sources.len() * n).unwrap();
        let ptr = {
            let (ptr, _guard) = input.device_ptr(&pre.stream);
            ptr
        };
        let frames: Vec<(Vec<u8>, (u32, u32))> = sources
            .into_iter()
            .map(|(src_h, src_w)| {
                let mut frame = Vec::with_capacity(src_h * src_w * 3);
                for y in 0..src_h {
                    for x in 0..src_w {
                        frame.extend_from_slice(&[
                            (x % 256) as u8,
                            (y % 256) as u8,
                            ((x + y) % 256) as u8,
                        ]);
                    }
                }
                (frame, (src_h as u32, src_w as u32))
            })
            .collect();
        let views: Vec<(&[u8], (u32, u32), u32)> = frames
            .iter()
            .map(|(buf, shape)| (buf.as_slice(), *shape, 3))
            .collect();
        // All images share a rect target and occupy separate slots of one batch tensor.
        unsafe { pre.preprocess_batch(&views, dst, ptr) }.expect("gpu preprocess");
        let gpu = readback(&pre, &input);

        let mut expected = Vec::with_capacity(sources.len() * n);
        for (frame, (src_h, src_w)) in frames {
            let img = image::DynamicImage::ImageRgb8(
                image::RgbImage::from_raw(src_w, src_h, frame).expect("rgb image"),
            );
            let cpu = crate::preprocessing::preprocess_image_with_precision(&img, dst, 32, None);
            expected.extend_from_slice(cpu.tensor.as_slice().expect("contiguous cpu tensor"));
        }
        let max_diff = gpu
            .iter()
            .zip(expected)
            .fold(0.0f32, |m, (g, c)| m.max((g - c).abs()));
        // 1/255 == 0.0039: anything above one input quantization step is a real
        // resampling mismatch, not float noise (the CPU uses OpenCV's 11-bit
        // fixed-point weights, the kernel f32).
        assert!(
            max_diff < 1.0 / 255.0,
            "gpu batch letterbox deviates from cpu by {max_diff}"
        );
    }
}
