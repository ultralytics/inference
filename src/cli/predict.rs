// Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

use std::path::Path;
use std::process;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::RecvTimeoutError;
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::time::Duration;

#[cfg(feature = "annotate")]
use crate::annotate::{AnnotateOptions, annotate_image_with_options, annotate_texts};
use crate::io::find_next_run_dir;

#[cfg(feature = "visualize")]
use crate::visualizer::Viewer;
#[cfg(feature = "visualize")]
use image::GenericImageView;

use crate::{DISPLAY_NAME, InferenceConfig, Quantization, Results, VERSION, YOLOModel};

use crate::batch::BatchProcessor;
use crate::cli::args::PredictArgs;
#[cfg(feature = "track")]
use crate::cli::args::TrackArgs;
use crate::ocr::{DEFAULT_ORIENTATION, TextRecognizer};
use crate::task::Task;
use crate::{error, verbose, warn};

/// Run the `predict` command end to end.
///
/// Loads (downloading if needed) the model, iterates the source, and prints, annotates, and
/// saves results according to `args`. Errors are reported to stderr and exit the process,
/// since this is the CLI entry point.
pub fn run_prediction(args: &PredictArgs) {
    run(args, None);
}

/// Run the `track` command: [`run_prediction`] with a tracker over the frames, saving to
/// `runs/<task>/track`.
#[cfg(feature = "track")]
pub fn run_tracking(args: &TrackArgs) {
    run(&args.predict, Some(&args.tracker));
}

/// Predict, and track with `tracker` (a tracker name or YAML file) when given.
#[allow(
    clippy::too_many_lines,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation
)]
fn run(args: &PredictArgs, tracker: Option<&str>) {
    let mode = tracker.map_or("predict", |_| "track");
    // Parse arguments - use default model if not specified
    let (model_path, model_is_default) = resolve_model_path(args);
    let source_path = &args.source;
    let save = args.save;
    let save_json = args.save_json;
    #[cfg(feature = "annotate")]
    let draw = AnnotateOptions {
        line_width: args.line_width,
        show_boxes: args.show_boxes,
        show_labels: args.show_labels,
        show_conf: args.show_conf,
        ..AnnotateOptions::default()
    };
    let verbose = args.verbose;
    let batch_size = args.batch as usize;
    let device = parse_device_arg(args.device.as_deref()).unwrap_or_else(|e| {
        error!("{e}");
        process::exit(1);
    });
    #[cfg(feature = "visualize")]
    let mut show = args.show;
    if model_is_default && verbose {
        warn!("'model' argument is missing. Using default '--model={model_path}'.");
    }

    // Load model first so we can determine appropriate default source based on task
    let config = build_inference_config(args, device).unwrap_or_else(|e| {
        error!("{e}");
        process::exit(1);
    });

    let mut model = match YOLOModel::load_with_config(model_path, config) {
        Ok(m) => m,
        Err(e) => {
            error!("Error loading model: {e}");
            process::exit(1);
        }
    };

    // A default model was picked from --task, so only an explicit one can disagree with it.
    if let Some(task) = args.task
        && !model_is_default
        && task != model.task()
    {
        error!(
            "'--task={task}' conflicts with task '{}' detected from model metadata. \
             Provide a model that matches the requested task, or omit --task.",
            model.task()
        );
        process::exit(1);
    }

    #[cfg(feature = "track")]
    let mut tracker = tracker.map(|name| SourceTracker::load(&mut model, name));
    #[cfg(not(feature = "track"))]
    let _ = tracker;

    let mut reader = args.ocr.as_ref().map(|recognizer| {
        TextRecognizer::new(&model, recognizer, DEFAULT_ORIENTATION).unwrap_or_else(|e| {
            error!("Error loading the OCR models: {e}");
            process::exit(1);
        })
    });

    // Determine source
    let source = source_path.as_ref().map_or_else(
        || {
            // Select default images based on model task
            let task = if args.ocr.is_some() {
                Task::Detect
            } else {
                model.task()
            };
            let default_urls = crate::download::default_images(task);

            if verbose {
                warn!(
                    "'source' argument is missing. Using default images: {}",
                    default_urls.join(", ")
                );
            }

            // Download images to current directory (skips if already exists)
            let downloaded_files = crate::download::download_images(default_urls);

            if downloaded_files.is_empty() {
                error!("Failed to download any images");
                process::exit(1);
            }

            // Convert to PathBufs for ImageList
            let paths = downloaded_files
                .into_iter()
                .map(std::path::PathBuf::from)
                .collect();

            crate::source::Source::ImageList(paths)
        },
        |s| crate::source::Source::from(s.as_str()),
    );

    if save_json && model.task() != crate::task::Task::Semantic {
        warn!(
            "--save-json is currently supported only for semantic segmentation; ignoring for task '{}'.",
            model.task()
        );
    }

    // Determine whether we need an incremented predict dir. `--save` always needs one
    // when annotation support is compiled in; semantic class-map export also needs one.
    let need_predict_dir = needs_predict_dir(save, save_json, model.task());

    let save_dir: Option<std::path::PathBuf> = if need_predict_dir {
        let parent_dir = Path::new("runs").join(model.task().as_str());
        let dir = find_next_run_dir(&parent_dir.to_string_lossy(), mode);
        if let Err(e) = crate::io::ensure_dir(Path::new(&dir)) {
            error!("Failed to create save directory '{dir}': {e}");
            process::exit(1);
        }
        Some(std::path::PathBuf::from(dir))
    } else {
        None
    };

    // Per-image semantic class maps go in `<save_dir>/results/<stem>.png`.
    let results_dir: Option<std::path::PathBuf> = save_dir.as_ref().and_then(|d| {
        if !needs_results_dir(save_json, model.task()) {
            return None;
        }
        let dir = d.join("results");
        if let Err(e) = crate::io::ensure_dir(&dir) {
            error!(
                "Failed to create results directory '{}': {e}",
                dir.display()
            );
            process::exit(1);
        }
        Some(dir)
    });

    #[cfg(not(feature = "annotate"))]
    if save {
        warn!(
            "--save requires the 'annotate' feature. Compile with --features annotate to enable saving."
        );
    }

    let precision = precision_label(model.quantize());
    let device_str = provider_label(model.execution_provider());
    let (engine, runtime) = match model.execution_provider() {
        "OpenVINO" => ("OpenVINO", "OpenVINO Runtime".to_owned()),
        provider => ("ONNX", format!("ONNX Runtime {provider}")),
    };
    println!("{DISPLAY_NAME} {VERSION} 🚀 Rust {engine} {precision} {device_str}");
    println!("Using {runtime}");

    let imgsz = model.imgsz();
    verbose!(
        "{} summary: {} classes, imgsz=({}, {})",
        model.metadata().model_name(),
        model.num_classes(),
        imgsz.0,
        imgsz.1
    );
    verbose!("");

    // Source is already initialized above
    let is_video = source.is_video();
    #[cfg(feature = "track")]
    if let Some(t) = &mut tracker {
        t.tracker.set_still(!is_video);
        model.track_conf_for(&t.tracker);
    }
    #[cfg(not(feature = "video"))]
    if is_video {
        warn!(
            "Video source detected but video support is not enabled. Please compile with '--features video'"
        );
        process::exit(1);
    }

    // Only the count is used below; keeping the results would pin every frame's image.
    let mut result_count = 0usize;
    let mut total_preprocess = 0.0;
    let mut total_inference = 0.0;
    let mut total_postprocess = 0.0;
    let mut last_inference_shape = (0, 0);

    #[cfg(feature = "visualize")]
    let mut viewer: Option<Viewer> = None;

    // Initialize ResultSaver if saving is enabled
    #[cfg(feature = "annotate")]
    let mut result_saver = save_dir
        .as_ref()
        .filter(|_| save)
        .map(|d| crate::io::SaveResults::new(d.clone(), args.save_frames));
    #[cfg(not(feature = "annotate"))]
    let result_saver: Option<crate::io::SaveResults> = None;

    // A webcam keeps capturing while inference runs, so like Ultralytics it keeps only the
    // latest frame for inference instead of blocking until the capture buffer overflows or
    // handing inference a stale queued frame.
    let webcam = matches!(source, crate::source::Source::Webcam(_));
    // The latest webcam frame inference has not taken yet, and whether the source has ended.
    let latest = Arc::new((Mutex::new((None, false)), Condvar::new()));

    // Create a bounded channel for pipelined processing
    // Buffer size 2x batch size ensures we can decode the next batch while processing current one
    let channel_capacity = batch_size * 2;
    let (sender, receiver) = std::sync::mpsc::sync_channel(channel_capacity);

    // Spawn producer thread for frame decoding
    let slot = Arc::clone(&latest);
    std::thread::spawn(move || {
        match crate::source::SourceIterator::new(source) {
            Ok(iter) => {
                for item in iter {
                    if webcam {
                        if Arc::strong_count(&slot) == 1 {
                            break; // Consumer finished, stop capturing
                        }
                        slot.0.lock().unwrap_or_else(PoisonError::into_inner).0 = Some(item);
                        slot.1.notify_one();
                    } else if sender.send(item).is_err() {
                        break; // Receiver dropped, stop decoding
                    }
                }
            }
            Err(e) => {
                error!("Error initializing source in thread: {e}");
            }
        }
        slot.0.lock().unwrap_or_else(PoisonError::into_inner).1 = true;
        slot.1.notify_one();
    });
    // Both waits wake up to check `STOP`, so Ctrl+C still ends a run whose source has stalled.
    let tick = Duration::from_millis(100);
    let frames = std::iter::from_fn(move || {
        if !webcam {
            loop {
                match receiver.recv_timeout(tick) {
                    Err(RecvTimeoutError::Timeout) if !STOP.load(Ordering::Relaxed) => {}
                    item => return item.ok(),
                }
            }
        }
        let (lock, ready) = &*latest;
        let mut state = lock.lock().unwrap_or_else(PoisonError::into_inner);
        while state.0.is_none() && !state.1 && !STOP.load(Ordering::Relaxed) {
            (state, _) = ready
                .wait_timeout(state, tick)
                .unwrap_or_else(PoisonError::into_inner);
        }
        state.0.take()
    });

    STOP.store(false, Ordering::Relaxed);
    stop_on_ctrl_c(true);

    // Use BatchProcessor for centralized batch management
    {
        let mut batch_processor = BatchProcessor::new(
            &mut model,
            batch_size,
            |batch_results: Vec<Vec<Results>>,
             images: &[image::DynamicImage],
             paths: &[String],
             metas: &[crate::source::SourceMeta]| {
                for (results, (meta, (image_path, img))) in batch_results
                    .into_iter()
                    .zip(metas.iter().zip(paths.iter().zip(images.iter())))
                {
                    #[cfg(feature = "track")]
                    let results = match &mut tracker {
                        Some(t) => {
                            t.update(image_path, (meta.fps, !is_video, meta.frame_idx), results)
                        }
                        None => results,
                    };
                    for result in results {
                        let texts = reader.as_mut().map(|r| {
                            r.read(img, &result).unwrap_or_else(|e| {
                                error!("OCR failed: {e}");
                                Vec::new()
                            })
                        });
                        // Get image dimensions from result
                        let inference_shape = result.inference_shape();
                        last_inference_shape =
                            (inference_shape.0 as usize, inference_shape.1 as usize);

                        if crate::logging::is_verbose() {
                            let frames = meta
                                .total_frames
                                .map_or_else(|| "?".to_string(), |n| n.to_string());
                            let position = if is_video {
                                format!("video 1/1 (frame {}/{frames})", meta.frame_idx + 1)
                            } else {
                                format!("image {}/{frames}", meta.frame_idx + 1)
                            };
                            let read = texts.as_ref().map_or_else(String::new, |t| {
                                let words: Vec<&str> = t.iter().map(|t| t.text.as_str()).collect();
                                format!(" ({})", words.join(" "))
                            });
                            verbose!(
                                "{position} {image_path}: {}x{} {}{read}, {:.1}ms",
                                inference_shape.0,
                                inference_shape.1,
                                result.detection_summary(),
                                result.speed.inference.unwrap_or(0.0)
                            );
                        }

                        if let Some(ref cdir) = results_dir
                            && let Some(ref sm) = result.semantic_mask
                        {
                            let stem =
                                semantic_output_stem(image_path, meta.frame_idx, meta.total_frames);
                            let out_path = cdir.join(format!("{stem}.png"));
                            let (h, w) = (sm.data.shape()[0] as u32, sm.data.shape()[1] as u32);
                            let max_id = sm.data.iter().copied().max().unwrap_or(0);
                            let saved = if max_id > 255 {
                                // Class IDs exceed 8-bit range; save as 16-bit grayscale PNG.
                                warn!(
                                    "Semantic class IDs exceed 255 (max={max_id}); saving 16-bit PNG: {}",
                                    out_path.display()
                                );
                                image::ImageBuffer::<image::Luma<u16>, Vec<u16>>::from_raw(
                                    w,
                                    h,
                                    sm.data.iter().copied().collect(),
                                )
                                .map(|img| img.save(&out_path))
                            } else {
                                image::GrayImage::from_raw(
                                    w,
                                    h,
                                    sm.data.iter().map(|&v| v as u8).collect(),
                                )
                                .map(|img| img.save(&out_path))
                            };
                            if let Some(Err(e)) = saved {
                                error!(
                                    "Failed to save semantic mask '{}': {e}",
                                    out_path.display()
                                );
                            }
                        }

                        // Annotate once for both the saved file and the window.
                        #[cfg(feature = "annotate")]
                        let wanted = save;
                        #[cfg(feature = "visualize")]
                        let wanted = wanted || show;
                        #[cfg(feature = "annotate")]
                        let annotated = wanted.then(|| {
                            texts.as_ref().map_or_else(
                                || annotate_image_with_options(img, &result, &draw),
                                |t| annotate_texts(img, t, &draw),
                            )
                        });

                        #[cfg(feature = "visualize")]
                        if show {
                            let (orig_w, orig_h) = img.dimensions();
                            let view_width = orig_w as usize;
                            let view_height = orig_h as usize;

                            if let Some(ref v) = viewer
                                && (v.width != view_width || v.height != view_height)
                            {
                                viewer = None;
                            }

                            if viewer.is_none() {
                                // No display (headless, SSH without forwarding) must not kill a
                                // run whose inference already succeeded: warn once, then carry on
                                // without the window, like an unreadable input is skipped.
                                match Viewer::new(DISPLAY_NAME, view_width, view_height) {
                                    Ok(v) => viewer = Some(v),
                                    Err(e) => {
                                        warn!(
                                            "Cannot open a display window ({e}). Continuing without --show."
                                        );
                                        show = false;
                                    }
                                }
                            }

                            if let Some(ref mut v) = viewer
                                && let Some(annotated) = &annotated
                            {
                                // Images stay up briefly. Q, Esc or closing the window ends
                                // the run, like the `q` key in Ultralytics.
                                let open = v.update(annotated).unwrap_or(true)
                                    && (is_video
                                        || v.wait(Duration::from_millis(200)).unwrap_or(true));
                                if !open {
                                    STOP.store(true, Ordering::Relaxed);
                                }
                            }
                        }

                        #[cfg(feature = "annotate")]
                        if let Some(saver) = &mut result_saver
                            && let Some(annotated) = annotated
                            && let Err(e) = saver.save_owned(is_video, meta, annotated)
                        {
                            error!("Failed to save result: {e}");
                        }

                        total_preprocess += result.speed.preprocess.unwrap_or(0.0);
                        total_inference += result.speed.inference.unwrap_or(0.0);
                        total_postprocess += result.speed.postprocess.unwrap_or(0.0);
                        result_count += 1;
                    }
                }
            },
        );

        // Main thread: consume frames from channel and run inference. One unreadable file must
        // not abandon the rest of the source, so skip it and carry on like Ultralytics does.
        let (mut read, mut skipped) = (0usize, 0usize);
        for item in frames {
            if STOP.load(Ordering::Relaxed) {
                break;
            }
            let (img, meta) = match item {
                Ok(val) => val,
                Err(e) => {
                    error!("Error reading source: {e}");
                    skipped += 1;
                    continue;
                }
            };
            read += 1;
            batch_processor.add(img, meta.path.clone(), meta);
        }
        batch_processor.flush();
        // Like Ultralytics, a source with nothing to predict on is an error, not an empty run.
        if read == 0 && !STOP.load(Ordering::Relaxed) {
            error!(
                "No images or videos found in '{}'",
                source_path.as_deref().unwrap_or_default()
            );
            process::exit(1);
        }
        if skipped > 0 {
            warn!("Skipped {skipped} unreadable input(s) in the source");
        }
    }

    if let Some(saver) = result_saver
        && let Err(e) = saver.finish()
    {
        error!("Failed to finish saving: {e}");
    }
    stop_on_ctrl_c(false);

    // Print speed summary with inference tensor shape (after letterboxing)
    let num_results = result_count.max(1) as f64;
    verbose!(
        "Speed: {:.1}ms preprocess, {:.1}ms inference, {:.1}ms postprocess per image at shape ({}, 3, {}, {})",
        total_preprocess / num_results,
        total_inference / num_results,
        total_postprocess / num_results,
        batch_size,
        last_inference_shape.0,
        last_inference_shape.1
    );

    // Print save directory if --save was used
    #[cfg(feature = "annotate")]
    if let Some(ref dir) = save_dir {
        verbose!("Results saved to {}", dir.display());
    }

    // Print footer
    verbose!("💡 Learn more at https://docs.ultralytics.com/modes/{mode}");
}

/// The tracker of the `track` command, which starts over on each new video or image like
/// Ultralytics.
#[cfg(feature = "track")]
struct SourceTracker {
    tracker: crate::tracker::Tracker,
    /// The video or image the tracks belong to.
    source: Option<String>,
    /// The index of the last frame tracked, to count the frames a webcam skipped.
    frame_idx: usize,
}

#[cfg(feature = "track")]
impl SourceTracker {
    /// Load the tracker `name` for `model` and have `model` add the loose result it needs,
    /// exiting when the task has no boxes or the tracker cannot be loaded.
    fn load(model: &mut YOLOModel, name: &str) -> Self {
        if !model.task().has_boxes() {
            error!(
                "Task '{}' doesn't support tracking, valid tasks are detect, segment, pose, obb",
                model.task()
            );
            process::exit(1);
        }
        let tracker = crate::tracker::TrackerConfig::load(name)
            .and_then(|c| crate::tracker::Tracker::new(c, model))
            .unwrap_or_else(|e| {
                error!("{e}");
                process::exit(1);
            });
        model.loose_iou = tracker.loose_iou(model.metadata());
        model.track_features = tracker.uses_features();
        Self {
            tracker,
            source: None,
            frame_idx: 0,
        }
    }

    /// Track the results of a frame of `source`, followed by its loose result when there is one.
    fn update(
        &mut self,
        source: &str,
        (fps, still, frame_idx): (Option<f32>, bool, usize),
        mut results: Vec<Results>,
    ) -> Vec<Results> {
        if self.source.as_deref() == Some(source) {
            self.tracker
                .set_gap(frame_idx.saturating_sub(self.frame_idx));
        } else {
            self.tracker.reset();
            self.tracker.set_fps(fps.unwrap_or(0.0));
            self.tracker.set_still(still);
            self.source = Some(source.to_owned());
        }
        self.frame_idx = frame_idx;
        let loose = results.drain(1..).next();
        if let Some(result) = results.first_mut()
            && let Err(e) = self.tracker.update(result, loose.as_ref())
        {
            error!("Tracking failed: {e}");
        }
        results
    }
}

/// Resolve the model path from `--model`, falling back to the task's default nano model.
///
/// Returns the path and whether it came from the fallback (the caller downloads defaults).
fn resolve_model_path(args: &PredictArgs) -> (String, bool) {
    let model_is_default = args.model.is_none();
    let model_path = args.model.clone().unwrap_or_else(|| {
        if args.ocr.is_some() {
            "yolo26n-text.onnx".to_owned()
        } else {
            args.task.unwrap_or(Task::Detect).default_model()
        }
    });
    (model_path, model_is_default)
}

fn parse_device_arg(device: Option<&str>) -> Result<Option<crate::Device>, String> {
    device
        .map(|d| d.parse().map_err(|e| format!("Invalid device '{d}': {e}")))
        .transpose()
}

/// Build an [`InferenceConfig`] from the parsed CLI arguments.
///
/// Optional arguments (`--imgsz`, `--device`, `--classes`) are only applied when present,
/// so unset flags keep the [`InferenceConfig`] defaults. An empty `--classes` list is
/// ignored rather than treated as "match nothing".
fn build_inference_config(
    args: &PredictArgs,
    device: Option<crate::Device>,
) -> Result<InferenceConfig, String> {
    let mut config = InferenceConfig::new()
        .with_confidence(args.conf)
        .with_iou(args.iou)
        .with_batch(args.batch as usize)
        .with_half(args.half)
        .with_save_frames(args.save_frames)
        .with_rect(args.rect)
        .with_retina_masks(args.retina_masks)
        .with_max_det(args.max_det);

    if let Some(quantize) = args.quantize {
        config = config.with_quantize(quantize);
    }
    config.normalize_precision();

    if let Some(sz) = args.imgsz {
        config = config.with_imgsz(sz, sz);
    }

    if let Some(tile) = args.tile {
        config = config.with_tile(tile);
    }
    config = config.with_tile_overlap(args.tile_overlap);

    if let Some(d) = device {
        config = config.with_device(d);
    }

    if let Some(classes_str) = &args.classes {
        let classes = crate::cli::args::parse_classes(classes_str)
            .map_err(|e| format!("Error parsing classes: {e}"))?;
        if !classes.is_empty() {
            config = config.with_classes(classes);
        }
    }

    Ok(config)
}

/// Set by Ctrl+C or a closed viewer to stop reading the source, so queued saves and the video
/// trailer still finish.
static STOP: AtomicBool = AtomicBool::new(false);

/// While `on`, the first Ctrl+C sets [`STOP`] instead of killing the process, like the `finally`
/// that releases the video writers in Ultralytics, and a second one exits. Off restores the
/// handler that was there before.
#[allow(unsafe_code)]
fn stop_on_ctrl_c(on: bool) {
    #[cfg(unix)]
    {
        use std::sync::atomic::AtomicUsize;
        const SIGINT: i32 = 2;
        static PREV: AtomicUsize = AtomicUsize::new(0); // SIG_DFL
        // SAFETY: the libc signature with `sighandler_t` as an address, so the `SIG_DFL` (0) and
        // `SIG_IGN` (1) sentinels round-trip; both calls are async-signal-safe.
        unsafe extern "C" {
            safe fn signal(signum: i32, handler: usize) -> usize;
        }
        extern "C" fn handle(_: i32) {
            STOP.store(true, Ordering::Relaxed);
            signal(SIGINT, 0);
        }
        if on {
            PREV.store(
                signal(SIGINT, handle as extern "C" fn(i32) as usize),
                Ordering::Relaxed,
            );
        } else {
            signal(SIGINT, PREV.load(Ordering::Relaxed));
        }
    }
    #[cfg(windows)]
    {
        // SAFETY: the kernel32 signature; std always links kernel32.
        unsafe extern "system" {
            safe fn SetConsoleCtrlHandler(
                handler: Option<extern "system" fn(u32) -> i32>,
                add: i32,
            ) -> i32;
        }
        extern "system" fn handle(_: u32) -> i32 {
            i32::from(!STOP.swap(true, Ordering::Relaxed))
        }
        SetConsoleCtrlHandler(Some(handle), i32::from(on));
    }
}

/// Whether a `runs/<task>/predictN` directory is needed for this run.
///
/// Without the `annotate` feature there is nothing to save but the semantic class maps,
/// so `save` is ignored.
fn needs_predict_dir(save: bool, save_json: bool, task: Task) -> bool {
    #[cfg(feature = "annotate")]
    {
        save || needs_results_dir(save_json, task)
    }
    #[cfg(not(feature = "annotate"))]
    {
        let _ = save;
        needs_results_dir(save_json, task)
    }
}

fn needs_results_dir(save_json: bool, task: Task) -> bool {
    save_json && task == Task::Semantic
}

const fn precision_label(quantize: Option<Quantization>) -> &'static str {
    match quantize {
        Some(Quantization::Int8) => "INT8",
        Some(Quantization::Fp16) => "FP16",
        Some(Quantization::Fp32) | None => "FP32",
        Some(Quantization::W8a16) => "W8A16",
        Some(Quantization::W8a32) => "W8A32",
    }
}

/// Map an ONNX Runtime execution provider name to its display label, e.g. `"CoreML"`.
///
/// Falls back to `"CPU"` for unrecognized providers.
fn provider_label(provider: &str) -> &'static str {
    let provider = provider.to_ascii_lowercase();
    if provider.contains("coreml") {
        "CoreML"
    } else if provider.contains("cuda") {
        "CUDA"
    } else if provider.contains("tensorrt") {
        "TensorRT"
    } else if provider.contains("directml") {
        "DirectML"
    } else if provider.contains("rocm") {
        "ROCm"
    } else if provider.contains("migraphx") {
        "MIGraphX"
    } else if provider.contains("openvino") {
        "OpenVINO"
    } else {
        "CPU"
    }
}

/// File stem for a semantic class-map PNG.
///
/// A single image keeps its own stem; every other source appends the zero-padded frame
/// index so directory, glob, and video runs stay ordered and collision-free.
fn semantic_output_stem(image_path: &str, frame_idx: usize, total_frames: Option<usize>) -> String {
    let base_stem = std::path::Path::new(image_path)
        .file_stem()
        .map_or_else(|| "frame".to_owned(), |s| s.to_string_lossy().into_owned());
    if total_frames == Some(1) {
        base_stem
    } else {
        format!("{base_stem}_{frame_idx:06}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn predict_args() -> PredictArgs {
        PredictArgs {
            model: None,
            task: None,
            source: None,
            conf: InferenceConfig::DEFAULT_CONF,
            iou: InferenceConfig::DEFAULT_IOU,
            max_det: InferenceConfig::DEFAULT_MAX_DET,
            imgsz: None,
            rect: InferenceConfig::DEFAULT_RECT,
            tile: None,
            tile_overlap: InferenceConfig::DEFAULT_TILE_OVERLAP,
            retina_masks: InferenceConfig::default().retina_masks,
            ocr: None,
            batch: 1,
            quantize: InferenceConfig::DEFAULT_QUANTIZE,
            half: false,
            save: InferenceConfig::DEFAULT_SAVE,
            save_frames: InferenceConfig::DEFAULT_SAVE_FRAMES,
            save_json: false,
            show: false,
            show_labels: true,
            show_conf: true,
            show_boxes: true,
            line_width: None,
            device: None,
            verbose: true,
            classes: None,
        }
    }

    #[test]
    fn test_resolve_model_path_uses_detect_default() {
        let args = predict_args();

        let (model_path, model_is_default) = resolve_model_path(&args);

        assert_eq!(model_path, "yolo26n.onnx");
        assert!(model_is_default);
    }

    #[test]
    fn test_resolve_model_path_uses_task_default() {
        let args = PredictArgs {
            task: Some(Task::Semantic),
            ..predict_args()
        };

        let (model_path, model_is_default) = resolve_model_path(&args);

        assert_eq!(model_path, "yolo26n-sem.onnx");
        assert!(model_is_default);
    }

    #[test]
    fn test_resolve_model_path_keeps_explicit_model() {
        let args = PredictArgs {
            model: Some("custom.onnx".to_string()),
            task: Some(Task::Pose),
            ..predict_args()
        };

        let (model_path, model_is_default) = resolve_model_path(&args);

        assert_eq!(model_path, "custom.onnx");
        assert!(!model_is_default);
    }

    #[test]
    fn test_parse_device_arg() {
        assert_eq!(parse_device_arg(None).unwrap(), None);
        assert_eq!(
            parse_device_arg(Some("cuda:2")).unwrap(),
            Some(crate::Device::Cuda(2))
        );

        let err = parse_device_arg(Some("neural")).unwrap_err();
        assert!(err.contains("Invalid device 'neural'"));
        assert!(err.contains("Unknown device: neural"));
    }

    #[test]
    fn test_build_inference_config_from_cli_args() {
        let args = PredictArgs {
            conf: 0.42,
            iou: 0.55,
            max_det: 77,
            imgsz: Some(512),
            rect: false,
            tile: Some(320),
            tile_overlap: 0.3,
            retina_masks: true,
            ocr: None,
            batch: 4,
            quantize: Some(Quantization::Fp16),
            half: false,
            save_frames: true,
            classes: Some("[0, 2, 5]".to_string()),
            ..predict_args()
        };

        let config = build_inference_config(&args, Some(crate::Device::Npu)).unwrap();

        assert!((config.confidence_threshold - 0.42).abs() < f32::EPSILON);
        assert!((config.iou_threshold - 0.55).abs() < f32::EPSILON);
        assert_eq!(config.max_det, 77);
        assert_eq!(config.imgsz, Some((512, 512)));
        assert_eq!(config.batch, Some(4));
        assert_eq!(config.quantize, Some(Quantization::Fp16));
        assert_eq!(config.device, Some(crate::Device::Npu));
        assert!(config.save_frames);
        assert_eq!(config.tile, Some(320));
        assert!((config.tile_overlap - 0.3).abs() < f32::EPSILON);
        assert!(config.retina_masks);
        assert!(!config.rect);
        assert_eq!(config.classes, Some(vec![0, 2, 5]));
    }

    #[test]
    fn test_build_inference_config_maps_deprecated_half() {
        let config = build_inference_config(
            &PredictArgs {
                half: true,
                ..predict_args()
            },
            None,
        )
        .unwrap();
        assert_eq!(config.quantize, Some(Quantization::Fp16));

        let config = build_inference_config(
            &PredictArgs {
                quantize: Some(Quantization::Fp32),
                half: true,
                ..predict_args()
            },
            None,
        )
        .unwrap();
        assert_eq!(config.quantize, Some(Quantization::Fp32));
    }

    #[test]
    fn test_build_inference_config_ignores_empty_class_filter() {
        let args = PredictArgs {
            classes: Some("[]".to_string()),
            ..predict_args()
        };

        let config = build_inference_config(&args, None).unwrap();

        assert!(config.classes.is_none());
    }

    #[test]
    fn test_build_inference_config_rejects_invalid_classes() {
        let args = PredictArgs {
            classes: Some("0,truck".to_string()),
            ..predict_args()
        };

        let err = build_inference_config(&args, None).unwrap_err();

        assert!(err.contains("Error parsing classes"));
        assert!(err.contains("Invalid class ID 'truck'"));
    }

    #[test]
    fn test_default_images_are_task_specific() {
        assert_eq!(
            crate::download::default_images(Task::Detect),
            crate::download::DEFAULT_IMAGES
        );
        assert_eq!(
            crate::download::default_images(Task::Segment),
            crate::download::DEFAULT_IMAGES
        );
        assert_eq!(
            crate::download::default_images(Task::Obb),
            &[crate::download::DEFAULT_OBB_IMAGE]
        );
    }

    #[test]
    fn test_predict_dir_needed_for_saves_and_semantic_json() {
        assert!(needs_predict_dir(false, true, Task::Semantic));
        assert!(!needs_predict_dir(false, true, Task::Detect));
        assert!(needs_results_dir(true, Task::Semantic));
        assert!(!needs_results_dir(true, Task::Segment));
        assert!(!needs_results_dir(false, Task::Semantic));

        #[cfg(feature = "annotate")]
        assert!(needs_predict_dir(true, false, Task::Detect));

        #[cfg(not(feature = "annotate"))]
        assert!(!needs_predict_dir(true, false, Task::Detect));
    }

    #[test]
    fn test_precision_and_provider_labels() {
        assert_eq!(precision_label(None), "FP32");
        assert_eq!(precision_label(Some(Quantization::Fp16)), "FP16");
        assert_eq!(precision_label(Some(Quantization::Int8)), "INT8");
        assert_eq!(provider_label("CoreMLExecutionProvider"), "CoreML");
        assert_eq!(provider_label("CUDAExecutionProvider"), "CUDA");
        assert_eq!(provider_label("TensorrtExecutionProvider"), "TensorRT");
        assert_eq!(provider_label("TensorRTExecutionProvider"), "TensorRT");
        assert_eq!(provider_label("DirectMLExecutionProvider"), "DirectML");
        assert_eq!(provider_label("ROCmExecutionProvider"), "ROCm");
        assert_eq!(provider_label("OpenVINOExecutionProvider"), "OpenVINO");
        assert_eq!(provider_label("CPUExecutionProvider"), "CPU");
    }

    #[test]
    fn test_semantic_output_stem_single_image_and_frames() {
        assert_eq!(
            semantic_output_stem("images/bus.jpg", 0, Some(1)),
            "bus".to_string()
        );
        assert_eq!(
            semantic_output_stem("stream", 42, Some(100)),
            "stream_000042".to_string()
        );
        assert_eq!(
            semantic_output_stem("", 3, None),
            "frame_000003".to_string()
        );
    }
}
