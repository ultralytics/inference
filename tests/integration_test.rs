// Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

//! Integration tests for the inference library

use tempfile::tempdir;
#[cfg(any(feature = "coreml", feature = "cuda"))]
use ultralytics_inference::Device;
use ultralytics_inference::InferenceConfig;
#[cfg(any(feature = "coreml", feature = "cuda", feature = "openvino-native"))]
use ultralytics_inference::YOLOModel;
use ultralytics_inference::cli::args::PredictArgs;
use ultralytics_inference::cli::predict::run_prediction;
use ultralytics_inference::task::Task;

/// CLI arguments for an end-to-end run on the bus.jpg sample.
fn predict_args(model: &str, task: Option<Task>, save_json: bool) -> PredictArgs {
    use clap::Parser;
    use ultralytics_inference::cli::args::{Cli, Commands};
    let cli = Cli::parse_from(
        format!(
            "app predict --model {model} --source {BUS} --iou 0.45 --max-det 300 --imgsz 640 \
             --rect false --retina-masks false --save false --verbose false"
        )
        .split_whitespace(),
    );
    let Commands::Predict(args) = cli.command else {
        unreachable!("parsed the predict command");
    };
    PredictArgs {
        task,
        save_json,
        ..args
    }
}

/// The bus.jpg sample shipped in the repo. Models load from the repo root like the unit tests
/// do, so each one downloads once and a `TensorRT` engine cache next to it is reused.
const BUS: &str = "assets/bus.jpg";

/// Runs a native `OpenVINO` export end to end: set `OPENVINO_TEST_MODEL` to a detect model folder
/// from `yolo export format=openvino` and install the `OpenVINO` runtime.
#[cfg(feature = "openvino-native")]
#[test]
#[ignore = "needs an OpenVINO detect export in OPENVINO_TEST_MODEL and the OpenVINO runtime"]
fn test_openvino_model_predicts() {
    let dir = std::env::var("OPENVINO_TEST_MODEL").expect("OPENVINO_TEST_MODEL is not set");
    let mut model = YOLOModel::load(dir).unwrap();
    assert_eq!(model.execution_provider(), "OpenVINO");
    let results = model.predict("assets/bus.jpg").unwrap();
    assert!(results[0].boxes.as_ref().is_some_and(|b| b.len() >= 4));
}

/// Runs a dynamic native `OpenVINO` depth export, which loads pinned to a static shape on two
/// threads and is resampled on the host: set `OPENVINO_TEST_DEPTH_MODEL` to the folder from
/// `yolo export model=yolo26n-depth.pt format=openvino dynamic=True`.
#[cfg(feature = "openvino-native")]
#[test]
#[ignore = "needs a dynamic OpenVINO depth export in OPENVINO_TEST_DEPTH_MODEL and the OpenVINO runtime"]
fn test_openvino_dynamic_depth_model_predicts() {
    let dir =
        std::env::var("OPENVINO_TEST_DEPTH_MODEL").expect("OPENVINO_TEST_DEPTH_MODEL is not set");
    let mut model =
        YOLOModel::load_with_config(dir, InferenceConfig::new().with_threads(2)).unwrap();
    let results = model.predict(BUS).unwrap();
    let depth = results[0].depth.as_ref().expect("a depth map");
    assert_eq!(
        depth.data.shape(),
        [1080, 810],
        "resampled to the image size"
    );
}

/// Reads frames from webcam 0, which CI provides as a `v4l2loopback` device fed a 640x480
/// test pattern by `ffmpeg`.
#[cfg(all(feature = "video", target_os = "linux"))]
#[test]
#[ignore = "needs a 640x480 camera at /dev/video0"]
fn test_webcam_source_reads_frames() {
    use ultralytics_inference::{Source, SourceIterator};

    let frames = SourceIterator::new(Source::from("0")).unwrap().take(5);
    let mut count = 0;
    for (i, frame) in frames.enumerate() {
        let (img, meta) = frame.unwrap();
        assert_eq!((img.width(), img.height()), (640, 480));
        assert_eq!((meta.frame_idx, meta.path.as_str()), (i, "Webcam 0"));
        count += 1;
    }
    assert_eq!(count, 5);
}

/// End-to-end `CoreML` test covering two known regressions:
///
/// 1. **Issue #148 / PR #149**: `GatherElements op: Out of range` during warmup.
///    `CoreML`'s DFL head produces out-of-range gather indices on an all-zeros dummy input.
///
/// 2. **`graph_input_cast_0` crash**: `CoreML` must not rename the ONNX input
///    (e.g. `images`) to an internal cast node that ORT cannot feed. The current
///    `MLProgram` path uses static input shapes and `FastPrediction` to avoid that cast.
#[cfg(feature = "coreml")]
#[test]
#[ignore = "downloads a YOLO model; requires CoreML (macOS only)"]
fn test_coreml_model_loads_and_warms_up() {
    let config = InferenceConfig::new().with_device(Device::CoreMl);
    let mut model =
        YOLOModel::load_with_config("yolo26n.onnx", config).expect("CoreML model should load");

    // warmup() must succeed: graph_input_cast_0 errors are gone (static-shape MLProgram path)
    // and GatherElements out-of-range is tolerated (issue #148 fix).
    model.warmup().expect("CoreML warmup should not fail");
}

#[test]
#[ignore = "downloads a YOLO model and sample image"]
fn test_run_prediction_e2e() {
    let args = PredictArgs {
        source: Some("https://ultralytics.com/images/bus.jpg".to_string()),
        ..predict_args("yolo26n.onnx", None, false)
    };

    run_prediction(&args);
}

#[test]
#[ignore = "downloads the semantic and depth models from GitHub releases; requires network"]
fn test_auto_download_semantic_and_depth_models() {
    let temp_dir = tempdir().expect("temp dir should be created");
    for name in ["yolo26n-sem.onnx", "yolo26n-depth.onnx"] {
        let model_path = temp_dir.path().join(name);
        let result = ultralytics_inference::download::try_download_model(&model_path);
        assert!(
            result.is_ok(),
            "{name} download should succeed: {:?}",
            result.err()
        );
        let size = std::fs::metadata(&model_path).map_or(0, |m| m.len());
        assert!(
            size > 1_000_000,
            "{name} should be a real model (>1 MB), got {size} bytes"
        );
    }
}

#[test]
#[ignore = "downloads a YOLO semantic model and sample image"]
fn test_run_prediction_e2e_semantic() {
    let model_path = "yolo26n-sem.onnx";

    let args = predict_args(model_path, Some(Task::Semantic), false);

    run_prediction(&args);
}

#[test]
#[ignore = "downloads a YOLO semantic model and sample image; writes class-map PNG to runs/"]
fn test_semantic_save_class_map() {
    let model_path = "yolo26n-sem.onnx";

    let args = predict_args(model_path, Some(Task::Semantic), true);

    run_prediction(&args);

    // Verify a results/ dir was created under runs/semantic/predict*/
    let runs_dir = std::path::Path::new("runs").join("semantic");
    assert!(
        runs_dir.exists(),
        "runs/semantic/ should exist after save_json=true for semantic task"
    );
    let results_png_exists = std::fs::read_dir(&runs_dir)
        .ok()
        .into_iter()
        .flatten()
        .filter_map(std::result::Result::ok)
        .any(|predict_dir| predict_dir.path().join("results").join("bus.png").exists());
    assert!(
        results_png_exists,
        "class-map PNG should be written to runs/semantic/predict*/results/bus.png"
    );
}

#[test]
#[ignore = "downloads a YOLO depth model and sample image"]
fn test_run_prediction_e2e_depth() {
    let model_path = "yolo26n-depth.onnx";

    let args = predict_args(model_path, Some(Task::Depth), false);

    run_prediction(&args);
}

#[test]
#[ignore = "downloads a YOLO depth model and sample image; inspects the depth map"]
fn test_depth_results_has_map() {
    use ultralytics_inference::YOLOModel;

    let model_path = "yolo26n-depth.onnx";

    let mut model = YOLOModel::load(model_path).expect("depth model should load");
    assert_eq!(model.task(), Task::Depth);
    // `predict` takes a filesystem path, so fetch the sample image first.
    let source = BUS;
    let results = model.predict(source).expect("prediction should succeed");

    let depth = results[0]
        .depth
        .as_ref()
        .expect("depth task should populate results.depth");
    // Depth map is at original image resolution and holds positive metric values.
    assert_eq!(depth.data.shape().len(), 2);
    let lo = depth.min_depth().expect("valid pixels expected");
    let hi = depth.max_depth().expect("valid pixels expected");
    assert!(lo > 0.0 && hi >= lo, "implausible depth range {lo}-{hi}");
}

#[test]
#[cfg(feature = "annotate")]
#[ignore = "downloads a YOLO depth model and sample image; annotates the depth map"]
fn test_depth_annotation_blends_over_image() {
    use ultralytics_inference::YOLOModel;
    use ultralytics_inference::annotate::{annotate_image, annotate_image_with, load_image};
    use ultralytics_inference::visualizer::color::{Colormap, DepthViz};

    let model_path = "yolo26n-depth.onnx";

    // Pinned to CPU so the assertion is about the annotator, not the build's EPs.
    let cfg = InferenceConfig::new().with_device(ultralytics_inference::Device::Cpu);
    let mut model = YOLOModel::load_with_config(model_path, cfg).expect("depth model should load");
    let source = BUS;
    let results = model.predict(source).expect("prediction should succeed");

    let image = load_image(source).expect("sample image should decode");
    let annotated = annotate_image(&image, &results[0], None);
    // The depth overlay is blended in place, so the annotation keeps the source size
    // (a side-by-side composition would double the width).
    assert_eq!(annotated.width(), image.width());
    assert_eq!(annotated.height(), image.height());
    // Blending at alpha 0.6 must actually change pixels.
    assert_ne!(annotated.to_rgb8().into_raw(), image.to_rgb8().into_raw());
    // At alpha 1 the colorized map replaces the image, so it differs from the blend too.
    let full = annotate_image_with(
        &image,
        &results[0],
        None,
        Colormap::Inferno,
        DepthViz::Metric,
        1.0,
    );
    assert_eq!(
        (full.width(), full.height()),
        (image.width(), image.height())
    );
    assert_ne!(full.to_rgb8().into_raw(), annotated.to_rgb8().into_raw());
}

#[cfg(feature = "cuda")]
#[test]
#[allow(clippy::cast_precision_loss)]
#[ignore = "requires an NVIDIA GPU; downloads a YOLO depth model and sample image"]
fn test_depth_cpu_matches_cuda() {
    use ultralytics_inference::{Device, InferenceConfig, YOLOModel};

    let model_path = "yolo26n-depth.onnx";
    let source = BUS;

    let depth_map = |device: Device| {
        let cfg = InferenceConfig::new().with_device(device);
        let mut model = YOLOModel::load_with_config(model_path, cfg).expect("model should load");
        let results = model.predict(source).expect("prediction should succeed");
        results[0]
            .depth
            .as_ref()
            .expect("depth task should populate results.depth")
            .data
            .clone()
    };

    let cpu = depth_map(Device::Cpu);
    let cuda = depth_map(Device::Cuda(0));
    assert_eq!(cpu.shape(), cuda.shape());
    // Both devices must letterbox identically, so only float/kernel noise remains. A
    // geometry mismatch (padding or resampling) lands orders of magnitude above this.
    let mean_abs = cpu
        .iter()
        .zip(cuda.iter())
        .map(|(a, b)| (a - b).abs())
        .sum::<f32>()
        / cpu.len() as f32;
    assert!(mean_abs < 0.05, "cpu vs cuda depth differs by {mean_abs} m");
}

/// Whether every model in `names` is present or downloadable, so the end-to-end tests below run
/// in CI, which has network, and skip offline instead of letting the CLI exit the test process.
fn models_available(names: &[&str]) -> bool {
    names
        .iter()
        .all(|name| ultralytics_inference::download::try_download_model(name).is_ok())
}

/// Streaming must expose the same pixels and box rows as ordinary prediction, without
/// retaining masks or affecting later calls on the same model.
#[test]
fn test_predict_with_masks() {
    use ultralytics_inference::YOLOModel;

    if !models_available(&["yolo26n-seg.onnx"]) {
        return;
    }
    let mut model = YOLOModel::load("yolo26n-seg.onnx").unwrap();
    let image = image::open(BUS).unwrap();
    let dense = model
        .predict_image(&image, String::new())
        .unwrap()
        .remove(0);
    let boxes = dense.boxes.unwrap().data;
    let masks = dense.masks.unwrap().data;
    assert!(boxes.nrows() > 1);

    let mut seen = 0;
    let streamed = model
        .predict_with_masks(&image, |mask, bbox| {
            assert_eq!(bbox, boxes.row(seen));
            assert_eq!(mask, masks.index_axis(ndarray::Axis(0), seen));
            seen += 1;
        })
        .unwrap();
    assert_eq!(seen, boxes.nrows());
    assert_eq!(streamed.boxes.unwrap().data, boxes);
    assert!(streamed.masks.is_none());
    assert!(
        model.predict_image(&image, String::new()).unwrap()[0]
            .masks
            .is_some()
    );
}

#[test]
fn test_predict_with_masks_rejects_unsupported_configs() {
    use ultralytics_inference::{InferenceError, YOLOModel};

    let image = image::DynamicImage::new_rgb8(64, 48);
    for (name, config) in [
        ("yolo26n.onnx", InferenceConfig::new()),
        ("yolo26n-seg.onnx", InferenceConfig::new().with_tile(640)),
    ] {
        if !models_available(&[name]) {
            continue;
        }
        // Avoid compiling the same CoreML cache entry as test_predict_with_masks in parallel.
        let config = config.with_device(ultralytics_inference::Device::Cpu);
        let mut model = YOLOModel::load_with_config(name, config).unwrap();
        let result = model.predict_with_masks(&image, |_, _| panic!("unexpected mask"));
        assert!(
            matches!(result, Err(InferenceError::ConfigError(_))),
            "{name}"
        );
    }
}

/// The default sources: the OCR command without `--model` or `--source` reads the default images
/// with its default model, saving and printing what it reads, and `predict_default` detects in them.
#[cfg(feature = "annotate")]
#[test]
fn test_default_model_and_images() {
    use ultralytics_inference::download::{DEFAULT_IMAGES, download_images};
    use ultralytics_inference::ocr::{DEFAULT_ORIENTATION, DEFAULT_RECOGNIZER};
    let models = [
        "yolo26n.onnx",
        "yolo26n-text.onnx",
        DEFAULT_RECOGNIZER,
        DEFAULT_ORIENTATION,
    ];
    if !models_available(&models) || download_images(DEFAULT_IMAGES).len() != DEFAULT_IMAGES.len() {
        return;
    }
    run_prediction(&PredictArgs {
        model: None,
        source: None,
        ocr: Some(DEFAULT_RECOGNIZER.to_string()),
        save: true,
        verbose: true,
        ..predict_args("unused", None, false)
    });
    let results = ultralytics_inference::YOLOModel::load("yolo26n.onnx")
        .unwrap()
        .predict_default()
        .unwrap();
    assert_eq!(results.len(), DEFAULT_IMAGES.len());
    assert!(
        results
            .iter()
            .all(|r| r.boxes.as_ref().is_some_and(|b| !b.is_empty()))
    );
}

// The tracking tests below need `track` and `video`, which only the coverage job builds together,
// so the segmentation and ReID models they download stay out of the other jobs.

/// A 800 px tall window of bus.jpg starting at `x` and `width` wide, or a dark frame for `None`.
#[cfg(all(feature = "track", feature = "video", feature = "annotate"))]
fn bus_window(bus: &image::DynamicImage, x: Option<u32>, width: u32) -> image::DynamicImage {
    x.map_or_else(
        || image::DynamicImage::new_rgb8(width, 800),
        |x| bus.crop_imm(x, 100, width, 800),
    )
}

/// Tracks a pan across bus.jpg, with the objects gone for two frames midway, through the `track`
/// command with every tracker on detect, segment and OBB models, and through
/// `YOLOModel::track_image`.
#[cfg(all(feature = "track", feature = "video", feature = "annotate"))]
#[test]
fn test_track_video_with_every_tracker() {
    use image::DynamicImage;
    use ultralytics_inference::YOLOModel;
    use ultralytics_inference::cli::args::TrackArgs;
    use ultralytics_inference::cli::predict::run_tracking;
    use ultralytics_inference::io::VideoWriter;

    if !models_available(&["yolo26n.onnx", "yolo26n-seg.onnx", "yolo26n-text.onnx"]) {
        return;
    }
    let bus = image::open(BUS).unwrap();
    let frames: Vec<DynamicImage> = (0..12u32)
        .map(|i| bus_window(&bus, (!matches!(i, 6 | 7)).then_some(i * 14), 640))
        .collect();

    // The saved video takes the source's name, so a unique one counts this test's saves.
    let dir = tempdir().unwrap();
    let video = dir.path().join("track_e2e_pan.mp4");
    let mut writer = VideoWriter::new(&video, 640, 800, 10.0).unwrap();
    for frame in &frames {
        writer.write_frame(frame).unwrap();
    }
    writer.finish().unwrap();
    let saved = || {
        glob::glob("runs/*/track*/track_e2e_pan.mp4")
            .unwrap()
            .count()
    };
    let before = saved();

    let runs = [
        ("yolo26n.onnx", "botsort", None),
        ("yolo26n.onnx", "bytetrack", None),
        ("yolo26n.onnx", "ocsort", None),
        ("yolo26n.onnx", "deepocsort", None),
        ("yolo26n.onnx", "fasttrack", None),
        ("yolo26n.onnx", "tracktrack", None),
        ("yolo26n.onnx", "ultralytics-tracker", None),
        ("yolo26n-seg.onnx", "bytetrack", None),
        // Text boxes are oriented, and tiles cut each frame into overlapping windows.
        ("yolo26n-text.onnx", "tracktrack", Some(0)),
    ];
    for (model, tracker, tile) in runs {
        run_tracking(&TrackArgs {
            predict: PredictArgs {
                source: Some(video.to_string_lossy().into_owned()),
                imgsz: None,
                tile,
                batch: 2,
                save: true,
                verbose: true,
                line_width: Some(4),
                show_conf: false,
                ..predict_args(model, None, false)
            },
            tracker: tracker.to_string(),
        });
    }
    assert_eq!(saved(), before + runs.len());

    // The library API keeps the bus's track id across the pan and restarts ids after a reset.
    let mut model = YOLOModel::load("yolo26n.onnx").unwrap();
    let bus_id = |model: &mut YOLOModel, frame: &DynamicImage| {
        let results = model
            .track_image(frame, String::new(), "bytetrack")
            .unwrap();
        let boxes = results[0].boxes.as_ref().unwrap();
        boxes
            .cls()
            .iter()
            .position(|&c| (c - 5.0).abs() < 0.5) // COCO class 5 is the bus
            .and_then(|i| boxes.id().map(|ids| ids[i]))
    };
    let ids: Vec<_> = frames[..6].iter().map(|f| bus_id(&mut model, f)).collect();
    assert!(
        ids.iter().all(|&id| id.is_some() && id == ids[0]),
        "{ids:?}"
    );
    model.reset_tracker();
    let results = model.track(BUS, "bytetrack").unwrap();
    let ids = results[0].boxes.as_ref().unwrap().id().unwrap().to_vec();
    assert!(ids.contains(&1.0), "{ids:?}");
}

/// Tracked instance masks: with `retina_masks` each box keeps an original-size mask inside it and
/// the bus's mask fills most of its box; without it the masks stay at the model input size and
/// drawing scales them back onto the bus.
#[cfg(all(feature = "track", feature = "video", feature = "annotate"))]
#[test]
#[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
fn test_tracked_masks_fit_their_boxes() {
    use image::GenericImageView;
    use ultralytics_inference::YOLOModel;

    if !models_available(&["yolo26n-seg.onnx"]) {
        return;
    }
    // 642 px wide, so the letterbox padding is no multiple of the mask stride and the prototypes
    // are upsampled before cropping.
    let frame = bus_window(&image::open(BUS).unwrap(), Some(0), 642);
    let mut seg = YOLOModel::load("yolo26n-seg.onnx").unwrap();
    // A first ByteTrack frame shows every detection with its own box.
    let tracked = seg
        .track_image(&frame, String::new(), "bytetrack")
        .unwrap()
        .remove(0);
    let drawn = ultralytics_inference::annotate::annotate_image(&frame, &tracked, None);
    let (boxes, masks) = (tracked.boxes.unwrap(), tracked.masks.unwrap());
    assert_eq!(masks.data.dim(), (boxes.len(), 800, 642));
    let mut bus_pixel = None;
    for ((mask, xyxy), cls) in masks
        .data
        .outer_iter()
        .zip(boxes.xyxy().outer_iter())
        .zip(boxes.cls())
    {
        let set: Vec<(usize, usize)> = mask
            .indexed_iter()
            .filter(|&(_, &v)| v > 0.0)
            .map(|(i, _)| i)
            .collect();
        let inside = |v: usize, lo: f32, hi: f32| (lo - 2.0..=hi + 2.0).contains(&(v as f32));
        assert_ne!(set.len(), 0);
        assert!(
            set.iter()
                .all(|&(y, x)| inside(x, xyxy[0], xyxy[2]) && inside(y, xyxy[1], xyxy[3]))
        );
        if (cls - 5.0).abs() < 0.5 {
            let area = (xyxy[2] - xyxy[0]) * (xyxy[3] - xyxy[1]);
            assert!(set.len() as f32 > 0.5 * area);
            bus_pixel = Some(set[set.len() / 2]);
        }
    }

    let cfg = InferenceConfig::new().with_retina_masks(false);
    let mut seg = YOLOModel::load_with_config("yolo26n-seg.onnx", cfg).unwrap();
    let result = seg.predict_image(&frame, String::new()).unwrap().remove(0);
    let masks = &result.masks.as_ref().unwrap().data;
    let (count, mask_h, mask_w) = masks.dim();
    assert!(count > 0);
    assert_eq!((mask_h, mask_w), (640, 640));
    let (y, x) = bus_pixel.expect("the bus is segmented");
    let annotated = ultralytics_inference::annotate::annotate_image(&frame, &result, None);
    let (x, y) = (x as u32, y as u32);
    assert_ne!(annotated.get_pixel(x, y), frame.get_pixel(x, y));
    assert_ne!(drawn.get_pixel(x, y), frame.get_pixel(x, y));
}

/// Appearance re-associates: the camera jumps 120 px while the frame is dark, and `TrackTrack`
/// keeps the third person's id only when it also matches by `ReID` features. `BoT-SORT` and
/// `Deep OC-SORT` with `ReID` keep the first two people.
#[cfg(all(feature = "track", feature = "video", feature = "annotate"))]
#[test]
fn test_reid_recovers_a_track_motion_loses() {
    use ultralytics_inference::YOLOModel;

    if !models_available(&["yolo26n.onnx", "yolo26n-reid.onnx"]) {
        return;
    }
    let bus = image::open(BUS).unwrap();
    let frames: Vec<_> = (0..10u32)
        .map(|i| {
            let x = match i {
                0..5 => Some(i * 10),
                5 | 6 => None,
                _ => Some(160 + (i - 7) * 10),
            };
            bus_window(&bus, x, 560)
        })
        .collect();
    let dir = tempdir().unwrap();
    let last_ids = |tracker: &str, with_reid: &str| {
        let yaml = dir.path().join(format!("{tracker}_reid_{with_reid}.yaml"));
        let config = format!("tracker_type: {tracker}\ngmc_method: none\nwith_reid: {with_reid}\n");
        std::fs::write(&yaml, config).unwrap();
        let mut model = YOLOModel::load("yolo26n.onnx").unwrap();
        let mut ids = Vec::new();
        for frame in &frames {
            let results = model
                .track_image(frame, String::new(), yaml.to_str().unwrap())
                .unwrap();
            ids = results[0]
                .boxes
                .as_ref()
                .and_then(|b| b.id().map(|i| i.to_vec()))
                .unwrap_or_default();
        }
        ids
    };
    let (motion, appearance) = (
        last_ids("tracktrack", "False"),
        last_ids("tracktrack", "True"),
    );
    assert!(!motion.contains(&3.0), "{motion:?}");
    assert!(appearance.contains(&3.0), "{appearance:?}");
    // The other appearance trackers keep the first two people across the jump with ReID too.
    for tracker in ["botsort", "deepocsort"] {
        let ids = last_ids(tracker, "True");
        assert!(
            ids.contains(&1.0) && ids.contains(&2.0),
            "{tracker}: {ids:?}"
        );
    }
}

// GPU inference tests. Gated on the `cuda` feature and `#[ignore]`d so they run
// only on the self-hosted GPU CI (via `--include-ignored`), never on hosted
// runners. They auto-download `yolo26n.onnx` and the bus.jpg sample.

/// Loading on `Device::Cuda(0)` registers the CUDA execution provider and warms
/// up without error (warmup runs inside `load_with_config`).
#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires NVIDIA GPU; run on GPU CI"]
fn test_cuda_model_loads_and_warms_up() {
    let config = InferenceConfig::new().with_device(Device::Cuda(0));
    let model = YOLOModel::load_with_config("yolo26n.onnx", config)
        .expect("CUDA model should load and warm up");

    let ep = model.execution_provider();
    assert!(
        ep.to_lowercase().contains("cuda"),
        "expected the CUDA execution provider, got '{ep}'"
    );
}

/// End-to-end CUDA inference on bus.jpg yields at least one detection.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires NVIDIA GPU; run on GPU CI"]
fn test_cuda_predict_bus_has_detections() {
    let config = InferenceConfig::new().with_device(Device::Cuda(0));
    let mut model =
        YOLOModel::load_with_config("yolo26n.onnx", config).expect("CUDA model should load");
    let image = BUS;

    let results = model
        .predict(image)
        .expect("CUDA prediction should succeed");
    let boxes = results
        .first()
        .and_then(|r| r.boxes.as_ref())
        .expect("bus.jpg should produce boxes on CUDA");
    assert!(
        !boxes.is_empty(),
        "expected at least one detection on bus.jpg"
    );
}

/// CUDA and CPU inference produce equivalent detections on the same image.
/// Both sides use the CPU letterbox preprocess (the CUDA model pins
/// `with_cuda_preprocess(false)`, which the `cuda-preprocess` feature otherwise
/// defaults on) so the comparison isolates the inference engines rather than the
/// resize path; the fused GPU preprocess is covered by
/// `test_cuda_preprocess_on_off_parity`.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires NVIDIA GPU; run on GPU CI"]
fn test_cuda_cpu_detection_parity() {
    let image = BUS;

    let mut cuda_model = YOLOModel::load_with_config(
        "yolo26n.onnx",
        InferenceConfig::new()
            .with_device(Device::Cuda(0))
            .with_cuda_preprocess(false),
    )
    .expect("CUDA model should load");
    let cuda = cuda_model.predict(image).expect("CUDA prediction");
    let cuda_boxes = cuda
        .first()
        .and_then(|r| r.boxes.as_ref())
        .expect("CUDA boxes");

    let mut cpu_model = YOLOModel::load_with_config(
        "yolo26n.onnx",
        InferenceConfig::new().with_device(Device::Cpu),
    )
    .expect("CPU model should load");
    let cpu = cpu_model.predict(image).expect("CPU prediction");
    let cpu_boxes = cpu
        .first()
        .and_then(|r| r.boxes.as_ref())
        .expect("CPU boxes");

    // Counts match within one box: NMS can keep/drop a borderline candidate
    // differently under GPU vs CPU rounding.
    let diff = cuda_boxes.len().abs_diff(cpu_boxes.len());
    assert!(
        diff <= 1,
        "detection count mismatch: cuda={}, cpu={}",
        cuda_boxes.len(),
        cpu_boxes.len()
    );

    // Matched leading boxes (sorted by confidence) agree to a couple of pixels.
    for (cb, pb) in cuda_boxes
        .xyxy()
        .outer_iter()
        .zip(cpu_boxes.xyxy().outer_iter())
    {
        for (x, y) in cb.iter().zip(pb.iter()) {
            let d = (x - y).abs();
            assert!(d < 2.0, "box corner differs by {d}px between cuda and cpu");
        }
    }
}

/// The fused GPU preprocess (`cuda-preprocess`) and the CPU preprocess produce
/// equivalent detections through the same CUDA execution provider.
#[cfg(feature = "cuda-preprocess")]
#[test]
#[ignore = "requires NVIDIA GPU; run on GPU CI"]
fn test_cuda_preprocess_on_off_parity() {
    let mut fused = YOLOModel::load_with_config(
        "yolo26n.onnx",
        InferenceConfig::new()
            .with_device(Device::Cuda(0))
            .with_cuda_preprocess(true),
    )
    .expect("model with fused GPU preprocess should load");
    let mut cpu_pre = YOLOModel::load_with_config(
        "yolo26n.onnx",
        InferenceConfig::new()
            .with_device(Device::Cuda(0))
            .with_cuda_preprocess(false),
    )
    .expect("model with CPU preprocess should load");
    for image in [BUS, "assets/zidane.jpg", BUS] {
        let fused_res = fused.predict(image).expect("fused prediction");
        let fused_boxes = fused_res
            .first()
            .and_then(|r| r.boxes.as_ref())
            .expect("fused boxes");
        let cpu_pre_res = cpu_pre.predict(image).expect("cpu-preprocess prediction");
        let cpu_pre_boxes = cpu_pre_res
            .first()
            .and_then(|r| r.boxes.as_ref())
            .expect("cpu-preprocess boxes");

        let diff = fused_boxes.len().abs_diff(cpu_pre_boxes.len());
        assert!(
            diff <= 1,
            "detection count mismatch for {image}: fused={}, cpu-preprocess={}",
            fused_boxes.len(),
            cpu_pre_boxes.len()
        );
    }
}

/// Replaying a `TensorRT` graph must read the current frame, not the image bound at load time.
#[cfg(feature = "cuda-preprocess")]
#[test]
#[ignore = "requires NVIDIA GPU; run on GPU CI"]
fn test_tensorrt_input_changes_between_frames() {
    let mut model = YOLOModel::load_with_config(
        "yolo26n.onnx",
        InferenceConfig::new()
            .with_device(Device::TensorRt(0))
            .with_cuda_preprocess(true),
    )
    .expect("TensorRT model should load");
    let first = model.predict(BUS).expect("first prediction");
    let other = model
        .predict("assets/zidane.jpg")
        .expect("second prediction");
    let again = model.predict(BUS).expect("repeated prediction");
    let boxes = |results: &[ultralytics_inference::Results]| {
        results[0].boxes.as_ref().expect("boxes").xyxy().to_owned()
    };
    let (first, other, again) = (boxes(&first), boxes(&other), boxes(&again));
    assert!(first.nrows() > 0 && other.nrows() > 0);
    assert_ne!(first, other, "different frames must not reuse stale output");
    assert_eq!(first.shape(), again.shape());
    for (a, b) in first.iter().zip(again.iter()) {
        assert!(
            (a - b).abs() < 1.0,
            "repeated frame changed by {}px",
            (a - b).abs()
        );
    }
}
