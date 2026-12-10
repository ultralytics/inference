// Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

//! Run inference on a video and write the annotated frames to an MP4 file.
//!
//! Requires the `annotate` and `video` features. Takes an optional video path or URL (defaulting
//! to a sample video), an optional output path (defaulting to `output.mp4`), and an optional
//! model path (defaulting to `yolo26n.onnx`):
//!
//! ```bash
//! cargo run --example video --features annotate,video
//! cargo run --example video --features annotate,video -- path/to/video.mp4 output.mp4
//! cargo run --example video --features annotate,video -- path/to/video.mp4 output.mp4 yolo26n.onnx
//! ```

use ultralytics_inference::annotate::annotate_image;
use ultralytics_inference::io::VideoWriter;
use ultralytics_inference::{Source, SourceIterator, YOLOModel};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let video = args.next().unwrap_or_else(|| {
        "https://github.com/ultralytics/assets/releases/download/v0.0.0/solutions_ci_demo.mp4"
            .into()
    });
    let output = args.next().unwrap_or_else(|| "output.mp4".to_string());
    let model_path = args.next().unwrap_or_else(|| "yolo26n.onnx".to_string());

    let mut model = YOLOModel::load(&model_path)?;
    let mut writer: Option<VideoWriter> = None;
    let mut frames = 0usize;

    for frame in SourceIterator::new(Source::from(video.as_str()))? {
        let (image, meta) = frame?;
        let results = model.predict_image(&image, meta.path)?;
        let annotated = if let Some(result) = results.first() {
            annotate_image(&image, result, None)
        } else {
            image
        };

        // Open the encoder on the first frame once the decoded dimensions and FPS are known.
        let out = match &mut writer {
            Some(w) => w,
            None => writer.insert(VideoWriter::new(
                &output,
                annotated.width() as usize,
                annotated.height() as usize,
                meta.fps.unwrap_or(30.0),
            )?),
        };
        out.write_frame(&annotated)?;
        frames += 1;
    }

    if let Some(writer) = writer {
        writer.finish()?;
        println!("Saved {frames} annotated frames to {output}");
    }

    Ok(())
}
