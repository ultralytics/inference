// Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

//! Batch inference over a directory, glob, or image source with `BatchProcessor`.
//!
//! Takes an optional source path (defaulting to `assets/`), then an optional model path
//! (defaulting to `yolo26n.onnx`). Run it:
//!
//! ```bash
//! cargo run --example batch
//! cargo run --example batch -- path/to/images/
//! cargo run --example batch -- "path/to/images/*.jpg" yolo26n.onnx
//! ```

use ultralytics_inference::batch::BatchProcessor;
use ultralytics_inference::{Boxes, InferenceConfig, Source, SourceIterator, YOLOModel};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    const BATCH_SIZE: usize = 4;

    let mut args = std::env::args().skip(1);
    let source = args.next().unwrap_or_else(|| "assets".to_string());
    let model_path = args.next().unwrap_or_else(|| "yolo26n.onnx".to_string());

    let config = InferenceConfig::new().with_batch(BATCH_SIZE);
    let mut model = YOLOModel::load_with_config(&model_path, config)?;

    let mut total_detections = 0usize;
    let mut total_images = 0usize;

    // Buffer incoming frames up to BATCH_SIZE and process each full batch in the callback.
    {
        let mut processor =
            BatchProcessor::new(&mut model, BATCH_SIZE, |results, _images, paths, _metas| {
                for (path, per_image) in paths.iter().zip(&results) {
                    let count: usize = per_image
                        .iter()
                        .filter_map(|r| r.boxes.as_ref())
                        .map(Boxes::len)
                        .sum();
                    println!("{path}: {count} detections");
                    total_detections += count;
                    total_images += 1;
                }
            });

        for frame in SourceIterator::new(Source::from(source.as_str()))? {
            let (image, meta) = frame?;
            processor.add(image, meta.path.clone(), meta);
        }

        // Process any remaining images in the final partial batch.
        processor.flush();
    }

    println!("Processed {total_images} images, {total_detections} total detections");

    Ok(())
}
