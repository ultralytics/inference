// Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

//! Tiled inference on large images using overlapping windows.
//!
//! Splits an image into overlapping 640px tiles, runs inference on each tile, and merges the
//! detections back into original image coordinates. Takes an optional image path (defaulting to
//! the downloaded `bus.jpg` sample), then an optional model path (defaulting to `yolo26n.onnx`):
//!
//! ```bash
//! cargo run --example tile
//! cargo run --example tile -- path/to/large_image.jpg
//! cargo run --example tile -- path/to/large_image.jpg yolo26n.onnx
//! ```

use ultralytics_inference::download::{DEFAULT_IMAGES, download_image};
use ultralytics_inference::{Boxes, InferenceConfig, YOLOModel};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let image_path = args
        .next()
        .map_or_else(|| download_image(DEFAULT_IMAGES[0]), Ok)?;
    let model_path = args.next().unwrap_or_else(|| "yolo26n.onnx".to_string());

    // Split into 640px tiles, each sharing 20% with its neighbor (the default `tile_overlap`).
    let config = InferenceConfig::new().with_tile(640);
    let mut model = YOLOModel::load_with_config(&model_path, config)?;

    let results = model.predict(&image_path)?;
    let count = results[0].boxes.as_ref().map_or(0, Boxes::len);
    println!("{image_path}: {count} detections merged across tiles");

    Ok(())
}
