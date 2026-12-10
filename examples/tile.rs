// Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

//! Tiled inference on large images using overlapping windows.
//!
//! Splits an image into overlapping 640px tiles, runs inference on each tile, and merges the
//! detections back into original image coordinates. Takes an optional image path (defaulting to
//! `assets/bus.jpg`), then an optional model path (defaulting to `yolo26n.onnx`):
//!
//! ```bash
//! cargo run --example tile
//! cargo run --example tile -- path/to/large_image.jpg
//! cargo run --example tile -- path/to/large_image.jpg yolo26n.onnx
//! ```

use ultralytics_inference::{InferenceConfig, YOLOModel};

#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let image_path = args.next().unwrap_or_else(|| "assets/bus.jpg".to_string());
    let model_path = args.next().unwrap_or_else(|| "yolo26n.onnx".to_string());

    // Configure overlapping 640px tiles with 20% overlap between neighbors.
    let config = InferenceConfig::new().with_tile(640).with_tile_overlap(0.2);
    let mut model = YOLOModel::load_with_config(&model_path, config)?;

    let results = model.predict(&image_path)?;

    for result in &results {
        let Some(boxes) = &result.boxes else { continue };
        println!("Found {} detections", boxes.len());
        let xyxy = boxes.xyxy();
        for i in 0..boxes.len() {
            let cls = boxes.cls()[i] as usize;
            let conf = boxes.conf()[i];
            let name = result.names.get(&cls).map_or("unknown", String::as_str);
            let b = xyxy.row(i);
            println!(
                "  {name} {conf:.2} [{:.1} {:.1} {:.1} {:.1}]",
                b[0], b[1], b[2], b[3]
            );
        }
    }

    Ok(())
}
