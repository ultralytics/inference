// Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

//! Scene text OCR: detect text regions with YOLO26-Text and read them with `PaddleOCR`.
//!
//! Takes an optional image path (defaulting to the downloaded `bus.jpg` sample), then an optional recognizer
//! model name or path (defaulting to `PP-OCRv6_medium_rec.onnx`). Run it (auto-downloads the
//! detector, recognizer, and orientation classifier on first use):
//!
//! ```bash
//! cargo run --example ocr
//! cargo run --example ocr -- path/to/sign.jpg
//! cargo run --example ocr -- path/to/sign.jpg korean_PP-OCRv5_mobile_rec.onnx
//! ```

use ultralytics_inference::YOLOModel;
use ultralytics_inference::download::{DEFAULT_IMAGES, download_image};
use ultralytics_inference::ocr::{DEFAULT_ORIENTATION, DEFAULT_RECOGNIZER, TextRecognizer};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let image_path = args
        .next()
        .map_or_else(|| download_image(DEFAULT_IMAGES[0]), Ok)?;
    let recognizer = args
        .next()
        .unwrap_or_else(|| DEFAULT_RECOGNIZER.to_string());

    // Load the text detector and its companion PaddleOCR recognizer and orientation classifier.
    let mut model = YOLOModel::load("yolo26n-text.onnx")?;
    let mut ocr = TextRecognizer::new(&model, &recognizer, DEFAULT_ORIENTATION)?;

    let image = image::open(&image_path)?;
    let results = model.predict_image(&image, image_path)?;

    // Texts are returned in reading order along with their recognition confidence and corners.
    let texts = ocr.read(&image, &results[0])?;
    println!("Found {} text regions", texts.len());
    for item in &texts {
        let coords: Vec<String> = item
            .polygon
            .iter()
            .map(|[x, y]| format!("({x:.0},{y:.0})"))
            .collect();
        println!(
            "  {:?} {:.2} (det {:.2}) [{}]",
            item.text,
            item.confidence,
            item.detection_confidence,
            coords.join(" ")
        );
    }

    Ok(())
}
