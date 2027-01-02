// Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

//! Model downloading utilities.
//!
//! This module provides functionality to automatically download YOLO models
//! from Ultralytics GitHub releases when they are not found locally.

use std::fs::{self, File};
use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use crate::error::{InferenceError, Result};

const ASSETS_BASE_URL: &str = "https://github.com/ultralytics/assets/releases/download/v8.4.0";

/// YOLO Model families, sizes, and variants supported for auto-download.
const MODEL_FAMILIES: &[&str] = &["yolo26", "yolo11", "yolov8"];
const MODEL_SIZES: &[&str] = &["n", "s", "m", "l", "x"];
const MODEL_VARIANTS: &[&str] = &["", "-seg", "-pose", "-obb", "-cls"];
/// Variants only available for the yolo26 family.
const YOLO26_ONLY_VARIANTS: &[&str] = &["-sem", "-depth", "-text", "-reid"];
/// Scripts of the `PaddleOCR` PP-OCRv5 language recognizers, `{script}_PP-OCRv5_mobile_rec.onnx`.
const OCR_LANGUAGES: &[&str] = &[
    "arabic",
    "cyrillic",
    "devanagari",
    "el",
    "en",
    "eslav",
    "korean",
    "latin",
    "ta",
    "te",
    "th",
];

/// Every auto-downloadable model filename, as the cross product of family, size, and variant.
///
/// `-sem`, `-depth`, `-text` and `-reid` are only emitted for the `yolo26` family, followed by the
/// `PaddleOCR` models that read text and its language recognizers.
fn downloadable_models() -> Vec<String> {
    MODEL_FAMILIES
        .iter()
        .flat_map(|family| {
            let extra: &[&str] = if *family == "yolo26" {
                YOLO26_ONLY_VARIANTS
            } else {
                &[]
            };
            MODEL_SIZES.iter().flat_map(move |size| {
                MODEL_VARIANTS
                    .iter()
                    .chain(extra.iter())
                    .map(move |variant| format!("{family}{size}{variant}.onnx"))
            })
        })
        .chain(
            [
                crate::ocr::DEFAULT_RECOGNIZER,
                crate::ocr::DEFAULT_ORIENTATION,
            ]
            .map(String::from),
        )
        .chain(
            OCR_LANGUAGES
                .iter()
                .map(|script| format!("{script}_PP-OCRv5_mobile_rec.onnx")),
        )
        .collect()
}

/// Human-readable summary of the supported families, sizes, and variants for error messages.
fn supported_models_help() -> String {
    let variants_display = [
        "detect",
        "-seg",
        "-sem (yolo26 only)",
        "-depth (yolo26 only)",
        "-cls",
        "-pose",
        "-obb",
        "-text (yolo26 only, OBB text detectors for --ocr)",
        "-reid (yolo26 only, appearance features for tracking)",
    ];
    let sizes_display = MODEL_SIZES.join(", ");
    let variants_joined = variants_display.join(", ");

    let family_lines: Vec<String> = MODEL_FAMILIES
        .iter()
        .map(|f| format!("    {f:<8} sizes: [{sizes_display}]  variants: [{variants_joined}]"))
        .collect();

    format!(
        "Auto-download is supported for:\n{}\n\n  Usage:\n    ultralytics-inference predict --model yolo26n\n    ultralytics-inference predict --model yolo26n.onnx",
        family_lines.join("\n")
    )
}

const DEFAULT_BUS_IMAGE_URL: &str = "https://ultralytics.com/images/bus.jpg";
const DEFAULT_ZIDANE_IMAGE_URL: &str = "https://ultralytics.com/images/zidane.jpg";
const DEFAULT_BOATS_IMAGE_URL: &str = "https://ultralytics.com/images/boats.jpg";

/// Default image URLs for detection, segmentation, semantic, depth, classification, and pose tasks.
pub const DEFAULT_IMAGES: &[&str] = &[DEFAULT_BUS_IMAGE_URL, DEFAULT_ZIDANE_IMAGE_URL];

/// Default image URL for OBB (Oriented Bounding Box) tasks.
pub const DEFAULT_OBB_IMAGE: &str = DEFAULT_BOATS_IMAGE_URL;

/// Default image URLs for a `task` model: the boats image for OBB, otherwise [`DEFAULT_IMAGES`].
pub(crate) const fn default_images(task: crate::task::Task) -> &'static [&'static str] {
    match task {
        crate::task::Task::Obb => &[DEFAULT_OBB_IMAGE],
        _ => DEFAULT_IMAGES,
    }
}

const CONNECT_TIMEOUT: u64 = 30;
const READ_TIMEOUT: u64 = 300;
const MAX_RETRIES: u32 = 3;
const RETRY_BASE_DELAY_SECS: u64 = 2;
const BAR_WIDTH: usize = 12;
const MIN_UPDATE_INTERVAL: f64 = 0.1;

fn format_bytes(bytes: f64) -> String {
    for (unit, factor) in [
        ("GB", 1_073_741_824.0_f64),
        ("MB", 1_048_576.0),
        ("KB", 1024.0),
    ] {
        if bytes >= factor {
            return format!("{:.1}{unit}", bytes / factor);
        }
    }
    format!("{bytes:.0}B")
}

#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn format_time(seconds: f64) -> String {
    if seconds < 60.0 {
        format!("{seconds:.1}s")
    } else if seconds < 3600.0 {
        format!("{}:{:04.1}", (seconds / 60.0) as u32, seconds % 60.0)
    } else {
        format!(
            "{}:{:02}:{:04.1}",
            (seconds / 3600.0) as u32,
            ((seconds % 3600.0) / 60.0) as u32,
            seconds % 60.0
        )
    }
}

#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]
fn generate_bar(progress: f64, width: usize) -> String {
    let filled = ((progress * width as f64) as usize).min(width);
    format!("{}{}", "━".repeat(filled), "─".repeat(width - filled))
}

/// Render one progress line, e.g. `Downloading …: 42% ━━━──── 4.2MB/10MB 1.1MB/s 3.8s`.
///
/// The percentage and bar are dropped when the server sent no `content-length`
/// (`total_size == 0`), so the same line serves the in-flight updates and the final one.
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]
fn progress_line(downloaded: u64, total_size: u64, elapsed: f64) -> String {
    let rate = if elapsed > 0.0 {
        downloaded as f64 / elapsed
    } else {
        0.0
    };
    let done = format_bytes(downloaded as f64);
    let speed = format_bytes(rate);
    let time = format_time(elapsed);
    if total_size == 0 {
        return format!("  {done} {speed}/s {time}");
    }
    let progress = (downloaded as f64 / total_size as f64).min(1.0);
    format!(
        "  {:>3}% {} {done}/{} {speed}/s {time}",
        (progress * 100.0) as u8,
        generate_bar(progress, BAR_WIDTH),
        format_bytes(total_size as f64),
    )
}

/// Whether a download error is worth retrying: timeouts, I/O errors, and 5xx responses.
const fn is_transient(e: &ureq::Error) -> bool {
    match e {
        ureq::Error::Timeout(_) | ureq::Error::Io(_) => true,
        ureq::Error::StatusCode(c) => *c >= 500,
        _ => false,
    }
}

/// Unique sibling `<name>.part.<pid>.<nanos>` of `dest`, so an interrupted or concurrent
/// download never leaves a truncated file at `dest` itself.
pub(crate) fn part_path(dest: &Path) -> PathBuf {
    dest.with_file_name(format!(
        "{}.part.{}.{}",
        dest.file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("download"),
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .subsec_nanos()
    ))
}

/// Build an HTTP agent using the system TLS stack with download timeouts.
pub(crate) fn http_agent() -> ureq::Agent {
    let config = ureq::Agent::config_builder()
        .timeout_connect(Some(Duration::from_secs(CONNECT_TIMEOUT)))
        .timeout_recv_body(Some(Duration::from_secs(READ_TIMEOUT)))
        .tls_config(
            ureq::tls::TlsConfig::builder()
                .provider(ureq::tls::TlsProvider::NativeTls)
                .build(),
        )
        .build();
    ureq::Agent::new_with_config(config)
}

/// Download a file from URL to the specified path with progress bar and retry.
///
/// Retries up to `MAX_RETRIES` times on transient failures with exponential backoff.
/// Permanent errors (4xx, filesystem) are returned immediately without retrying.
/// Uses a temp file and atomic rename to prevent corrupted partial downloads.
#[allow(clippy::too_many_lines, clippy::large_stack_arrays)]
pub(crate) fn download_file(url: &str, dest: &Path) -> Result<()> {
    let mut last_err = InferenceError::ModelLoadError(String::new());
    if let Some(dir) = dest.parent() {
        std::fs::create_dir_all(dir)?;
    }

    let agent = http_agent();

    for attempt in 1..=MAX_RETRIES {
        // An error paired with whether retrying the download could help.
        let fail = |msg: String, transient: bool| (InferenceError::ModelLoadError(msg), transient);
        let temp_path = part_path(dest);
        let attempt_result: std::result::Result<(), (InferenceError, bool)> = (|| {
            let response = agent.get(url).call().map_err(|e| {
                let msg = match &e {
                    ureq::Error::Timeout(_) => {
                        format!("Connection timed out while downloading {url}")
                    }
                    ureq::Error::Io(io_err) => format!("Network error downloading {url}: {io_err}"),
                    _ => format!("Failed to download {url}: {e}"),
                };
                fail(msg, is_transient(&e))
            })?;

            let total_size: u64 = response
                .headers()
                .get("content-length")
                .and_then(|v| v.to_str().ok())
                .and_then(|s| s.parse().ok())
                .unwrap_or(0);

            let _ = fs::remove_file(&temp_path);

            let mut downloaded: u64 = 0;
            let start_time = Instant::now();
            eprintln!("Downloading {url} to '{}'", dest.display());
            {
                let mut writer = BufWriter::new(File::create(&temp_path).map_err(|e| {
                    fail(
                        format!("Failed to create temp file {}: {e}", temp_path.display()),
                        false,
                    )
                })?);
                let mut reader = response.into_body().into_reader();
                let mut buffer = [0u8; 65536];
                let mut last_update = Instant::now();

                loop {
                    let bytes_read = reader
                        .read(&mut buffer)
                        .map_err(|e| fail(format!("Failed to read from network: {e}"), true))?;
                    if bytes_read == 0 {
                        break;
                    }
                    writer
                        .write_all(&buffer[..bytes_read])
                        .map_err(|e| fail(format!("Failed to write to temp file: {e}"), false))?;
                    downloaded += bytes_read as u64;

                    let now = Instant::now();
                    if now.duration_since(last_update).as_secs_f64() < MIN_UPDATE_INTERVAL {
                        continue;
                    }
                    last_update = now;

                    let elapsed = start_time.elapsed().as_secs_f64();
                    eprint!("\r\x1b[K{}", progress_line(downloaded, total_size, elapsed));
                    std::io::stderr().flush().ok();
                }
                writer
                    .flush()
                    .map_err(|e| fail(format!("Failed to flush temp file: {e}"), false))?;
                // The writer closes here so the rename below works on every platform.
            }

            let elapsed = start_time.elapsed().as_secs_f64();
            eprintln!("\r\x1b[K{}", progress_line(downloaded, total_size, elapsed));

            // Models, archives and fonts are binary, and the only text images (ASCII PNM) start
            // with a header `image` knows, so a short text body that is not an image is an error
            // page sent with a success status, as GitHub release downloads sometimes do. It is
            // retried instead of saved.
            if downloaded <= 4096
                && let Ok(body) = fs::read(&temp_path)
                && let Ok(text) = std::str::from_utf8(&body)
                && !text.contains('\0')
                && image::guess_format(&body).is_err()
            {
                return Err(fail(
                    format!(
                        "{url} sent a {downloaded} byte text page instead of the file: {}",
                        text.trim()
                    ),
                    true,
                ));
            }

            // A concurrent download that already placed the file counts as success.
            if let Err(e) = fs::rename(&temp_path, dest)
                && !dest.exists()
            {
                return Err(fail(
                    format!("Failed to move downloaded file to {}: {e}", dest.display()),
                    false,
                ));
            }
            Ok(())
        })();
        // The temp file is gone after a successful rename; any failure leaves it behind.
        let _ = fs::remove_file(&temp_path);

        match attempt_result {
            Ok(()) => return Ok(()),
            Err((e, false)) => return Err(e),
            Err((e, true)) => {
                last_err = e;
                if attempt < MAX_RETRIES {
                    let delay = RETRY_BASE_DELAY_SECS * (1 << (attempt - 1));
                    eprintln!(
                        "Download attempt {attempt}/{MAX_RETRIES} failed: {last_err}. Retrying in {delay}s..."
                    );
                    std::thread::sleep(Duration::from_secs(delay));
                }
            }
        }
    }

    Err(last_err)
}

/// Append `.onnx` to extensionless paths and normalize case-variant extensions (e.g. `.ONNX`).
/// Paths with any other extension (e.g. `.pt`) are returned unchanged.
fn normalize_model_path(path: &Path) -> PathBuf {
    match path.extension().and_then(|e| e.to_str()) {
        None => {
            let stem = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
            path.with_file_name(format!("{stem}.onnx"))
        }
        Some(e) if e.eq_ignore_ascii_case("onnx") && e != "onnx" => {
            let stem = path.file_stem().and_then(|n| n.to_str()).unwrap_or("");
            path.with_file_name(format!("{stem}.onnx"))
        }
        _ => path.to_path_buf(),
    }
}

/// Resolve a model path, downloading it if it matches a known downloadable model.
///
/// An existing file at the normalized path (e.g. `yolo26n.onnx` for `yolo26n`) is reused as is.
/// Supports all `YOLO26`, `YOLO11`, and `YOLOv8` ONNX models across sizes (n/s/m/l/x) and
/// task variants (detect, segment, semantic, depth, classify, pose, obb).
/// Every supported file resolves to `{ASSETS_BASE_URL}/{filename}`.
///
/// # Errors
///
/// Returns an error if the model name is not in the supported list, or if the download fails.
pub fn try_download_model<P: AsRef<Path>>(path: P) -> Result<PathBuf> {
    let path = path.as_ref();
    let normalized = normalize_model_path(path);
    if normalized.is_file() {
        return Ok(normalized);
    }
    if normalized.exists() {
        return Err(InferenceError::ModelLoadError(format!(
            "'{}' exists but is not a model file",
            normalized.display()
        )));
    }

    let filename = normalized
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("");

    let models = downloadable_models();
    if !models.iter().any(|m| m == filename) {
        return Err(InferenceError::ModelLoadError(format!(
            "Model file not found: {}\n\n{}",
            path.display(),
            supported_models_help(),
        )));
    }

    download_file(&format!("{ASSETS_BASE_URL}/{filename}"), &normalized)?;
    Ok(normalized)
}

/// Download an image from a URL to the current directory.
/// Skips download if the file already exists.
///
/// # Errors
/// Returns an error if the download fails or file I/O errors occur.
pub fn download_image(url: &str) -> Result<String> {
    let filename = url.rsplit('/').next().unwrap_or("image.jpg");
    let dest = Path::new(filename);

    if !dest.exists() {
        download_file(url, dest)?;
    }

    Ok(std::path::absolute(dest).map_or_else(
        |_| filename.to_string(),
        |p| p.to_string_lossy().into_owned(),
    ))
}

/// Download multiple images from URLs to the current directory.
/// Skips files that already exist.
#[must_use]
pub fn download_images(urls: &[&str]) -> Vec<String> {
    urls.iter()
        .filter_map(|url| download_image(url).ok())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_unknown_model_returns_error() {
        let result = try_download_model("unknown_model.onnx");
        assert!(result.is_err());
        let err = result.unwrap_err().to_string();
        assert!(err.contains("Model file not found"));
    }

    /// A missing release asset is a permanent error: it fails without leaving a file behind.
    #[test]
    #[ignore = "requests a missing GitHub release asset; requires network"]
    fn test_missing_asset_fails_without_leaving_a_file() {
        let dir = tempfile::tempdir().unwrap();
        let dest = dir.path().join("missing.onnx");
        assert!(download_file(&format!("{ASSETS_BASE_URL}/missing.onnx"), &dest).is_err());
        assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 0);
    }

    /// Serve `body` with a success status for `times` requests on a local port.
    fn serve(body: impl AsRef<[u8]> + Send + 'static, times: usize) -> String {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        std::thread::spawn(move || {
            for mut stream in listener.incoming().take(times).flatten() {
                let body = body.as_ref();
                let _ = stream.read(&mut [0u8; 1024]);
                let head = format!(
                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    body.len()
                );
                let _ = stream.write_all([head.as_bytes(), body].concat().as_slice());
            }
        });
        format!("http://{addr}")
    }

    /// A short text page sent with a success status is retried and never saved.
    #[test]
    fn test_text_page_is_not_saved() {
        let url = format!(
            "{}/yolo26n.onnx",
            serve("error page\n", MAX_RETRIES as usize)
        );
        let dir = tempfile::tempdir().unwrap();
        let err = download_file(&url, &dir.path().join("yolo26n.onnx")).unwrap_err();
        assert!(
            err.to_string()
                .contains("11 byte text page instead of the file: error page"),
            "{err}"
        );
        assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 0);
    }

    /// A small ASCII PNM image is text too, and is saved like any other image.
    #[test]
    fn test_ascii_pnm_is_saved() {
        let pnm = "P1\n2 2\n0 1\n1 0\n";
        let url = format!("{}/tiny.pbm", serve(pnm, 1));
        let dir = tempfile::tempdir().unwrap();
        let dest = dir.path().join("tiny.pbm");
        download_file(&url, &dest).unwrap();
        assert_eq!(fs::read_to_string(&dest).unwrap(), pnm);
        assert_eq!(image::open(&dest).unwrap().width(), 2);
    }

    /// An image URL source loads a file above ureq's default 10 MB body limit.
    #[test]
    fn test_large_image_url_loads() {
        let mut bmp = std::io::Cursor::new(Vec::new());
        image::DynamicImage::new_rgb8(2000, 2000)
            .write_to(&mut bmp, image::ImageFormat::Bmp)
            .unwrap();
        let url = format!("{}/large.bmp", serve(bmp.into_inner(), 1));
        let mut images = crate::source::SourceIterator::new(url.as_str().into()).unwrap();
        assert_eq!(images.next().unwrap().unwrap().0.width(), 2000);
    }

    #[test]
    fn test_normalize_model_path() {
        // no extension -> append .onnx
        assert_eq!(
            normalize_model_path(Path::new("yolo26n")),
            PathBuf::from("yolo26n.onnx")
        );
        // already .onnx -> unchanged
        assert_eq!(
            normalize_model_path(Path::new("yolo26n.onnx")),
            PathBuf::from("yolo26n.onnx")
        );
        // case-variant .ONNX -> normalized to .onnx
        assert_eq!(
            normalize_model_path(Path::new("yolo26n.ONNX")),
            PathBuf::from("yolo26n.onnx")
        );
        // unrelated extension -> preserved as-is (will fail name check later)
        assert_eq!(
            normalize_model_path(Path::new("yolo26n.pt")),
            PathBuf::from("yolo26n.pt")
        );
    }

    #[test]
    fn test_format_bytes() {
        assert_eq!(format_bytes(500.0), "500B");
        assert_eq!(format_bytes(1024.0), "1.0KB");
        assert_eq!(format_bytes(1_048_576.0), "1.0MB");
        assert_eq!(format_bytes(1_073_741_824.0), "1.0GB");
    }

    #[test]
    fn test_format_time() {
        assert_eq!(format_time(5.5), "5.5s");
        assert_eq!(format_time(65.0), "1:05.0");
        // >= 3600s switches to the H:MM:SS.s layout.
        assert!(format_time(3661.5).starts_with("1:01:"));
    }

    #[test]
    fn test_generate_bar() {
        assert_eq!(generate_bar(0.0, 10), "──────────");
        assert_eq!(generate_bar(1.0, 10), "━━━━━━━━━━");
        assert_eq!(generate_bar(0.5, 10), "━━━━━─────");
        // progress > 1.0 never exceeds the bar width.
        assert_eq!(generate_bar(2.0, 6), "━━━━━━");
    }

    #[test]
    fn test_progress_line() {
        // With content-length: percentage, bar, transferred/total, and rate.
        let line = progress_line(5 * 1_048_576, 10 * 1_048_576, 2.0);
        assert!(line.contains(" 50% "), "{line}");
        assert!(line.contains("5.0MB/10.0MB"), "{line}");
        assert!(line.contains("2.5MB/s"), "{line}");
        assert!(line.contains('━') && line.contains('─'), "{line}");

        // A server that sent no content-length drops the percentage and the bar.
        let line = progress_line(1024, 0, 1.0);
        assert!(!line.contains('%'), "{line}");
        assert!(!line.contains('━') && !line.contains('─'), "{line}");
        assert_eq!(line.trim(), "1.0KB 1.0KB/s 1.0s");

        // Zero elapsed must not divide by zero, and an overshooting server clamps at 100%.
        assert!(progress_line(1024, 0, 0.0).contains("0B/s"), "zero elapsed");
        assert!(progress_line(20, 10, 1.0).contains("100%"), "overshoot");
    }

    #[test]
    fn test_downloadable_models_membership() {
        let models = downloadable_models();
        assert!(models.iter().any(|m| m == "yolo26n.onnx"));
        assert!(models.iter().any(|m| m == "yolo11n-seg.onnx"));
        assert!(models.iter().any(|m| m == "yolov8n.onnx"));
        // `-sem` and `-depth` are yolo26-only variants.
        assert!(models.iter().any(|m| m == "yolo26n-sem.onnx"));
        assert!(models.iter().any(|m| m == "yolo26n-depth.onnx"));
        assert!(models.iter().any(|m| m == "yolo26x-text.onnx"));
        assert!(models.iter().any(|m| m == crate::ocr::DEFAULT_RECOGNIZER));
        assert!(!models.iter().any(|m| m == "yolo11n-text.onnx"));
    }

    #[test]
    fn test_supported_models_help_text() {
        let help = supported_models_help();
        assert!(help.contains("Auto-download is supported for:"));
        assert!(help.contains("yolo26"));
    }
}
