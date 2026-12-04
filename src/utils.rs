// Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

//! Utility functions for the inference library

use wide::f32x8;

/// Calculate `IoU` (Intersection over Union) between two bounding boxes
///
/// # Arguments
///
/// * `box1` - First bounding box [x1, y1, x2, y2]
/// * `box2` - Second bounding box [x1, y1, x2, y2]
///
/// # Returns
///
/// `IoU` value between 0.0 and 1.0
#[must_use]
pub(crate) fn calculate_iou(box1: &[f32; 4], box2: &[f32; 4]) -> f32 {
    let x1 = box1[0].max(box2[0]);
    let y1 = box1[1].max(box2[1]);
    let x2 = box1[2].min(box2[2]);
    let y2 = box1[3].min(box2[3]);

    let intersection = ((x2 - x1).max(0.0)) * ((y2 - y1).max(0.0));

    let area1 = (box1[2] - box1[0]) * (box1[3] - box1[1]);
    let area2 = (box2[2] - box2[0]) * (box2[3] - box2[1]);
    let union = area1 + area2 - intersection;

    if union > 0.0 {
        intersection / union
    } else {
        0.0
    }
}

/// Calculate parameters for the covariance matrix of an oriented bounding box
fn get_covariance_params(w: f32, h: f32, angle: f32) -> (f32, f32, f32) {
    let a = w.powi(2) / 12.0;
    let b = h.powi(2) / 12.0;

    let cos = angle.cos();
    let sin = angle.sin();
    let cos2 = cos.powi(2);
    let sin2 = sin.powi(2);

    let a_val = b.mul_add(sin2, a * cos2);
    let b_val = b.mul_add(cos2, a * sin2);
    let c_val = (a - b) * cos * sin;

    (a_val, b_val, c_val)
}

/// Calculate `ProbIoU` (Probabilistic `IoU`) between two oriented bounding boxes
///
/// This metric uses the Hellinger distance between 2D Gaussian distributions
/// to estimate the `IoU` of rotated bounding boxes. It is used in Ultralytics
/// OBB models for NMS.
///
/// It provides a differentiable and robust overlap metric for oriented boxes
/// where standard Polygon `IoU` can be unstable or computationally expensive.
///
/// # Arguments
///
/// * `box1` - [cx, cy, w, h, angle]
/// * `box2` - [cx, cy, w, h, angle]
///
/// # Returns
///
/// `ProbIoU` value between 0.0 and 1.0
#[must_use]
pub fn calculate_probiou(box1: &[f32; 5], box2: &[f32; 5]) -> f32 {
    probiou_prepared(&ProbIouBox::new(box1), &ProbIouBox::new(box2))
}

/// A rotated box reduced to the terms [`probiou_prepared`] needs.
///
/// The covariance `(a, b, c)` and its determinant depend only on one box, but
/// [`calculate_probiou`] recomputed them for both boxes of every pair, putting four trig
/// calls inside an O(n^2) loop. Building this once per box moves that work to O(n).
#[derive(Clone, Copy)]
struct ProbIouBox {
    x: f32,
    y: f32,
    a: f32,
    b: f32,
    c: f32,
    /// `a * b - c^2`, clamped at zero for the `t3` denominator.
    det: f32,
}

impl ProbIouBox {
    fn new(b: &[f32; 5]) -> Self {
        let (a, bb, c) = get_covariance_params(b[2], b[3], b[4]);
        Self {
            x: b[0],
            y: b[1],
            a,
            b: bb,
            c,
            det: a.mul_add(bb, -c.powi(2)).max(0.0),
        }
    }
}

/// [`calculate_probiou`] over two boxes whose covariance terms are already computed.
fn probiou_prepared(p1: &ProbIouBox, p2: &ProbIouBox) -> f32 {
    let eps = 1e-7;

    let (a1, b1, c1) = (p1.a, p1.b, p1.c);
    let (a2, b2, c2) = (p2.a, p2.b, p2.c);
    let (x1, y1, x2, y2) = (p1.x, p1.y, p2.x, p2.y);

    let denom = (a1 + a2).mul_add(b1 + b2, -(c1 + c2).powi(2) + eps);

    let t1 = ((a1 + a2).mul_add((y1 - y2).powi(2), (b1 + b2) * (x1 - x2).powi(2)) / denom) * 0.25;

    let t2 = (((c1 + c2) * (x2 - x1) * (y1 - y2)) / denom) * 0.5;

    let t3_num = (a1 + a2).mul_add(b1 + b2, -(c1 + c2).powi(2));
    let t3_den = 4.0f32.mul_add((p1.det * p2.det).sqrt(), eps);
    let t3 = (t3_num / t3_den + eps).ln() * 0.5;

    let bd = (t1 + t2 + t3).clamp(eps, 100.0);
    let hd = (1.0 - (-bd).exp() + eps).sqrt();

    1.0 - hd
}

/// Box indices by descending score, with any NaN last. `total_cmp` alone would rank a positive
/// NaN above every finite score, letting it suppress a valid overlapping box of the same class;
/// testing `is_nan` first processes every real score before the NaNs.
fn score_order<T>(boxes: &[(T, f32, usize)]) -> Vec<usize> {
    let mut indices: Vec<usize> = (0..boxes.len()).collect();
    indices.sort_by(|&a, &b| {
        boxes[a]
            .1
            .is_nan()
            .cmp(&boxes[b].1.is_nan())
            .then_with(|| boxes[b].1.total_cmp(&boxes[a].1))
    });
    indices
}

/// Per-class Non-Maximum Suppression (NMS) for filtering overlapping detections
///
/// Only suppresses boxes within the same class, matching Ultralytics behavior.
///
/// # Arguments
///
/// * `boxes` - Vector of bounding boxes with scores and class IDs [(bbox, score, `class_id`)]
/// * `iou_threshold` - `IoU` threshold for suppression
///
/// # Returns
///
/// Indices of boxes to keep, at most `max_det` of them. Suppression stops once `max_det`
/// boxes are kept, since going on would only order boxes that get discarded: on a full
/// `8400`-prediction head that is the difference between roughly 26 ms and 2 ms.
#[must_use]
pub fn nms_per_class(
    boxes: &[([f32; 4], f32, usize)],
    iou_threshold: f32,
    max_det: usize,
) -> Vec<usize> {
    // `max_det == 0` is reachable through `with_max_det(0)` and `--max-det 0`, and the cap
    // below is only checked after a box is pushed, so it has to be rejected up front.
    if boxes.is_empty() || max_det == 0 {
        return vec![];
    }
    let indices = score_order(boxes);
    let mut keep = vec![];
    let mut suppressed = vec![false; boxes.len()];
    for (pos, &i) in indices.iter().enumerate() {
        if suppressed[i] {
            continue;
        }
        keep.push(i);
        if keep.len() >= max_det {
            break;
        }
        for &j in &indices[pos + 1..] {
            if !suppressed[j]
                && boxes[j].2 == boxes[i].2
                && calculate_iou(&boxes[i].0, &boxes[j].0) > iou_threshold
            {
                suppressed[j] = true;
            }
        }
    }
    keep
}

/// Rotated Per-class Non-Maximum Suppression (NMS) using `ProbIoU`
///
/// This function performs NMS specifically for Oriented Bounding Boxes (OBB).
/// Instead of standard `IoU`, it uses `ProbIoU` (Hellinger distance) to determine overlap,
/// which correctly handles the rotation angle of the boxes. Like Ultralytics, it runs Fast-NMS:
/// a box overlapping any higher-scoring box of its class is dropped, even one that was dropped
/// itself.
///
/// Every pair is first tested, eight at a time, against a bound that rules out an overlap above
/// the threshold: the `ProbIoU` distance is at least `|d|^2 / (4 * trace)` of the summed
/// covariances, and the overlap exceeds the threshold only when that distance is below
/// `-ln(1 - (1 - iou_threshold)^2)`. The bound ignores the `1e-7` stabilizers in
/// [`probiou_prepared`], which only matter for tiny or degenerate boxes, so pairs whose summed
/// covariance determinant is below 1 (boxes of about 2 px or less) and thresholds of 0.99 and
/// above always take the full computation.
///
/// # Arguments
///
/// * `boxes` - Vector of rotated bounding boxes: [cx, cy, w, h, angle], score, `class_id`
/// * `iou_threshold` - `IoU` threshold for suppression
///
/// # Returns
///
/// Indices of boxes to keep, at most `max_det` of them (see [`nms_per_class`]).
#[must_use]
pub fn nms_rotated_per_class(
    boxes: &[([f32; 5], f32, usize)],
    iou_threshold: f32,
    max_det: usize,
) -> Vec<usize> {
    if boxes.is_empty() || max_det == 0 {
        return vec![];
    }
    // 1% margin over the bound so float rounding in the full computation cannot matter.
    let gap = 1.0 - iou_threshold;
    let limit = f32x8::splat(if iou_threshold < 0.99 {
        -gap.mul_add(-gap, 1.0).ln() * 4.04
    } else {
        f32::INFINITY
    });
    let order = score_order(boxes);
    let n = order.len();
    let prepared: Vec<ProbIouBox> = order
        .iter()
        .map(|&i| ProbIouBox::new(&boxes[i].0))
        .collect();
    // One padded column per term, so any 8 boxes from `i + 1` on load as one vector.
    let column = |term: fn(&ProbIouBox) -> f32| {
        let mut v: Vec<f32> = prepared.iter().map(term).collect();
        v.resize(n + 8, 0.0);
        v
    };
    let terms: [fn(&ProbIouBox) -> f32; 5] = [|p| p.x, |p| p.y, |p| p.a, |p| p.b, |p| p.c];
    let [xs, ys, avs, bvs, cvs] = terms.map(column);
    let lanes = |v: &[f32], j: usize| f32x8::new(std::array::from_fn(|k| v[j + k]));

    let mut keep = vec![];
    let mut suppressed = vec![false; n];
    for i in 0..n {
        if !suppressed[i] {
            keep.push(order[i]);
            // Callers cap the result at `max_det`, so suppression past that point only decides
            // the order of boxes that are dropped. Stopping here is not an approximation.
            if keep.len() >= max_det {
                break;
            }
        }
        let box_i = &prepared[i];
        let class_i = boxes[order[i]].2;
        let [px, py, pa, pb, pc] = [box_i.x, box_i.y, box_i.a, box_i.b, box_i.c].map(f32x8::splat);
        for j in (i + 1..n).step_by(8) {
            let (dx, dy) = (lanes(&xs, j) - px, lanes(&ys, j) - py);
            let (sa, sb, sc) = (
                lanes(&avs, j) + pa,
                lanes(&bvs, j) + pb,
                lanes(&cvs, j) + pc,
            );
            let far = sc.mul_neg_add(sc, sa * sb).simd_ge(f32x8::ONE)
                & (dx * dx + dy * dy).simd_gt(limit * (sa + sb));
            let mut near = !far.to_bitmask() & ((1 << (n - j).min(8)) - 1);
            while near != 0 {
                let hit = j + near.trailing_zeros() as usize;
                near &= near - 1;
                if !suppressed[hit]
                    && boxes[order[hit]].2 == class_i
                    && probiou_prepared(box_i, &prepared[hit]) > iou_threshold
                {
                    suppressed[hit] = true;
                }
            }
        }
    }
    keep
}

/// Simple pluralization for common COCO class names.
///
/// # Arguments
///
/// * `word` - Singular noun to pluralize
///
/// # Returns
///
/// Plural form of the word
#[must_use]
pub(crate) fn pluralize(word: &str) -> String {
    match word {
        "person" => "persons".to_string(),
        "bus" => "buses".to_string(),
        "knife" => "knives".to_string(),
        "mouse" => "mice".to_string(),
        "sheep" => "sheep".to_string(),
        "skis" => "skis".to_string(),
        _ => {
            if word.ends_with('s')
                || word.ends_with('x')
                || word.ends_with("ch")
                || word.ends_with("sh")
            {
                format!("{word}es")
            } else if word.ends_with('y')
                && !word.ends_with("ey")
                && !word.ends_with("ay")
                && !word.ends_with("oy")
            {
                format!("{}ies", &word[..word.len() - 1])
            } else {
                format!("{word}s")
            }
        }
    }
}

use std::io::{BufRead, Seek};

use image::{DynamicImage, ImageDecoder, ImageReader};
use ndarray::Array3;

use crate::error::{InferenceError, Result};

/// Decode an image by its contents rather than its extension, upright per its EXIF
/// orientation (matching `cv2.imread` and browsers), with JPEG 2000 support on native targets.
///
/// # Errors
///
/// Returns an error if the format is unrecognized or the image cannot be decoded.
pub fn decode_image<R: BufRead + Seek>(reader: ImageReader<R>) -> image::ImageResult<DynamicImage> {
    #[cfg(not(target_arch = "wasm32"))]
    hayro_jpeg2000::integration::register_decoding_hook();
    let mut decoder = reader.with_guessed_format()?.into_decoder()?;
    // `ImageReader::decode` checks the buffer size against the default limit; keep that check.
    image::Limits::default().reserve(decoder.total_bytes())?;
    let orientation = decoder.orientation()?;
    let mut img = DynamicImage::from_decoder(decoder)?;
    img.apply_orientation(orientation);
    Ok(img)
}

/// Convert an HWC u8 array to a `DynamicImage`.
///
/// # Arguments
///
/// * `arr` - Input array with shape (H, W, 3).
///
/// # Returns
///
/// * A `DynamicImage` containing the image data.
///
/// # Errors
///
/// Returns an error if dimensions are invalid or conversion fails.
pub fn array_to_image(arr: &Array3<u8>) -> Result<DynamicImage> {
    let shape = arr.shape();
    let height = u32::try_from(shape[0])
        .map_err(|_| InferenceError::ImageError("Image height exceeds u32::MAX".to_string()))?;
    let width = u32::try_from(shape[1])
        .map_err(|_| InferenceError::ImageError("Image width exceeds u32::MAX".to_string()))?;

    // HWC RGB is already row-major, so a flat copy matches the pixel order `RgbImage` expects.
    // Copy the backing slice in one memcpy rather than element by element: at 1080p that is
    // 0.22 ms instead of 3.0 ms. `as_slice` succeeds whenever the array is contiguous, which
    // it is for anything built by `Array3::from_shape_vec`; the iterator covers other layouts.
    let rgb_data: Vec<u8> = arr
        .as_slice()
        .map_or_else(|| arr.iter().copied().collect(), <[u8]>::to_vec);

    let img_buffer = image::RgbImage::from_raw(width, height, rgb_data).ok_or_else(|| {
        InferenceError::ImageError("Failed to create image from array".to_string())
    })?;

    Ok(DynamicImage::ImageRgb8(img_buffer))
}

/// Convert a center-form box `(cx, cy, w, h)` to corner form `[x1, y1, x2, y2]`.
#[inline]
pub(crate) fn xywh_to_xyxy(cx: f32, cy: f32, w: f32, h: f32) -> [f32; 4] {
    [cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_calculate_iou() {
        // (box1, box2, expected): partial overlap 25 / (100 + 100 - 25), identical, disjoint.
        let cases = [
            ([0.0, 0.0, 10.0, 10.0], [5.0, 5.0, 15.0, 15.0], 0.142_857),
            ([0.0, 0.0, 10.0, 10.0], [0.0, 0.0, 10.0, 10.0], 1.0),
            ([0.0, 0.0, 5.0, 5.0], [10.0, 10.0, 20.0, 20.0], 0.0),
        ];
        for (box1, box2, expected) in cases {
            assert!((calculate_iou(&box1, &box2) - expected).abs() < 0.001);
        }
    }

    #[test]
    fn test_calculate_probiou_identical() {
        // eps terms in the formula prevent reaching exactly 1.0; expect near-perfect overlap
        let box1 = [5.0, 5.0, 4.0, 2.0, 0.0];
        assert!(calculate_probiou(&box1, &box1) > 0.999);
    }

    #[test]
    fn test_calculate_probiou_distant() {
        let box1 = [0.0, 0.0, 2.0, 2.0, 0.0];
        let box2 = [1000.0, 1000.0, 2.0, 2.0, 0.0];
        assert!(calculate_probiou(&box1, &box2) < 0.01);
    }

    #[test]
    fn test_nms_per_class() {
        // Overlapping boxes of different classes are kept; non-overlapping ones always are.
        let boxes = vec![
            ([0.0, 0.0, 10.0, 10.0], 0.9, 0),
            ([1.0, 1.0, 11.0, 11.0], 0.8, 1),
            ([100.0, 100.0, 110.0, 110.0], 0.95, 0),
        ];
        assert_eq!(nms_per_class(&boxes, 0.5, usize::MAX).len(), 3);

        // Overlapping within one class: the lower score is suppressed.
        let boxes = vec![
            ([0.0, 0.0, 10.0, 10.0], 0.9, 0),
            ([1.0, 1.0, 11.0, 11.0], 0.8, 0),
        ];
        let keep = nms_per_class(&boxes, 0.5, usize::MAX);
        assert_eq!(keep, vec![0]);

        // A zero cap keeps nothing, matching the `truncate(max_det)` this replaced.
        let boxes = vec![
            ([0.0, 0.0, 10.0, 10.0], 0.9, 0),
            ([50.0, 50.0, 60.0, 60.0], 0.8, 0),
        ];
        assert_eq!(nms_per_class(&boxes, 0.5, 0), Vec::<usize>::new());
        assert_eq!(nms_per_class(&boxes, 0.5, 1), vec![0]);

        // A NaN score used to panic in the sort comparator.
        let boxes = vec![
            ([0.0, 0.0, 10.0, 10.0], f32::NAN, 0),
            ([100.0, 100.0, 110.0, 110.0], 0.9, 0),
        ];
        assert_eq!(nms_per_class(&boxes, 0.5, usize::MAX).len(), 2);

        // A NaN-scored box overlapping a valid one of the same class must not outrank it and
        // suppress it: the real detection is processed first and survives.
        let boxes = vec![
            ([0.0, 0.0, 10.0, 10.0], f32::NAN, 0),
            ([1.0, 1.0, 11.0, 11.0], 0.9, 0),
        ];
        assert_eq!(nms_per_class(&boxes, 0.5, usize::MAX), vec![1]);
    }

    #[test]
    fn test_nms_rotated_per_class() {
        // Same rotated box twice: kept across classes, suppressed within one.
        let across = vec![
            ([5.0, 5.0, 4.0, 2.0, 0.0], 0.9, 0),
            ([5.0, 5.0, 4.0, 2.0, 0.0], 0.8, 1),
        ];
        assert_eq!(nms_rotated_per_class(&across, 0.5, usize::MAX).len(), 2);

        let within = vec![
            ([5.0, 5.0, 4.0, 2.0, 0.0], 0.9, 0),
            ([5.0, 5.0, 4.0, 2.0, 0.0], 0.8, 0),
        ];
        assert_eq!(nms_rotated_per_class(&within, 0.5, usize::MAX), vec![0]);
        assert_eq!(nms_rotated_per_class(&within, 0.5, 0), Vec::<usize>::new());

        // A chain where box 1 overlaps both neighbors but box 0 and box 2 do not overlap:
        // Fast-NMS drops box 2 through the suppressed box 1, as Ultralytics does.
        let chain = vec![
            ([5.0, 5.0, 4.0, 2.0, 0.0], 0.9, 0),
            ([6.0, 5.0, 4.0, 2.0, 0.0], 0.8, 0),
            ([7.0, 5.0, 4.0, 2.0, 0.0], 0.7, 0),
        ];
        assert_eq!(nms_rotated_per_class(&chain, 0.5, usize::MAX), vec![0]);

        // More than 8 boxes spanning full SIMD chunks and a partial tail, with distant (`far`),
        // overlapping, tiny (`det < 1`), rotated, and multi-class pairs: matches brute-force
        // Fast-NMS at both standard and >= 0.99 thresholds, and respects `max_det`.
        let mixed: Vec<([f32; 5], f32, usize)> = vec![
            ([10.0, 10.0, 20.0, 10.0, 0.3], 0.95, 0),
            ([11.0, 10.5, 20.0, 10.0, 0.35], 0.90, 0), // overlaps 0
            ([500.0, 500.0, 20.0, 10.0, 0.0], 0.88, 0), // distant from 0
            ([10.0, 10.0, 20.0, 10.0, 0.3], 0.85, 1),  // different class
            ([200.0, 200.0, 1.0, 1.0, 0.2], 0.82, 0),  // tiny (det < 1)
            ([200.1, 200.1, 1.0, 1.0, 0.2], 0.80, 0),  // overlaps tiny
            ([501.0, 500.0, 20.0, 10.0, 0.05], 0.78, 0), // overlaps 2
            ([900.0, 100.0, 30.0, 15.0, 1.1], 0.75, 0),
            ([1200.0, 800.0, 25.0, 12.0, 0.5], 0.72, 1),
            ([1201.0, 800.5, 25.0, 12.0, 0.5], 0.70, 1), // overlaps 8
            ([300.0, 900.0, 40.0, 10.0, -0.7], 0.65, 0),
            ([700.0, 700.0, 15.0, 15.0, 0.0], 0.60, 0),
            ([702.0, 700.0, 15.0, 15.0, 0.0], 0.55, 0), // overlaps 11
        ];
        let brute_force = |iou_thresh: f32, max_det: usize| {
            let order = score_order(&mixed);
            let mut keep = vec![];
            let mut sup = vec![false; mixed.len()];
            for (pos, &i) in order.iter().enumerate() {
                if !sup[i] {
                    keep.push(i);
                    if keep.len() >= max_det {
                        break;
                    }
                }
                for &j in &order[pos + 1..] {
                    if !sup[j]
                        && mixed[j].2 == mixed[i].2
                        && calculate_probiou(&mixed[i].0, &mixed[j].0) > iou_thresh
                    {
                        sup[j] = true;
                    }
                }
            }
            keep
        };
        for (thresh, cap) in [(0.5, usize::MAX), (0.995, usize::MAX), (0.5, 2)] {
            assert_eq!(
                nms_rotated_per_class(&mixed, thresh, cap),
                brute_force(thresh, cap),
                "thresh={thresh}, cap={cap}"
            );
        }
    }

    #[test]
    fn test_pluralize() {
        assert_eq!(pluralize("person"), "persons");
        assert_eq!(pluralize("bus"), "buses");
        assert_eq!(pluralize("match"), "matches");
        assert_eq!(pluralize("box"), "boxes");
        assert_eq!(pluralize("car"), "cars");
        assert_eq!(pluralize("baby"), "babies");
        assert_eq!(pluralize("toy"), "toys");
    }

    /// A non-contiguous array takes the iterator fallback instead of the memcpy, so check it
    /// lays the pixels out identically; a wrong order there would be silent.
    #[test]
    fn test_array_to_image_non_contiguous_matches() {
        let hwc = Array3::from_shape_fn((2, 3, 3), |(y, x, c)| {
            u8::try_from(y * 30 + x * 3 + c).unwrap()
        });
        // Same image stored as (W, H, C) and permuted back: equal contents, other strides.
        let whc = Array3::from_shape_fn((3, 2, 3), |(x, y, c)| {
            u8::try_from(y * 30 + x * 3 + c).unwrap()
        });
        let permuted = whc.permuted_axes([1, 0, 2]);
        assert_eq!(permuted, hwc);
        assert!(permuted.as_slice().is_none(), "expected the fallback path");

        let fast = array_to_image(&hwc).unwrap().to_rgb8();
        let slow = array_to_image(&permuted).unwrap().to_rgb8();
        assert_eq!(fast.dimensions(), (3, 2));
        assert_eq!(fast.as_raw(), slow.as_raw());
    }

    #[test]
    fn test_decode_image_applies_exif_orientation() {
        use image::ImageEncoder;
        // Little-endian TIFF header with a single IFD entry: Orientation (0x0112) = 6 (rotate 90 CW).
        let exif = b"II*\0\x08\0\0\0\x01\0\x12\x01\x03\0\x01\0\0\0\x06\0\0\0\0\0\0\0".to_vec();
        let mut png = Vec::new();
        let mut encoder = image::codecs::png::PngEncoder::new(&mut png);
        encoder.set_exif_metadata(exif).unwrap();
        // 2x1 stored pixels: red, green.
        encoder
            .write_image(
                &[255, 0, 0, 0, 255, 0],
                2,
                1,
                image::ExtendedColorType::Rgb8,
            )
            .unwrap();

        let rgb = decode_image(ImageReader::new(std::io::Cursor::new(png)))
            .unwrap()
            .to_rgb8();
        assert_eq!(rgb.dimensions(), (1, 2));
        assert_eq!(rgb.as_raw(), &[255, 0, 0, 0, 255, 0]);
    }

    #[test]
    fn test_array_to_image() {
        let data = vec![255, 0, 0, 0, 255, 0]; // 2 pixels: Red, Green
        let arr = Array3::from_shape_vec((1, 2, 3), data).unwrap();
        let img = array_to_image(&arr).unwrap();

        assert_eq!(img.width(), 2);
        assert_eq!(img.height(), 1);

        let rgb = img.to_rgb8();
        let p1 = rgb.get_pixel(0, 0);
        assert_eq!(p1[0], 255);
        assert_eq!(p1[1], 0);
        assert_eq!(p1[2], 0);

        let p2 = rgb.get_pixel(1, 0);
        assert_eq!(p2[0], 0);
        assert_eq!(p2[1], 255);
        assert_eq!(p2[2], 0);
    }
}
