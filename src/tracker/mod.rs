// Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

//! Multi-object tracking, ported from the Ultralytics trackers.
//!
//! `BoT-SORT`, `ByteTrack`, `OC-SORT`, `Deep OC-SORT`, `FastTrack`, `TrackTrack` and
//! `Ultralytics Tracker` (the default), with sparse optical flow camera motion compensation and `ReID`
//! appearance features from an ONNX model.
//!
//! [`YOLOModel::track`] runs it like `model.track(persist=True)` in Ultralytics: it keeps the
//! tracked detections, replaces their boxes with the Kalman filter estimate and adds a track id
//! to every row, which [`Boxes::id`] and [`Obb::id`] then return.
//!
//! ```no_run
//! use ultralytics_inference::YOLOModel;
//!
//! let mut model = YOLOModel::load("yolo26n.onnx")?;
//! for frame in ["frame1.jpg", "frame2.jpg"] {
//!     let results = model.track(frame, "ultralytics-tracker.yaml")?;
//!     println!("{:?}", results[0].boxes.as_ref().and_then(|b| b.id()));
//! }
//! # Ok::<(), ultralytics_inference::InferenceError>(())
//! ```
//!
//! A [`Tracker`] does the same for your own [`Results`], fed each frame's in order.

// Track math mixes f32 results with f64 Kalman states as Ultralytics mixes float32 and float64,
// keeps the short matrix names of the papers and OpenCV, and avoids fused multiply-adds and
// midpoints that would round differently from them.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::manual_midpoint,
    clippy::many_single_char_names,
    clippy::needless_range_loop,
    clippy::suboptimal_flops,
    clippy::suspicious_operation_groupings
)]

mod bot_sort;
mod byte_tracker;
mod config;
mod deep_oc_sort;
mod fast_tracker;
mod gmc;
mod kalman_filter;
mod matching;
mod oc_sort;
#[cfg(not(target_arch = "wasm32"))]
mod reid;
mod track_tracker;
mod ultralytics_tracker;

use std::collections::VecDeque;
use std::f32::consts::PI;

use ndarray::{Array2, Array3, Axis};

use crate::error::Result;
use crate::inference::InferenceConfig;
use crate::metadata::ModelMetadata;
#[cfg(not(target_arch = "wasm32"))]
use crate::model::YOLOModel;
use crate::results::{Boxes, Keypoints, Masks, Obb, Results};
use crate::task::Task;
use crate::utils::calculate_iou;
pub use config::{GmcMethod, TrackerConfig, TrackerType};

type Mat8 = [[f64; 8]; 8];
/// A detection row: center box, angle of an oriented box, score and class.
type Row = ([f32; 4], Option<f32>, f32, f32);
/// A 2x3 affine camera motion from the previous frame to the current one.
type Warp = [[f64; 3]; 2];
/// The `ReID` features of `[x, y, w, h]` boxes of an image, `None` where a crop is empty. A
/// function, so the tracker builds where no `ReID` model runs, like the browser.
type Embed =
    Box<dyn FnMut(&Array3<u8>, &[[f32; 4]]) -> Result<Vec<Option<Vec<f32>>>> + Send + Sync>;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
enum State {
    /// Started but not confirmed yet (`TrackTrack`).
    #[default]
    New,
    Tracked,
    Lost,
    Removed,
}

/// One track, or one detection before it is matched or starts a track. Holds the state every
/// tracker needs; each tracker only uses its own fields.
#[derive(Debug, Clone, Default)]
struct Track {
    kind: TrackerType,
    /// Kalman state: the measurement and its velocity.
    mean: [f64; 8],
    cov: Mat8,
    state: State,
    /// Confirmed, so it shows in the output.
    activated: bool,
    id: u64,
    score: f32,
    cls: f32,
    /// Rotation of an oriented box.
    angle: Option<f32>,
    /// Row of the latest matched detection in its frame's results.
    idx: usize,
    frame_id: u32,
    start_frame: u32,
    /// Matched frames since the track started (`TrackTrack`).
    tracklet_len: u32,
    /// Unit appearance feature of the latest detection, and its moving average.
    curr_feat: Option<Vec<f32>>,
    smooth_feat: Option<Vec<f32>>,
    /// Recent observed `xyxy` boxes by frame, oldest first (`OC-SORT`, `TrackTrack`).
    observations: VecDeque<(u32, [f32; 4])>,
    /// Latest observed box, `-1` before any (`OC-SORT`).
    last_observation: [f32; 4],
    /// Unit motion direction of the box center (`OC-SORT`).
    velocity: Option<[f32; 2]>,
    /// Kalman state after the latest observation (`OC-SORT`).
    saved: Option<([f64; 8], Mat8)>,
    /// Kalman states after recent updates, oldest first (`FastTrack`).
    history: VecDeque<([f64; 8], Mat8)>,
    /// `FastTrack` occlusion state.
    not_matched: u32,
    occluded: bool,
    occluded_len: u32,
    last_occluded_frame: u32,
    recently_occluded: bool,
    /// Score before the latest update (`TrackTrack`).
    prev_score: f32,
    /// Unit motion direction of each box corner (`TrackTrack`).
    corner_velocity: [[f32; 2]; 4],
}

impl Track {
    /// A detection from row `idx` of its frame's results, with its appearance feature.
    fn new(
        kind: TrackerType,
        (mut xywh, mut angle, score, cls): Row,
        idx: usize,
        feat: Option<Vec<f32>>,
    ) -> Self {
        // Keep oriented boxes long side first, so equal boxes always give equal measurements.
        if let Some(a) = angle.as_mut()
            && xywh[2] < xywh[3]
        {
            xywh.swap(2, 3);
            *a += PI / 2.0;
        }
        let (mean, cov) = kind.initiate(xywh.map(f64::from));
        let curr_feat = feat.and_then(|mut f| bot_sort::normalize_in_place(&mut f).then_some(f));
        Self {
            kind,
            mean,
            cov,
            score,
            cls,
            angle,
            idx,
            curr_feat,
            last_observation: [-1.0; 4],
            prev_score: score,
            ..Self::default()
        }
    }

    /// Take the frame, score, class, row and angle of a matched detection.
    fn take_detection(&mut self, det: &Self, frame: u32) {
        self.frame_id = frame;
        self.score = det.score;
        self.cls = det.cls;
        self.idx = det.idx;
        // Of the angles that give the same box, keep the one nearest the track, so it never flips.
        if let (Some(a), Some(b)) = (self.angle.as_mut(), det.angle) {
            *a = PI.mul_add(-((b - *a) / PI).round_ties_even(), b);
        }
    }

    /// The detection box as a Kalman measurement.
    const fn measurement(&self) -> [f64; 4] {
        [self.mean[0], self.mean[1], self.mean[2], self.mean[3]]
    }

    /// Remember an observed box, keeping the latest `keep`.
    fn record(&mut self, frame: u32, xyxy: [f32; 4], keep: usize) {
        self.last_observation = xyxy;
        self.observations.push_back((frame, xyxy));
        while self.observations.len() > keep {
            self.observations.pop_front();
        }
    }

    /// Box as `[x_center, y_center, width, height]` from the Kalman state.
    fn xywh(&self) -> [f64; 4] {
        let [x, y, a, h] = self.measurement();
        [x, y, if self.kind.xyah() { a * h } else { a }, h]
    }

    /// Box as `[x1, y1, x2, y2]`, computed like `STrack.xyxy` in Ultralytics.
    fn xyxy(&self) -> [f32; 4] {
        let [x, y, w, h] = self.xywh();
        let (x1, y1) = (x - w / 2.0, y - h / 2.0);
        [x1, y1, x1 + w, y1 + h].map(|v| v as f32)
    }

    /// `[x, y, w, h, angle]` of an oriented track.
    fn xywha(&self) -> Option<[f32; 5]> {
        let a = self.angle?;
        let [x, y, w, h] = self.xywh().map(|v| v as f32);
        Some([x, y, w, h, a])
    }
}

fn center(b: &[f32; 4]) -> [f32; 2] {
    [(b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0]
}

/// The track at arena index `t` and the detection at `d`, which comes after every track.
const fn pair(all: &mut [Track], t: usize, d: usize) -> (&mut Track, &Track) {
    let (tracks, dets) = all.split_at_mut(d);
    (&mut tracks[t], &dets[0])
}

/// The rows of `result`, or `None` when it has no boxes.
fn detections(result: &Results) -> Option<Vec<Row>> {
    let (r, conf, cls) = match (&result.boxes, &result.obb) {
        (Some(b), _) => (b.xywh(), b.conf(), b.cls()),
        (None, Some(o)) => (o.xywhr().to_owned(), o.conf(), o.cls()),
        (None, None) => return None,
    };
    let angle = |i: usize| (r.ncols() > 4).then(|| r[[i, 4]]);
    let row = |i: usize| ([0, 1, 2, 3].map(|k| r[[i, k]]), angle(i), conf[i], cls[i]);
    Some((0..conf.len()).map(row).collect())
}

/// The rows of `loose`, a looser NMS of the same frame, scoring above `thresh` that no box of
/// `result` overlaps by an `IoU` of 0.97: the `dets_del` that `TrackTrack` recovers in
/// Ultralytics. Oriented boxes compare by their axis-aligned bounds.
fn recovered(result: &Results, loose: &Results, thresh: f32) -> Vec<Row> {
    let (kept, all) = (xyxy_rows(result), xyxy_rows(loose));
    let rows = detections(loose).unwrap_or_default();
    (rows.into_iter().zip(all))
        .filter(|((_, _, score, _), b)| {
            *score > thresh && kept.iter().all(|k| calculate_iou(b, k) < 0.97)
        })
        .map(|(row, _)| row)
        .collect()
}

/// Keep rows `idx` of every per-detection field of `result`.
fn keep_rows(result: &mut Results, idx: &[usize]) {
    let rows = |a: &Array2<f32>| a.select(Axis(0), idx);
    if let Some(b) = &mut result.boxes {
        *b = Boxes::new(rows(&b.data), b.orig_shape);
    }
    if let Some(o) = &mut result.obb {
        *o = Obb::new(rows(&o.data), o.orig_shape);
    }
    if let Some(m) = &mut result.masks {
        *m = Masks::new(m.data.select(Axis(0), idx), m.orig_shape);
    }
    if let Some(k) = &mut result.keypoints {
        *k = Keypoints::new(k.data.select(Axis(0), idx), k.orig_shape);
    }
}

/// A track to show: its row, box, oriented box and `[id, score, class]`.
struct Shown {
    idx: usize,
    xyxy: [f32; 4],
    xywha: Option<[f32; 5]>,
    tail: [f32; 3],
}

/// Keep only the rows of `shown` in `result`, with their boxes clipped to the image and their
/// ids, and return the kept rows.
fn show(result: &mut Results, shown: &[Shown]) -> Vec<usize> {
    let idx: Vec<usize> = shown.iter().map(|s| s.idx).collect();
    keep_rows(result, &idx);
    if idx.is_empty() {
        return idx;
    }
    let (h, w) = (result.orig_shape.0 as f32, result.orig_shape.1 as f32);
    if let Some(b) = &mut result.boxes {
        let rows = shown.iter().flat_map(|s| {
            let xyxy = s.xyxy.into_iter().zip([w, h, w, h]);
            xyxy.map(|(v, max)| v.clamp(0.0, max)).chain(s.tail)
        });
        let data = Array2::from_shape_vec((shown.len(), 7), rows.collect());
        *b = Boxes::new(data.unwrap_or_default(), b.orig_shape);
    } else if let Some(o) = &mut result.obb {
        let rows = shown
            .iter()
            .flat_map(|s| s.xywha.unwrap_or_default().into_iter().chain(s.tail));
        let data = Array2::from_shape_vec((shown.len(), 8), rows.collect());
        *o = Obb::new(data.unwrap_or_default(), o.orig_shape);
    }
    idx
}

/// The `xyxy` box of every row of `result`, the bounds of an oriented box.
fn xyxy_rows(result: &Results) -> Vec<[f32; 4]> {
    let b = match (&result.boxes, &result.obb) {
        (Some(b), _) => b.xyxy().to_owned(),
        (None, Some(o)) => o.xyxy(),
        (None, None) => return Vec::new(),
    };
    b.rows()
        .into_iter()
        .map(|r| [r[0], r[1], r[2], r[3]])
        .collect()
}

/// Multi-object tracker, the Ultralytics `BYTETracker` and the trackers built on it.
///
/// Call [`update`](Self::update) once per frame in order and [`reset`](Self::reset) before
/// a new video.
pub struct Tracker {
    config: TrackerConfig,
    tracked: Vec<Track>,
    lost: Vec<Track>,
    frame_id: u32,
    last_id: u64,
    gmc: Option<gmc::Gmc>,
    reid: Option<Embed>,
    ultralytics: ultralytics_tracker::UltralyticsTracker,
    frame_dt: f64,
    gap: f64,
    still: bool,
}

impl Tracker {
    /// Create a tracker for the detections of `model`, loading the `ReID` model of `config` on
    /// the same device when it matches by appearance.
    ///
    /// # Errors
    ///
    /// Returns an error if the `ReID` model cannot be downloaded or loaded.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn new(config: TrackerConfig, model: &YOLOModel) -> Result<Self> {
        let reid = (config.tracker_type.gmc_reid() && config.with_reid)
            .then(|| reid::Reid::new(model, &config.model))
            .transpose()?
            .map(|mut r| {
                Box::new(move |img: &Array3<u8>, b: &[[f32; 4]]| r.embed(img, b)) as Embed
            });
        Ok(Self::with_reid(config, reid))
    }

    /// A tracker without the `ReID` model of `with_reid`, which [`Tracker::new`] loads, so it
    /// matches by motion alone. The browser build has only this one.
    #[must_use]
    pub fn without_reid(config: TrackerConfig) -> Self {
        Self::with_reid(config, None)
    }

    fn with_reid(config: TrackerConfig, reid: Option<Embed>) -> Self {
        let kind = config.tracker_type;
        let gmc = (kind.gmc_reid() || kind == TrackerType::UltralyticsTracker)
            && config.gmc_method == GmcMethod::SparseOptFlow;
        Self {
            config,
            tracked: Vec::new(),
            lost: Vec::new(),
            frame_id: 0,
            last_id: 0,
            gmc: gmc.then(gmc::Gmc::default),
            reid,
            ultralytics: ultralytics_tracker::UltralyticsTracker::new(),
            frame_dt: 1.0 / 30.0,
            gap: 1.0,
            still: false,
        }
    }

    /// Forget every track and the previous frame, and restart the ids at 1.
    pub fn reset(&mut self) {
        let (reid, still) = (self.reid.take(), self.still);
        let ut = &mut self.ultralytics;
        let (classes, nms, conf) = (ut.classes.take(), ut.nms, ut.conf);
        *self = Self::with_reid(self.config.clone(), reid);
        let ut = &mut self.ultralytics;
        (self.still, ut.classes, ut.nms, ut.conf) = (still, classes, nms, conf);
    }

    /// Set the frame rate of the source, which `Ultralytics Tracker` uses to turn `max_age`
    /// seconds into frames, as 1/30 s apart until it is set, or when `fps` is not in `(0, 1000)`.
    pub fn set_fps(&mut self, fps: f32) {
        let known = fps.is_finite() && fps > 0.0 && fps < 1000.0;
        self.frame_dt = 1.0 / f64::from(if known { fps } else { 30.0 });
    }

    /// Set the source frames since the previous update, which a webcam skips when inference is
    /// slower than capture, so `Ultralytics Tracker` advances by the elapsed time. At least 1.
    pub fn set_gap(&mut self, frames: usize) {
        self.gap = frames.max(1) as f64;
    }

    /// Mark the source as still images, which have no track history: `Ultralytics Tracker` keeps
    /// their detections without ids, as Ultralytics does for images that do not persist.
    pub const fn set_still(&mut self, still: bool) {
        self.still = still;
    }

    /// Set `config` up for this tracker and return the NMS `IoU` of [`Tracker::loose_iou`] and
    /// whether to sample the finest `embed` feature map into [`Results::feats`]. On detection
    /// models `Ultralytics Tracker` also takes faint detections on video and every class as crowd
    /// evidence, tracking only `classes`, and recovers boxes NMS dropped, as Ultralytics does.
    /// Tiling merges without the classes and the recovery.
    pub fn configure(
        &mut self,
        config: &mut InferenceConfig,
        metadata: &ModelMetadata,
    ) -> (Option<f32>, bool) {
        let ultralytics = self.config.tracker_type == TrackerType::UltralyticsTracker;
        let features =
            ultralytics && self.config.with_reid && metadata.embed > 0 && config.tile.is_none();
        let detect = ultralytics && metadata.task == Task::Detect;
        // The scene is measured below `conf`, which still decides which boxes start or show tracks.
        self.ultralytics.conf = f64::from(config.confidence_threshold);
        if detect && !self.still {
            config.confidence_threshold =
                (config.confidence_threshold).min(ultralytics_tracker::RECOVERY_FLOOR);
        }
        let untiled = detect && config.tile.is_none();
        self.ultralytics.nms = untiled.then_some((f64::from(config.iou_threshold), config.max_det));
        self.ultralytics.classes = (config.classes.take_if(|_| untiled))
            .map(|c| (c, std::mem::replace(&mut config.max_det, usize::MAX)));
        let loose = self.loose_iou(metadata).filter(|_| !ultralytics || untiled);
        (loose, features)
    }

    /// The NMS `IoU` of the looser pass to pass [`Tracker::update`] for a model with `metadata`,
    /// like Ultralytics: `TrackTrack` recovers boxes from it on NMS detection and OBB models, and
    /// `Ultralytics Tracker` from every box before NMS on NMS detection models.
    #[must_use]
    pub fn loose_iou(&self, metadata: &ModelMetadata) -> Option<f32> {
        let nms = !metadata.end2end && !metadata.is_detr();
        match (self.config.tracker_type, metadata.task) {
            (TrackerType::TrackTrack, Task::Detect | Task::Obb) if nms => Some(0.95),
            (TrackerType::UltralyticsTracker, Task::Detect) if nms => Some(1.0),
            _ => None,
        }
    }

    /// Track the detections of the next frame.
    ///
    /// Keeps the shown tracks of `result` (`Ultralytics Tracker` in detection order, the others in
    /// track order), with their Kalman filter boxes
    /// clipped to the image and their track ids. New tracks show once confirmed. A frame with no
    /// track to show keeps its detections without ids, as in Ultralytics (`Ultralytics Tracker`
    /// only for still images, see [`Tracker::set_still`]), and results of semantic segmentation,
    /// depth or classification are left as they are.
    ///
    /// `loose` is the same frame postprocessed with the NMS `IoU` of [`Tracker::loose_iou`], from
    /// which `TrackTrack` and `Ultralytics Tracker` also match the boxes the NMS dropped, as
    /// Ultralytics does for NMS models. Pass `None` when [`Tracker::loose_iou`] is `None`.
    ///
    /// Returns the rows of `result` before the update that its rows now are, for data kept
    /// outside it, or `None` when `result` is unchanged.
    ///
    /// # Errors
    ///
    /// Returns an error if the `ReID` model fails.
    pub fn update(
        &mut self,
        result: &mut Results,
        loose: Option<&Results>,
    ) -> Result<Option<Vec<usize>>> {
        let kind = self.config.tracker_type;
        let feats = result.feats.take();
        let rows = detections(result);
        if rows.is_none()
            && (result.semantic_mask.is_some() || result.depth.is_some() || result.probs.is_some())
        {
            return Ok(None);
        }
        // A frame without detections still ages the tracks.
        let mut rows = rows.unwrap_or_default();
        let n = rows.len();
        self.frame_id += 1;
        // The camera motion only moves tracks, so it is measured only when there are some.
        let follow =
            !self.tracked.is_empty() || !self.lost.is_empty() || !self.ultralytics.is_empty();
        let warp = self.gmc.as_mut().map(|g| g.apply(&result.orig_img, follow));

        if kind == TrackerType::UltralyticsTracker {
            return Ok(self.step_ultralytics(result, &rows, warp, feats.as_ref(), loose));
        }

        // High and low score rows; `TrackTrack` keeps degenerate boxes, the others drop them
        // since an aspect ratio of a zero height is infinite.
        let c = &self.config;
        let (mut high, mut low) = (Vec::new(), Vec::new());
        for (i, (b, _, score, _)) in rows.iter().enumerate() {
            if kind != TrackerType::TrackTrack && !(b[2] > 0.0 && b[3] > 0.0) {
                continue;
            }
            if *score >= c.track_high_thresh {
                high.push(i);
            } else if *score > c.track_low_thresh {
                low.push(i);
            }
        }
        // Appearance features of the rows that can match by appearance.
        let embedded = if kind == TrackerType::TrackTrack {
            high.len()
        } else {
            high.len() + low.len()
        };
        if let Some(l) = loose.filter(|_| kind == TrackerType::TrackTrack && n > 0) {
            rows.extend(recovered(result, l, c.track_high_thresh));
        }
        let order: Vec<usize> = high
            .iter()
            .chain(&low)
            .copied()
            .chain(n..rows.len())
            .collect();
        let feats = match &mut self.reid {
            Some(embed) => {
                let crops: Vec<[f32; 4]> = order[..embedded].iter().map(|&i| rows[i].0).collect();
                embed(&result.orig_img, &crops)?
            }
            None => Vec::new(),
        };
        // A recovered box has no row of its own and takes the last one, like index -1 does.
        let mut feats = feats.into_iter();
        let dets: Vec<Track> = order
            .iter()
            .map(|&i| {
                Track::new(
                    kind,
                    rows[i],
                    i.min(n.saturating_sub(1)),
                    feats.next().flatten(),
                )
            })
            .collect();
        if kind == TrackerType::TrackTrack {
            self.step_tracktrack(dets, (high.len(), low.len()), warp);
        } else {
            self.step(dets, high.len(), warp);
        }
        Ok(self.write(result))
    }

    /// Keep the rows of the tracks shown this frame in `result`, with their boxes and ids, and
    /// return them.
    fn write(&self, result: &mut Results) -> Option<Vec<usize>> {
        let shown: Vec<Shown> = self
            .tracked
            .iter()
            .filter(|t| t.activated && t.frame_id == self.frame_id)
            .map(|t| Shown {
                idx: t.idx,
                xyxy: t.xyxy(),
                xywha: t.xywha(),
                tail: [t.id as f32, t.score, t.cls],
            })
            .collect();
        // Like Ultralytics, a frame with no track to show keeps its detections, unless new tracks
        // wait to be confirmed.
        if shown.is_empty() && self.tracked.iter().all(|t| t.activated) {
            return None;
        }
        Some(show(result, &shown))
    }

    /// Track the rows of `result` with `Ultralytics Tracker`, which shows only the confirmed ones,
    /// and the boxes of `loose` that NMS dropped.
    fn step_ultralytics(
        &mut self,
        result: &mut Results,
        rows: &[Row],
        warp: Option<Warp>,
        feats: Option<&Array2<f32>>,
        loose: Option<&Results>,
    ) -> Option<Vec<usize>> {
        if self.still {
            // Still images keep their detections without ids, of the requested classes only.
            let (c, max_det) = self.ultralytics.classes.as_ref()?;
            let idx: Vec<usize> = (0..rows.len())
                .filter(|&i| c.contains(&(rows[i].3 as usize)))
                .take(*max_det)
                .collect();
            keep_rows(result, &idx);
            return Some(idx);
        }
        let boxes = xyxy_rows(result);
        let all = loose.and_then(|l| {
            let b = l.boxes.as_ref()?;
            Some((xyxy_rows(l), b.conf().to_vec(), b.cls().to_vec()))
        });
        let conf: Vec<f32> = rows.iter().map(|r| r.2).collect();
        let cls: Vec<f32> = rows.iter().map(|r| r.3).collect();
        let c = &self.config;
        let limits = (
            f64::from(c.track_low_thresh),
            f64::from(c.new_track_thresh),
            f64::from(c.max_age),
        );
        let warp = warp.unwrap_or(gmc::IDENTITY);
        let gap = std::mem::replace(&mut self.gap, 1.0);
        let hits = self.ultralytics.update(
            (&boxes, &conf, &cls),
            (result.orig_shape.0 as usize, result.orig_shape.1 as usize),
            &warp,
            self.frame_dt * gap,
            limits,
            feats.map(|f| (f, rows.iter().all(|r| r.1.is_none()))),
            all.as_ref()
                .map(|(b, c, l)| (b.as_slice(), c.as_slice(), l.as_slice())),
        );
        let shown: Vec<Shown> = hits
            .iter()
            .map(|h| {
                // A recovered box has no row of its own and takes the last one, like index -1 does.
                let idx = h.idx.unwrap_or(rows.len() - 1);
                let (xywh, angle, _, _) = rows[idx];
                // An OBB keeps its size and angle and takes the filtered center of its bounds.
                let [x1, y1, x2, y2] = boxes[idx];
                let [fx1, fy1, fx2, fy2] = h.xyxy;
                Shown {
                    idx,
                    xyxy: h.xyxy,
                    xywha: angle.map(|a| {
                        let (dx, dy) = ((fx1 + fx2 - x1 - x2) / 2.0, (fy1 + fy2 - y1 - y2) / 2.0);
                        [xywh[0] + dx, xywh[1] + dy, xywh[2], xywh[3], a]
                    }),
                    tail: [h.id as f32, h.score, h.cls],
                }
            })
            .collect();
        Some(show(result, &shown))
    }

    /// One arena of the tracked tracks, the lost tracks and `dets`, with the first two counts.
    fn arena(&mut self, dets: Vec<Track>) -> (Vec<Track>, usize, usize) {
        let (n_t, n_l) = (self.tracked.len(), self.lost.len());
        let mut all = std::mem::take(&mut self.tracked);
        all.append(&mut self.lost);
        all.extend(dets);
        (all, n_t, n_l)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::results::{DepthMap, Probs, SemanticMask};
    use std::collections::HashMap;
    use std::sync::Arc;

    fn frame(rows: &[[f32; 6]]) -> Results {
        let mut r = Results::new(
            ndarray::Array3::zeros((480, 640, 3)),
            String::new(),
            Arc::new(HashMap::new()),
            crate::Speed::default(),
            (480, 640),
        );
        let data = Array2::from_shape_vec((rows.len(), 6), rows.concat()).unwrap();
        r.boxes = Some(Boxes::new(data, (480, 640)));
        r
    }

    #[test]
    fn test_every_tracker_keeps_ids_across_frames() {
        for kind in [
            TrackerType::BotSort,
            TrackerType::ByteTrack,
            TrackerType::OcSort,
            TrackerType::DeepOcSort,
            TrackerType::FastTrack,
            TrackerType::TrackTrack,
        ] {
            let mut tracker = Tracker::without_reid(kind.into());
            let mut ids = Vec::new();
            for step in 0..6u8 {
                let dx = f32::from(step) * 4.0;
                let mut r = frame(&[
                    [10.0 + dx, 10.0, 60.0 + dx, 90.0, 0.9, 0.0],
                    [300.0 - dx, 200.0, 360.0 - dx, 300.0, 0.8, 2.0],
                ]);
                tracker.update(&mut r, None).unwrap();
                let boxes = r.boxes.unwrap();
                ids.push(boxes.id().unwrap().to_vec());
                assert!((boxes.xyxy()[[0, 0]] - (10.0 + dx)).abs() < 1.0, "{kind:?}");
            }
            assert!(ids.iter().all(|i| i == &[1.0, 2.0]), "{kind:?}: {ids:?}");
        }
    }

    #[test]
    fn test_ultralytics_tracker_follows_obb_and_segment_rows() {
        let mut tracker = Tracker::without_reid(TrackerType::UltralyticsTracker.into());
        let mut tracker_seg = Tracker::without_reid(TrackerType::UltralyticsTracker.into());
        for step in 0..4u8 {
            let dx = f32::from(step) * 4.0;
            let mut r = frame(&[]);
            r.boxes = None;
            r.obb = Some(Obb::new(
                ndarray::array![[100.0 + dx, 100.0, 40.0, 20.0, 0.3, 0.9, 2.0]],
                (480, 640),
            ));
            tracker.update(&mut r, None).unwrap();
            if step == 3 {
                let obb = r.obb.unwrap();
                assert_eq!(obb.id().unwrap().to_vec(), vec![1.0]);
                assert!((obb.xywhr()[[0, 4]] - 0.3).abs() < 1e-6);
            }
            let mut r = frame(&[[10.0 + dx, 10.0, 60.0 + dx, 90.0, 0.9, 0.0]]);
            r.masks = Some(Masks::new(
                ndarray::Array3::zeros((1, 480, 640)),
                (480, 640),
            ));
            tracker_seg.update(&mut r, None).unwrap();
            if step == 3 {
                assert_eq!(r.boxes.unwrap().id().unwrap().to_vec(), vec![1.0]);
                assert_eq!(r.masks.unwrap().data.shape()[0], 1);
            }
        }
    }

    #[test]
    fn test_ultralytics_tracker_keeps_still_image_detections_without_a_track() {
        for (still, kept) in [(true, 1), (false, 0)] {
            let mut tracker = Tracker::without_reid(TrackerType::UltralyticsTracker.into());
            tracker.set_still(still);
            let mut r = frame(&[[10.0, 10.0, 60.0, 90.0, 0.3, 0.0]]);
            tracker.update(&mut r, None).unwrap();
            assert_eq!(r.boxes.unwrap().len(), kept);
            // With `classes` set, only the requested classes come back, at most `max_det` of them.
            tracker.ultralytics.classes = Some((vec![0], 1));
            for _ in 0..4 {
                let mut r = frame(&[
                    [10.0, 10.0, 60.0, 90.0, 0.9, 0.0],
                    [200.0, 10.0, 260.0, 90.0, 0.9, 1.0],
                    [400.0, 10.0, 460.0, 90.0, 0.8, 0.0],
                ]);
                tracker.update(&mut r, None).unwrap();
                let b = r.boxes.unwrap();
                assert!(b.len() <= 1 && b.cls().iter().all(|&c| c == 0.0), "{still}");
            }
        }
    }

    #[test]
    fn test_ultralytics_tracker_advances_by_the_skipped_frames() {
        let mut tracker = Tracker::without_reid(TrackerType::UltralyticsTracker.into());
        tracker.set_gap(0);
        assert!((tracker.gap - 1.0).abs() < 1e-12);
        tracker.set_gap(4);
        assert!((tracker.frame_dt * tracker.gap - 4.0 / 30.0).abs() < 1e-12);
        // One update spends the gap, so the next frame advances by one frame again.
        tracker.update(&mut frame(&[]), None).unwrap();
        assert!((tracker.gap - 1.0).abs() < 1e-12);
    }

    #[test]
    fn test_ultralytics_tracker_detects_fainter_boxes_on_video_only() {
        let mut tracker = Tracker::without_reid(TrackerType::UltralyticsTracker.into());
        let mut metadata = ModelMetadata {
            embed: 1,
            ..ModelMetadata::default()
        };
        let conf = |t: &mut Tracker, c, m: &ModelMetadata, tile| {
            let mut config = InferenceConfig::new().with_confidence(c);
            config.tile = tile;
            let features = t.configure(&mut config, m).1;
            (config.confidence_threshold, features)
        };
        assert!((conf(&mut tracker, 0.1, &metadata, None).0 - 0.065).abs() < 1e-6);
        // A higher `conf` still decides which boxes start or show tracks.
        assert!((conf(&mut tracker, 0.25, &metadata, None).0 - 0.065).abs() < 1e-6);
        assert!((tracker.ultralytics.conf - 0.25).abs() < 1e-6);
        assert!(conf(&mut tracker, 0.1, &metadata, None).1);
        // Tiles and models without features take them too, without sampling features.
        let tiled = conf(&mut tracker, 0.1, &metadata, Some(2));
        assert!((tiled.0 - 0.065).abs() < 1e-6 && !tiled.1);
        metadata.embed = 0;
        assert!((conf(&mut tracker, 0.1, &metadata, None).0 - 0.065).abs() < 1e-6);
        metadata.embed = 1;
        tracker.set_still(true);
        assert!((conf(&mut tracker, 0.1, &metadata, None).0 - 0.1).abs() < 1e-6);
    }

    #[test]
    fn test_ultralytics_tracker_ages_by_the_source_frame_rate() {
        let mut slow = Tracker::without_reid(TrackerType::UltralyticsTracker.into());
        let mut fast = Tracker::without_reid(TrackerType::UltralyticsTracker.into());
        slow.set_fps(15.0);
        fast.set_fps(60.0);
        assert!(slow.frame_dt > fast.frame_dt * 3.9);
        for bad in [0.0, f32::INFINITY, f32::NAN, 1000.0] {
            fast.set_fps(bad);
            assert!((fast.frame_dt - 1.0 / 30.0).abs() < 1e-12, "{bad}");
        }
    }

    #[test]
    fn test_ultralytics_tracker_leaves_semantic_depth_and_classification_results_unchanged() {
        let mut tracker = Tracker::without_reid(TrackerType::UltralyticsTracker.into());
        let mut results = Vec::new();
        for kind in 0..3 {
            let mut r = frame(&[]);
            r.boxes = None;
            match kind {
                0 => r.semantic_mask = Some(SemanticMask::new(ndarray::array![[0u16, 1]], (1, 2))),
                1 => r.depth = Some(DepthMap::new(ndarray::array![[1.0f32, 2.0]], (1, 2))),
                _ => r.probs = Some(Probs::new(ndarray::array![0.2, 0.8])),
            }
            results.push(r);
        }
        for r in &mut results {
            assert_eq!(tracker.update(r, None).unwrap(), None);
        }
        // They are not frames of a video: no frame counted, so the first box result is frame 1.
        assert_eq!(tracker.frame_id, 0);
    }

    #[test]
    fn test_tracker_reset_forgets_tracks_but_keeps_the_still_flag() {
        let mut tracker = Tracker::without_reid(TrackerType::UltralyticsTracker.into());
        tracker.set_fps(60.0);
        for _ in 0..4 {
            let mut r = frame(&[[10.0, 10.0, 60.0, 90.0, 0.9, 0.0]]);
            tracker.update(&mut r, None).unwrap();
        }
        assert!(!tracker.ultralytics.is_empty());
        tracker.set_still(true);
        tracker.reset();
        assert!(tracker.ultralytics.is_empty());
        assert_eq!(tracker.frame_id, 0);
        assert!(tracker.still);
    }

    #[test]
    fn test_bytetrack_fuse_score_changes_the_match() {
        for (fuse_score, expected) in [(false, 0), (true, 1)] {
            let mut config: TrackerConfig = TrackerType::ByteTrack.into();
            config.fuse_score = fuse_score;
            let mut tracker = Tracker::without_reid(config);
            let mut first = frame(&[[10.0, 10.0, 60.0, 90.0, 0.9, 0.0]]);
            tracker.update(&mut first, None).unwrap();
            let mut next = frame(&[
                [10.0, 10.0, 60.0, 90.0, 0.4, 0.0],
                [20.0, 10.0, 70.0, 90.0, 0.9, 0.0],
            ]);
            assert_eq!(
                tracker.update(&mut next, None).unwrap(),
                Some(vec![expected])
            );
        }
    }

    #[test]
    fn test_tracker_hides_new_tracks_until_confirmed() {
        let mut tracker = Tracker::without_reid(TrackerType::ByteTrack.into());
        let mut r = frame(&[]);
        tracker.update(&mut r, None).unwrap();
        let mut r = frame(&[[10.0, 10.0, 60.0, 90.0, 0.9, 0.0]]);
        tracker.update(&mut r, None).unwrap();
        assert!(r.boxes.unwrap().is_empty());
        let mut r = frame(&[[11.0, 10.0, 61.0, 90.0, 0.9, 0.0]]);
        tracker.update(&mut r, None).unwrap();
        assert_eq!(r.boxes.unwrap().id().unwrap().to_vec(), vec![1.0]);
        let mut config: TrackerConfig = TrackerType::UltralyticsTracker.into();
        config.new_track_thresh = 0.3;
        let mut tracker = Tracker::without_reid(config);
        assert!((0..60).any(|_| {
            let mut r = frame(&[[10.0, 10.0, 60.0, 90.0, 0.45, 0.0]]);
            tracker.update(&mut r, None).unwrap();
            !r.boxes.unwrap().is_empty()
        }));
    }

    #[test]
    fn test_tracker_keeps_boxes_without_ids_on_a_frame_with_no_track_to_show() {
        let mut tracker = Tracker::without_reid(TrackerType::ByteTrack.into());
        let mut first = frame(&[[10.0, 10.0, 60.0, 90.0, 0.9, 0.0]]);
        tracker.update(&mut first, None).unwrap();
        let mut second = frame(&[[400.0, 300.0, 460.0, 380.0, 0.9, 0.0]]);
        tracker.update(&mut second, None).unwrap();
        let boxes = second.boxes.unwrap();
        assert_eq!((boxes.data.nrows(), boxes.data.ncols()), (0, 6));
        assert!(boxes.id().is_none());
    }
}
