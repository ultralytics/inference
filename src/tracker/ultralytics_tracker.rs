// Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

//! `Ultralytics Tracker`: an online filter over a damped constant velocity box whose
//! observations are weighed by visibility, confidence and the scene. It also matches the native
//! detector features of four box points when the model outputs them, and by motion alone when it
//! does not.

use ndarray::Array2;

use super::Warp;
use super::matching::assign;

/// Seconds over which the box velocity decays.
const VELOCITY_TIME: f64 = 2.0;
/// Seconds over which a motion residual fades.
const INNOVATION_TIME: f64 = 0.22;
/// Lowest score of a detection that is kept for recovery.
pub(super) const RECOVERY_FLOOR: f32 = 0.065;

type V2 = [f64; 2];
type V4 = [f64; 4];

/// The boxes, scores and classes of a frame before NMS.
pub(super) type Candidates<'a> = (&'a [[f32; 4]], &'a [f32], &'a [f32]);

/// Integrate the damped velocity and white acceleration over `dt` seconds: the decay, the
/// position step, the integral of the squared decay and the position noise.
fn transition(dt: f64) -> (f64, f64, f64, f64) {
    let tau = VELOCITY_TIME;
    let decay = (-dt / tau).exp();
    let step = -tau * (-dt / tau).exp_m1();
    let integral = -0.5 * tau * (-2.0 * dt / tau).exp_m1();
    (
        decay,
        step,
        integral,
        tau * tau * (dt - 2.0 * step + integral),
    )
}

/// Integrate the decaying acceleration noise against the damped velocity transition.
fn innovation_transition(dt: f64) -> (f64, f64, f64) {
    let decay = transition(dt).0;
    let rate = 2.0 / INNOVATION_TIME;
    let damping = 1.0 / VELOCITY_TIME;
    let zero = -(-rate * dt).exp_m1() / rate;
    let first = -decay * (-(rate - damping) * dt).exp_m1() / (rate - damping);
    let second =
        -(decay * decay) * (-(rate - 2.0 * damping) * dt).exp_m1() / (rate - 2.0 * damping);
    (
        (zero - 2.0 * first + second).max(0.0) / (damping * damping),
        (first - second).max(0.0) / damping,
        second,
    )
}

/// Opposite corners from the center and log extent of a state.
fn corners(s: &V4) -> [f64; 4] {
    let half = extent(s).map(|v| 0.5 * v);
    [
        s[0] - half[0],
        s[1] - half[1],
        s[0] + half[0],
        s[1] + half[1],
    ]
}

fn extent(s: &V4) -> V2 {
    [2, 3].map(|i| s[i].clamp(0.0, 10.0).exp())
}

/// `IoU` of two `xyxy` boxes.
fn iou(a: &[f64; 4], b: &[f64; 4]) -> f64 {
    let w = (a[2].min(b[2]) - a[0].max(b[0])).max(0.0);
    let h = (a[3].min(b[3]) - a[1].max(b[1])).max(0.0);
    let inter = w * h;
    let area = |b: &[f64; 4]| (b[2] - b[0]) * (b[3] - b[1]);
    inter / (area(a) + area(b) - inter + 1e-7)
}

/// The pairs of the assignment that maximizes the total of `gain`, which must lie in `[0, 1]`.
fn maximize(gain: &Array2<f64>) -> Vec<(usize, usize)> {
    assign(&gain.mapv(|g| 2.0 - g), 8.0).0
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Scale `v` to unit length.
fn unit(v: &mut [f64]) {
    let norm = dot(v, v).sqrt().max(1e-8);
    for x in v {
        *x /= norm;
    }
}

/// The index of the first largest of `values`, 0 when it is empty.
fn argmax(values: impl Iterator<Item = f64>) -> usize {
    let mut best = (0, f64::NEG_INFINITY);
    for (i, v) in values.enumerate() {
        if v > best.1 {
            best = (i, v);
        }
    }
    best.0
}

/// One identity, its motion posterior and its confidence statistics.
#[derive(Debug, Clone)]
struct Ut {
    id: u64,
    label: i64,
    /// Center and log extent, their velocity and covariances.
    state: V4,
    velocity: V4,
    variance: V4,
    cross: V4,
    velocity_variance: V4,
    /// The state at the latest observation.
    anchor: V4,
    /// Fading mean of the normalized motion residuals.
    innovation: V2,
    hits: u32,
    missed: u32,
    pending: u32,
    /// Seconds of the latest observation and of the latest trusted one.
    last: f64,
    trusted: f64,
    peak: f64,
    confidence: f64,
    /// Seconds of the latest frame that showed the identity, `-inf` before the first.
    reported: f64,
    /// The evidence for showing the identity, gathered in seconds, in `[0, 1]`.
    evidence: f64,
    /// The appearance of the latest trusted observation, once there is one.
    app: Option<App>,
}

/// The online mean and variance of a track's normalized detector features.
#[derive(Debug, Clone)]
struct App {
    mean: Vec<f64>,
    var: Vec<f64>,
    /// The unit per-point descriptor, which ranks the candidates of a detection against each other.
    full: Vec<f64>,
    /// Seconds of the latest trusted observation.
    time: f64,
}

impl App {
    /// Start from the features of `d` at `time`.
    fn new(d: &Det, time: f64) -> Self {
        Self {
            mean: d.feat.clone(),
            var: vec![0.3 / d.feat.len() as f64; d.feat.len()],
            full: d.full.clone(),
            time,
        }
    }

    /// Move toward the features of `d` at `rate`, less where its point is hidden.
    fn learn(&mut self, d: &Det, rate: f64, time: f64) {
        let dim = d.feat.len();
        let mut mean_alpha = 0.0;
        for c in 0..dim {
            let trust = d
                .quad
                .map_or(1.0, |q| 1.0 - 0.75 * (1.0 - q[c / (dim / 4)]));
            let alpha = rate * trust;
            mean_alpha += alpha / dim as f64;
            let diff = d.feat[c] - self.mean[c];
            self.mean[c] += alpha * diff;
            self.var[c] = (1.0 - alpha) * (self.var[c] + alpha * diff * diff);
        }
        for (f, g) in self.full.iter_mut().zip(&d.full) {
            *f += mean_alpha * (g - *f);
        }
        unit(&mut self.full);
        self.time = time;
    }
}

impl Ut {
    /// Whether the identity has been shown.
    const fn established(&self) -> bool {
        self.reported.is_finite()
    }

    /// Move the track with the camera: `warp` takes the previous frame to this one.
    fn warp(&mut self, w: &Warp) {
        let apply = |v: V2| {
            [
                w[0][0] * v[0] + w[0][1] * v[1],
                w[1][0] * v[0] + w[1][1] * v[1],
            ]
        };
        let zoom = w[0][0].hypot(w[0][1]).max(0.1).ln();
        let square = |v: V2| {
            [
                w[0][0] * w[0][0] * v[0] + w[0][1] * w[0][1] * v[1],
                w[1][0] * w[1][0] * v[0] + w[1][1] * w[1][1] * v[1],
            ]
        };
        for s in [&mut self.state, &mut self.anchor] {
            let c = apply([s[0], s[1]]);
            *s = [c[0] + w[0][2], c[1] + w[1][2], s[2] + zoom, s[3] + zoom];
        }
        let v = apply([self.velocity[0], self.velocity[1]]);
        [self.velocity[0], self.velocity[1]] = v;
        for c in [
            &mut self.variance,
            &mut self.cross,
            &mut self.velocity_variance,
        ] {
            let m = square([c[0], c[1]]);
            [c[0], c[1]] = m;
        }
    }

    /// Propagate the motion posterior over `dt` seconds; `age` is the seconds since the last
    /// observation at the start of the step.
    fn advance(&mut self, age: f64, dt: f64) {
        let (decay, step, integral, integrated) = transition(dt);
        let residual = [0, 1].map(|i| {
            2.0 * self.innovation[i].powi(2).min(4.0)
                * (-2.0 * age.max(0.0) / INNOVATION_TIME).exp()
        });
        for i in 0..4 {
            self.state[i] += step * self.velocity[i];
            self.velocity[i] *= decay;
        }
        // Widen the center forecast as speed or time between observations increases.
        let span2 = extent(&self.state).map(|e| e * e);
        let scale = (dt / 0.1).min(1.0);
        let process = [0, 1].map(|i| {
            let energy = self.velocity[i].powi(2) + (dt / 0.20).powi(2).min(2.0) * span2[i];
            0.63_f64.powi(2) * scale * span2[i]
                + (0.85_f64.powi(2) * scale * span2[i]).min(0.54_f64.powi(2) * energy)
        });
        let noise: V4 = [process[0], process[1], 0.315_f64.powi(2), 0.315_f64.powi(2)];
        let (qxx, qxv, qvv) = innovation_transition(dt);
        for i in 0..4 {
            let (cross, vv) = (self.cross[i], self.velocity_variance[i]);
            self.variance[i] += 2.0 * step * cross + step * step * vv + noise[i] * integrated;
            self.cross[i] = decay * (cross + step * vv) + 0.5 * noise[i] * step * step;
            self.velocity_variance[i] = decay * decay * vv + noise[i] * integral;
        }
        for i in 0..2 {
            let excess = span2[i] * residual[i];
            self.variance[i] += qxx * excess;
            self.cross[i] += qxv * excess;
            self.velocity_variance[i] += qvv * excess;
        }
    }

    /// The box `m` of a shown observation scoring `score`, pulled toward the filtered box by at
    /// most the box's own size on each axis.
    fn smooth(&self, m: [f64; 4], score: f64) -> [f32; 4] {
        let span = [m[2] - m[0], m[3] - m[1]];
        let p = corners(&self.state);
        let w = (1.0 - score).powf(0.75);
        [0, 1, 2, 3].map(|k| {
            let estimate = p[k].clamp(m[k] - span[k % 2], m[k] + span[k % 2]);
            ((1.0 - w) * m[k] + w * estimate) as f32
        })
    }
}

/// A tracked detection: its row (`None` for a box recovered from before NMS), box, track id,
/// score and class.
pub(super) struct Hit {
    pub(super) idx: Option<usize>,
    pub(super) xyxy: [f32; 4],
    pub(super) id: u64,
    pub(super) score: f32,
    pub(super) cls: f32,
}

/// One detection of a frame.
struct Det {
    /// Corners and size of the box.
    b: [f64; 4],
    size: V2,
    /// Center and log size.
    state: V4,
    conf: f64,
    label: i64,
    /// Trust in the left, top, right and bottom edges, below 1 where an edge is hidden.
    low: V2,
    high: V2,
    /// Normalized detector features, empty without them, pooled to 64 values when they allow it.
    feat: Vec<f64>,
    /// The unit per-point features before pooling.
    full: Vec<f64>,
    /// Visibility of the four sampled points, which is known for axis-aligned boxes.
    quad: Option<V4>,
}

impl Det {
    /// A detection of box `b`, without features.
    fn new(b: [f64; 4], conf: f64, label: i64) -> Self {
        let size = [(b[2] - b[0]).max(1.0), (b[3] - b[1]).max(1.0)];
        Self {
            b,
            size,
            state: [
                b[0] + size[0] * 0.5,
                b[1] + size[1] * 0.5,
                size[0].ln(),
                size[1].ln(),
            ],
            conf,
            label,
            low: [1.0; 2],
            high: [1.0; 2],
            feat: Vec::new(),
            full: Vec::new(),
            quad: None,
        }
    }
}

/// The tracker state of one video.
#[derive(Debug, Clone)]
pub(super) struct UltralyticsTracker {
    tracks: Vec<Ut>,
    next_id: u64,
    time: f64,
    /// The fading share of weak detections in a frame.
    clutter: f64,
    /// How crowded the frame is with confident detections, in `[0, 1]`.
    density: f64,
    /// The running mean and between-object variance of the features of the scene.
    scene: Option<(Vec<f64>, Vec<f64>)>,
    /// The classes to track and at most how many of their rows, when detections hold every class.
    pub(super) classes: Option<(Vec<usize>, usize)>,
    /// The NMS `IoU` and `max_det`, when tracks can take back boxes that NMS dropped.
    pub(super) nms: Option<(f64, usize)>,
}

impl UltralyticsTracker {
    pub(super) const fn is_empty(&self) -> bool {
        self.tracks.is_empty()
    }

    pub(super) const fn new() -> Self {
        Self {
            tracks: Vec::new(),
            next_id: 1,
            time: 0.0,
            clutter: 0.30,
            density: 0.0,
            scene: None,
            classes: None,
            nms: None,
        }
    }

    /// Estimate which detection edges are visible from the image border and overlapping boxes
    /// of the same class in front.
    fn visibility(dets: &mut [Det], shape: (usize, usize)) {
        let (h, w) = (shape.0 as f64, shape.1 as f64);
        for d in dets.iter_mut() {
            let border = [(0.025 * d.size[0]).max(2.0), (0.025 * d.size[1]).max(2.0)];
            d.low = [0, 1].map(|i| (d.b[i] / border[i]).clamp(0.0, 1.0));
            d.high = [0, 1].map(|i| (([w, h][i] - d.b[2 + i]) / border[i]).clamp(0.0, 1.0));
        }
        let covers: Vec<(V2, V2)> = (0..dets.len())
            .map(|i| {
                let a = &dets[i];
                let (mut occ_low, mut occ_high) = ([0.0_f64; 2], [0.0_f64; 2]);
                for (j, o) in dets.iter().enumerate() {
                    // A weak foreground cue: an overlapping box that ends lower.
                    let dx = (a.b[2].min(o.b[2]) - a.b[0].max(o.b[0])).max(0.0);
                    let dy = (a.b[3].min(o.b[3]) - a.b[1].max(o.b[1])).max(0.0);
                    if j == i
                        || dx * dy < 0.15 * a.size[0] * a.size[1]
                        || o.b[3] <= a.b[3] + 0.05 * a.size[1]
                        || o.conf <= 0.45
                        || o.label != a.label
                    {
                        continue;
                    }
                    let cover = [(dy / a.size[1]).min(1.0), (dx / a.size[0]).min(1.0)];
                    for k in 0..2 {
                        if o.b[k] <= a.b[k] && o.b[2 + k] > a.b[k] {
                            occ_low[k] = f64::max(occ_low[k], cover[k]);
                        }
                        if o.b[k] < a.b[2 + k] && o.b[2 + k] >= a.b[2 + k] {
                            occ_high[k] = f64::max(occ_high[k], cover[k]);
                        }
                    }
                }
                (occ_low, occ_high)
            })
            .collect();
        for (d, (occ_low, occ_high)) in dets.iter_mut().zip(covers) {
            for k in 0..2 {
                d.low[k] *= 1.0 - occ_low[k];
                d.high[k] *= 1.0 - occ_high[k];
            }
        }
    }

    /// Overlap, geometric score and class-aware gate of every track and detection.
    fn geometry(&self, dets: &[Det]) -> (Array2<f64>, Array2<f64>, Array2<bool>) {
        let dim = (self.tracks.len(), dets.len());
        let preds: Vec<[f64; 4]> = self.tracks.iter().map(|t| corners(&t.state)).collect();
        let ext: Vec<V2> = self.tracks.iter().map(|t| extent(&t.state)).collect();
        let mut overlap = Array2::from_shape_fn(dim, |(i, j)| iou(&preds[i], &dets[j].b));
        let var = |i: usize, j: usize| {
            let (t, d) = (&self.tracks[i], &dets[j]);
            [
                t.variance[0] + (d.size[0] * 0.13).powi(2),
                t.variance[1] + (d.size[1] * 0.13).powi(2),
            ]
        };
        let mut distance = Array2::from_shape_fn(dim, |(i, j)| {
            let (t, d, v) = (&self.tracks[i], &dets[j], var(i, j));
            (d.state[0] - t.state[0]).powi(2) / v[0] + (d.state[1] - t.state[1]).powi(2) / v[1]
        });
        let same = |i: usize, j: usize| self.tracks[i].label == dets[j].label;
        // Rebuild only the detector edges that could be hidden from view.
        for i in 0..dim.0 {
            for j in 0..dim.1 {
                let d = &dets[j];
                let hidden = d.low.iter().chain(&d.high).any(|&v| v < 0.95);
                if overlap[[i, j]] <= 0.05 || !same(i, j) || !hidden {
                    continue;
                }
                let p = &preds[i];
                let lo = [0, 1].map(|k| d.b[k] + 0.5 * (p[k] - d.b[k]).min(0.0) * (1.0 - d.low[k]));
                let hi = [0, 1].map(|k| {
                    d.b[2 + k] + 0.5 * (p[2 + k] - d.b[2 + k]).max(0.0) * (1.0 - d.high[k])
                });
                let common: f64 = (0..2)
                    .map(|k| (p[2 + k].min(hi[k]) - p[k].max(lo[k])).max(0.0))
                    .product();
                let (e, v) = (ext[i], var(i, j));
                let revised =
                    common / (e[0] * e[1] + (hi[0] - lo[0]) * (hi[1] - lo[1]) - common).max(1.0);
                let r = [0, 1].map(|k| (lo[k] + hi[k]) * 0.5 - self.tracks[i].state[k]);
                // The original geometry stays as a separate observation hypothesis.
                overlap[[i, j]] = overlap[[i, j]].max(revised);
                distance[[i, j]] = distance[[i, j]].min(r[0] * r[0] / v[0] + r[1] * r[1] / v[1]);
            }
        }
        let gate = Array2::from_shape_fn(dim, |(i, j)| {
            (distance[[i, j]] < 25.0 || overlap[[i, j]] > 0.1) && same(i, j)
        });
        let density = self.density;
        let score = Array2::from_shape_fn(dim, |(i, j)| {
            let (t, d) = (&self.tracks[i], &dets[j]);
            let age = self.time - t.last;
            let y = (preds[i][3].min(d.b[3]) - preds[i][1].max(d.b[1])).max(0.0);
            let mut s = overlap[[i, j]] * (0.5 + 0.5 * y / (ext[i][1] + d.size[1] - y).max(1.0));
            // A nearby center can support a fast target even when its boxes barely overlap.
            if gate[[i, j]] && s < 0.82 {
                let scale = (d.state[2] - t.state[2]).abs() + (d.state[3] - t.state[3]).abs();
                let missed = if t.missed > 0 { age } else { 0.0 };
                let spread = distance[[i, j]] / (20.0 - 6.0 * density);
                s = s.max((0.82 - 0.17 * density) * (-scale - missed - spread).exp());
            }
            s * (-0.4 * (d.conf - t.confidence).abs() / (1.0 + age)).exp()
        });
        (overlap, score, gate)
    }

    /// Match the detections to the tracks, `-1` for none.
    #[allow(clippy::too_many_lines)]
    fn associate(&self, dets: &[Det], shape: (usize, usize), low_thresh: f64) -> Vec<i64> {
        let (overlap, mut score, gate) = self.geometry(dets);
        let (n, m) = score.dim();
        // A detection that several tracks gate, or a track that missed the last frame.
        let crowded: Vec<bool> = (0..m)
            .map(|j| gate.column(j).iter().filter(|&&g| g).count() > 1)
            .collect();
        let ambiguous = |i: usize, j: usize| crowded[j] || self.tracks[i].missed > 0;
        self.appearance(dets, &overlap, &gate, &ambiguous, &mut score);
        self.rank_known(dets, &gate, &mut score);
        let (h, w) = (shape.0 as f64, shape.1 as f64);
        for (i, t) in self.tracks.iter().enumerate() {
            let age = self.time - t.last;
            // Penalize a match to a track that was moving out of view.
            if t.missed > 0 && age > 0.12 {
                let a = corners(&t.anchor);
                let margin = [a[0], a[1], w - a[2], h - a[3]];
                let dir = [t.state[0] - t.anchor[0], t.state[1] - t.anchor[1]];
                let e = extent(&t.state);
                let scale = [0, 1, 0, 1].map(|k| e[k].max(1.0));
                let outward = [-dir[0], -dir[1], dir[0], dir[1]];
                let strength = (0..4)
                    .map(|k| {
                        (outward[k] / (0.5 * scale[k])).clamp(0.0, 1.0)
                            * (1.0 - margin[k] / (0.3 * scale[k])).clamp(0.0, 1.0)
                    })
                    .fold(0.0, f64::max);
                let cost = 0.1 * strength * (1.0 - (-(age - 0.12) / 0.25).exp());
                score.row_mut(i).mapv_inplace(|s| s - cost);
            }
            let discount = (-age * 0.15).exp();
            for (j, d) in dets.iter().enumerate() {
                let s = &mut score[[i, j]];
                *s = if gate[[i, j]] {
                    *s * discount - 0.25 * (0.6 - d.conf).max(0.0)
                } else {
                    -1.0
                };
            }
        }
        for (i, t) in self.tracks.iter().enumerate() {
            let e = extent(&t.state);
            // Prefer motion along the last observed heading, less after a gap or at low speed.
            let v = [0, 1].map(|k| t.velocity[k] / e[k]);
            let reliable = (-(self.time - t.last) / 0.6).exp();
            let a = corners(&t.anchor);
            let edge = [a[0].min(w - a[2]), a[1].min(h - a[3])];
            for (j, d) in dets.iter().enumerate() {
                if !ambiguous(i, j) || score[[i, j]] <= 0.14 {
                    continue;
                }
                let u = [0, 1].map(|k| (d.state[k] - t.anchor[k]) / e[k]);
                let norm = ((dot(&v, &v) + 0.16) * (dot(&u, &u) + 0.0625)).sqrt();
                score[[i, j]] += 0.22 * reliable * (1.0 - overlap[[i, j]]) * dot(&v, &u) / norm;
                // A clipped box near an image edge often overlaps a larger neighbor entering.
                let gain = (0..2)
                    .filter(|&k| edge[k] < 0.05 * e[k])
                    .map(|k| (d.size[k] / t.anchor[2 + k].exp() - 1.15).max(0.0))
                    .fold(0.0, f64::max);
                score[[i, j]] *= (-2.0 * gain).exp();
            }
        }
        // Competing tracks and detections both have to prefer a crowded match. In sparse scenes,
        // favor recent observations with high confidence. Tentative tracks weigh less until shown.
        let density = self.density;
        let recent: Vec<f64> = (self.tracks.iter())
            .map(|t| (t.reported - self.time).exp())
            .collect();
        for (i, t) in self.tracks.iter().enumerate() {
            let missed = f64::from(u8::from(t.missed > 0));
            let bias =
                (0.08 + 0.20 * (0.65 - t.confidence).max(0.0)) * missed * (1.0 - 0.65 * recent[i]);
            for (j, d) in dets.iter().enumerate() {
                let s = &mut score[[i, j]];
                *s -= density * bias.min(0.8 * (*s - 0.20).max(0.0));
                *s *= 1.0 - density * 0.25 * (0.70 - d.conf).max(0.0);
            }
        }
        let best_track: Vec<f64> = (0..m)
            .map(|j| score.column(j).fold(0.20_f64, |a, &s| a.max(s)))
            .collect();
        let best_det: Vec<f64> = (0..n)
            .map(|i| score.row(i).fold(f64::NEG_INFINITY, |a, &s| a.max(s)))
            .collect();
        let weak: Vec<bool> = dets.iter().map(|d| d.conf < low_thresh).collect();
        let mut reward = Array2::from_shape_fn((n, m), |(i, j)| {
            let (t, d, s) = (&self.tracks[i], &dets[j], score[[i, j]]);
            let s =
                s * (1.0 - density * (1.0 - (s.max(0.0) / best_track[j].max(best_det[i])).sqrt()));
            let priority = if t.established() {
                1.0 + 0.5 * density * recent[i] * t.confidence
            } else {
                0.1
            };
            let mut r = (s - 0.20).max(0.0) * priority;
            if density < 1.0 {
                let trust = (0.5 + 0.5 * recent[i]) * (1.0 + t.confidence);
                r *= 1.0 + (1.0 - density) * (trust * (1.0 + d.conf) - 1.0);
            }
            // A faint observation can update the motion of an established identity, but cannot
            // start or show a track.
            let known = t.established() && self.time - t.trusted <= 0.25 && t.peak >= 0.75;
            if weak[j] && !(known && overlap[[i, j]] >= 0.30) {
                r = 0.0;
            }
            r
        });
        let mut matched = vec![-1_i64; m];
        // Match the trusted detections first; only the tracks left can take the weaker ones.
        for faint in [false, true] {
            let cols: Vec<usize> = (0..m).filter(|&j| weak[j] == faint).collect();
            let top = (cols.iter())
                .flat_map(|&j| reward.column(j).to_vec())
                .fold(0.0, f64::max);
            if top <= 0.0 {
                continue;
            }
            let local = Array2::from_shape_fn((n, cols.len()), |(i, b)| reward[[i, cols[b]]] / top);
            for (i, b) in maximize(&local) {
                if local[[i, b]] > 0.0 {
                    matched[cols[b]] = i as i64;
                    reward.row_mut(i).fill(0.0);
                }
            }
        }
        matched
    }

    /// Add the appearance gain to the score of every gated pair of a known track that is
    /// `ambiguous` and has geometric support.
    fn appearance(
        &self,
        dets: &[Det],
        overlap: &Array2<f64>,
        gate: &Array2<bool>,
        ambiguous: &impl Fn(usize, usize) -> bool,
        score: &mut Array2<f64>,
    ) {
        let Some((background, between)) = &self.scene else {
            return;
        };
        let dim = background.len();
        let d = dim as f64;
        let scene: Vec<f64> = between.iter().map(|b| b.max(0.08 / d)).collect();
        let other: Vec<Vec<f64>> = dets
            .iter()
            .map(|det| {
                (0..dim)
                    .map(|c| ((det.feat[c] - background[c]).powi(2) / (3.0 * scene[c])).ln_1p())
                    .collect()
            })
            .collect();
        let mut evidence = vec![0.0; dim];
        for (i, t) in self.tracks.iter().enumerate() {
            let Some(app) = &t.app else { continue };
            let grown = 1.0 + self.time - app.time;
            let var: Vec<f64> = (0..dim)
                .map(|c| (app.var[c].max(0.06 / d) * grown).max(0.08 * scene[c]))
                .collect();
            for (j, det) in dets.iter().enumerate() {
                if !gate[[i, j]] || !ambiguous(i, j) || score[[i, j]] < 0.2 {
                    continue;
                }
                let scale = (1.0 - overlap[[i, j]]).max(0.3);
                for c in 0..dim {
                    let same = ((det.feat[c] - app.mean[c]).powi(2) / (3.0 * var[c])).ln_1p();
                    evidence[c] = 0.5 * (scene[c] / var[c]).ln() + 2.0 * (other[j][c] - same);
                }
                let mean = |part: &[f64]| part.iter().sum::<f64>() / part.len() as f64;
                let total = det.quad.map_or_else(
                    || mean(&evidence),
                    |q| {
                        let trust = q.map(|v| 1.0 - 0.9 * (1.0 - v));
                        let parts = evidence.chunks(dim / 4).zip(trust);
                        parts.map(|(p, r)| mean(p) * r).sum::<f64>() / trust.iter().sum::<f64>()
                    },
                );
                score[[i, j]] += 0.4 * ((0.5 + total).clamp(0.0, 1.0) - 0.3) * scale;
            }
        }
    }

    /// Discount the weaker per-point descriptor matches of the known tracks that gate a detection
    /// against the strongest of them.
    fn rank_known(&self, dets: &[Det], gate: &Array2<bool>, score: &mut Array2<f64>) {
        for (j, d) in dets.iter().enumerate() {
            let known: Vec<(usize, f64)> = (0..self.tracks.len())
                .filter(|&i| gate[[i, j]])
                .filter_map(|i| {
                    let app = self.tracks[i].app.as_ref()?;
                    Some((i, dot(&app.full, &d.full)))
                })
                .collect();
            if known.len() >= 2 {
                let best = known.iter().map(|k| k.1).fold(f64::NEG_INFINITY, f64::max);
                for (i, dot) in known {
                    score[[i, j]] += 0.25 * (dot - best);
                }
            }
        }
    }

    /// Correct the edges of an observation that a hidden edge truncates and return the
    /// innovation, the corrected low and high corners and the corrections of each.
    fn observation_error(t: &Ut, d: &Det) -> (V4, (V2, V2), (V2, V2)) {
        let p = corners(&t.state);
        // A box cut by the frame cannot tell how far the object reaches past it.
        let span = [0, 1].map(|k| d.b[2 + k] - d.b[k]);
        let cl = [0, 1].map(|k| ((p[k] - d.b[k]).min(0.0) * (1.0 - d.low[k])).max(-span[k]));
        let ch =
            [0, 1].map(|k| ((p[2 + k] - d.b[2 + k]).max(0.0) * (1.0 - d.high[k])).min(span[k]));
        let lo = [0, 1].map(|k| d.b[k] + 0.8 * cl[k]);
        let hi = [0, 1].map(|k| d.b[2 + k] + 0.8 * ch[k]);
        let revised = [
            (lo[0] + hi[0]) / 2.0,
            (lo[1] + hi[1]) / 2.0,
            (hi[0] - lo[0]).max(1.0).ln(),
            (hi[1] - lo[1]).max(1.0).ln(),
        ];
        let delta = [0, 1, 2, 3].map(|k| revised[k] - t.state[k]);
        (delta, (lo, hi), (cl, ch))
    }

    /// Fold the features `rows` of the trusted detections of every class into the mean and the
    /// between-object variance of the scene.
    fn observe_scene(&mut self, rows: &[Vec<f64>], dt: f64) {
        if rows.is_empty() {
            return;
        }
        let n = rows.len() as f64;
        let mean: Vec<f64> = (0..rows[0].len())
            .map(|c| rows.iter().map(|r| r[c]).sum::<f64>() / n)
            .collect();
        let Some((background, between)) = &mut self.scene else {
            self.scene = Some((mean.clone(), vec![0.5 / mean.len() as f64; mean.len()]));
            return;
        };
        let gain = -(-dt).exp_m1();
        for c in 0..mean.len() {
            let delta = mean[c] - background[c];
            let var = rows.iter().map(|r| (r[c] - mean[c]).powi(2)).sum::<f64>() / n;
            between[c] = (1.0 - gain) * between[c] + gain * (var + (1.0 - gain) * delta * delta);
            background[c] += gain * delta;
        }
    }

    /// Fold the accepted observation `d` into track `k`.
    fn update_match(&mut self, k: usize, d: &Det, reliable: bool, dt: f64) {
        let time = self.time;
        let t = &mut self.tracks[k];
        let r = f64::from(u8::from(reliable));
        let weight = 1.0 + 6.0 * (1.0 - d.conf).powi(2);
        let noise: V4 =
            [d.size[0] * 0.06, d.size[1] * 0.06, 0.10, 0.10].map(|v| 1.6 * v * v * weight);
        let (mut delta, (lo, hi), (cl, ch)) = Self::observation_error(t, d);
        let (prior_var, prior_cross) = (t.variance, t.cross);
        let mut total: V4 = [0, 1, 2, 3].map(|i| prior_var[i] + noise[i]);
        // Large center and size errors in a weak observation are evidence of detector noise.
        let pos_err = [0, 1].map(|i| delta[i] / total[i].sqrt());
        let center_error: f64 = pos_err.iter().map(|v| v * v).sum();
        let size_error: f64 = (2..4).map(|i| delta[i] * delta[i] / total[i]).sum();
        let agreement = (t.innovation[0] * pos_err[0] + t.innovation[1] * pos_err[1]).max(0.0);
        let weak = (1.0 - d.conf) * (size_error / 3.0).min(1.0) / (1.0 + agreement);
        let extra = (0.8 * (center_error - 2.0).max(0.0) * weak).min(4.0);
        total = [0, 1, 2, 3].map(|i| total[i] + noise[i] * extra);
        let mut gain: V4 = [0, 1, 2, 3].map(|i| prior_var[i] / total[i]);
        let mut vel_gain: V4 = [0, 1, 2, 3].map(|i| prior_cross[i] / total[i]);
        let mut position: V4 = [0, 1, 2, 3].map(|i| gain[i] * delta[i]);
        let mut motion: V4 = [0, 1, 2, 3].map(|i| vel_gain[i] * delta[i]);
        if cl.iter().chain(&ch).any(|&c| c != 0.0) {
            // Project independent edge noise into each center and log-size measurement pair.
            let span = [0, 1].map(|k| (hi[k] - lo[k]).max(1.0));
            let (el, eh) = (cl.map(|c| (0.8 * c).powi(2)), ch.map(|c| (0.8 * c).powi(2)));
            let mut residual = [0.0; 4];
            let mut diagonal = [0.0; 4];
            let mut det = [0.0; 4];
            for a in 0..2 {
                let edge_var = el[a] + eh[a];
                let cv = total[a] + 0.25 * edge_var;
                let sv = total[2 + a] + edge_var / (span[a] * span[a]);
                let cov = 0.5 * (eh[a] - el[a]) / span[a];
                let denom = cv * sv - cov * cov;
                residual[a] = (sv * delta[a] - cov * delta[2 + a]) / denom;
                residual[2 + a] = (cv * delta[2 + a] - cov * delta[a]) / denom;
                (diagonal[a], diagonal[2 + a]) = (sv, cv);
                (det[a], det[2 + a]) = (denom, denom);
            }
            for i in 0..4 {
                delta[i] = residual[i] * total[i];
                position[i] = prior_var[i] * residual[i];
                motion[i] = prior_cross[i] * residual[i];
                gain[i] = prior_var[i] * diagonal[i] / det[i];
                vel_gain[i] = prior_cross[i] * diagonal[i] / det[i];
            }
        }
        if reliable && !d.feat.is_empty() {
            // Downweight appearance updates from low-confidence or poorly localized observations.
            let innovation: f64 = (0..2).map(|i| delta[i] * delta[i] / total[i]).sum();
            let rate = (1.0 / (1.0 + f64::from(t.hits))).max(0.12)
                * (0.25 + d.conf - 0.12 * innovation).clamp(0.10, 1.0);
            t.app
                .get_or_insert_with(|| App::new(d, time))
                .learn(d, rate, time);
        }
        let norm = [0, 1].map(|i| (delta[i] / total[i].sqrt()).clamp(-3.0, 3.0));
        let alpha = -(-dt / INNOVATION_TIME).exp_m1() * r * f64::from(u8::from(t.missed == 1));
        for i in 0..4 {
            t.velocity[i] += motion[i];
            t.state[i] += position[i];
            t.velocity_variance[i] -= vel_gain[i] * prior_cross[i];
            t.cross[i] *= 1.0 - gain[i];
            t.variance[i] *= 1.0 - gain[i];
        }
        for i in 0..2 {
            t.innovation[i] += alpha * (norm[i] * d.low[i] * d.high[i] - t.innovation[i]);
        }
        let gap = time - t.last;
        t.confidence += -(-dt / 0.25).exp_m1() * (d.conf - t.confidence) * r;
        t.peak = t.peak.max(d.conf);
        t.pending = if t.missed > 1 && (gap >= 1.0 || t.pending > 0) {
            2
        } else {
            t.pending.saturating_sub(u32::from(reliable))
        };
        t.anchor = d.state;
        t.hits += u32::from(reliable);
        t.missed = 0;
        t.last = time;
        if reliable {
            t.trusted = time;
        }
    }

    /// How much evidence each detection needs to start a track, from its size against the other
    /// objects of its class `group` in view, and how far behind them it looks. Also measures how
    /// crowded the frame is.
    fn birth_prior(
        &mut self,
        dets: &[Det],
        (group, groups): (&[usize], usize),
        shape: (usize, usize),
        dt: f64,
        (seed, crowd, clean, sensitivity): (f64, f64, f64, f64),
    ) -> Vec<(f64, f64)> {
        let image = ((shape.0 * shape.1) as f64).sqrt();
        let scale: Vec<f64> = (dets.iter())
            .map(|d| d.size[1].min((d.size[0] * d.size[1]).sqrt()) / image)
            .collect();
        // Use high-confidence boxes to estimate the typical size of each class in this frame.
        let weights: Vec<f64> = dets.iter().map(|d| d.conf * d.conf).collect();
        let total: f64 = weights.iter().sum();
        self.density = (total / 24.0).powi(2).min(1.0);
        let per_class = |f: &dyn Fn(usize) -> f64| {
            let mut sum = vec![0.0; groups];
            for (j, &g) in group.iter().enumerate() {
                sum[g] += f(j);
            }
            sum
        };
        let mass = per_class(&|j| weights[j]);
        let portion = |j: usize| weights[j] / mass[group[j]].max(0.001);
        let typical = per_class(&|j| portion(j) * scale[j]);
        let ratio = |j: usize| scale[j] / typical[group[j]].max(0.001);
        let spread = per_class(&|j| portion(j) * (ratio(j) - 1.0).powi(2));
        // At a low frame rate, motion and scale carry less evidence against a new observation.
        let slow = (dt / 0.14).powi(4).min(1.0);
        (dets.iter().enumerate())
            .map(|(j, d)| {
                let g = group[j];
                let (mass, typical, spread, ratio) = (mass[g], typical[g], spread[g], ratio(j));
                let purity = (mass / total.max(0.001)).powi(2);
                let coherence = (-(spread / 0.3).powi(2)).exp();
                let focus = coherence * (mass / 12.0).min(1.0) * (typical / 0.10).powi(4).min(1.0);
                // Discount small background objects when one class dominates at a steady scale.
                let small = focus
                    * (1.0 - slow)
                    * purity
                    * (1.0 - ratio / (1.0 + spread)).max(0.0).powf(1.4);
                let same = coherence * (-(typical / 0.25).powi(4) - (ratio - 1.0).powi(2)).exp();
                let agreement = mass.min(1.0);
                let context = agreement * slow.max(crowd).max(same);
                let distance = agreement
                    * (d.size[1] / d.size[0]).min(1.0)
                    * (0.90 - ratio).max(0.0)
                    * (1.0 - context);
                let relief = clean.max(context) * (1.0 - 0.5 * clean);
                let risk = 2.5 * small * (1.0 - 0.5 * clean * purity)
                    + (0.6 * distance * (1.0 - relief)).min(0.2);
                let prior = seed - (seed - 0.25).max(0.0) * relief + risk * sensitivity;
                (prior, distance)
            })
            .collect()
    }

    /// The recently shown tracks among `waiting` that NMS took a box from, with that box: a
    /// candidate of their class that they and no other track prefer, and that fits them better
    /// than the detection that suppressed it.
    fn recover(
        &self,
        preds: &[[f64; 4]],
        dets: &[Det],
        (boxes, conf, cls): Candidates<'_>,
        (nms_iou, max_det): (f64, usize),
        (shown, low_thresh): (usize, f64),
    ) -> Vec<(usize, Det)> {
        let count = preds.len();
        let recent =
            |t: &Ut| self.time - t.reported < 1.0 && t.pending == 0 && t.confidence >= 0.25;
        let waiting: Vec<usize> = (0..count)
            .filter(|&i| self.tracks[i].missed > 0 && recent(&self.tracks[i]))
            .collect();
        if waiting.is_empty() || dets.len() >= max_det {
            return Vec::new();
        }
        let raw: Vec<Det> = (0..conf.len())
            .filter(|&r| {
                let b = boxes[r];
                f64::from(conf[r]) > low_thresh.max(0.25) && b[2] > b[0] && b[3] > b[1]
            })
            .map(|r| Det::new(boxes[r].map(f64::from), f64::from(conf[r]), cls[r] as i64))
            .collect();
        if raw.is_empty() {
            return Vec::new();
        }
        let fit = |p: &[f64; 4], label: i64, c: &Det| {
            if label == c.label { iou(p, &c.b) } else { 0.0 }
        };
        let active: Vec<usize> = (0..count)
            .filter(|&i| self.tracks[i].missed == 0 || recent(&self.tracks[i]))
            .collect();
        let mut out = Vec::new();
        for &w in &waiting {
            let label = self.tracks[w].label;
            let best = argmax(raw.iter().map(|c| fit(&preds[w], label, c)));
            let choice = &raw[best];
            let quality = fit(&preds[w], label, choice);
            // Matched tracks compete too, so another track cannot take their duplicate.
            let rival =
                argmax((active.iter()).map(|&i| fit(&preds[i], self.tracks[i].label, choice)));
            let other = (dets.iter())
                .map(|d| fit(&d.b, d.label, choice))
                .fold(f64::NEG_INFINITY, f64::max);
            let mutual = active.get(rival) == Some(&w);
            if mutual && quality > other && other > nms_iou && other < 0.97 {
                let c = Det::new(choice.b, choice.conf, choice.label);
                out.push((w, c));
            }
        }
        out.truncate(max_det.saturating_sub(shown));
        out
    }

    /// Advance the tracks by `dt` seconds over a frame of `shape` and return the shown ones.
    /// `warp` is the camera motion since the last frame, `low`, `new` and `max_age` the
    /// `track_low_thresh`, `new_track_thresh` and `max_age` settings. `feats` holds the detector
    /// features of every box, and whether the boxes are axis-aligned. A recently shown track that
    /// misses this frame can take back a box of `candidates` that NMS dropped.
    #[allow(clippy::too_many_lines, clippy::too_many_arguments)]
    pub(super) fn update(
        &mut self,
        (boxes, conf, label): (&[[f32; 4]], &[f32], &[f32]),
        shape: (usize, usize),
        warp: &Warp,
        dt: f64,
        (low_thresh, new_thresh, max_age): (f64, f64, f64),
        feats: Option<(&Array2<f32>, bool)>,
        candidates: Option<Candidates<'_>>,
    ) -> Vec<Hit> {
        self.time += dt;
        let floor = low_thresh.min(f64::from(RECOVERY_FLOOR));
        let idx: Vec<usize> = (0..conf.len())
            .filter(|&i| {
                let b = boxes[i];
                f64::from(conf[i]) >= floor
                    && b.iter().all(|v| v.is_finite())
                    && b[2] > b[0]
                    && b[3] > b[1]
            })
            .collect();
        let mut dets: Vec<Det> = idx
            .iter()
            .map(|&i| {
                let mut d = Det::new(boxes[i].map(f64::from), f64::from(conf[i]), label[i] as i64);
                d.full = feats.map_or_else(Vec::new, |(f, _)| {
                    f.row(i).iter().map(|&v| f64::from(v)).collect()
                });
                unit(&mut d.full);
                // Scene-relative evidence pools 64 channels; the full descriptor ranks candidates.
                d.feat = if !d.full.is_empty() && d.full.len().is_multiple_of(64) {
                    let group = d.full.len() / 64;
                    (d.full.chunks(group))
                        .map(|g| g.iter().sum::<f64>() / group as f64)
                        .collect()
                } else {
                    d.full.clone()
                };
                unit(&mut d.feat);
                d
            })
            .collect();
        // Measure clutter, object scale and appearance over every class before picking the ones
        // to track.
        let seed = low_thresh.max(new_thresh);
        let weak_mass: f64 = (dets.iter())
            .map(|d| (1.0 - d.conf / seed.max(1e-8)).max(0.0))
            .sum();
        let clutter = (weak_mass + 0.3) / (dets.len() as f64 + 1.0);
        self.clutter += -(-dt / 0.6).exp_m1() * (clutter - self.clutter);
        let clean = (-(self.clutter / 0.22).powi(4)).exp();
        let crowd = (weak_mass / 50.0).powi(4).min(1.0);
        let mut labels: Vec<i64> = dets.iter().map(|d| d.label).collect();
        labels.sort_unstable();
        labels.dedup();
        let mut group: Vec<usize> = (dets.iter())
            .map(|d| labels.binary_search(&d.label).unwrap_or_default())
            .collect();
        let sensitivity = ((seed - 0.30) / 0.2).clamp(0.0, 1.0);
        let mut prior = self.birth_prior(
            &dets,
            (&group, labels.len()),
            shape,
            dt,
            (seed, crowd, clean, sensitivity),
        );
        let center: Option<Vec<f64>> = dets.first().filter(|d| !d.full.is_empty()).map(|d| {
            let n = dets.len() as f64;
            (0..d.full.len())
                .map(|c| dets.iter().map(|o| o.full[c]).sum::<f64>() / n)
                .collect()
        });
        let scene: Vec<Vec<f64>> = (dets.iter())
            .filter(|d| d.conf >= low_thresh && !d.feat.is_empty())
            .map(|d| d.feat.clone())
            .collect();
        let mut idx = idx;
        if let Some((c, max_det)) = &self.classes {
            // Every class is crowd evidence; only the requested ones are tracked, capped like NMS.
            let keep: Vec<usize> = (0..dets.len())
                .filter(|&j| c.contains(&(dets[j].label as usize)))
                .take(*max_det)
                .collect();
            let mut all: Vec<Option<Det>> = dets.into_iter().map(Some).collect();
            dets = keep.iter().filter_map(|&j| all[j].take()).collect();
            idx = keep.iter().map(|&j| idx[j]).collect();
            prior = keep.iter().map(|&j| prior[j]).collect();
            group = keep.iter().map(|&j| group[j]).collect();
        }
        let time = self.time;
        self.tracks.retain(|t| {
            let pending = t.hits >= 3 && t.missed <= 1;
            time - t.last <= max_age && (t.missed == 0 || t.established() || pending)
        });
        let count = self.tracks.len();
        let mut matched = vec![-1_i64; dets.len()];
        let mut preds = Vec::new();
        if count > 0 {
            for t in &mut self.tracks {
                t.warp(warp);
                t.advance(time - dt - t.last, dt);
            }
            preds = self.tracks.iter().map(|t| corners(&t.state)).collect();
            if !dets.is_empty() {
                Self::visibility(&mut dets, shape);
                if feats.is_some_and(|(_, axis_aligned)| axis_aligned) {
                    for d in &mut dets {
                        let ([l0, l1], [h0, h1]) = (d.low, d.high);
                        d.quad = Some([l0 * l1, h0 * l1, l0 * h1, h0 * h1]);
                    }
                }
                matched = self.associate(&dets, shape, low_thresh);
            }
            for t in &mut self.tracks {
                t.missed += 1;
            }
        }
        self.observe_scene(&scene, dt);
        for (j, d) in dets.iter().enumerate() {
            if matched[j] >= 0 {
                self.update_match(matched[j] as usize, d, d.conf >= low_thresh, dt);
            }
        }
        // Limit the adjustment to the configured prior, above all when a high score is asked for.
        let lowest = seed - (seed - 0.2).max(0.0).min(0.85 * (1.0 - seed));
        let relief = 0.32 * (weak_mass / 60.0).min(1.0);
        // A new track starts where no stronger or matched detection of its class overlaps it.
        let births: Vec<usize> = (0..dets.len())
            .filter(|&j| {
                let d = &dets[j];
                let admission = seed.min(prior[j].0) - relief;
                matched[j] == -1
                    && d.conf >= low_thresh
                    && d.conf as f32 >= lowest.max(admission) as f32
                    && !dets.iter().enumerate().any(|(o, r)| {
                        r.label == d.label
                            && (matched[o] >= 0 || r.conf > d.conf)
                            && iou(&d.b, &r.b) > 0.5
                    })
            })
            .collect();
        for j in births {
            let d = &dets[j];
            let s = d.state;
            self.tracks.push(Ut {
                id: self.next_id,
                label: d.label,
                state: s,
                velocity: [0.0; 4],
                variance: [d.size[0] * 0.15, d.size[1] * 0.15, 0.2, 0.2].map(|v| v * v),
                cross: [0.0; 4],
                velocity_variance: [d.size[0], d.size[1], 0.5, 0.5].map(|v| v * v),
                anchor: s,
                innovation: [0.0; 2],
                hits: 1,
                missed: 0,
                pending: 0,
                last: time,
                trusted: time,
                peak: d.conf,
                confidence: d.conf,
                reported: f64::NEG_INFINITY,
                evidence: 0.0,
                app: (!d.feat.is_empty()).then(|| App::new(d, time)),
            });
            matched[j] = (self.tracks.len() - 1) as i64;
            self.next_id += 1;
        }
        // The pooled features of the confident detections of each class, less the shared scene.
        let reference: Option<Vec<Vec<f64>>> = center.as_ref().map(|center| {
            let mut sum = vec![vec![0.0; center.len()]; labels.len()];
            for (d, &g) in dets.iter().zip(&group).filter(|(d, _)| d.conf >= 0.55) {
                for (s, (f, c)) in sum[g].iter_mut().zip(d.full.iter().zip(center)) {
                    *s += d.conf * d.conf * (f - c);
                }
            }
            sum
        });
        let confident: Vec<i64> = (self.tracks.iter())
            .filter(|t| t.peak >= 0.8)
            .map(|t| t.label)
            .collect();
        let strong = dets.iter().any(|d| d.conf >= 0.55);
        let mut hits = Vec::new();
        for j in (0..dets.len()).filter(|&j| matched[j] >= 0) {
            let d = &dets[j];
            let (prior, distance) = prior[j];
            let trusted = d.conf >= low_thresh;
            let t = &mut self.tracks[matched[j] as usize];
            // Compare the detection with confident examples of its class.
            let mut supported = crowd.max(clean);
            if strong && let (Some(center), Some(reference)) = (&center, &reference) {
                let r = &reference[group[j]];
                let sample: Vec<f64> = d.full.iter().zip(center).map(|(f, c)| f - c).collect();
                let affinity =
                    dot(r, &sample) / (dot(r, r).sqrt() * dot(&sample, &sample).sqrt()).max(0.001);
                supported = supported.max((0.50 + affinity * 1.25).clamp(0.0, 1.0));
            }
            // Measure speed against both its uncertainty and the size of the object.
            let power = t.velocity[0].powi(2) + t.velocity[1].powi(2);
            let noise = t.velocity_variance[0] + t.velocity_variance[1];
            let motion = power / (power + noise + 0.65 * d.size[0] * 0.65 * d.size[1])
                * (1.0 - distance.min(1.0));
            // Require more evidence in clutter while this class has no confident track.
            let unsupported = if confident.contains(&d.label) {
                0.0
            } else {
                ((0.8 - t.peak) / 0.1).clamp(0.0, 1.0) * sensitivity * (1.0 - crowd.max(clean))
            };
            let supported = motion.max(supported);
            let recent = time - t.reported <= 0.50;
            let minimum = f64::from(
                seed.min((0.50 - 0.32 * supported).max(0.75 * clean * self.density)) as f32,
            );
            let minimum = minimum + unsupported * (seed - minimum);
            // Gather evidence in seconds: a steady detection at the configured score always votes
            // for showing the track.
            let vote = if d.conf >= minimum {
                1.0 + (1.0 - distance / 0.5).max(0.0) * (motion + 8.0 * (d.conf - minimum))
            } else {
                -1.0
            };
            let gained = if trusted { dt.min(0.5) * vote } else { 0.0 };
            t.evidence = (t.evidence + gained).clamp(0.0, 1.0);
            let exposure = t.evidence;
            let confidence = t.confidence;
            let error = [0, 1]
                .map(|k| (d.state[k] - t.state[k]) / d.size[k])
                .iter()
                .map(|v| v * v)
                .sum::<f64>()
                .sqrt();
            let quality = confidence + 0.15 * (t.peak - confidence) - 0.65 * error.min(0.40);
            let ready = (t.hits >= 2
                && (recent || confidence >= 0.62 || exposure >= 0.60 - 0.35 * motion))
                || confidence >= seed.max(0.72 + dt);
            let credible = (quality + 0.12 * f64::from(u8::from(recent))
                >= prior + 0.5 * unsupported - 0.14 * exposure.max(supported)
                || (exposure >= 0.9 && confidence >= seed))
                && (recent || confidence >= minimum.min(prior));
            if ready && credible && t.pending == 0 && trusted {
                t.reported = time;
                hits.push(Hit {
                    idx: Some(idx[j]),
                    xyxy: t.smooth(d.b, d.conf),
                    id: t.id,
                    score: conf[idx[j]],
                    cls: label[idx[j]],
                });
            }
        }
        if let (Some(candidates), Some(nms)) = (candidates, self.nms)
            && count > 0
            && !dets.is_empty()
        {
            let (ids, mut found): (Vec<usize>, Vec<Det>) = self
                .recover(&preds, &dets, candidates, nms, (hits.len(), low_thresh))
                .into_iter()
                .unzip();
            Self::visibility(&mut found, shape);
            for (k, c) in ids.into_iter().zip(found) {
                // A box from before NMS updates motion only: its appearance can be the occluder's.
                self.update_match(k, &c, true, dt);
                let t = &mut self.tracks[k];
                t.reported = time;
                hits.push(Hit {
                    idx: None,
                    xyxy: t.smooth(c.b, c.conf),
                    id: t.id,
                    score: c.conf as f32,
                    cls: c.label as f32,
                });
            }
        }
        hits
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::tracker::gmc::IDENTITY;

    fn step(t: &mut UltralyticsTracker, boxes: &[[f32; 4]], conf: &[f32]) -> Vec<Hit> {
        let label = vec![0.0; boxes.len()];
        t.update(
            (boxes, conf, &label),
            (480, 640),
            &IDENTITY,
            1.0 / 30.0,
            (0.1, 0.55, 10.0),
            None,
            None,
        )
    }

    #[test]
    fn test_ultralytics_tracker_starts_equal_confidence_overlaps_together_and_skips_bad_boxes() {
        let mut t = UltralyticsTracker::new();
        let same = [10.0, 10.0, 60.0, 90.0];
        step(&mut t, &[same, same], &[0.9, 0.9]);
        assert_eq!(t.tracks.len(), 2);
        let mut t = UltralyticsTracker::new();
        step(&mut t, &[[0.0, 0.0, f32::INFINITY, f32::INFINITY]], &[0.9]);
        assert!(t.tracks.is_empty());
    }

    #[test]
    fn test_weak_box_at_the_old_place_does_not_take_a_fast_track_id() {
        let mut t = UltralyticsTracker::new();
        let mut frame = |boxes: &[[f32; 4]], conf: &[f32]| {
            let label = vec![0.0; boxes.len()];
            let limits = (0.1, 0.55, 10.0);
            t.update(
                (boxes, conf, &label),
                (640, 640),
                &IDENTITY,
                1.0 / 30.0,
                limits,
                None,
                None,
            )
        };
        let old = [200.0, 175.0, 328.0, 431.0];
        let mut previous = Vec::new();
        for _ in 0..10 {
            previous = frame(&[old], &[0.9]);
        }
        // The track moved on, with a duplicate next to it, and a faint box stayed behind.
        let moved = [
            [295.0, 175.0, 423.0, 431.0],
            [318.0, 175.0, 446.0, 431.0],
            old,
        ];
        let hits = frame(&moved, &[0.9, 0.8, 0.08]);
        let shown: Vec<_> = hits.iter().map(|h| (h.id, h.idx)).collect();
        assert_eq!(shown, vec![(previous[0].id, Some(0))]);
    }

    #[test]
    fn test_ultralytics_tracker_keeps_ids_and_waits_for_confirmation() {
        let mut t = UltralyticsTracker::new();
        let mut ids = Vec::new();
        for s in 0..6_u8 {
            let dx = f32::from(s) * 4.0;
            let hits = step(
                &mut t,
                &[
                    [10.0 + dx, 10.0, 60.0 + dx, 90.0],
                    [300.0 - dx, 200.0, 360.0 - dx, 300.0],
                ],
                &[0.9, 0.8],
            );
            ids.push(hits.iter().map(|h| h.id).collect::<Vec<_>>());
        }
        assert!(ids[0].is_empty() || ids[0].len() == 2);
        assert_eq!(ids[5], [1, 2], "{ids:?}");
        assert!(ids[2..].iter().all(|i| i == &[1, 2]), "{ids:?}");
    }

    fn gap(t: &mut UltralyticsTracker, dt: f64, boxes: &[[f32; 4]]) -> Vec<Hit> {
        t.update(
            (boxes, &vec![0.9; boxes.len()], &vec![0.0; boxes.len()]),
            (480, 640),
            &IDENTITY,
            dt,
            (0.1, 0.55, 10.0),
            None,
            None,
        )
    }

    /// A tracker with one mature identity per box in `boxes`, each seen four frames.
    fn mature(boxes: &[[f32; 4]]) -> UltralyticsTracker {
        let mut t = UltralyticsTracker::new();
        for _ in 0..4 {
            step(&mut t, boxes, &vec![0.9; boxes.len()]);
        }
        assert!(t.tracks.iter().all(|t| t.hits >= 3));
        t
    }

    fn det(b: [f64; 4], conf: f64, label: i64) -> Det {
        let size = [b[2] - b[0], b[3] - b[1]];
        Det {
            b,
            size,
            state: [b[0] + size[0] / 2.0, b[1] + size[1] / 2.0, 0.0, 0.0],
            conf,
            label,
            low: [1.0; 2],
            high: [1.0; 2],
            feat: Vec::new(),
            full: Vec::new(),
            quad: None,
        }
    }

    #[test]
    fn test_visibility_hides_the_edges_at_the_border_and_under_a_box_in_front() {
        let a = [100.0, 100.0, 200.0, 200.0];
        // Same class, confident and ending lower: it covers the left edge and part of the bottom.
        let front = [90.0, 120.0, 150.0, 260.0];
        let mut dets = [det(a, 0.9, 0), det(front, 0.9, 0)];
        UltralyticsTracker::visibility(&mut dets, (480, 640));
        assert!((dets[0].low[0] - 0.2).abs() < 1e-9, "{:?}", dets[0].low);
        assert!((dets[0].high[1] - 0.5).abs() < 1e-9, "{:?}", dets[0].high);
        assert!((dets[0].low[1] - 1.0).abs() < 1e-9 && (dets[0].high[0] - 1.0).abs() < 1e-9);
        assert_eq!((dets[1].low, dets[1].high), ([1.0; 2], [1.0; 2]));
        // Another class, or a low score, hides nothing.
        for (conf, label) in [(0.9, 1), (0.4, 0)] {
            let mut dets = [det(a, 0.9, 0), det(front, conf, label)];
            UltralyticsTracker::visibility(&mut dets, (480, 640));
            assert_eq!((dets[0].low, dets[0].high), ([1.0; 2], [1.0; 2]));
        }
        // An edge on the image border has no trust, one a border width inside has all of it.
        let mut dets = [det([0.0, 100.0, 100.0, 480.0], 0.9, 0)];
        UltralyticsTracker::visibility(&mut dets, (480, 640));
        assert_eq!(dets[0].low[0], 0.0);
        assert_eq!(dets[0].high[1], 0.0);
        assert_eq!((dets[0].low[1], dets[0].high[0]), (1.0, 1.0));
    }

    #[test]
    fn test_lost_track_is_found_again_after_a_short_and_a_long_gap() {
        for seconds in [0.2, 1.5] {
            let mut t = mature(&[[300.0, 200.0, 360.0, 300.0]]);
            gap(&mut t, seconds, &[]);
            assert_eq!(t.tracks[0].missed, 1);
            step(&mut t, &[[302.0, 200.0, 362.0, 300.0]], &[0.9]);
            assert_eq!((t.tracks.len(), t.tracks[0].id), (1, 1), "{seconds}");
            assert_eq!(t.tracks[0].missed, 0);
            // A gap of a second or more makes the identity prove itself again.
            let shown = (0..3)
                .map(|_| step(&mut t, &[[302.0, 200.0, 362.0, 300.0]], &[0.9]).len())
                .collect::<Vec<_>>();
            assert_eq!(shown, if seconds > 1.0 { [0, 1, 1] } else { [1, 1, 1] });
        }
        // Frames a second apart show the identity once it is confirmed.
        let mut t = UltralyticsTracker::new();
        assert!((0..4).any(|_| !gap(&mut t, 1.0, &[[300.0, 200.0, 360.0, 300.0]]).is_empty()));
    }

    #[test]
    fn test_camera_pan_and_zoom_move_the_track_with_the_scene() {
        let mut t = mature(&[[100.0, 100.0, 140.0, 140.0]]);
        let before = t.tracks[0].clone();
        let pan: Warp = [[1.0, 0.0, 20.0], [0.0, 1.0, 0.0]];
        let moved = |t: &mut UltralyticsTracker, w: &Warp| {
            t.update(
                (&[[120.0, 100.0, 160.0, 140.0]], &[0.9], &[0.0]),
                (480, 640),
                w,
                1.0 / 30.0,
                (0.1, 0.55, 10.0),
                None,
                None,
            )
        };
        assert_eq!(moved(&mut t, &pan).len(), 1);
        assert_eq!(
            (t.tracks.len(), t.tracks[0].id, t.tracks[0].hits),
            (1, 1, 5)
        );
        assert!(
            (t.tracks[0].state[0] - 140.0).abs() < 1.0,
            "{:?}",
            t.tracks[0].state
        );
        // A zoom about the origin scales the center and adds its log to the log extent.
        let mut z = before.clone();
        z.warp(&[[2.0, 0.0, 5.0], [0.0, 2.0, 0.0]]);
        assert!((z.state[0] - (2.0 * before.state[0] + 5.0)).abs() < 1e-9);
        assert!((z.state[1] - 2.0 * before.state[1]).abs() < 1e-9);
        assert!((z.state[2] - before.state[2] - 2.0_f64.ln()).abs() < 1e-9);
        assert!((z.anchor[0] - z.state[0]).abs() < 1e-9);
        assert!((z.variance[0] - 4.0 * before.variance[0]).abs() < 1e-9 * z.variance[0]);
    }

    /// Two tracked boxes 20 pixels apart, then one box midway that shows the features `hot`.
    fn midway_id(hot: usize) -> Vec<u64> {
        let mut t = UltralyticsTracker::new();
        let feat = |hot: usize| {
            (0..64)
                .map(|c| ((c * 7 + hot * 13) % 11) as f32 + 1.0)
                .collect::<Vec<_>>()
        };
        let mut last = Vec::new();
        for frame in 0..12 {
            let (boxes, rows): (&[[f32; 4]], _) = if frame < 8 {
                (
                    &[[100.0, 100.0, 150.0, 200.0], [120.0, 100.0, 170.0, 200.0]],
                    vec![feat(1), feat(2)],
                )
            } else {
                (&[[110.0, 100.0, 160.0, 200.0]], vec![feat(hot)])
            };
            let feats = Array2::from_shape_vec((rows.len(), 64), rows.concat()).unwrap();
            let hits = t.update(
                (boxes, &[0.9, 0.85][..boxes.len()], &[0.0; 2][..boxes.len()]),
                (480, 640),
                &IDENTITY,
                1.0 / 30.0,
                (0.1, 0.55, 10.0),
                Some((&feats, true)),
                None,
            );
            last = hits.iter().map(|h| h.id).collect();
        }
        last
    }

    #[test]
    fn test_ultralytics_tracker_follows_appearance_between_two_tracks() {
        assert_eq!(midway_id(1), [1]);
        assert_eq!(midway_id(2), [2]);
    }
}
