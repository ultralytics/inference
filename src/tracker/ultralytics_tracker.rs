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

/// Scale `v` to unit length.
fn unit(v: &mut [f64]) {
    let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-8);
    for x in v {
        *x /= norm;
    }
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
    confidence_integral: f64,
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
    const fn mature(&self) -> bool {
        self.hits >= 3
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
        let ext = extent(&self.state);
        let noise: V4 = [
            (0.7 * ext[0]).powi(2),
            (0.7 * ext[1]).powi(2),
            0.315_f64.powi(2),
            0.315_f64.powi(2),
        ];
        let (qxx, qxv, qvv) = innovation_transition(dt);
        for i in 0..4 {
            let (cross, vv) = (self.cross[i], self.velocity_variance[i]);
            self.variance[i] += 2.0 * step * cross + step * step * vv + noise[i] * integrated;
            self.cross[i] = decay * (cross + step * vv) + 0.5 * noise[i] * step * step;
            self.velocity_variance[i] = decay * decay * vv + noise[i] * integral;
        }
        for i in 0..2 {
            let excess = noise[i] * residual[i];
            self.variance[i] += qxx * excess;
            self.cross[i] += qxv * excess;
            self.velocity_variance[i] += qvv * excess;
        }
    }
}

/// A tracked detection: its row, box and track id.
pub(super) struct Hit {
    pub(super) idx: usize,
    pub(super) xyxy: [f32; 4],
    pub(super) id: u64,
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

/// The tracker state of one video.
#[derive(Debug, Clone, Default)]
pub(super) struct UltralyticsTracker {
    tracks: Vec<Ut>,
    next_id: u64,
    time: f64,
    confidence_scale: f64,
    /// The running mean and between-object variance of the features of the scene.
    scene: Option<(Vec<f64>, Vec<f64>)>,
}

impl UltralyticsTracker {
    pub(super) const fn is_empty(&self) -> bool {
        self.tracks.is_empty()
    }

    pub(super) fn new() -> Self {
        Self {
            next_id: 1,
            confidence_scale: 1.0,
            ..Self::default()
        }
    }

    /// Whether `t` is kept at `time`.
    fn keep(t: &Ut, time: f64, max_age: f64) -> bool {
        time - t.last <= max_age && (t.hits >= 3 || t.missed == 0)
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
        let mut gate = Array2::from_shape_fn(dim, |(i, j)| {
            (distance[[i, j]] < 25.0 || overlap[[i, j]] > 0.1) && same(i, j)
        });
        let mut score = Array2::from_shape_fn(dim, |(i, j)| {
            let y = (preds[i][3].min(dets[j].b[3]) - preds[i][1].max(dets[j].b[1])).max(0.0);
            overlap[[i, j]] * (0.5 + 0.5 * y / (ext[i][1] + dets[j].size[1] - y).max(1.0))
        });
        // The Gaussian center forecast can link plausible motion even when consecutive boxes
        // barely overlap.
        let mut spatial = Array2::from_shape_fn(dim, |(i, j)| {
            let v = var(i, j);
            let relative = (v[0] * v[1]).sqrt() / (ext[i][0] * ext[i][1]).max(1.0);
            (-0.5 * distance[[i, j]].min(25.0)).exp() / (1.0 + relative)
        });
        for (i, t) in self.tracks.iter().enumerate() {
            let age = self.time - t.last;
            if t.missed == 0 {
                continue;
            }
            if age < 0.55 {
                let weight = 0.45 * (1.0 - (-age / 0.15).exp());
                let anchor = corners(&t.anchor);
                for j in 0..dim.1 {
                    score[[i, j]] =
                        (1.0 - weight) * score[[i, j]] + weight * iou(&anchor, &dets[j].b);
                }
                continue;
            }
            // A stopped object stays near its last observation while coasting follows velocity.
            let typical = ext[i].map(|v| v.max(1.0));
            let progress: f64 = (0..2)
                .map(|k| (t.state[k] - t.anchor[k]).powi(2) / typical[k].powi(2))
                .sum();
            let weight = 0.65 * (1.0 - (-age).exp()) * (1.0 - 0.4 * progress.tanh());
            let spread = typical.map(|v| (v * 0.12).powi(2));
            for j in 0..dim.1 {
                let v = var(i, j);
                let (sx, sy) = ((0.65 * v[0]).max(spread[0]), (0.65 * v[1]).max(spread[1]));
                let (dx, dy) = (
                    dets[j].state[0] - t.anchor[0],
                    dets[j].state[1] - t.anchor[1],
                );
                let stopped_distance = dx * dx / sx + dy * dy / sy;
                let stopped = (-0.5 * stopped_distance.min(25.0)).exp()
                    / (1.0 + (sx * sy).sqrt() / (typical[0] * typical[1]).max(1.0));
                spatial[[i, j]] = (1.0 - weight) * spatial[[i, j]] + weight * stopped;
                gate[[i, j]] |= stopped_distance < 9.0 && same(i, j);
            }
        }
        for ((i, j), s) in score.indexed_iter_mut() {
            let (t, d) = (&self.tracks[i], &dets[j]);
            *s = s.max(0.62 * spatial[[i, j]])
                * (-0.2 * (d.conf - t.confidence).abs() / (1.0 + self.time - t.last)).exp();
        }
        (overlap, score, gate)
    }

    /// Match the detections to the tracks, `-1` for none and `-2` to wait for more evidence.
    fn associate(&self, dets: &[Det], shape: (usize, usize), low_thresh: f64) -> Vec<i64> {
        let (overlap, mut score, gate) = self.geometry(dets);
        self.appearance(dets, &overlap, &gate, &mut score);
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
        let weak: Vec<bool> = dets.iter().map(|d| d.conf < low_thresh).collect();
        let mut matched = vec![-1_i64; dets.len()];
        let groups = [
            |t: &Ut| t.mature() && t.missed == 0,
            |t: &Ut| t.mature() && t.missed > 0,
            |t: &Ut| !t.mature(),
        ];
        for group in groups {
            let tracks: Vec<usize> = (0..self.tracks.len())
                .filter(|&i| group(&self.tracks[i]))
                .collect();
            let free: Vec<usize> = (0..dets.len())
                .filter(|&j| matched[j] < 0 && !weak[j])
                .collect();
            if tracks.is_empty() || free.is_empty() {
                continue;
            }
            let local = Array2::from_shape_fn((tracks.len(), free.len()), |(a, b)| {
                score[[tracks[a], free[b]]]
            });
            for (a, b) in maximize(&local.mapv(|s| (s - 0.25).max(0.0))) {
                if local[[a, b]] > 0.25 {
                    matched[free[b]] = tracks[a] as i64;
                }
            }
        }
        if weak.iter().any(|&w| w) {
            // Faint detections can update recently observed mature tracks after ordinary assignment.
            let tracks: Vec<usize> = (0..self.tracks.len())
                .filter(|&i| {
                    let t = &self.tracks[i];
                    t.mature()
                        && !matched.contains(&(i as i64))
                        && self.time - t.trusted <= 0.25
                        && t.peak >= 0.75
                })
                .collect();
            let free: Vec<usize> = (0..dets.len()).filter(|&j| weak[j]).collect();
            if !tracks.is_empty() {
                let recovery = Array2::from_shape_fn((tracks.len(), free.len()), |(a, b)| {
                    let (i, j) = (tracks[a], free[b]);
                    if overlap[[i, j]] >= 0.30 && score[[i, j]] > 0.25 {
                        score[[i, j]]
                    } else {
                        0.0
                    }
                });
                for (a, b) in maximize(&recovery) {
                    if recovery[[a, b]] > 0.0 {
                        matched[free[b]] = tracks[a] as i64;
                    }
                }
            }
        }
        self.challenge(&mut matched, dets, &overlap, &score, &weak);
        self.defer_ambiguous(&mut matched, dets, &overlap, &score);
        matched
    }

    /// Add the appearance gain to the score of every gated pair that needs it: a detection that
    /// several tracks gate, or a track that missed the last frame.
    fn appearance(
        &self,
        dets: &[Det],
        overlap: &Array2<f64>,
        gate: &Array2<bool>,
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
            let discount = (-(self.time - t.last) * 0.15).exp();
            let grown = 1.0 + self.time - app.time;
            let var: Vec<f64> = (0..dim)
                .map(|c| (app.var[c].max(0.06 / d) * grown).max(0.08 * scene[c]))
                .collect();
            for (j, det) in dets.iter().enumerate() {
                let crowded = || gate.column(j).iter().filter(|&&g| g).count() > 1;
                if !gate[[i, j]] || !(t.missed > 0 || crowded()) {
                    continue;
                }
                let scale = (1.0 - overlap[[i, j]]).max(0.3);
                // The largest possible gain cannot help a pair below the match threshold.
                let penalty = 0.25 * (0.6 - det.conf).max(0.0);
                if (score[[i, j]] + 0.28 * scale) * discount - penalty <= 0.249_999 {
                    continue;
                }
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

    /// Rank the known tracks that gate a detection against each other by their per-point
    /// descriptors, zero-mean per detection.
    fn rank_known(&self, dets: &[Det], gate: &Array2<bool>, score: &mut Array2<f64>) {
        for (j, d) in dets.iter().enumerate() {
            let known: Vec<(usize, f64)> = (0..self.tracks.len())
                .filter(|&i| gate[[i, j]])
                .filter_map(|i| {
                    let app = self.tracks[i].app.as_ref()?;
                    let dot = app.full.iter().zip(&d.full).map(|(a, b)| a * b).sum();
                    Some((i, dot))
                })
                .collect();
            if known.len() >= 2 {
                let mean = known.iter().map(|k| k.1).sum::<f64>() / known.len() as f64;
                for (i, dot) in known {
                    score[[i, j]] += dot - mean;
                }
            }
        }
    }

    /// Let a recently lost track challenge an active match when both geometry and appearance
    /// agree.
    fn challenge(
        &self,
        matched: &mut [i64],
        dets: &[Det],
        overlap: &Array2<f64>,
        score: &Array2<f64>,
        weak: &[bool],
    ) {
        let observed: Vec<usize> = (0..dets.len()).filter(|&j| matched[j] >= 0).collect();
        let challengers: Vec<usize> = (0..self.tracks.len())
            .filter(|&i| {
                let t = &self.tracks[i];
                let age = self.time - t.last;
                t.mature()
                    && t.missed > 0
                    && (0.15..=1.3).contains(&age)
                    && t.app.is_some()
                    && !matched.contains(&(i as i64))
            })
            .collect();
        if challengers.is_empty() || observed.is_empty() {
            return;
        }
        let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
        let similarity = |i: usize, j: usize| {
            let m = &self.tracks[i]
                .app
                .as_ref()
                .expect("tracks have features")
                .mean;
            dot(m, &dets[j].feat) / dot(m, m).sqrt().max(1e-8)
        };
        let mut gain = Array2::zeros((challengers.len(), observed.len()));
        for (a, &i) in challengers.iter().enumerate() {
            let age = self.time - self.tracks[i].last;
            for (b, &j) in observed.iter().enumerate() {
                let inc = matched[j] as usize;
                let active = &self.tracks[inc];
                let advantage = score[[i, j]] - score[[inc, j]] - 0.02 - 0.02 * age;
                let viable = active.mature()
                    && active.missed == 0
                    && !weak[j]
                    && active.app.is_some()
                    && overlap[[i, j]] >= 0.30
                    && overlap[[i, j]] - overlap[[inc, j]] >= 0.04
                    && advantage > 0.0;
                if viable {
                    let lost = similarity(i, j);
                    if lost >= 0.60 && lost - similarity(inc, j) >= 0.055 {
                        gain[[a, b]] = advantage;
                    }
                }
            }
        }
        for (a, b) in maximize(&gain) {
            if gain[[a, b]] > 0.0 {
                matched[observed[b]] = challengers[a] as i64;
            }
        }
    }

    /// Defer an observation while two recent identities plausibly explain it.
    fn defer_ambiguous(
        &self,
        matched: &mut [i64],
        dets: &[Det],
        overlap: &Array2<f64>,
        score: &Array2<f64>,
    ) {
        let rivals: Vec<usize> = (0..self.tracks.len())
            .filter(|&i| {
                let t = &self.tracks[i];
                t.mature() && self.time - t.last <= 0.12 && !matched.contains(&(i as i64))
            })
            .collect();
        for j in 0..dets.len() {
            if matched[j] < 0 {
                continue;
            }
            let a = matched[j] as usize;
            let alt = |r: usize| {
                if overlap[[r, j]] > 0.3 {
                    score[[r, j]]
                } else {
                    -1.0
                }
            };
            let Some(other) = rivals
                .iter()
                .copied()
                .reduce(|best, r| if alt(r) > alt(best) { r } else { best })
            else {
                continue;
            };
            let competing = alt(other);
            let (ta, to) = (&self.tracks[a], &self.tracks[other]);
            let scale = extent(&ta.state).map(|v| v.max(1.0));
            let rel = |from: &Ut, to: V2| [0, 1].map(|k| (to[k] - from.state[k]) / scale[k]);
            let residual = rel(ta, [dets[j].state[0], dets[j].state[1]]);
            let separation = rel(ta, [to.state[0], to.state[1]]);
            let rival = rel(to, [dets[j].state[0], dets[j].state[1]]);
            let norm = |v: V2| v[0] * v[0] + v[1] * v[1];
            let progress = (separation[0] * residual[0] + separation[1] * residual[1])
                / norm(separation).max(1e-6);
            let ambiguous = competing > 0.25
                && score[[a, j]] - competing < 0.10
                && ta.mature()
                && ta.missed == 0
                && overlap[[a, j]] > 0.3
                && (norm(residual) - norm(rival)).abs() < 0.25
                && progress > 0.12;
            if ambiguous {
                matched[j] = -2;
            }
        }
    }

    /// Correct the edges of an observation that a hidden edge truncates and return the
    /// innovation, the corrected boxes and the corrections.
    fn observation_error(t: &Ut, d: &Det) -> (V4, [f64; 4], [f64; 4]) {
        let p = corners(&t.state);
        let cl = [0, 1].map(|k| (p[k] - d.b[k]).min(0.0) * (1.0 - d.low[k]));
        let ch = [0, 1].map(|k| (p[2 + k] - d.b[2 + k]).max(0.0) * (1.0 - d.high[k]));
        let lo = [0, 1].map(|k| d.b[k] + 0.8 * cl[k]);
        let hi = [0, 1].map(|k| d.b[2 + k] + 0.8 * ch[k]);
        let revised = [
            (lo[0] + hi[0]) / 2.0,
            (lo[1] + hi[1]) / 2.0,
            (hi[0] - lo[0]).max(1.0).ln(),
            (hi[1] - lo[1]).max(1.0).ln(),
        ];
        let delta = [0, 1, 2, 3].map(|k| revised[k] - t.state[k]);
        (
            delta,
            [lo[0], lo[1], hi[0], hi[1]],
            [cl[0], cl[1], ch[0], ch[1]],
        )
    }

    /// Fold the features of the trusted detections into the mean and the between-object variance
    /// of the scene.
    fn observe_scene(&mut self, dets: &[Det], low_thresh: f64, dt: f64) {
        let rows: Vec<&Vec<f64>> = (dets.iter())
            .filter(|d| d.conf >= low_thresh && !d.feat.is_empty())
            .map(|d| &d.feat)
            .collect();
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
    fn update_match(&mut self, k: usize, d: &Det, reliable: bool, evidence: f64, dt: f64) {
        let time = self.time;
        let t = &mut self.tracks[k];
        let r = f64::from(u8::from(reliable));
        let mut noise: V4 = [d.size[0] * 0.06, d.size[1] * 0.06, 0.10, 0.10].map(|v| 1.6 * v * v);
        if !reliable {
            noise = noise.map(|v| v * 4.0);
        }
        let (mut delta, edge, cor) = Self::observation_error(t, d);
        let (lo, hi) = ([edge[0], edge[1]], [edge[2], edge[3]]);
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
        if cor.iter().any(|&c| c != 0.0) {
            // Project independent edge noise into each center and log-size measurement pair.
            let span = [0, 1].map(|k| (hi[k] - lo[k]).max(1.0));
            let (el, eh) = (
                [0, 1].map(|k| (1.2 * cor[k]).powi(2)),
                [0, 1].map(|k| (1.2 * cor[2 + k]).powi(2)),
            );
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
            let dim = d.feat.len();
            let app = t.app.get_or_insert_with(|| App {
                mean: d.feat.clone(),
                var: vec![0.3 / dim as f64; dim],
                full: d.full.clone(),
                time,
            });
            app.learn(d, rate, time);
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
        t.confidence_integral = (-gap / 0.5).exp() * t.confidence_integral + evidence * r;
        t.confidence += -(-dt / 0.25).exp_m1() * (d.conf - t.confidence) * r;
        t.peak = t.peak.max(d.conf);
        let interrupted = t.pending > 0 && t.missed > 1;
        t.pending = if gap >= 1.0 || interrupted {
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

    /// Advance the tracks by `dt` seconds over a frame of `shape` and return the confirmed
    /// ones. `warp` is the camera motion since the last frame, `low`, `new` and `max_age` the
    /// `track_low_thresh`, `new_track_thresh` and `max_age` settings. `feats` holds the detector
    /// features of every box, and whether the boxes are axis-aligned.
    #[allow(clippy::too_many_lines)]
    pub(super) fn update(
        &mut self,
        (boxes, conf, label): (&[[f32; 4]], &[f32], &[f32]),
        shape: (usize, usize),
        warp: &Warp,
        dt: f64,
        (low_thresh, new_thresh, max_age): (f64, f64, f64),
        feats: Option<(&Array2<f32>, bool)>,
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
        let confs: Vec<f64> = idx.iter().map(|&i| f64::from(conf[i])).collect();
        // Weigh the lower score quantile more as evidence from weak detections accumulates.
        let seed = low_thresh.max(new_thresh);
        let weak_mass: f64 = confs
            .iter()
            .map(|c| (1.0 - c / seed.max(1e-8)).max(0.0))
            .sum();
        let odds = (weak_mass / 42.0).powi(8);
        let adaptation = odds / (1.0 + odds);
        let mut scale = 1.0;
        if !confs.is_empty() {
            let n = confs.len();
            let mut ordered = confs;
            ordered.sort_by(f64::total_cmp);
            let (lo, hi) = (
                ordered[(0.65 * n as f64) as usize],
                ordered[(0.85 * n as f64) as usize],
            );
            let reference = hi + adaptation * (lo - hi);
            let reliability = -(-((n as f64 / 28.0).powi(4))).exp_m1();
            scale += reliability * ((0.57 / reference.max(0.1)).clamp(1.0, 2.8) - 1.0);
        }
        self.confidence_scale += -(-dt / 0.40).exp_m1() * (scale - self.confidence_scale);
        let scale = if self.confidence_scale >= 1.015 {
            self.confidence_scale
        } else {
            1.0
        };
        let calibrated = |c: f64| if scale > 1.0 { (scale * c).min(1.0) } else { c };

        let mut dets: Vec<Det> = idx
            .iter()
            .map(|&i| {
                let mut full: Vec<f64> = feats.map_or_else(Vec::new, |(f, _)| {
                    f.row(i).iter().map(|&v| f64::from(v)).collect()
                });
                unit(&mut full);
                // Scene-relative evidence pools 64 channels; the full descriptor ranks candidates.
                let mut feat = if !full.is_empty() && full.len().is_multiple_of(64) {
                    let group = full.len() / 64;
                    full.chunks(group)
                        .map(|g| g.iter().sum::<f64>() / group as f64)
                        .collect()
                } else {
                    full.clone()
                };
                unit(&mut feat);
                let b = boxes[i].map(f64::from);
                let size = [(b[2] - b[0]).max(1.0), (b[3] - b[1]).max(1.0)];
                Det {
                    b,
                    size,
                    state: [
                        b[0] + size[0] * 0.5,
                        b[1] + size[1] * 0.5,
                        size[0].ln(),
                        size[1].ln(),
                    ],
                    conf: f64::from(conf[i]),
                    label: label[i] as i64,
                    low: [1.0; 2],
                    high: [1.0; 2],
                    feat,
                    full,
                    quad: None,
                }
            })
            .collect();
        let time = self.time;
        self.tracks.retain(|t| Self::keep(t, time, max_age));
        let count = self.tracks.len();
        let mut matched = vec![-1_i64; dets.len()];
        if count > 0 {
            for t in &mut self.tracks {
                t.warp(warp);
                t.advance(time - dt - t.last, dt);
            }
            if !dets.is_empty() {
                Self::visibility(&mut dets, shape);
                if feats.is_some_and(|(f, axis_aligned)| axis_aligned && f.ncols() % 4 == 0) {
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
        self.observe_scene(&dets, low_thresh, dt);
        let evidence =
            |c: f64| -0.5 * (-dt / 0.5).exp_m1() * (calibrated(c) - 0.4).clamp(-0.5, 0.5);
        for (j, d) in dets.iter().enumerate() {
            if matched[j] >= 0 {
                self.update_match(
                    matched[j] as usize,
                    d,
                    d.conf >= low_thresh,
                    evidence(d.conf),
                    dt,
                );
            }
        }
        // A new track starts where no stronger or matched detection of its class overlaps it.
        let births: Vec<usize> = (0..dets.len())
            .filter(|&j| {
                let d = &dets[j];
                matched[j] == -1
                    && d.conf >= low_thresh
                    && calibrated(d.conf) >= new_thresh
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
                confidence_integral: evidence(d.conf),
                app: (!d.feat.is_empty()).then(|| App {
                    mean: d.feat.clone(),
                    var: vec![0.3 / d.feat.len() as f64; d.feat.len()],
                    full: d.full.clone(),
                    time,
                }),
            });
            matched[j] = (self.tracks.len() - 1) as i64;
            self.next_id += 1;
        }
        let shown: Vec<usize> = (0..dets.len()).filter(|&j| matched[j] >= 0).collect();
        // Use the configured score as a prior and let each track weigh in as it accumulates hits.
        let weights: Vec<f64> = shown
            .iter()
            .map(|&j| -(-(f64::from(self.tracks[matched[j] as usize].hits) - 1.0) / 4.0).exp_m1())
            .collect();
        let support = 1.0 + weights.iter().sum::<f64>();
        let confs_shown = shown
            .iter()
            .map(|&j| self.tracks[matched[j] as usize].confidence);
        let (first, second) = weights
            .iter()
            .zip(confs_shown)
            .fold((0.0, 0.0), |(a, b), (w, c)| (a + w * c, b + w * c * c));
        let center = (seed + first) / support;
        let variance = (seed * seed + second) / support - center * center;
        let learned = low_thresh.max(0.60 * (center - 0.5 * variance.max(0.0).sqrt()));
        let floor = 1.0 - (1.0 - learned) * adaptation * (1.0 - 1.0 / support);
        let mut hits = Vec::new();
        // Persistent tracks can confirm with weaker detections as the scene gets denser.
        let crowd = -(-(weak_mass / 34.0).powi(4)).exp_m1();
        for (&j, w) in shown.iter().zip(&weights) {
            let (t, d) = (&self.tracks[matched[j] as usize], &dets[j]);
            let ready = t.hits >= 3 || (t.hits >= 2 && t.confidence > 0.55);
            let mut credible = (t.peak >= 0.75 && t.confidence + d.conf > 1.15)
                || (t.confidence >= 0.4 && t.confidence_integral >= 0.065);
            if scale > 1.0 {
                // Require repeated evidence before showing an identity from lower scores.
                let sustained = t.hits >= 6 && t.confidence_integral >= 0.040;
                credible |= sustained && scale * t.confidence >= 0.45 && calibrated(d.conf) >= 0.35;
            }
            let h = f64::from(t.hits);
            credible |= (1.0 - 2.0 / (1.0 + h).powi(2)) * t.confidence >= floor;
            credible |= w * crowd * t.confidence >= 0.17;
            if ready && credible && t.pending == 0 && d.conf >= low_thresh && d.conf >= 0.12 {
                // Pull a faint detection toward the filtered box.
                let w = (1.0 - d.conf).clamp(0.15, 0.85);
                let p = corners(&t.state);
                let xyxy = [0, 1, 2, 3].map(|k| ((1.0 - w) * d.b[k] + w * p[k]) as f32);
                hits.push(Hit {
                    idx: idx[j],
                    xyxy,
                    id: t.id,
                });
            }
        }
        hits
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const IDENTITY: Warp = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];

    fn step(t: &mut UltralyticsTracker, boxes: &[[f32; 4]], conf: &[f32]) -> Vec<Hit> {
        let label = vec![0.0; boxes.len()];
        t.update(
            (boxes, conf, &label),
            (480, 640),
            &IDENTITY,
            1.0 / 30.0,
            (0.1, 0.55, 10.0),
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

    #[test]
    fn test_ultralytics_tracker_drops_tracks_after_max_age() {
        let mut t = UltralyticsTracker::new();
        for _ in 0..4 {
            step(&mut t, &[[10.0, 10.0, 60.0, 90.0]], &[0.9]);
        }
        assert!(!t.is_empty());
        gap(&mut t, 11.0);
        assert!(t.is_empty());
        assert_eq!(step(&mut t, &[[10.0, 10.0, 60.0, 90.0]], &[0.9]).len(), 0);
    }

    fn gap(t: &mut UltralyticsTracker, dt: f64) {
        t.update(
            (&[], &[], &[]),
            (480, 640),
            &IDENTITY,
            dt,
            (0.1, 0.55, 10.0),
            None,
        );
    }

    /// A tracker with one mature identity per box in `boxes`, each seen four frames.
    fn mature(boxes: &[[f32; 4]]) -> UltralyticsTracker {
        let mut t = UltralyticsTracker::new();
        for _ in 0..4 {
            step(&mut t, boxes, &vec![0.9; boxes.len()]);
        }
        assert!(t.tracks.iter().all(Ut::mature));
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
    fn test_occluded_edge_is_rebuilt_instead_of_shrinking_the_track() {
        let width_after = |front: bool| {
            let mut t = mature(&[[100.0, 100.0, 200.0, 200.0]]);
            let (mut boxes, mut conf) = (vec![[130.0, 100.0, 200.0, 200.0]], vec![0.8]);
            if front {
                boxes.push([90.0, 120.0, 170.0, 260.0]);
                conf.push(0.9);
            }
            step(&mut t, &boxes, &conf);
            assert_eq!(t.tracks[0].id, 1);
            assert_eq!(t.tracks[0].hits, 5);
            t.tracks[0].state[2].exp()
        };
        let (hidden, plain) = (width_after(true), width_after(false));
        assert!(hidden > plain + 2.0, "{hidden} {plain}");
        assert!(hidden < 100.0 && plain > 70.0, "{hidden} {plain}");
    }

    #[test]
    fn test_lost_track_is_found_again_after_a_short_and_a_long_gap() {
        for seconds in [0.2, 1.5] {
            let mut t = mature(&[[300.0, 200.0, 360.0, 300.0]]);
            gap(&mut t, seconds);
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
    }

    #[test]
    fn test_lost_track_leaving_the_frame_is_kept_then_dropped_after_max_age() {
        let mut t = UltralyticsTracker::new();
        for s in 0..8_u8 {
            let dx = f32::from(s) * 12.0;
            step(&mut t, &[[540.0 + dx, 200.0, 590.0 + dx, 300.0]], &[0.9]);
        }
        // Past 0.12 s a match to a track that was leaving the image pays an exit penalty.
        gap(&mut t, 0.2);
        step(&mut t, &[[664.0, 200.0, 714.0, 300.0]], &[0.9]);
        assert_eq!((t.tracks.len(), t.tracks[0].id), (1, 1));
        gap(&mut t, 11.0);
        assert!(t.is_empty());
        step(&mut t, &[[664.0, 200.0, 714.0, 300.0]], &[0.9]);
        assert_eq!(t.tracks[0].id, 2);
    }

    #[test]
    fn test_weak_detection_keeps_a_mature_track_but_not_an_immature_one() {
        let b = [300.0, 200.0, 360.0, 300.0];
        let mut t = mature(&[b]);
        step(&mut t, &[b], &[0.08]);
        let track = &t.tracks[0];
        assert_eq!((track.missed, track.hits), (0, 4));
        assert!((track.last - t.time).abs() < 1e-12);
        // Below the recovery floor nothing is detected, so the track is missed.
        let mut t = mature(&[b]);
        step(&mut t, &[b], &[0.05]);
        assert_eq!(t.tracks[0].missed, 1);
        // A track below three hits is not recovered and dies at its first miss.
        let mut t = UltralyticsTracker::new();
        step(&mut t, &[b], &[0.9]);
        step(&mut t, &[b], &[0.08]);
        assert_eq!(t.tracks[0].missed, 1);
        step(&mut t, &[], &[]);
        assert!(t.is_empty());
    }

    #[test]
    fn test_ambiguous_detection_between_two_recent_tracks_is_deferred() {
        let mut t = mature(&[[100.0, 100.0, 160.0, 180.0], [125.0, 100.0, 185.0, 180.0]]);
        assert_eq!(t.tracks.len(), 2);
        step(&mut t, &[[112.0, 100.0, 172.0, 180.0]], &[0.9]);
        // Neither identity takes the observation and no new one starts from it.
        assert_eq!(t.tracks.len(), 2);
        assert!(t.tracks.iter().all(|k| k.hits == 4 && k.missed == 1));
        // Next to one identity only, the detection is taken.
        let mut t = mature(&[[100.0, 100.0, 160.0, 180.0], [400.0, 100.0, 460.0, 180.0]]);
        step(&mut t, &[[112.0, 100.0, 172.0, 180.0]], &[0.9]);
        assert_eq!((t.tracks[0].hits, t.tracks[1].missed), (5, 1));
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

    /// A grid of faint boxes away from the tracked one.
    fn faint_crowd(n: usize) -> (Vec<[f32; 4]>, Vec<f32>) {
        let boxes = (0..n)
            .map(|i| {
                let (x, y) = (
                    (i % 10) as f32 * 60.0 + 100.0,
                    (i / 10) as f32 * 60.0 + 150.0,
                );
                [x, y, x + 30.0, y + 30.0]
            })
            .collect();
        (boxes, vec![0.08; n])
    }

    #[test]
    fn test_crowd_of_weak_detections_confirms_a_persistent_track_but_a_lone_one_does_not() {
        let tracked = [10.0, 10.0, 60.0, 90.0];
        let shown = |crowd: usize| {
            let mut t = UltralyticsTracker::new();
            let mut out = Vec::new();
            for _ in 0..5 {
                let (mut boxes, mut conf) = faint_crowd(crowd);
                boxes.push(tracked);
                conf.push(0.6);
                out.push(step(&mut t, &boxes, &conf).len());
            }
            out
        };
        assert_eq!(shown(1), [0, 0, 0, 0, 0]);
        assert_eq!(shown(50)[4], 1);
    }

    #[test]
    fn test_confidence_scale_rises_with_faint_detections_and_lets_a_low_score_start_a_track() {
        let born = |crowd: usize| {
            let mut t = UltralyticsTracker::new();
            for _ in 0..12 {
                let (boxes, conf) = faint_crowd(crowd);
                step(&mut t, &boxes, &conf);
            }
            let scale = t.confidence_scale;
            step(&mut t, &[[10.0, 10.0, 60.0, 90.0]], &[0.3]);
            (scale, t.tracks.len())
        };
        let (calm, started) = born(0);
        assert_eq!((calm, started), (1.0, 0));
        let (scale, started) = born(50);
        assert!(scale > 1.5, "{scale}");
        assert_eq!(started, 1);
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
