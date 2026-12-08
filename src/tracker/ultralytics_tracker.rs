// Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

//! `Ultralytics Tracker`: an online filter over a damped constant velocity box whose
//! observations are weighed by visibility, confidence and the scene. The Ultralytics tracker also
//! matches the native detector features of four box points, which an ONNX model does not output,
//! so this port matches by motion alone like Ultralytics does for backends without them.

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
    let half = [0, 1].map(|i| 0.5 * s[2 + i].clamp(0.0, 10.0).exp());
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
}

impl Ut {
    const fn mature(&self) -> bool {
        self.hits >= 3
    }

    /// Move the track with the camera: `warp` takes the previous frame to this one.
    fn warp(&mut self, w: &Warp) {
        let l = [[w[0][0], w[0][1]], [w[1][0], w[1][1]]];
        let apply = |v: V2| {
            [
                l[0][0] * v[0] + l[0][1] * v[1],
                l[1][0] * v[0] + l[1][1] * v[1],
            ]
        };
        let square = |v: V2| {
            [
                l[0][0] * l[0][0] * v[0] + l[0][1] * l[0][1] * v[1],
                l[1][0] * l[1][0] * v[0] + l[1][1] * l[1][1] * v[1],
            ]
        };
        for s in [&mut self.state, &mut self.anchor] {
            let c = apply([s[0], s[1]]);
            // The axis-aligned extents of the warped box, so a roll swaps width and height.
            let e = [s[2].exp(), s[3].exp()];
            let grown = [0, 1].map(|i| {
                (l[i][0].abs() * e[0] + l[i][1].abs() * e[1])
                    .max(0.1 * e[i])
                    .ln()
            });
            *s = [c[0] + w[0][2], c[1] + w[1][2], grown[0], grown[1]];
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
        let noise: V4 = [0, 1, 2, 3].map(|i| {
            if i < 2 {
                (0.7 * ext[i]).powi(2)
            } else {
                0.315_f64.powi(2)
            }
        });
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
}

/// The tracker state of one video.
#[derive(Debug, Clone, Default)]
pub(super) struct UltralyticsTracker {
    tracks: Vec<Ut>,
    next_id: u64,
    time: f64,
    confidence_scale: f64,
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
        let covers: Vec<(usize, V2, V2)> = (0..dets.len())
            .filter_map(|i| {
                let a = &dets[i];
                let (mut occ_low, mut occ_high, mut any) = ([0.0_f64; 2], [0.0_f64; 2], false);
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
                    any = true;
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
                any.then_some((i, occ_low, occ_high))
            })
            .collect();
        for (i, occ_low, occ_high) in covers {
            for k in 0..2 {
                dets[i].low[k] *= 1.0 - occ_low[k];
                dets[i].high[k] *= 1.0 - occ_high[k];
            }
        }
    }

    /// Overlap, geometric score and class-aware gate of every track and detection.
    fn geometry(
        &self,
        dets: &[Det],
        ext: &[V2],
        shape: (usize, usize),
    ) -> (Array2<f64>, Array2<f64>, Array2<bool>) {
        let dim = (self.tracks.len(), dets.len());
        let preds: Vec<[f64; 4]> = self.tracks.iter().map(|t| corners(&t.state)).collect();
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
            }
        }
        // The Gaussian center forecast can link plausible motion even when consecutive boxes
        // barely overlap.
        let mut spatial = Array2::from_shape_fn(dim, |(i, j)| {
            let v = var(i, j);
            let relative = (v[0] * v[1]).sqrt() / (ext[i][0] * ext[i][1]).max(1.0);
            (-0.5 * distance[[i, j]].min(25.0)).exp() / (1.0 + relative)
        });
        for (i, t) in self.tracks.iter().enumerate() {
            let age = self.time - t.last;
            if t.missed == 0 || age < 0.55 {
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
        let _ = shape;
        (overlap, score, gate)
    }

    /// Match the detections to the tracks, `-1` for none and `-2` to wait for more evidence.
    fn associate(
        &self,
        dets: &[Det],
        ext: &[V2],
        shape: (usize, usize),
        low_thresh: f64,
    ) -> Vec<i64> {
        let (overlap, mut score, gate) = self.geometry(dets, ext, shape);
        let (h, w) = (shape.0 as f64, shape.1 as f64);
        for (i, t) in self.tracks.iter().enumerate() {
            let age = self.time - t.last;
            // Penalize a match to a track that was moving out of view.
            if t.missed > 0 && age > 0.12 {
                let a = corners(&t.anchor);
                let margin = [a[0], a[1], w - a[2], h - a[3]];
                let dir = [t.state[0] - t.anchor[0], t.state[1] - t.anchor[1]];
                let scale = [0, 1, 0, 1].map(|k| ext[i][k].max(1.0));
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
        let mature: Vec<bool> = self.tracks.iter().map(Ut::mature).collect();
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
            let mut claimed = vec![false; self.tracks.len()];
            for &m in matched.iter().filter(|&&m| m >= 0) {
                claimed[m as usize] = true;
            }
            let tracks: Vec<usize> = (0..self.tracks.len())
                .filter(|&i| {
                    let t = &self.tracks[i];
                    mature[i] && !claimed[i] && self.time - t.trusted <= 0.25 && t.peak >= 0.75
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
        self.defer_ambiguous(&mut matched, &mature, ext, dets, &overlap, &score);
        matched
    }

    /// Defer an observation while two recent identities plausibly explain it.
    fn defer_ambiguous(
        &self,
        matched: &mut [i64],
        mature: &[bool],
        ext: &[V2],
        dets: &[Det],
        overlap: &Array2<f64>,
        score: &Array2<f64>,
    ) {
        let mut eligible: Vec<bool> = self
            .tracks
            .iter()
            .map(|t| t.mature() && self.time - t.last <= 0.12)
            .collect();
        for &m in matched.iter().filter(|&&m| m >= 0) {
            eligible[m as usize] = false;
        }
        let rivals: Vec<usize> = (0..eligible.len()).filter(|&i| eligible[i]).collect();
        if rivals.is_empty() {
            return;
        }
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
            let other =
                rivals.iter().copied().fold(
                    rivals[0],
                    |best, r| if alt(r) > alt(best) { r } else { best },
                );
            let competing = alt(other);
            let (ta, to) = (&self.tracks[a], &self.tracks[other]);
            let scale = ext[a].map(|v| v.max(1.0));
            let rel = |from: &Ut, to: V2| [0, 1].map(|k| (to[k] - from.state[k]) / scale[k]);
            let residual = rel(ta, [dets[j].state[0], dets[j].state[1]]);
            let separation = rel(ta, [to.state[0], to.state[1]]);
            let rival = rel(to, [dets[j].state[0], dets[j].state[1]]);
            let norm = |v: V2| v[0] * v[0] + v[1] * v[1];
            let progress = (separation[0] * residual[0] + separation[1] * residual[1])
                / norm(separation).max(1e-6);
            let ambiguous = competing > 0.25
                && score[[a, j]] - competing < 0.10
                && mature[a]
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

    /// Fold the accepted observation `d` into track `k`.
    fn update_match(&mut self, k: usize, d: &Det, reliable: bool, evidence: f64, dt: f64) {
        let time = self.time;
        let t = &mut self.tracks[k];
        let r = f64::from(u8::from(reliable));
        let mut noise: V4 = [0, 1, 2, 3]
            .map(|i| 1.6 * if i < 2 { d.size[i] * 0.06 } else { 0.10 })
            .map(|v| v * v);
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
            for k in 0..2 {
                let edge_var = el[k] + eh[k];
                let cv = total[k] + 0.25 * edge_var;
                let sv = total[2 + k] + edge_var / (span[k] * span[k]);
                let cov = 0.5 * (eh[k] - el[k]) / span[k];
                let dt = cv * sv - cov * cov;
                residual[k] = (sv * delta[k] - cov * delta[2 + k]) / dt;
                residual[2 + k] = (cv * delta[2 + k] - cov * delta[k]) / dt;
                (diagonal[k], diagonal[2 + k]) = (sv, cv);
                (det[k], det[2 + k]) = (dt, dt);
            }
            for i in 0..4 {
                delta[i] = residual[i] * total[i];
                position[i] = prior_var[i] * residual[i];
                motion[i] = prior_cross[i] * residual[i];
                gain[i] = prior_var[i] * diagonal[i] / det[i];
                vel_gain[i] = prior_cross[i] * diagonal[i] / det[i];
            }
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
    /// `track_low_thresh`, `new_track_thresh` and `max_age` settings.
    #[allow(clippy::too_many_lines)]
    pub(super) fn update(
        &mut self,
        (boxes, conf, label): (&[[f32; 4]], &[f32], &[f32]),
        shape: (usize, usize),
        warp: &Warp,
        dt: f64,
        (low_thresh, new_thresh, max_age): (f64, f64, f64),
    ) -> Vec<Hit> {
        self.time += dt;
        let floor = low_thresh.min(f64::from(RECOVERY_FLOOR));
        let idx: Vec<usize> = (0..conf.len())
            .filter(|&i| {
                let b = boxes[i];
                f64::from(conf[i]) >= floor && b[2] > b[0] && b[3] > b[1]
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
                }
            })
            .collect();
        let time = self.time;
        self.tracks.retain(|t| Self::keep(t, time, max_age));
        let count = self.tracks.len();
        let mut matched = vec![-1_i64; dets.len()];
        if count > 0 {
            let mut ext = Vec::with_capacity(count);
            for t in &mut self.tracks {
                t.warp(warp);
                t.advance(time - dt - t.last, dt);
                ext.push(extent(&t.state));
            }
            if !dets.is_empty() {
                Self::visibility(&mut dets, shape);
                matched = self.associate(&dets, &ext, shape, low_thresh);
            }
            for t in &mut self.tracks {
                t.missed += 1;
            }
        }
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
        for j in 0..dets.len() {
            let d = &dets[j];
            if matched[j] != -1 || d.conf < low_thresh || calibrated(d.conf) < new_thresh {
                continue;
            }
            let blocked = dets.iter().enumerate().any(|(o, r)| {
                r.label == d.label && (matched[o] >= 0 || r.conf > d.conf) && iou(&d.b, &r.b) > 0.5
            });
            if blocked {
                continue;
            }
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
        )
    }

    #[test]
    fn test_ultralytics_tracker_swaps_extents_when_the_camera_rolls() {
        let mut t = UltralyticsTracker::new();
        for _ in 0..4 {
            step(&mut t, &[[100.0, 100.0, 140.0, 200.0]], &[0.9]);
        }
        let before = extent(&t.tracks[0].state);
        let roll = [[0.0, -1.0, 300.0], [1.0, 0.0, 0.0]];
        t.tracks[0].warp(&roll);
        let after = extent(&t.tracks[0].state);
        assert!((after[0] - before[1]).abs() < 1e-6 && (after[1] - before[0]).abs() < 1e-6);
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
        t.update(
            (&[], &[], &[]),
            (480, 640),
            &IDENTITY,
            11.0,
            (0.1, 0.55, 10.0),
        );
        assert!(t.is_empty());
        assert_eq!(step(&mut t, &[[10.0, 10.0, 60.0, 90.0]], &[0.9]).len(), 0);
    }
}
