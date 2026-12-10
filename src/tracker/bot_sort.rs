// Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

//! `BoT-SORT` appearance matching, which `Deep OC-SORT` and `TrackTrack` reuse: a moving
//! average of each track's `ReID` features, and costs lowered to the appearance distance of
//! pairs that look alike and overlap enough.

use ndarray::Array2;

use super::{Track, Tracker};

impl Track {
    /// Blend a feature into the appearance moving average with weight `alpha` on the old one.
    /// A zero feature carries no appearance and is skipped.
    pub(super) fn update_features(&mut self, feat: &[f32], alpha: f32) {
        let norm = dot(feat, feat).sqrt();
        if f64::from(norm) < 1e-12 {
            return;
        }
        let curr = self.curr_feat.get_or_insert_with(Vec::new);
        curr.clear();
        curr.extend(feat.iter().map(|&x| x / norm));
        if let Some(s) = self.smooth_feat.as_mut() {
            for (s, &f) in s.iter_mut().zip(curr.iter()) {
                *s = alpha * *s + (1.0 - alpha) * f;
            }
            if !normalize_in_place(s) {
                self.smooth_feat = None;
            }
        } else {
            self.smooth_feat = Some(curr.clone());
        }
    }
}

/// Dot product of two features.
pub(super) fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

/// Scale `v` to unit length in place, returning `false` for a zero vector.
pub(super) fn normalize_in_place(v: &mut [f32]) -> bool {
    let norm = dot(v, v).sqrt();
    if f64::from(norm) >= 1e-12 {
        for x in v {
            *x /= norm;
        }
        true
    } else {
        false
    }
}

impl Tracker {
    /// Lower the cost to the appearance cost of pairs that look alike and overlap enough.
    pub(super) fn with_appearance(
        &self,
        mut cost: Array2<f64>,
        iou: &Array2<f64>,
        all: &[Track],
        tracks: &[usize],
        dets: &[usize],
    ) -> Array2<f64> {
        if self.reid.is_none() || cost.is_empty() {
            return cost;
        }
        let c = &self.config;
        let prox_limit = f64::from(1.0 - c.proximity_thresh);
        let app_limit = f64::from(1.0 - c.appearance_thresh);
        let t_feats: Vec<Option<(&[f32], f32)>> = tracks
            .iter()
            .map(|&t| all[t].smooth_feat.as_deref().map(|a| (a, dot(a, a).sqrt())))
            .collect();
        let d_feats: Vec<Option<(&[f32], f32)>> = dets
            .iter()
            .map(|&d| all[d].curr_feat.as_deref().map(|b| (b, dot(b, b).sqrt())))
            .collect();
        for (i, tf) in t_feats.iter().enumerate() {
            for (j, df) in d_feats.iter().enumerate() {
                let cell = &mut cost[[i, j]];
                if iou[[i, j]] > prox_limit {
                    *cell = cell.min(1.0);
                    continue;
                }
                let emb = match (tf, df) {
                    (Some((a, na)), Some((b, nb))) => {
                        let norms = na * nb;
                        f64::from((1.0 - dot(a, b) / norms.max(f32::EPSILON)).max(0.0) / 2.0)
                    }
                    _ => 1.0,
                };
                *cell = cell.min(if emb > app_limit { 1.0 } else { emb });
            }
        }
        cost
    }
}
