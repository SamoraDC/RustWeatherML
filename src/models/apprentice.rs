//! What a station remembers and how it corrects the shared model.
//!
//! The shared network turns the weather of an hour into a baseline, a direction and a weight. A station keeps only a
//! small matrix `S` and a vector `b`: it forgets a little every day, adds the hours that were observed, and corrects
//! the baseline by `direction · (1 + S)⁻¹ b`. `formal/Formal/Apprentice.lean` holds the same definitions with proofs:
//! the daily update equals recomputing the whole archive, the system can always be solved, the correction is the only
//! optimum of its objective, and one more observation never increases the uncertainty.

use super::linear::{at, backward, dot, factor, forward};
use serde::{Deserialize, Serialize};

/// Everything a station keeps between two days.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Memory {
    /// Lower triangle of `S`.
    s: Vec<f64>,
    b: Vec<f64>,
}

impl Memory {
    /// A station that has just been installed, for directions of length `size`.
    pub fn new(size: usize) -> Self {
        Self {
            s: vec![0.0; at(size, 0)],
            b: vec![0.0; size],
        }
    }

    pub(crate) fn valid(&self, size: usize) -> bool {
        if self.s.len() != at(size, 0) || self.b.len() != size || !self.s.iter().chain(&self.b).all(|v| v.is_finite()) {
            return false;
        }
        let mut matrix = self.s.clone();
        for i in 0..size {
            if matrix[at(i, i)] < 0. {
                return false;
            }
            matrix[at(i, i)] += 1.;
        }
        super::linear::checked_solve(&matrix, &self.b, 1.).is_ok()
    }

    /// One day of forgetting.
    pub fn fade(&mut self, keep: f64) {
        assert!((0.0..=1.).contains(&keep), "invalid retention");
        self.s.iter_mut().chain(&mut self.b).for_each(|x| *x *= keep);
    }

    /// Learns one observed hour: `resid` is the observation minus the baseline, in the units of the network.
    pub fn learn(&mut self, direction: &[f32], weight: f64, resid: f64) {
        assert!(
            weight >= 0. && weight.is_finite() && resid.is_finite() && direction.iter().all(|x| x.is_finite()),
            "invalid observation"
        );
        assert_eq!(direction.len(), self.b.len(), "direction of the wrong length");
        for (i, di) in direction.iter().map(|d| f64::from(*d)).enumerate() {
            for (j, dj) in direction[..=i].iter().enumerate() {
                self.s[at(i, j)] += weight * di * f64::from(*dj);
            }
            self.b[i] += weight * resid * di;
        }
    }

    /// Solves the station once, so that many hours can be corrected.
    pub fn recall(&self) -> Recall {
        // 1 + S is positive definite whatever was observed (theorem `system_posDef`).
        let mut root = self.s.clone();
        (0..self.b.len()).for_each(|i| root[at(i, i)] += 1.0);
        factor(&mut root, self.b.len());
        let mut coef = self.b.clone();
        forward(&root, &mut coef);
        backward(&root, &mut coef);
        Recall { root, coef }
    }

    /// Rounded residual length. In exact arithmetic this bounds coefficient error (theorem `certificate`).
    pub fn residual(&self, recall: &Recall) -> f64 {
        let (n, d) = (self.b.len(), &recall.coef);
        let entry = |i: usize, j: usize| self.s[at(i.max(j), i.min(j))];
        (0..n)
            .map(|i| d[i] - self.b[i] + (0..n).map(|j| entry(i, j) * d[j]).sum::<f64>())
            .map(|r| r * r)
            .sum::<f64>()
            .sqrt()
    }
}

/// A memory ready to be used.
#[derive(Debug, Clone)]
pub struct Recall {
    root: Vec<f64>,
    coef: Vec<f64>,
}

impl Recall {
    /// What to add to the baseline, and the part of the variance that comes from not knowing the station yet.
    pub fn correct(&self, direction: &[f32]) -> (f64, f64) {
        let mut v: Vec<f64> = direction.iter().map(|d| f64::from(*d)).collect();
        let correction = dot(&v, &self.coef);
        forward(&self.root, &mut v);
        (correction, dot(&v, &v))
    }
}
