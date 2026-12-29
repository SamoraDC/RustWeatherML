pub mod models {
pub mod apprentice {
// //! What a station remembers and how it corrects the shared model.
// //!
// //! The shared network turns the weather of an hour into a baseline, a direction and a weight. A station keeps only a
// //! small matrix `S` and a vector `b`: it forgets a little every day, adds the hours that were observed, and corrects
// //! the baseline by `direction · (1 + S)⁻¹ b`. `formal/Formal/Apprentice.lean` holds the same definitions with proofs:
// //! the daily update equals recomputing the whole archive, the system can always be solved, the correction is the only
// //! optimum of its objective, and one more observation never increases the uncertainty.


/// Position of row `i`, column `j <= i` in a triangle stored row by row.
fn at(i: usize, j: usize) -> usize {
    i * (i + 1) / 2 + j
}

/// Everything a station keeps between two days.
#[derive(Debug, Clone, PartialEq)]
pub struct Memory {
    /// Lower triangle of `S`.
    s: Vec<f64>,
    b: Vec<f64>,
}

impl Memory {
    /// A station that has just been installed, for directions of length `size`.
    pub fn new(size: usize) -> Self {
        Self { s: vec![0.0; at(size, 0)], b: vec![0.0; size] }
    }

    /// One day of forgetting.
    pub fn fade(&mut self, keep: f64) {
        self.s.iter_mut().chain(&mut self.b).for_each(|x| *x *= keep);
    }

    /// Learns one observed hour: `resid` is the observation minus the baseline, in the units of the network.
    pub fn learn(&mut self, direction: &[f32], weight: f64, resid: f64) {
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
        let n = self.b.len();
        // Cholesky factor of 1 + S, which is positive definite whatever was observed (theorem `system_posDef`).
        let mut root = self.s.clone();
        for i in 0..n {
            root[at(i, i)] += 1.0;
            for j in 0..=i {
                let dot: f64 = (0..j).map(|k| root[at(i, k)] * root[at(j, k)]).sum();
                let rest = root[at(i, j)] - dot;
                root[at(i, j)] = if i == j { rest.sqrt() } else { rest / root[at(j, j)] };
            }
        }
        let mut coef = self.b.clone();
        forward(&root, &mut coef);
        for i in (0..n).rev() {
            let dot: f64 = (i + 1..n).map(|k| root[at(k, i)] * coef[k]).sum();
            coef[i] = (coef[i] - dot) / root[at(i, i)];
        }
        Recall { root, coef }
    }

    /// Length of `(1 + S) coef - b`. The true coefficients are at most this far away (theorem `certificate`).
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

/// Solves `root x = v` in place.
fn forward(root: &[f64], v: &mut [f64]) {
    for i in 0..v.len() {
        let dot: f64 = (0..i).map(|k| root[at(i, k)] * v[k]).sum();
        v[i] = (v[i] - dot) / root[at(i, i)];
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
        let correction = v.iter().zip(&self.coef).map(|(d, c)| d * c).sum();
        forward(&self.root, &mut v);
        (correction, v.iter().map(|x| x * x).sum())
    }
}

}
}
