//! Small, deterministic, row-major normal equations. All fits include
//! positive diagonal penalties. There is no fallback inverse or implicit jitter.
use crate::Error;

pub(crate) fn dot(a: &[f64], b: &[f64]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}
pub(crate) fn add(dst: &mut [f64], w: f64, v: &[f64]) {
    debug_assert_eq!(dst.len(), v.len());
    for (x, y) in dst.iter_mut().zip(v) {
        *x += w * y;
    }
}

#[derive(Clone)]
pub(crate) struct Matrix {
    pub(crate) n: usize,
    pub(crate) values: Vec<f64>,
}
impl Matrix {
    pub(crate) fn zero(n: usize) -> Self {
        Self {
            n,
            values: vec![0.; n * n],
        }
    }
    pub(crate) fn get(&self, i: usize, j: usize) -> f64 {
        self.values[i * self.n + j]
    }
    pub(crate) fn set(&mut self, i: usize, j: usize, x: f64) {
        self.values[i * self.n + j] = x;
    }
    pub(crate) fn row(&self, i: usize) -> &[f64] {
        &self.values[i * self.n..(i + 1) * self.n]
    }
    pub(crate) fn shrink(&mut self, lambda: f64) {
        for i in 0..self.n {
            self.values[i * (self.n + 1)] += lambda;
        }
    }
    /// Update only the lower triangle. Mirroring once avoids asymmetric round-off.
    pub(crate) fn outer(&mut self, x: &[f64], weight: f64) {
        debug_assert_eq!(x.len(), self.n);
        for (i, dest) in self.values.chunks_exact_mut(self.n).enumerate() {
            add(&mut dest[..=i], weight * x[i], &x[..=i]);
        }
    }
    pub(crate) fn mirror(&mut self) {
        for i in 0..self.n {
            for j in 0..i {
                self.set(j, i, self.get(i, j));
            }
        }
    }
    pub(crate) fn top(&self, n: usize) -> Self {
        let mut out = Self::zero(n);
        for (i, row) in out.values.chunks_exact_mut(n).enumerate() {
            row.copy_from_slice(&self.row(i)[..n]);
        }
        out
    }
    pub(crate) fn quadratic(&self, x: &[f64]) -> f64 {
        (0..self.n).map(|i| x[i] * dot(self.row(i), x)).sum()
    }
}

pub(crate) struct Solver {
    matrix: Matrix,
    root: Matrix,
    lower: f64,
    pub(crate) smallest: f64,
    pub(crate) largest: f64,
}

impl Solver {
    /// The unpenalized exact mathematical matrix must be PSD. An unexpectedly
    /// small pivot or a non-finite residual is grounds for refusing the fit.
    pub(crate) fn new(mut a: Matrix, lambda: f64) -> Result<Self, Error> {
        if !(lambda.is_finite() && lambda > 0. && a.n > 0) {
            return Err(Error::NotPositive);
        }
        a.shrink(lambda);
        let mut root = Matrix::zero(a.n);
        let mut smallest = f64::INFINITY;
        let mut largest = 0f64;
        for i in 0..a.n {
            for j in 0..=i {
                let diff = a.get(i, j) - dot(&root.row(i)[..j], &root.row(j)[..j]);
                if !diff.is_finite() || a.get(i, j) != a.get(j, i) {
                    return Err(Error::NotPositive);
                }
                let value = if i == j {
                    if diff < lambda * 0.99 {
                        return Err(Error::NotPositive);
                    }
                    let d = diff.sqrt();
                    smallest = smallest.min(d);
                    largest = largest.max(d);
                    d
                } else {
                    diff / root.get(j, j)
                };
                root.set(i, j, value);
            }
        }
        Ok(Self {
            matrix: a,
            root,
            lower: lambda,
            smallest,
            largest,
        })
    }
    pub(crate) fn solve(&self, rhs: &[f64], report: &mut f64) -> Result<Vec<f64>, Error> {
        let n = self.root.n;
        if rhs.len() != n {
            return Err(Error::Shape);
        }
        let mut ans = rhs.to_vec();
        for i in 0..n {
            ans[i] = (ans[i] - dot(&self.root.row(i)[..i], &ans[..i])) / self.root.get(i, i);
        }
        for i in (0..n).rev() {
            ans[i] /= self.root.get(i, i);
            let w = ans[i];
            add(&mut ans[..i], -w, &self.root.row(i)[..i]);
        }
        let residual = (0..n)
            .map(|i| (dot(self.matrix.row(i), &ans) - rhs[i]).powi(2))
            .sum::<f64>()
            .sqrt();
        let normalized = residual / self.lower / (1. + dot(&ans, &ans).sqrt());
        if !normalized.is_finite() || normalized > 1e-7 || ans.iter().any(|x| !x.is_finite() || x.abs() > 1e5) {
            return Err(Error::Residual);
        }
        *report = report.max(normalized);
        Ok(ans)
    }
}
