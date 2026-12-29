//! Exact integrals for a piecewise-linear change of probability rank.
//! Only floating-point evaluation of logs and arithmetic remains approximate.
use crate::{Flux, Profile, CELLS, EDGES};
use std::sync::OnceLock;

pub(crate) const STEP: f64 = 1. / CELLS as f64;
pub(crate) fn knot(i: usize) -> f64 {
    i as f64 / CELLS as f64
}

#[derive(Debug, Clone, Copy)]
struct Line {
    /// Values at ranks zero and one after extrapolating this piece.
    start: f64,
    end: f64,
}

const ONE: Line = Line { start: 1., end: 1. };
const U: Line = Line { start: 0., end: 1. };
impl Line {
    fn rise(j: usize) -> Self {
        Self {
            start: -(j as f64),
            end: (CELLS - j) as f64,
        }
    }
    fn fall(j: usize) -> Self {
        Self {
            start: (j + 1) as f64,
            end: -((CELLS - j - 1) as f64),
        }
    }
    /// Integral of p(u) q(u) / (u(1-u)) from l to r. The only pieces reaching
    /// the outer endpoints have a structural zero cancelling the pole.
    fn inner(self, q: Self, l: f64, r: f64) -> f64 {
        if l >= r {
            return 0.;
        }
        let left = self.start * q.start;
        let right = self.end * q.end;
        let mut s = -(r - l) * (self.end - self.start) * (q.end - q.start);
        if left != 0. {
            s += left * ((r - l) / l).ln_1p()
        }
        if right != 0. {
            s += right * ((r - l) / (1. - r)).ln_1p()
        }
        s
    }
}

struct Form {
    diagonal: Flux,
    near: [f64; EDGES - 1],
    last: Flux,
    first: Flux,
}
impl Form {
    fn build() -> Self {
        let mut out = Self {
            diagonal: [0.; EDGES],
            near: [0.; EDGES - 1],
            last: [0.; EDGES],
            first: [0.; EDGES],
        };
        for k in 0..EDGES {
            let left = Line::rise(k);
            let right = Line::fall(k + 1);
            let (l, m, r) = (knot(k), knot(k + 1), knot(k + 2));
            out.diagonal[k] = left.inner(left, l, m) + right.inner(right, m, r);
            if k + 1 < EDGES {
                out.near[k] = right.inner(Line::rise(k + 1), m, r)
            }
            out.last[k] = left.inner(U, l, m) + right.inner(U, m, r);
            out.first[k] = out.last[k] - left.inner(ONE, l, m) - right.inner(ONE, m, r);
        }
        out
    }
}
fn form() -> &'static Form {
    static DATA: OnceLock<Form> = OnceLock::new();
    DATA.get_or_init(Form::build)
}

pub(crate) fn hessian_half(z: &Flux) -> Flux {
    let f = form();
    let mut out = [0.; EDGES];
    for i in 0..EDGES {
        out[i] = f.diagonal[i] * z[i];
        if i > 0 {
            out[i] += f.near[i - 1] * z[i - 1]
        }
        if i + 1 < EDGES {
            out[i] += f.near[i] * z[i + 1]
        }
    }
    out
}

/// Change in the linear part of CRPS at the pilot rank of one realized outcome.
pub(crate) fn linear(v: f64) -> Flux {
    let f = form();
    let mut out = [0.; EDGES];
    for i in 0..EDGES {
        let (l, m, r) = (knot(i), knot(i + 1), knot(i + 2));
        out[i] = if v <= l {
            f.first[i]
        } else if v >= r {
            f.last[i]
        } else if v < m {
            f.first[i] + Line::rise(i).inner(ONE, l, v)
        } else {
            f.last[i] - Line::fall(i + 1).inner(ONE, v, r)
        };
    }
    out
}
/// Boundary displacements, excluding the two fixed endpoints.
pub(crate) fn flux(a: &Profile) -> Flux {
    let mut sum = 0.;
    std::array::from_fn(|i| {
        sum += a[i];
        sum * STEP
    })
}
/// Reverse the prefix sum and exclude the constant endpoint.
pub(crate) fn pullback(g: &Flux) -> Profile {
    let mut out = [0.; CELLS];
    let mut total = 0.;
    for j in (0..EDGES).rev() {
        total += g[j];
        out[j] = total * STEP;
    }
    out
}
pub(crate) fn dot<const D: usize>(x: &[f64; D], y: &[f64; D]) -> f64 {
    x.iter().zip(y).map(|(u, v)| u * v).sum()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn positive_tridiagonal_and_tail_reflection() {
        let f = form();
        let mut row = [0.; EDGES];
        for i in 0..EDGES - 1 {
            assert!(f.near[i] > 0.);
            row[i] += f.near[i];
            row[i + 1] += f.near[i];
        }
        for (i, &s) in row.iter().enumerate() {
            assert!(f.diagonal[i] > s && s > 0.);
            assert!((f.first[i] + f.last[EDGES - 1 - i]).abs() < 5e-12);
        }
    }
    #[test]
    fn gradient_pullback_is_the_transpose() {
        let a = std::array::from_fn(|i| (i as f64).sin());
        let z = linear(0.72);
        assert!((dot(&flux(&a), &z) - dot(&a, &pullback(&z))).abs() < 1e-13);
    }
    #[test]
    fn continuous_at_every_knot() {
        for i in 0..=CELLS {
            let v = knot(i);
            let near = linear((v - 1e-12).max(0.));
            let far = linear((v + 1e-12).min(1.));
            for j in 0..EDGES {
                assert!((far[j] - near[j]).abs() < 1e-9);
            }
        }
    }
}
