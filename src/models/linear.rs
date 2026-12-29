//! Symmetric systems, solved in triangles that are stored row by row.

use std::ops::{Add, Mul};

/// Position of row `i`, column `j <= i`.
#[inline(always)]
pub fn at(i: usize, j: usize) -> usize {
    i * (i + 1) / 2 + j
}

/// `Σ aᵢ bᵢ`, eight at a time.
#[inline(always)]
pub fn dot<T: Copy + Default + Add<Output = T> + Mul<Output = T>>(a: &[T], b: &[T]) -> T {
    assert_eq!(a.len(), b.len(), "dot product shape mismatch");
    let ((a, rest_a), (b, rest_b)) = (a.as_chunks::<8>(), b.as_chunks::<8>());
    let mut sum = [T::default(); 8];
    for (a, b) in a.iter().zip(b) {
        for k in 0..8 {
            sum[k] = sum[k] + a[k] * b[k];
        }
    }
    let rest = rest_a.iter().zip(rest_b).map(|(a, b)| *a * *b);
    sum.into_iter().chain(rest).fold(T::default(), |sum, v| sum + v)
}

/// Turns the lower triangle of a positive definite matrix of `n` rows into `L`, with `L L'` equal to that matrix.
pub fn factor(a: &mut [f64], n: usize) {
    try_factor(a, n).expect("invalid positive definite system")
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SolveFailure {
    Shape,
    NonFinite,
    InvalidPrior,
    Pivot(usize),
    Residual,
}

/// Factor scratch storage. On failure the buffer contains only a partial factor
/// and must never be used for a forward or backward solve.
pub fn try_factor(a: &mut [f64], n: usize) -> Result<(), SolveFailure> {
    let expected = n.checked_add(1).and_then(|m| m.checked_mul(n)).map(|v| v / 2);
    if expected != Some(a.len()) {
        return Err(SolveFailure::Shape);
    }
    if !a.iter().all(|x| x.is_finite()) {
        return Err(SolveFailure::NonFinite);
    }
    for i in 0..n {
        for j in 0..=i {
            let rest = a[at(i, j)] - dot(&a[at(i, 0)..at(i, j)], &a[at(j, 0)..at(j, j)]);
            if i == j && !(rest.is_finite() && rest > 0.) {
                return Err(SolveFailure::Pivot(i));
            }
            let next = if i == j { rest.sqrt() } else { rest / a[at(j, j)] };
            if !next.is_finite() {
                return Err(SolveFailure::NonFinite);
            }
            a[at(i, j)] = next;
        }
    }
    Ok(())
}

/// Solves `L x = v` in place.
pub fn forward(root: &[f64], v: &mut [f64]) {
    for i in 0..v.len() {
        v[i] = (v[i] - dot(&root[at(i, 0)..at(i, i)], &v[..i])) / root[at(i, i)];
    }
}

/// Solves `L' x = v` in place.
pub fn backward(root: &[f64], v: &mut [f64]) {
    for i in (0..v.len()).rev() {
        v[i] /= root[at(i, i)];
        let (above, x) = v.split_at_mut(i);
        above
            .iter_mut()
            .zip(&root[at(i, 0)..])
            .for_each(|(a, l)| *a -= l * x[0]);
    }
}

/// A diagnostic, not an interval certificate. The exact inequality proved in
/// Formal.Slopes needs an exact residual and a valid lower spectral bound.
/// This floating point check deliberately does not claim either.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SolveReport {
    pub residual_norm: f64,
    pub scaled_residual: f64,
    pub min_cholesky_diagonal: Option<f64>,
}

pub fn checked_solve(matrix: &[f64], rhs: &[f64], lower: f64) -> Result<(Vec<f64>, SolveReport), SolveFailure> {
    if !(lower.is_finite() && lower > 0.) {
        return Err(SolveFailure::InvalidPrior);
    }
    if !rhs.iter().all(|x| x.is_finite()) {
        return Err(SolveFailure::NonFinite);
    }
    let mut root = matrix.to_vec();
    let n = rhs.len();
    try_factor(&mut root, n)?;
    let mut x = rhs.to_vec();
    forward(&root, &mut x);
    backward(&root, &mut x);
    if !x.iter().all(|v| v.is_finite()) {
        return Err(SolveFailure::NonFinite);
    }
    let mut residual: Vec<_> = rhs.iter().map(|v| -v).collect();
    for i in 0..n {
        residual[i] += dot(&matrix[at(i, 0)..=at(i, i)], &x[..=i]);
        for j in 0..i {
            residual[j] += matrix[at(i, j)] * x[i];
        }
    }
    let residual_norm = dot(&residual, &residual).sqrt();
    let scaled_residual = residual_norm / lower;
    let norm = dot(&x, &x).sqrt();
    if !norm.is_finite() || !scaled_residual.is_finite() || scaled_residual > 1e-7 * (1. + norm) {
        return Err(SolveFailure::Residual);
    }
    let min_cholesky_diagonal = (0..n).map(|i| root[at(i, i)]).reduce(f64::min);
    Ok((
        x,
        SolveReport {
            residual_norm,
            scaled_residual,
            min_cholesky_diagonal,
        },
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reject_bad_systems_before_they_spread_nan() {
        assert_eq!(try_factor(&mut [1., 2., 1.], 2), Err(SolveFailure::Pivot(1)));
        assert_eq!(try_factor(&mut [1., 1., 1.], 2), Err(SolveFailure::Pivot(1)));
        assert_eq!(try_factor(&mut [f64::INFINITY], 1), Err(SolveFailure::NonFinite));
        assert_eq!(try_factor(&mut [], usize::MAX), Err(SolveFailure::Shape));
        assert_eq!(checked_solve(&[1.], &[0.], 0.), Err(SolveFailure::InvalidPrior));
        assert_eq!(checked_solve(&[1.], &[1., 2.], 1.), Err(SolveFailure::Shape));
        assert_eq!(checked_solve(&[1.], &[f64::NAN], 1.), Err(SolveFailure::NonFinite));
    }
    #[test]
    fn solve_is_checked_on_the_original_matrix() {
        let (x, report) = checked_solve(&[2., 1., 2.], &[3., 3.], 1.).unwrap();
        assert!(x.iter().all(|v| (v - 1.).abs() < 1e-12));
        assert!(report.scaled_residual < 1e-12);
        assert!(report.min_cholesky_diagonal.unwrap() > 1.);
    }
    #[test]
    #[should_panic(expected = "shape mismatch")]
    fn a_mismatching_dot_product_cannot_quietly_drop_terms() {
        dot(&[1., 2.], &[1.]);
    }
}
