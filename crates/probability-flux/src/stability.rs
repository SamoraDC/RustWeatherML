//! Sensitivity to *optimization*, conditional on the training problem.
//! The mathematics is in Formal.FluxFit. These are numerical evaluations,
//! not outward-rounded floating point enclosures. Never interpret these
//! bands as coverage intervals for future observations.

use crate::{
    risk::{hessian_half, STEP},
    Error, Flux, Forecast, Input, Model, Report, BUDGET, CELLS, EDGES, RIDGE,
};

/// Same fitted model and report as Trainer::fit, plus information about
/// curvature of this exact training problem. Retained locally in memory.
/// The compact prediction file contains neither the Gram nor this basis.
#[derive(Clone, Debug)]
pub struct StableFit {
    model: Model,
    report: Report,
    basis: Vec<Vec<f64>>,
    inverse: Vec<Flux>,
}

/// From StableFit, bounds for an exact optimizer of the same objective.
/// From LabelFit, bounds given a label revision budget and a second gap.
/// They need not be sharp. The two bounding curves need not be realizable
/// by any single feasible parameter vector.
#[derive(Clone, Debug)]
pub struct OptimumBand {
    forecast: Forecast,
    lower: Forecast,
    upper: Forecast,
    radii: Flux,
}

impl OptimumBand {
    /// Ordinary prediction at the returned parameters.
    pub fn forecast(&self) -> &Forecast {
        &self.forecast
    }
    /// Raw probability radii at ranks 1/20 through 19/20, before imposing
    /// the structural slope constraints. A large radius can be vacuous.
    pub fn radii(&self) -> &[f64; EDGES] {
        &self.radii
    }
    /// Bounds on cumulative probability at the specified outcome.
    pub fn cdf(&self, y: f64) -> Result<[f64; 2], Error> {
        checked(self.lower.cdf(y)?, self.forecast.cdf(y)?, self.upper.cdf(y)?)
    }
    /// The higher CDF reaches a probability earlier. Reverse the bounds.
    pub fn quantile(&self, p: f64) -> Result<[f64; 2], Error> {
        checked(
            self.upper.quantile(p)?,
            self.forecast.quantile(p)?,
            self.lower.quantile(p)?,
        )
    }
}

fn checked(lo: f64, fitted: f64, hi: f64) -> Result<[f64; 2], Error> {
    if !lo.is_finite() || !hi.is_finite() || !fitted.is_finite() {
        return Err(Error::Numerical);
    }
    // A tolerance is for edge roundoff only. Keep the actual fitted point
    // in the reported interval even when the gap has rounded to zero.
    let fuzz = 256. * f64::EPSILON * (1. + lo.abs().max(hi.abs()).max(fitted.abs()));
    if lo > fitted + fuzz || fitted > hi + fuzz {
        return Err(Error::Numerical);
    }
    Ok([lo.min(fitted), hi.max(fitted)])
}

impl StableFit {
    pub fn model(&self) -> &Model {
        &self.model
    }
    pub fn report(&self) -> Report {
        self.report
    }
    pub(crate) fn new(model: Model, report: Report, gram: &[f64]) -> Result<Self, Error> {
        let n = model.schema().width();
        if !(report.gap >= 0. && report.gap.is_finite()) || gram.len() != n * n {
            return Err(Error::Numerical);
        }
        let basis = rotate(gram, n)?;
        let inverse = curvatures(gram, &basis)?;
        Ok(Self {
            model,
            report,
            basis,
            inverse,
        })
    }
    /// Bound what perfect convergence could change, at this input only.
    /// Enforces the fitted schema, feature bounds and clock.
    pub fn band(&self, case: Input<'_>) -> Result<OptimumBand, Error> {
        self.band_with_energy(case, 0.5 * self.report.gap)
    }

    pub(crate) fn band_with_energy(&self, case: Input<'_>, energy: f64) -> Result<OptimumBand, Error> {
        if !(energy.is_finite() && energy >= 0.) {
            return Err(Error::Numerical);
        }
        let forecast = self.model.forecast(case)?;
        let mut radius2 = [0.; EDGES];
        for (column, inverse) in self.basis.iter().zip(&self.inverse) {
            let projection = inner(column, case.features());
            for j in 0..EDGES {
                radius2[j] += (projection * projection) * inverse[j];
            }
        }
        let radii = radius2.map(|v| (v * energy).sqrt());
        if !radii.iter().all(|r| r.is_finite()) {
            return Err(Error::Numerical);
        }
        let (lower, upper) = limits(&forecast, &radii)?;
        Ok(OptimumBand {
            forecast,
            lower,
            upper,
            radii,
        })
    }
}

fn limits(forecast: &Forecast, radius: &Flux) -> Result<(Forecast, Forecast), Error> {
    let (mut lo, mut hi) = (*forecast.boundaries(), *forecast.boundaries());
    let (min, max) = ((1. - BUDGET) * STEP, (1. + BUDGET) * STEP);
    // Endpoints are fixed. Forward closure uses all earlier knots. Backward
    // closure propagates the later ones. Between knots both curves are affine.
    for i in 1..CELLS {
        lo[i] = (lo[i] - radius[i - 1]).max(lo[i - 1] + min);
        hi[i] = (hi[i] + radius[i - 1]).min(hi[i - 1] + max);
    }
    for i in (1..CELLS).rev() {
        lo[i] = lo[i].max(lo[i + 1] - max);
        hi[i] = hi[i].min(hi[i + 1] - min);
        let pair = checked(lo[i], forecast.boundaries()[i], hi[i])?;
        [lo[i], hi[i]] = pair;
    }
    let p = forecast.pilot();
    Ok((Forecast::from_knots(p, lo)?, Forecast::from_knots(p, hi)?))
}

fn inner(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Choose a basis by cyclic Jacobi rotations of the feature Gram. Returned
/// vectors are columns. Correctness never requires an exact eigensystem.
fn rotate(gram: &[f64], n: usize) -> Result<Vec<Vec<f64>>, Error> {
    if !gram.iter().all(|v| v.is_finite())
        || (0..n).any(|i| gram[i * n + i] < 0. || (0..i).any(|j| gram[i * n + j] != gram[j * n + i]))
    {
        return Err(Error::Numerical);
    }
    let norm = gram.iter().fold(0.0_f64, |t, v| t.max(v.abs()));
    let mut vectors = vec![vec![0.; n]; n];
    for (i, v) in vectors.iter_mut().enumerate() {
        v[i] = 1.;
    }
    if norm == 0. {
        return Ok(vectors);
    }
    let mut a = gram.iter().map(|x| x / norm).collect::<Vec<_>>();
    for _ in 0..40 {
        let mut rotated = false;
        for p in 0..n {
            for q in p + 1..n {
                let b = a[p * n + q];
                if b.abs() <= 2. * f64::EPSILON {
                    continue;
                }
                let delta = 0.5 * (a[q * n + q] - a[p * n + p]);
                let t = delta.signum() * b / (delta.abs() + delta.hypot(b));
                let c = 1. / (1. + t * t).sqrt();
                let s = c * t;
                if !s.is_finite() {
                    return Err(Error::Numerical);
                }
                rotated = true;
                a[p * n + p] -= t * b;
                a[q * n + q] += t * b;
                a[p * n + q] = 0.;
                a[q * n + p] = 0.;
                let update = |u: f64, v: f64| (c * u - s * v, s * u + c * v);
                for i in 0..n {
                    (vectors[p][i], vectors[q][i]) = update(vectors[p][i], vectors[q][i]);
                    if i != p && i != q {
                        let (u, v) = update(a[i * n + p], a[i * n + q]);
                        a[i * n + p] = u;
                        a[p * n + i] = u;
                        a[i * n + q] = v;
                        a[q * n + i] = v;
                    }
                }
            }
        }
        if !rotated {
            break;
        }
    }
    Ok(vectors)
}

/// Reduce the full problem by a *lower* quadratic form. In each rotated
/// feature row subtract all absolute off-diagonals in both matrices.
/// Tiny negative alpha is allowed only when the combined pivots are safe.
fn curvatures(gram: &[f64], basis: &[Vec<f64>]) -> Result<Vec<Flux>, Error> {
    let n = basis.len();
    let mapped = basis
        .iter()
        .map(|col| gram.chunks_exact(n).map(|row| inner(row, col)).collect::<Vec<_>>())
        .collect::<Vec<_>>();
    let mut out = Vec::with_capacity(n);
    for (i, col) in basis.iter().enumerate() {
        let mut alpha = inner(col, &mapped[i]);
        let mut beta = inner(col, col);
        for (j, other) in basis.iter().enumerate() {
            if i != j {
                alpha -= inner(col, &mapped[j]).abs().max(inner(other, &mapped[i]).abs());
                beta -= inner(col, other).abs();
            }
        }
        if !alpha.is_finite() || !beta.is_finite() || beta <= 0. {
            return Err(Error::Numerical);
        }
        out.push(inverse_diagonal(alpha, beta)?);
    }
    Ok(out)
}

/// Diagonal entries of (alpha H + ridge * J * beta L)^{-1}.
/// Eliminate every other edge from the two ends; no dense inversion.
fn inverse_diagonal(alpha: f64, beta: f64) -> Result<Flux, Error> {
    let r = RIDGE * CELLS as f64 * beta;
    let (mut d, mut e) = ([0.; EDGES], [0.; EDGES - 1]);
    for j in 0..EDGES {
        let mut unit = [0.; EDGES];
        unit[j] = 1.;
        let h = hessian_half(&unit);
        d[j] = alpha * h[j] + 2. * r;
        if j + 1 < EDGES {
            e[j] = alpha * h[j + 1] - r;
        }
    }
    let scale = d.iter().fold(0.0_f64, |u, v| u.max(v.abs()));
    let pivot = |x: f64| {
        if x.is_finite() && x.is_normal() && x > 128. * f64::EPSILON * scale {
            Ok(x)
        } else {
            Err(Error::Numerical)
        }
    };
    let mut left = [0.; EDGES];
    let mut right = [0.; EDGES];
    for k in 0..EDGES - 1 {
        let j = EDGES - 1 - k;
        left[k + 1] = (e[k] / pivot(d[k] - left[k])?) * e[k];
        right[j - 1] = (e[j - 1] / pivot(d[j] - right[j])?) * e[j - 1];
    }
    for j in 0..EDGES {
        d[j] = pivot(d[j] - left[j] - right[j])?.recip();
        if !d[j].is_normal() {
            return Err(Error::Numerical);
        }
    }
    Ok(d)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{risk::linear, Clock, Input, Outcome, Pilot, Schema, Stamp, Trainer};

    fn stamp(t: i64) -> Stamp {
        Stamp {
            series: 1,
            issued: t,
            valid: t + 1,
            received: t,
            clock: Clock::Receipts,
        }
    }
    fn add(trainer: &mut Trainer, schema: &Schema, t: i64, x: &[f64], pilot: Pilot, y: f64) {
        let input = Input::new(schema, stamp(t), pilot, x).unwrap();
        trainer
            .observe(
                input,
                Outcome {
                    series: 1,
                    valid: t + 1,
                    received: t + 2,
                    value: y,
                },
                1.,
            )
            .unwrap();
    }

    #[test]
    fn malformed_grams_singular_basis_and_bad_pivots_cannot_certify() {
        for a in [[0., 1., 0., 0.], [0., 0., 0., f64::INFINITY], [0., 0., 0., -1.]] {
            assert!(rotate(&a, 2).is_err());
        }
        let g = [1., 0., 0., 1.];
        assert!(curvatures(&g, &[vec![1., 0.], vec![1., 0.]]).is_err());
        assert!(inverse_diagonal(-100., 1.).is_err());
        assert!(inverse_diagonal(f64::INFINITY, 1.).is_err());
        assert!(checked(1., 0., 2.).is_err());
        assert!(checked(0., 1., f64::NAN).is_err());
        assert_eq!(
            Forecast::from_knots(Pilot::new(0., 1.).unwrap(), [0.; CELLS + 1]).unwrap_err(),
            Error::Numerical
        );
    }

    #[test]
    fn laplacian_inverse_is_the_discrete_bridge() {
        let v = inverse_diagonal(0., 1.).unwrap();
        for j in 1..CELLS {
            let exact = (j * (CELLS - j)) as f64 / ((CELLS * CELLS) as f64 * RIDGE);
            assert!((v[j - 1] - exact).abs() < 1e-11);
        }
        let x = rotate(&[2., 2., 2., 2.], 2).unwrap();
        let q = curvatures(&[2., 2., 2., 2.], &x).unwrap();
        let variance = |features: &[f64]| (0..2).map(|i| inner(features, &x[i]).powi(2) * q[i][9]).sum::<f64>();
        assert!((variance(&[1., -1.]) - 2. * v[9]).abs() < 1e-10);
        assert!(variance(&[1., 1.]) < variance(&[1., -1.]) / 10.);
    }

    #[test]
    fn ratios_on_all_knots_survive_dense_correlated_features() {
        // A non-diagonal feature basis, and H separately from the solver.
        // The bound must dominate every Rayleigh quotient we construct.
        for n in [1, 3, 9, 26, 128] {
            let x: Vec<_> = (0..n).map(|i| ((7 * i + 1) as f64).cos()).collect();
            let mut g = vec![0.; n * n];
            for i in 0..n {
                for j in 0..n {
                    g[i * n + j] = x[i] * x[j] + if i == j { (i % 7) as f64 / 20. } else { 0. };
                }
            }
            let b = rotate(&g, n).unwrap();
            let v = curvatures(&g, &b).unwrap();
            let z: Vec<Flux> = (0..n)
                .map(|i| std::array::from_fn(|j| ((i * 11 + j * 7 + 19) as f64).sin()))
                .collect();
            let mut q = 0.;
            for i in 0..n {
                let h = hessian_half(&z[i]);
                for j in 0..n {
                    q += g[i * n + j] * inner(&h, &z[j]);
                }
                let mut prev = 0.;
                for a in z[i].into_iter().chain([0.]) {
                    q += RIDGE * (CELLS as f64) * (a - prev).powi(2);
                    prev = a;
                }
            }
            for j in 0..EDGES {
                let diff = (0..n).map(|i| x[i] * z[i][j]).sum::<f64>();
                let leverage = (0..n).map(|i| inner(&x, &b[i]).powi(2) * v[i][j]).sum::<f64>();
                assert!(diff * diff <= leverage * q + 1e-12);
            }
        }
    }

    #[test]
    fn known_interior_optimum_belongs_to_quantile_and_cdf_bands() {
        // One small-scale example. Solve the unrestricted system by dense
        // row elimination, then verify that its optimum is strictly feasible.
        let schema = Schema::new(&["x"]).unwrap();
        let pilot = Pilot::new(0., 1e-4).unwrap();
        let y = 0.31 * pilot.scale();
        let a = pilot.scale();
        let r = RIDGE * CELLS as f64;
        let mut system = [[0.; EDGES]; EDGES];
        for i in 0..EDGES {
            let mut unit = [0.; EDGES];
            unit[i] = 1.;
            let h = hessian_half(&unit);
            for j in 0..EDGES {
                system[i][j] = a * h[j]
                    + r * match i.abs_diff(j) {
                        0 => 2.,
                        1 => -1.,
                        _ => 0.,
                    };
            }
        }
        let mut z = linear(pilot.rank(y).unwrap()).map(|v| -a * v);
        for i in 0..EDGES {
            let d = system[i][i];
            assert!(d > 0.);
            for j in 0..EDGES {
                system[i][j] /= d;
            }
            z[i] /= d;
            for k in 0..EDGES {
                if k == i {
                    continue;
                }
                let t = system[k][i];
                for j in 0..EDGES {
                    system[k][j] -= t * system[i][j];
                }
                z[k] -= t * z[i];
            }
        }
        let mut full = [0.; CELLS + 1];
        full[1..CELLS].copy_from_slice(&z);
        let profile = std::array::from_fn(|j| (full[j + 1] - full[j]) * (CELLS as f64));
        assert!(profile.iter().all(|d| d.abs() < BUDGET));
        let test = Pilot::new(22., 3.).unwrap();
        let exact = Forecast::adjusted(test, &profile).unwrap();
        let mut t = Trainer::new(schema.clone(), 10, Clock::Receipts);
        add(&mut t, &schema, 1, &[1.], pilot, y);
        let fitted = t.fit_with_stability().unwrap();
        let band = fitted
            .band(Input::new(&schema, stamp(10), test, &[1.]).unwrap())
            .unwrap();
        let [l, h] = band.quantile(0.5).unwrap();
        assert!(l < h && h - l < 2. * test.median_radius());
        for k in 1..1001 {
            let p = k as f64 / 1001.;
            let q = exact.quantile(p).unwrap();
            let [lo, hi] = band.quantile(p).unwrap();
            assert!(lo - 1e-10 <= q && q <= hi + 1e-10);
            let [lo, hi] = band.cdf(q).unwrap();
            assert!(lo - 1e-10 <= p && p <= hi + 1e-10);
        }
    }

    #[test]
    fn optional_path_preserves_exact_parameters_and_time_guards() {
        let schema = Schema::new(&["signed", "copy", "nearly"]).unwrap();
        let pilot = Pilot::new(18., 2.).unwrap();
        let train = |noisy: bool| {
            let mut t = Trainer::new(schema.clone(), 200, Clock::Receipts);
            for j in 0..160 {
                let x = (j as f64).sin() * 0.9;
                add(
                    &mut t,
                    &schema,
                    j,
                    &[x, x, x + 1e-9],
                    pilot,
                    if noisy {
                        18. + 0.2 * x + ((j * 19 % 97) as f64 - 48.) / 17.
                    } else if x > 0. {
                        19.
                    } else {
                        17.
                    },
                );
            }
            t
        };
        // The discrete problem reaches zero numerical gap. Even an
        // unsupported contrast must then have zero optimization radius.
        let exact = train(false).fit_with_stability().unwrap();
        assert_eq!(exact.report().gap, 0.);
        for x in [[1., 1., 1.], [1., -1., 0.]] {
            let case = Input::new(&schema, stamp(200), pilot, &x).unwrap();
            assert_eq!(*exact.band(case).unwrap().radii(), [0.; EDGES]);
        }
        let (m, report) = train(true).fit().unwrap();
        let fit = train(true).fit_with_stability().unwrap();
        assert!(report.gap > 0.);
        assert_eq!(m.to_bytes(), fit.model().to_bytes());
        assert_eq!(report.gap, fit.report().gap);
        let zero = [0.; 3];
        let band = |t, x: &[f64]| fit.band(Input::new(&schema, stamp(t), pilot, x).unwrap());
        assert_eq!(band(199, &zero).unwrap_err(), Error::NotReady);
        let base = band(200, &zero).unwrap();
        assert_eq!(*base.radii(), [0.; EDGES]);
        assert_eq!(base.quantile(0.5).unwrap(), [18., 18.]);
        assert!(base.quantile(1.).is_err());
        assert!(base.cdf(f64::NAN).is_err());
        let a = band(200, &[1., 1., 1.]).unwrap();
        let b = band(200, &[1., -1., 0.]).unwrap();
        assert!(
            a.radii()[9] < b.radii()[9],
            "gap={} training={} unseen={}",
            report.gap,
            a.radii()[9],
            b.radii()[9]
        );
        for p in [f64::from_bits(1), 1e-8, 0.25, 0.5, 0.75, 1. - f64::EPSILON] {
            let [lo, hi] = a.quantile(p).unwrap();
            let q = a.forecast().quantile(p).unwrap();
            assert!(lo <= q && q <= hi);
        }
    }
}
