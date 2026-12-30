//! Local arithmetic attribution for a fixed model. It neither refits the model
//! nor assumes that a world with some of the features suppressed is realistic.
use crate::{
    risk::{dot, flux, hessian_half, linear, STEP},
    Error, Flux, Input, Model, Outcome, BUDGET, CELLS,
};

/// Local decomposition relative to the logistic pilot, in units of the target.
/// A positive term raises a quantile or increases a loss, respectively.
/// Inputs appear in the original schema order, including the intercept.
#[derive(Debug, Clone)]
pub struct Breakdown {
    pub pilot: f64,
    pub adjusted: f64,
    pub terms: Vec<f64>,
    /// Difference between the direct adjustment and the sum of terms.
    /// No part of this numerical residual has been assigned to a feature.
    pub residual: f64,
}
impl Breakdown {
    fn new(pilot: f64, adjusted: f64, terms: Vec<f64>) -> Result<Self, Error> {
        let residual = adjusted - pilot - terms.iter().sum::<f64>();
        let scale = pilot.abs().max(adjusted.abs()).max(1.);
        if !pilot.is_finite() || !adjusted.is_finite() || !residual.is_finite() || residual.abs() > 1e-10 * scale {
            return Err(Error::Numerical);
        }
        Ok(Self {
            pilot,
            adjusted,
            terms,
            residual,
        })
    }
}

/// Monotone and finite on the admissible interval, continuous at zero.
fn rate(z: f64) -> Result<f64, Error> {
    if !z.is_finite() || z.abs() > BUDGET + 1e-9 {
        return Err(Error::Numerical);
    }
    Ok(if z == 0. { 1. } else { z.ln_1p() / z })
}

impl Model {
    /// Decompose the movement of a quantile into contributions in target units.
    /// This is an allocation at the fitted inverse rank, not a Shapley value.
    /// It requires no measurement and uses the same issue checks as forecast.
    pub fn quantile_parts(&self, input: Input<'_>, p: f64) -> Result<Breakdown, Error> {
        let f = self.forecast(input)?;
        let adjusted = f.quantile(p)?;
        let base = input.pilot.baseline().quantile(p)?;
        let knots = f.boundaries();
        let j = knots.partition_point(|v| *v < p) - 1;
        let u = ((p - knots[j]) / (knots[j + 1] - knots[j])).clamp(0., 1.);
        let (mut l, mut r) = (0., 0.);
        let mut parts = Vec::with_capacity(input.x.len());
        for (&x, row) in input.x.iter().zip(&self.profiles) {
            // Average density changes on each side of the fitted quantile.
            // The two outer cells have constant densities, so neither branch
            // divides by a tiny rank or forms 1 minus a near-unit rank.
            let (below, above) = if j == 0 {
                let v = u * STEP;
                let b = x * row[0];
                (b, -b * (v / (1. - v)))
            } else if j == CELLS - 1 {
                let tail = (1. - p) / (1. - knots[j]) * STEP;
                // Terminal cumulative mass is fixed by construction. Use
                // the actual profile ending at knot J-1 to match that anchor.
                let t = -x * row[..j].iter().sum::<f64>();
                (-t * (tail / (1. - tail)), t)
            } else {
                let prefix = row[..j].iter().sum::<f64>();
                let v = (j as f64 + u) * STEP;
                let delta = x * (prefix + u * row[j]) * STEP;
                (delta / v, -delta / (1. - v))
            };
            l += below;
            r += above;
            parts.push((below, above));
        }
        let (below, above) = (rate(l)?, rate(r)?);
        let terms = parts
            .into_iter()
            .map(|(b, t)| input.pilot.scale() * (t * above - b * below))
            .collect();
        Breakdown::new(base, adjusted, terms)
    }

    /// Decompose the change of CRPS *after* the measurement arrived. Callers
    /// supply the observation key, receipt and audit clock. Each interaction
    /// receives equal shares, equivalent to the mean of entering first and
    /// last for this particular quadratic score at fixed feature values.
    pub fn crps_parts(&self, input: Input<'_>, truth: Outcome, as_of: i64) -> Result<Breakdown, Error> {
        let f = self.forecast(input)?;
        if truth.series != input.stamp.series
            || truth.valid != input.stamp.valid
            || truth.received < truth.valid
            || !truth.value.is_finite()
        {
            return Err(Error::InvalidOutcome);
        }
        if truth.received > as_of {
            return Err(Error::FutureLabel);
        }
        let base = input.pilot.score(truth.value)?;
        let adjusted = f.crps(truth.value)?;
        let z: Flux = std::array::from_fn(|i| f.boundaries()[i + 1] - crate::risk::knot(i + 1));
        let half = hessian_half(&z);
        let direct = linear(input.pilot.rank(truth.value)?);
        let common: Flux = std::array::from_fn(|i| 2. * direct[i] + half[i]);
        let terms = input
            .x
            .iter()
            .zip(&self.profiles)
            .map(|(&x, row)| input.pilot.scale() * (x * dot(&flux(row), &common)))
            .collect();
        Breakdown::new(base, adjusted, terms)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Clock, Pilot, Profile, Schema, Stamp};
    fn model(profiles: Vec<Profile>) -> Model {
        let schema = Schema::new(&(0..profiles.len()).map(|i| format!("x{i}")).collect::<Vec<_>>()).unwrap();
        let m = Model {
            schema,
            profiles,
            rows: 1,
            before: 0,
            clock: Clock::Receipts,
        };
        m.validate().unwrap();
        m
    }
    fn case<'a>(m: &'a Model, x: &'a [f64]) -> Input<'a> {
        Input::new(
            m.schema(),
            Stamp {
                series: 1,
                valid: 1,
                issued: 0,
                received: 0,
                clock: Clock::Receipts,
            },
            Pilot::new(12., 1.75).unwrap(),
            x,
        )
        .unwrap()
    }
    fn reading(y: f64) -> Outcome {
        Outcome {
            series: 1,
            valid: 1,
            received: 2,
            value: y,
        }
    }
    fn ramp(k: usize, x: f64) -> Profile {
        std::array::from_fn(|j| if (j + k) % CELLS < CELLS / 2 { x } else { -x })
    }
    fn small(a: f64, b: f64) {
        assert!((a - b).abs() < 1e-10 * (1. + a.abs() + b.abs()), "{a} and {b}");
    }
    #[test]
    fn signed_tail_and_cancelling_terms() {
        let m = model(vec![ramp(0, 0.45), ramp(0, -0.45)]);
        let q = case(&m, &[1., 1.]);
        for p in [
            f64::from_bits(1),
            1e-300,
            1e-15,
            0.05,
            0.1,
            0.5,
            0.95,
            1. - f64::EPSILON,
            1_f64.next_down(),
        ] {
            let info = m.quantile_parts(q, p).unwrap();
            small(info.adjusted, info.pilot);
            assert!(info.terms[0] < 0. && info.terms[1] > 0.);
            small(info.terms[0], -info.terms[1]);
            for x in [-1., 1.] {
                let values = [x, -x];
                let z = m.quantile_parts(case(&m, &values), p).unwrap();
                small(z.adjusted - z.pilot, z.terms[0] * 2.);
                assert!(z.terms[0] * x < 0.);
            }
        }
        assert!(m.quantile_parts(q, 1.).is_err());
        assert!(m.quantile_parts(q, f64::NAN).is_err());
        assert_eq!(m.quantile_parts(case(&m, &[0., 0.]), 0.5).unwrap().terms, [0., 0.]);
        assert_eq!(m.quantile_parts(q, 0.5).unwrap().adjusted, q.pilot.center());
    }
    #[test]
    fn reflected_law_and_reordered_inputs() {
        let rows = vec![ramp(1, 0.31), ramp(4, 0.19), ramp(8, 0.40)];
        let mut rev = rows.clone();
        for row in &mut rev {
            row.reverse();
        }
        let normal = model(rows.clone());
        let reflected = model(rev);
        let swap = model(rows.into_iter().rev().collect());
        let q = case(&normal, &[0.7, -0.9, 0.13]);
        let r = case(&reflected, &[0.7, -0.9, 0.13]);
        let s = case(&swap, &[0.13, -0.9, 0.7]);
        for j in 1..1000 {
            let p = j as f64 / 1000.;
            let u = normal.quantile_parts(q, p).unwrap();
            let v = reflected.quantile_parts(r, 1. - p).unwrap();
            let w = swap.quantile_parts(s, p).unwrap();
            for k in 0..3 {
                small(u.terms[k], -v.terms[k]);
                small(u.terms[k], w.terms[2 - k]);
            }
        }
    }
    #[test]
    fn duplicate_features_do_not_identify_a_unique_driver() {
        let a = model(vec![ramp(0, 0.5), [0.; CELLS]]);
        let b = model(vec![[0.; CELLS], ramp(0, 0.5)]);
        let x = a.quantile_parts(case(&a, &[1., 1.]), 0.5).unwrap();
        let y = b.quantile_parts(case(&b, &[1., 1.]), 0.5).unwrap();
        assert_eq!(x.adjusted, y.adjusted);
        assert_ne!(x.terms, y.terms);
        assert_eq!(x.terms[0], y.terms[1]);
    }
    #[test]
    fn sum_over_every_order_of_four_inputs() {
        let m = model(vec![ramp(1, 0.19), ramp(2, -0.32), ramp(5, 0.23), ramp(8, 0.16)]);
        let x = [-0.7, 1., 0.5, -0.25];
        for value in [-10., 10., 12., 13.55, 57.] {
            let z = m.crps_parts(case(&m, &x), reading(value), 2).unwrap();
            let mut n = 0;
            let mut sums = [0.; 4];
            for a in 0..4 {
                for b in 0..4 {
                    for c in 0..4 {
                        for d in 0..4 {
                            let order = [a, b, c, d];
                            if !(0..4).all(|i| order.contains(&i)) {
                                continue;
                            }
                            let mut active = [0.; 4];
                            let mut prev = z.pilot;
                            for j in order {
                                active[j] = x[j];
                                let loss = m.forecast(case(&m, &active)).unwrap().crps(value).unwrap();
                                sums[j] += loss - prev;
                                prev = loss;
                            }
                            n += 1;
                        }
                    }
                }
            }
            assert_eq!(n, 24);
            for (i, sum) in sums.into_iter().enumerate() {
                small(sum / 24., z.terms[i]);
            }
            small(z.residual, 0.);
        }
    }
    #[test]
    fn refuses_early_forecasts_and_early_or_mismatched_outcomes() {
        let m = model(vec![ramp(0, 0.7)]);
        let q = case(&m, &[1.]);
        let mut old = q;
        old.stamp.issued = -1;
        old.stamp.received = -1;
        assert_eq!(m.quantile_parts(old, 0.5).unwrap_err(), Error::NotReady);
        assert_eq!(m.crps_parts(q, reading(11.), 1).unwrap_err(), Error::FutureLabel);
        let mut bad = reading(11.);
        bad.series = 5;
        assert_eq!(m.crps_parts(q, bad, 2).unwrap_err(), Error::InvalidOutcome);
        assert!(m.crps_parts(q, reading(f64::NAN), 2).is_err());
    }
}
