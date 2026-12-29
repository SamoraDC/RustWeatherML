//! Sensitivity of a *fixed* forecast, without fitting any new parameters.
//! All gains are relative to this forecast's logistic pilot. Arithmetic is
//! floating point, not an outward-rounded interval implementation.
use crate::{
    risk::{dot, hessian_half, knot, linear},
    Error, Flux, Forecast, CELLS,
};

/// Range of pilot CRPS minus adjusted CRPS in target units.
/// Positive means improvement. Endpoints can be limiting values.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GainRange {
    pub lower: f64,
    pub upper: f64,
}

/// Quantities computable before observing the verification. They do not
/// estimate a change probability or the distance from an unknown true law.
#[derive(Clone, Copy, Debug)]
pub struct Sensitivity {
    energy: f64,
    max_difference: f64,
    range: GainRange,
}
impl Sensitivity {
    /// Integral of squared CDF changes over the physical line. Nonnegative.
    pub fn energy(self) -> f64 {
        self.energy
    }
    /// Maximum absolute change of threshold probability.
    pub fn max_cdf_change(self) -> f64 {
        self.max_difference
    }
    /// Global Lipschitz constant of the paired gain in the observed value.
    pub fn gain_lipschitz(self) -> f64 {
        2. * self.max_difference
    }
    /// Range of the paired gain over all possible outcomes.
    pub fn possible_gain(self) -> GainRange {
        self.range
    }
    /// Hypothetical expected gain when the truth mixes the adjusted CDF
    /// with its reflection in the pilot, with reflection weight p in [0,1].
    /// No fit of p is implied. An arbitrary different shift need not behave this way.
    pub fn reflected_gain(self, p: f64) -> Result<f64, Error> {
        if !(0. ..=1.).contains(&p) {
            return Err(Error::InvalidProbability);
        }
        finite((1. - 4. * p) * self.energy)
    }
    /// Lower bound on expected gain if the true CDF is at most radius
    /// away from the adjusted CDF in L²(dy). The radius is in square root
    /// target units. It has to be supported by external information.
    pub fn local_lower_bound(self, radius: f64) -> Result<f64, Error> {
        if !radius.is_finite() || radius < 0. {
            return Err(Error::Numerical);
        }
        finite(self.energy - 2. * self.energy.sqrt() * radius)
    }
}
fn finite(x: f64) -> Result<f64, Error> {
    if x.is_finite() {
        Ok(x)
    } else {
        Err(Error::Numerical)
    }
}

impl Forecast {
    /// No outcome is used. In particular a favorable best case says
    /// nothing about the probability of realizing that improvement.
    pub fn sensitivity(&self) -> Result<Sensitivity, Error> {
        self.on_ranks(0., 1.)
    }
    /// Exact candidate extrema in real arithmetic, obtained from two ends,
    /// cell boundaries and interior CDF crossings. The physical interval is
    /// closed and finite. This diagnostic must never be used to feed labels
    /// back into a forecast. Use `sensitivity()` before verification.
    pub fn gain_range(&self, low: f64, high: f64) -> Result<GainRange, Error> {
        if low > high {
            return Err(Error::InvalidOutcome);
        }
        let p = self.pilot();
        Ok(self.on_ranks(p.rank(low)?, p.rank(high)?)?.range)
    }
    fn on_ranks(&self, low: f64, high: f64) -> Result<Sensitivity, Error> {
        let delta = |k: usize| self.boundaries()[k] - knot(k);
        let z: Flux = std::array::from_fn(|j| delta(j + 1));
        let scale = self.pilot().scale();
        let inner = dot(&hessian_half(&z), &z);
        let energy = finite(scale * inner)?;
        if energy < 0. {
            return Err(Error::Numerical);
        }
        let max_difference = z.into_iter().map(f64::abs).fold(0., f64::max);
        // Evaluate the difference directly, avoiding subtraction of two
        // nearly equal or very large absolute scores in the outer tails.
        let score = |v: f64| finite(-scale * (inner + 2. * dot(&linear(v), &z)));
        let first = score(low)?;
        let mut range = GainRange {
            lower: first,
            upper: first,
        };
        let mut visit = |v: f64| -> Result<(), Error> {
            if low < v && v <= high {
                let x = score(v)?;
                range.lower = range.lower.min(x);
                range.upper = range.upper.max(x);
            }
            Ok(())
        };
        visit(high)?;
        for j in 0..CELLS {
            let (l, r) = (knot(j), knot(j + 1));
            if l >= high {
                break;
            }
            if r <= low {
                continue;
            }
            visit(r)?;
            let (a, b) = (delta(j), delta(j + 1));
            if (a < 0. && b > 0.) || (a > 0. && b < 0.) {
                visit(l + (r - l) * (a / (a - b)))?;
            }
        }
        Ok(Sensitivity {
            energy,
            max_difference,
            range,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Pilot;
    fn p() -> Pilot {
        Pilot::new(0., std::f64::consts::PI / 3_f64.sqrt()).unwrap()
    }
    #[test]
    fn no_movement_means_no_gain() {
        let f = p().baseline();
        let d = f.sensitivity().unwrap();
        assert_eq!(d.energy(), 0.);
        assert_eq!(d.gain_lipschitz(), 0.);
        assert_eq!(d.possible_gain(), GainRange { lower: 0., upper: 0. });
        assert_eq!(d.reflected_gain(0.9), Ok(0.));
        for prob in [f64::NAN, -0.1, 1.1] {
            assert!(d.reflected_gain(prob).is_err());
        }
        assert!(d.local_lower_bound(-0.001).is_err());
        assert!(d.local_lower_bound(f64::INFINITY).is_err());
        assert!(f.gain_range(3., 2.).is_err());
        assert!(f.gain_range(0., f64::NAN).is_err());
    }
    #[test]
    fn sign_mistake_is_expensive_despite_monotone_quantiles() {
        let f = Forecast::adjusted(p(), &std::array::from_fn(|k| if k < CELLS / 2 { 0.6 } else { -0.6 })).unwrap();
        let s = f.sensitivity().unwrap();
        let energy = 0.36 * (2. * 2_f64.ln() - 1.);
        assert!((s.energy() - energy).abs() < 1e-12);
        assert!((s.gain_lipschitz() - 0.6).abs() < 1e-14);
        assert_eq!(s.reflected_gain(0.25), Ok(0.));
        assert!((s.reflected_gain(0.).unwrap() - energy).abs() < 1e-12);
        assert!((s.reflected_gain(1.).unwrap() + 3. * energy).abs() < 1e-12);
        assert!((s.local_lower_bound(0.5 * energy.sqrt()).unwrap()).abs() < 1e-12);
        let g = s.possible_gain();
        for (y, v) in [(-55., g.upper), (55., g.lower)] {
            assert!((p().score(y).unwrap() - f.crps(y).unwrap() - v).abs() < 1e-12);
            assert_eq!(f.gain_range(y, y).unwrap().lower, v);
        }
    }
    #[test]
    fn an_interior_extremum_beats_both_endpoints() {
        let f = Forecast::adjusted(p(), &std::array::from_fn(|k| [0.4, -0.8, 0.4, 0.][k % 4])).unwrap();
        let temp = |u: f64| (u / (1. - u)).ln();
        let g = f.gain_range(temp(0.05), temp(0.10)).unwrap();
        let delta = |u: f64| p().score(temp(u)).unwrap() - f.crps(temp(u)).unwrap();
        assert!(g.lower < delta(0.05) - 1e-5 && g.lower < delta(0.1) - 1e-5);
        assert!((g.lower - delta(0.075)).abs() < 1e-12);
        let s = f.sensitivity().unwrap();
        for j in 1..1000 {
            let u = j as f64 / 1000.;
            let y = temp(u);
            let d = delta(u);
            assert!(s.possible_gain().lower - 1e-12 <= d && d <= s.possible_gain().upper + 1e-12);
            let local = f.gain_range(y - 0.25, y + 0.25).unwrap();
            assert!(local.lower - 1e-12 <= d && d <= local.upper + 1e-12);
            assert!(local.upper - local.lower <= s.gain_lipschitz() * 0.5 + 1e-12);
        }
    }
}
