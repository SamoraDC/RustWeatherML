use crate::{
    risk::{self, dot, knot},
    Error, Flux, Profile, BUDGET, CELLS,
};

#[derive(Clone, Copy, Debug)]
pub struct Pilot {
    center: f64,
    sd: f64,
    scale: f64,
}
impl Pilot {
    /// A location and standard deviation in the target units. The associated
    /// logistic scale is sd · √3 / π. No truncation at the outer quantiles.
    pub fn new(center: f64, sd: f64) -> Result<Self, Error> {
        let scale = sd * (3_f64.sqrt() / std::f64::consts::PI);
        if !center.is_finite()
            || !scale.is_normal()
            || scale <= 0.
            || !(center.abs() + 760. * scale).is_finite()
            || center + scale == center
            || center - scale == center
        {
            return Err(Error::Pilot);
        }
        Ok(Self { center, sd, scale })
    }
    pub fn center(self) -> f64 {
        self.center
    }
    pub fn sd(self) -> f64 {
        self.sd
    }
    pub fn scale(self) -> f64 {
        self.scale
    }
    /// Maximum median displacement in target units, in exact arithmetic, over
    /// the entire model family. This is a limit on the correction, not on the
    /// observation. Allow numerical rounding in floating-point comparisons.
    pub fn median_radius(self) -> f64 {
        self.scale * (1.0 + 2.0 * BUDGET).ln()
    }
    /// Optimistic lower bound after verification, even with foreknowledge
    /// of the target. It is diagnostic only and must not enter the features.
    pub fn minimum_absolute_error(self, observed: f64) -> Result<f64, Error> {
        if !observed.is_finite() {
            return Err(Error::InvalidOutcome);
        }
        let d = (observed - self.center).abs();
        if !d.is_finite() {
            return Err(Error::Numerical);
        }
        Ok((d - self.median_radius()).max(0.0))
    }
    pub fn baseline(self) -> Forecast {
        Forecast {
            pilot: self,
            boundaries: std::array::from_fn(knot),
        }
    }
    pub(crate) fn rank(self, y: f64) -> Result<f64, Error> {
        if !y.is_finite() {
            return Err(Error::InvalidOutcome);
        }
        let z = (y - self.center) / self.scale;
        Ok(if z >= 0. {
            1. / (1. + (-z).exp())
        } else {
            let e = z.exp();
            e / (1. + e)
        })
    }
    // Signed distance to the rank edge in units of the logistic scale.
    // Splitting logit(k/20) prevents a rounded threshold from deciding the
    // density on an interval just one ULP wide. The residual of center-y is
    // recovered with TwoSum. Only interior edges are requested.
    fn edge_distance(self, edge: usize, y: f64) -> f64 {
        const _: () = assert!(CELLS == 20);
        // hi = nearest binary64 to ln(k/(20-k)), lo = nearest residual.
        // Reproduction and an independent decimal check in rare_check.py.
        const LOGIT: [(f64, f64); 10] = [
            (-2.9444389791664403, -1.9776172119535626e-16),
            (-2.1972245773362196, 1.814259447000306e-16),
            (-1.7346010553881064, -5.70600599615204e-18),
            (-1.3862943611198906, -4.638093627692599e-17),
            (-1.0986122886681098, 9.07129723500153e-17),
            (-0.8472978603872036, -5.292653196654872e-17),
            (-0.6190392084062234, -3.52283428737457e-17),
            (-0.4054651081081644, 2.8811380259626426e-18),
            (-0.20067069546215116, -5.563723264566896e-19),
            (0.0, 0.0),
        ];
        let (hi, lo) = if edge <= 10 {
            LOGIT[edge - 1]
        } else {
            let (h, l) = LOGIT[CELLS - edge - 1];
            (-h, -l)
        };
        let d = self.center - y;
        if !d.is_finite() {
            return d;
        }
        let b = d - self.center;
        let e = (self.center - (d - b)) + (-y - b);
        (self.scale.mul_add(hi, d) + self.scale.mul_add(lo, e)) / self.scale
    }
    pub(crate) fn score(self, y: f64) -> Result<f64, Error> {
        if !y.is_finite() {
            return Err(Error::InvalidOutcome);
        }
        let r = (y - self.center).abs();
        let s = r + self.scale * (2. * (-r / self.scale).exp().ln_1p() - 1.);
        if s.is_finite() && s >= 0. {
            Ok(s)
        } else {
            Err(Error::Numerical)
        }
    }
}

#[derive(Clone, Debug)]
pub struct Forecast {
    pilot: Pilot,
    boundaries: [f64; CELLS + 1],
}
impl Forecast {
    pub(crate) fn adjusted(pilot: Pilot, delta: &Profile) -> Result<Self, Error> {
        let edges = risk::flux(delta);
        let mut f = pilot.baseline();
        for (p, x) in f.boundaries[1..CELLS].iter_mut().zip(edges) {
            *p += x;
        }
        if f.density_ratios()
            .iter()
            .any(|d| !(1. - BUDGET - 1e-10..=1. + BUDGET + 1e-10).contains(d))
        {
            return Err(Error::BadModel);
        }
        Ok(f)
    }
    pub(crate) fn from_knots(pilot: Pilot, boundaries: [f64; CELLS + 1]) -> Result<Self, Error> {
        let f = Self { pilot, boundaries };
        if boundaries[0] != 0.
            || boundaries[CELLS] != 1.
            || f.density_ratios()
                .into_iter()
                .any(|d| !(1. - BUDGET - 1e-10..=1. + BUDGET + 1e-10).contains(&d))
        {
            return Err(Error::Numerical);
        }
        Ok(f)
    }
    pub fn pilot(&self) -> Pilot {
        self.pilot
    }
    /// Cumulative masses evaluated at pilot ranks j/20.
    pub fn boundaries(&self) -> &[f64; CELLS + 1] {
        &self.boundaries
    }
    /// Constant multipliers of the baseline density on each rank cell.
    pub fn density_ratios(&self) -> Profile {
        std::array::from_fn(|i| (self.boundaries[i + 1] - self.boundaries[i]) * CELLS as f64)
    }
    fn map(&self, u: f64) -> f64 {
        let j = ((u * CELLS as f64) as usize).min(CELLS - 1);
        let lo = self.boundaries[j];
        let hi = self.boundaries[j + 1];
        (lo + (hi - lo) * ((u - knot(j)) * CELLS as f64)).clamp(lo, hi)
    }
    // When z <= -100, 1+exp(z) rounds to one. Delay underflow until
    // the final multiplication, after applying the density adjustment.
    fn remote_mass(z: f64, multiplier: f64) -> f64 {
        let root = (0.5 * z).exp();
        root * (root * multiplier)
    }
    pub fn cdf(&self, y: f64) -> Result<f64, Error> {
        let u = self.pilot.rank(y)?;
        if u < f64::MIN_POSITIVE * 64.0 {
            let z = (y - self.pilot.center) / self.pilot.scale;
            return Ok(Self::remote_mass(z, self.boundaries[1] * CELLS as f64));
        }
        Ok(self.map(u))
    }
    fn reflected(&self) -> Self {
        Self {
            pilot: Pilot {
                center: -self.pilot.center,
                ..self.pilot
            },
            boundaries: std::array::from_fn(|i| 1.0 - self.boundaries[CELLS - i]),
        }
    }
    /// Probability of exceeding a finite threshold. The reflected lower tail
    /// remains usable when the original CDF has already rounded to one.
    pub fn survival(&self, threshold: f64) -> Result<f64, Error> {
        self.reflected().cdf(-threshold)
    }
    /// Threshold exceeded with probability p, for 0 < p < 1. Does not form
    /// 1 - p, which can round to one for a rare upper-tail event.
    pub fn inverse_survival(&self, p: f64) -> Result<f64, Error> {
        self.reflected().quantile(p).map(|x| -x)
    }
    /// Probability in a finite interval. Within a cell, integrate the
    /// logistic probability increment before multiplying by its density ratio.
    /// This handles narrow ranges and rare events without CDF cancellation.
    pub fn probability(&self, low: f64, high: f64) -> Result<f64, Error> {
        if !low.is_finite() || !high.is_finite() || low > high {
            return Err(Error::InvalidOutcome);
        }
        if low == high {
            return Ok(0.0);
        }
        let u = self.pilot.rank(low)?;
        let v = self.pilot.rank(high)?;
        let i = ((u * CELLS as f64) as usize).min(CELLS - 1);
        let j = ((v * CELLS as f64) as usize).min(CELLS - 1);
        if j > i + 1 {
            // One full cell separates the endpoints: at least 0.005 mass.
            return Ok(self.map(v) - self.map(u));
        }
        let s = self.pilot.scale;
        let z = (low - self.pilot.center) / s;
        let span = (high - low) / s;
        let ratio = |k: usize| (self.boundaries[k + 1] - self.boundaries[k]) * CELLS as f64;
        let zh = (high - self.pilot.center) / s;
        // In the far tails both endpoints belong to the outermost cell.
        if z >= 100.0 {
            return Ok(Self::remote_mass(-z, ratio(CELLS - 1) * -(-span).exp_m1()));
        }
        if zh <= -100.0 {
            return Ok(Self::remote_mass(zh, ratio(0) * -(-span).exp_m1()));
        }
        let back = 1. / (1. + z.exp());
        // For microscopic intervals around a knot, keep the two contributions
        // normal until they have been added. Here expm1(x) rounds to x.
        let lift = if span < 1e-200 { 2.0_f64.powi(64) } else { 1. };
        let step = if lift > 1. {
            ((high - low) * lift) / s
        } else {
            -(-span).exp_m1()
        };
        let mass = (v * back) * step;
        // A rounded rank can land in its neighbour. Detect near-ties even if
        // both rounded endpoints appear to be on the same side of a knot.
        let edge = if i != j {
            j
        } else if i > 0 && u - knot(i) <= 8. * f64::EPSILON {
            i
        } else if i + 1 < CELLS && knot(i + 1) - v <= 8. * f64::EPSILON {
            i + 1
        } else {
            return Ok((mass * ratio(i)) / lift);
        };
        let to_edge = self.pilot.edge_distance(edge, low);
        let left = if to_edge <= 0. {
            0.0
        } else if to_edge >= span {
            mass
        } else {
            ((knot(edge) * back) * (-(-to_edge).exp_m1() * lift)).min(mass)
        };
        Ok((left * ratio(edge - 1) + (mass - left) * ratio(edge)) / lift)
    }
    fn inverse(&self, p: f64) -> f64 {
        let i = self.boundaries.partition_point(|&x| x < p) - 1;
        let lo = self.boundaries[i];
        let hi = self.boundaries[i + 1];
        // Keep extreme logit tails representable, even when 1-u would round to zero.
        let logit = if i == 0 {
            let l = p.ln() - hi.ln() - (CELLS as f64).ln();
            l - (-l.exp()).ln_1p()
        } else if i == CELLS - 1 {
            let l = (-p).ln_1p() - (-lo).ln_1p() - (CELLS as f64).ln();
            (-l.exp()).ln_1p() - l
        } else {
            let u = (i as f64 + (p - lo) / (hi - lo)) * risk::STEP;
            u.ln() - (-u).ln_1p()
        };
        self.pilot.center + self.pilot.scale * logit
    }
    pub fn quantile(&self, p: f64) -> Result<f64, Error> {
        if !(p > 0. && p < 1.) {
            return Err(Error::InvalidProbability);
        }
        Ok(self.inverse(p))
    }
    pub fn median(&self) -> f64 {
        self.inverse(0.5)
    }
    /// Exact first moment using the primitive of logit(u).
    pub fn mean(&self) -> f64 {
        let primitive = |u: f64| {
            if u <= 0. || u >= 1. {
                0.
            } else {
                u * u.ln() + (1. - u) * (-u).ln_1p()
            }
        };
        let drift = self
            .density_ratios()
            .iter()
            .enumerate()
            .map(|(j, d)| (d - 1.) * (primitive(knot(j + 1)) - primitive(knot(j))))
            .sum::<f64>();
        self.pilot.center + self.pilot.scale * drift
    }
    pub fn crps(&self, actual: f64) -> Result<f64, Error> {
        let v = self.pilot.rank(actual)?;
        let z: Flux = std::array::from_fn(|j| self.boundaries[j + 1] - knot(j + 1));
        let delta = 2. * dot(&risk::linear(v), &z) + dot(&risk::hessian_half(&z), &z);
        let score = self.pilot.score(actual)? + self.pilot.scale * delta;
        if score.is_finite() && score >= 0. {
            Ok(score)
        } else {
            Err(Error::Numerical)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn sharp_bound_for_median_shift_and_residual() {
        let home = Pilot::new(15., 1.).unwrap();
        for sign in [-1., 1.] {
            let f = Forecast::adjusted(
                home,
                &std::array::from_fn(|j| sign * if j < CELLS / 2 { -BUDGET } else { BUDGET }),
            )
            .unwrap();
            let y = home.center() + sign * 3.;
            assert!(((f.median() - home.center()) * sign - home.median_radius()).abs() < 1e-13);
            assert!(((y - f.median()).abs() - home.minimum_absolute_error(y).unwrap()).abs() < 1e-13);
            assert_eq!(home.minimum_absolute_error(home.center()).unwrap(), 0.);
            assert!(home.minimum_absolute_error(f64::NAN).is_err());
        }
    }
    #[test]
    fn reciprocal_at_knots_and_neighbors() {
        let f = Forecast::adjusted(
            Pilot::new(1., 3.).unwrap(),
            &std::array::from_fn(|i| if i % 2 == 0 { BUDGET } else { -BUDGET }),
        )
        .unwrap();
        for &j in f.boundaries() {
            for p in [j - 1e-11, j, j + 1e-11] {
                if let Ok(y) = f.quantile(p) {
                    assert!((f.cdf(y).unwrap() - p).abs() < 1e-13)
                }
            }
        }
        for p in [f64::from_bits(1), 1. - f64::EPSILON] {
            assert!(f.quantile(p).unwrap().is_finite());
        }
    }
    #[test]
    fn positive_probability_even_when_the_cdf_is_one() {
        let f = Pilot::new(0., std::f64::consts::PI / 3_f64.sqrt()).unwrap().baseline();
        assert_eq!(f.cdf(40.).unwrap(), 1.);
        assert_eq!(f.cdf(41.).unwrap(), 1.);
        let p = f.probability(40., 41.).unwrap();
        let expected = (-40_f64).exp() - (-41_f64).exp();
        assert!((p / expected - 1.).abs() < 1e-13);
        assert!((f.survival(40.).unwrap() / (-40_f64).exp() - 1.).abs() < 1e-13);
        for p in [1e-300, 1e-80, 1e-25, 1e-14, 0.01, 0.5, 0.9, 1. - f64::EPSILON] {
            let q = f.inverse_survival(p).unwrap();
            assert!((f.survival(q).unwrap() / p - 1.).abs() < 3e-13);
        }
        let unit = f64::from_bits(1);
        assert_eq!(f.probability(745., 747.), Ok(0.));
        assert_eq!(f.probability(744., 745.), Ok(unit));
        assert!(f.inverse_survival(unit).unwrap().is_finite());
    }

    #[test]
    fn a_narrow_interval_can_cross_a_cell_boundary() {
        let pilot = Pilot::new(0., std::f64::consts::PI / 3_f64.sqrt()).unwrap();
        let f = Forecast::adjusted(
            pilot,
            &std::array::from_fn(|k| if k % 2 == 0 { BUDGET } else { -BUDGET }),
        )
        .unwrap();
        for i in 1..CELLS {
            let u = knot(i);
            let z = (u / (1. - u)).ln() * pilot.scale();
            let (l, h) = (z.next_down(), z.next_up());
            let m = f.probability(l, h).unwrap();
            assert!((0.0..=1.).contains(&m));
            if i != CELLS / 2 {
                let base = (h - l) * u * (1. - u) / pilot.scale();
                assert!((0.0999999999..=1.9000000001).contains(&(m / base)));
                assert!(((f.probability(l, z).unwrap() + f.probability(z, h).unwrap()) / m - 1.).abs() < 2e-13);
            }
        }
        let tiny = 1e-250;
        assert!((f.probability(-tiny, 2. * tiny).unwrap() / tiny - (0.1 + 2. * 1.9) / 4.).abs() < 1e-13);
        assert!((f.probability(-1e-14, 0.).unwrap() / 1e-14 - 0.1 / 4.).abs() < 1e-13);
    }

    #[test]
    fn finite_intervals_and_exceedances_agree() {
        for (center, sd) in [(18., 1.2), (-64., 0.25), (1e-140, 1e-141), (1e280, 1e279)] {
            let p = Pilot::new(center, sd).unwrap();
            let f = Forecast::adjusted(p, &std::array::from_fn(|k| if k < 10 { BUDGET } else { -BUDGET })).unwrap();
            let points = (-100..=100).map(|i| center + sd * i as f64 / 8.).collect::<Vec<_>>();
            let mut prev = 1.;
            for (i, &a) in points.iter().enumerate() {
                let c = f.cdf(a).unwrap();
                let s = f.survival(a).unwrap();
                assert!(s <= prev && (s + c - 1.).abs() < 5e-15);
                prev = s;
                assert!((s - f.probability(a, f64::MAX).unwrap()).abs() < 5e-15);
                for &b in &points[i..] {
                    let m = f.probability(a, b).unwrap();
                    assert!((0.0..=1.).contains(&m));
                    assert!((m + c - f.cdf(b).unwrap()).abs() < 5e-15);
                    assert!((m - f.reflected().probability(-b, -a).unwrap()).abs() < 5e-15);
                }
            }
            assert_eq!(f.probability(-f64::MAX, f64::MAX), Ok(1.));
        }
    }

    #[test]
    fn reject_undefined_tail_requests() {
        let f = Pilot::new(0., 1.).unwrap().baseline();
        for x in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert_eq!(f.survival(x), Err(Error::InvalidOutcome));
            assert_eq!(f.probability(x, 1.), Err(Error::InvalidOutcome));
            assert_eq!(f.probability(-1., x), Err(Error::InvalidOutcome));
            assert_eq!(f.inverse_survival(x), Err(Error::InvalidProbability));
        }
        for p in [-0.1, 0., 1., 1.1] {
            assert_eq!(f.inverse_survival(p), Err(Error::InvalidProbability));
        }
        assert_eq!(f.probability(4., -1.), Err(Error::InvalidOutcome));
        assert_eq!(f.probability(0., -0.), Ok(0.));
    }

    #[test]
    fn center_and_tails() {
        let p = Pilot::new(21., 2.).unwrap();
        let f = p.baseline();
        assert_eq!(f.median(), p.center());
        assert!((f.crps(21.).unwrap() / p.scale() - (2. * 2_f64.ln() - 1.)).abs() < 1e-14);
        assert!((f.crps(-1e6).unwrap() - 1e6 - 21. + p.scale()).abs() < 1e-9);
        assert_eq!(f.cdf(1e6), Ok(1.));
        assert_eq!(f.cdf(-1e6), Ok(0.));
        assert_eq!(f.quantile(1.), Err(Error::InvalidProbability));
        assert_eq!(f.quantile(0.), Err(Error::InvalidProbability));
    }
}
