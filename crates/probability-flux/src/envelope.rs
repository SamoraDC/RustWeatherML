//! Exact in real arithmetic. This computes sensitivity of the prediction to
//! a Cartesian product of possible input ranges. It is not a confidence band.
//! See Formal.FluxEnvelope. The returned extrema are numerical evaluations
//! at the optimizing witnesses, not outward-rounded floating point enclosures.

use crate::{risk, Error, Input, Model, Pilot, Stamp, CELLS};

/// An extremal *hypothetical* input. Re-evaluate using the originating model.
/// Distinct questions may require distinct (incompatible) witnesses.
#[derive(Clone, Debug)]
pub struct Witness {
    pub value: f64,
    pub pilot: Pilot,
    pub features: Vec<f64>,
}

/// Smallest and largest possible values in one region.
#[derive(Clone, Debug)]
pub struct Extrema {
    pub low: Witness,
    pub high: Witness,
}
impl Extrema {
    fn new(a: Witness, b: Witness) -> Result<Self, Error> {
        if !a.value.is_finite() || !b.value.is_finite() {
            return Err(Error::Numerical);
        }
        if a.value > b.value {
            // A nearly point-valued box can be reversed at rounding scale.
            let tol = 1e-12 * (1. + a.value.abs().max(b.value.abs()));
            if a.value - b.value > tol {
                return Err(Error::Numerical);
            }
            return Ok(Self { low: b, high: a });
        }
        Ok(Self { low: a, high: b })
    }
    pub fn width(&self) -> f64 {
        self.high.value - self.low.value
    }
}

type Curve = [f64; CELLS + 1];
struct Dimension {
    low: f64,
    high: f64,
    curve: Curve,
}
impl Dimension {
    fn vertex(&self, coefficient: f64, upper: bool) -> f64 {
        if (coefficient >= 0.) == upper {
            self.high
        } else {
            self.low
        }
    }
    fn coefficient(&self, cell: usize, t: f64) -> f64 {
        self.curve[cell] * (1. - t) + self.curve[cell + 1] * t
    }
}

/// Independent ranges for all features, pilot location and standard deviation.
/// The enclosing box can include impossible combinations for correlated inputs.
/// No labels are used. The prediction model is fixed.
pub struct Region<'m> {
    model: &'m Model,
    stamp: Stamp,
    dimensions: Vec<Dimension>,
    pilots: [Pilot; 4],
}

impl Model {
    /// Use the two inputs as opposite vertices (in any orientation).
    /// Both must be available by the same issue, with the same case, schema
    /// and clock. All four center/spread combinations must be representable.
    pub fn region(&self, a: Input<'_>, b: Input<'_>) -> Result<Region<'_>, Error> {
        self.forecast(a)?;
        self.forecast(b)?;
        let stamp = Stamp {
            received: a.stamp.received.max(b.stamp.received),
            ..a.stamp
        };
        if (stamp.series, stamp.issued, stamp.valid) != (b.stamp.series, b.stamp.issued, b.stamp.valid) {
            return Err(Error::DifferentCase);
        }
        let l = a.pilot.center().min(b.pilot.center());
        let h = a.pilot.center().max(b.pilot.center());
        let s = a.pilot.sd().min(b.pilot.sd());
        let t = a.pilot.sd().max(b.pilot.sd());
        let pilots = [
            Pilot::new(l, s)?,
            Pilot::new(l, t)?,
            Pilot::new(h, s)?,
            Pilot::new(h, t)?,
        ];
        let dimensions = self
            .profiles()
            .iter()
            .zip(a.x.iter().zip(b.x))
            .map(|(profile, (&x, &y))| {
                let mut curve = [0.; CELLS + 1];
                curve[1..CELLS].copy_from_slice(&risk::flux(profile));
                Dimension {
                    low: x.min(y),
                    high: x.max(y),
                    curve,
                }
            })
            .collect();
        Ok(Region {
            model: self,
            stamp,
            dimensions,
            pilots,
        })
    }
}

impl Region<'_> {
    /// Latest timestamp among both scenarios. The witness is hypothetical.
    pub fn stamp(&self) -> Stamp {
        self.stamp
    }

    fn vertex(&self, cell: usize, t: f64, upper: bool) -> Vec<f64> {
        self.dimensions
            .iter()
            .map(|d| d.vertex(d.coefficient(cell, t), upper))
            .collect()
    }

    /// Extreme CDF at a rank (cell + t) / CELLS.
    fn support(&self, cell: usize, t: f64, upper: bool) -> f64 {
        let mut value = (cell as f64 + t) * risk::STEP;
        for d in &self.dimensions {
            let c = d.coefficient(cell, t);
            value += d.vertex(c, upper) * c;
        }
        value
    }

    fn probability_at(&self, y: f64, upper: bool) -> Result<Witness, Error> {
        // For fixed y, the standardized threshold is monotone in m, and
        // monotone in sd for each given m. A corner attains the optimum.
        let mut pilot = self.pilots[0];
        let mut rank = pilot.rank(y)?;
        for next in &self.pilots[1..] {
            let u = next.rank(y)?;
            if (upper && u > rank) || (!upper && u < rank) {
                rank = u;
                pilot = *next;
            }
        }
        let z = rank * CELLS as f64;
        let cell = (z as usize).min(CELLS - 1);
        let features = self.vertex(cell, z - cell as f64, upper);
        let case = Input::new(self.model.schema(), self.stamp, pilot, &features)?;
        let value = self.model.forecast(case)?.cdf(y)?;
        Ok(Witness { value, pilot, features })
    }

    /// Extrema of P(Y ≤ y). A difference of independently optimized CDFs
    /// need not be attainable as the probability of a bounded interval.
    pub fn cdf(&self, y: f64) -> Result<Extrema, Error> {
        Extrema::new(self.probability_at(y, false)?, self.probability_at(y, true)?)
    }

    fn quantile_at(&self, p: f64, upper: bool) -> Result<Witness, Error> {
        // Minimize the quantile by maximizing the CDF and vice versa.
        let top = !upper;
        let mut left = 0;
        let mut right = CELLS;
        while left + 1 < right {
            let mid = (left + right) / 2;
            if self.support(mid, 0., top) < p {
                left = mid;
            } else {
                right = mid;
            }
        }
        let cell = left;
        // Within a cell each coefficient is affine. Only sign changes can
        // switch the optimal vertex. Identify that segment, then invoke the
        // ordinary model's analytic inverse (including its log-tail branches).
        let mut cuts = Vec::with_capacity(self.dimensions.len());
        for d in &self.dimensions {
            let (a, b) = (d.curve[cell], d.curve[cell + 1]);
            if (a < 0. && b > 0.) || (b < 0. && a > 0.) {
                cuts.push(a / (a - b));
            }
        }
        cuts.sort_unstable_by(f64::total_cmp);
        let k = cuts.partition_point(|&t| self.support(cell, t, top) < p);
        let l = if k == 0 { 0. } else { cuts[k - 1] };
        let r = cuts.get(k).copied().unwrap_or(1.);
        let features = self.vertex(cell, (l + r) * 0.5, top);
        // The rank does not depend on the pilot. The upper quantile always
        // uses the largest center. Compare both standard deviations.
        let i = if upper { 2 } else { 0 };
        let eval = |pilot: Pilot| {
            let case = Input::new(self.model.schema(), self.stamp, pilot, &features)?;
            self.model.forecast(case)?.quantile(p)
        };
        let (a, b) = (self.pilots[i], self.pilots[i + 1]);
        let x = eval(a)?;
        let y = if a.sd() == b.sd() { x } else { eval(b)? };
        let (value, pilot) = if (upper && y > x) || (!upper && y < x) {
            (y, b)
        } else {
            (x, a)
        };
        Ok(Witness { value, pilot, features })
    }

    /// Extrema of the p-quantile in the target's units, with 0 < p < 1.
    pub fn quantile(&self, p: f64) -> Result<Extrema, Error> {
        if !(p > 0. && p < 1.) {
            return Err(Error::InvalidProbability);
        }
        Extrema::new(self.quantile_at(p, false)?, self.quantile_at(p, true)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Clock, Forecast, Profile, Schema};

    fn make(profiles: Vec<Profile>) -> Model {
        let names: Vec<_> = (0..profiles.len()).map(|k| format!("x{k}")).collect();
        let model = Model {
            schema: Schema::new(&names).unwrap(),
            before: 50,
            clock: Clock::Receipts,
            rows: 50,
            profiles,
        };
        model.validate().unwrap();
        Model::from_bytes(&model.to_bytes()).unwrap()
    }
    fn time() -> Stamp {
        Stamp {
            series: 8,
            issued: 60,
            valid: 84,
            received: 59,
            clock: Clock::Receipts,
        }
    }
    fn input<'a>(m: &'a Model, x: &'a [f64], center: f64, sd: f64) -> Input<'a> {
        Input::new(m.schema(), time(), Pilot::new(center, sd).unwrap(), x).unwrap()
    }
    fn two() -> Model {
        let a = std::array::from_fn(|j| if j < CELLS / 2 { 0.3 } else { -0.3 });
        make(vec![a, a.map(|v| -v)])
    }
    #[test]
    fn checking_both_scenarios_alone_can_miss_a_large_error() {
        let m = two();
        let a = input(&m, &[-1., -1.], 0., 1.);
        let b = input(&m, &[1., 1.], 0., 1.);
        for v in [a, b] {
            assert_eq!(m.forecast(v).unwrap().cdf(0.).unwrap(), 0.5);
        }
        let region = m.region(a, b).unwrap();
        let cdf = region.cdf(0.).unwrap();
        assert!((cdf.low.value - 0.2).abs() < 1e-14);
        assert!((cdf.high.value - 0.8).abs() < 1e-14);
        assert_eq!(cdf.low.features, [-1., 1.]);
        assert_eq!(cdf.high.features, [1., -1.]);
        let quantile = region.quantile(0.5).unwrap();
        assert!(quantile.low.value < -0.4 && quantile.high.value > 0.4);
        assert_eq!(quantile.low.features, cdf.high.features);
    }
    #[test]
    fn same_case_and_both_clocks_are_enforced() {
        let m = two();
        let a = input(&m, &[1., 0.], 7., 1.);
        let b = input(&m, &[0., 0.], 7., 1.);
        let change = |stamp| Input::new(m.schema(), stamp, b.pilot(), b.features()).unwrap();
        for s in [
            Stamp { series: 1, ..time() },
            Stamp { valid: 85, ..time() },
            Stamp { issued: 61, ..time() },
        ] {
            assert!(matches!(m.region(a, change(s)), Err(Error::DifferentCase)));
        }
        let old = change(Stamp {
            issued: 40,
            received: 39,
            ..time()
        });
        assert!(matches!(m.region(a, old), Err(Error::NotReady)));
        let wrong = Schema::new(&["x1", "x0"]).unwrap();
        let other = Input::new(&wrong, time(), a.pilot(), a.features()).unwrap();
        assert!(matches!(m.region(other, a), Err(Error::Schema)));
        #[cfg(feature = "research")]
        assert!(matches!(
            m.region(
                a,
                change(Stamp {
                    clock: Clock::Nominal,
                    ..time()
                })
            ),
            Err(Error::ClockMismatch)
        ));
        let r = m.region(a, change(Stamp { received: 60, ..time() })).unwrap();
        assert_eq!(r.stamp().received, 60);
        for p in [0., 1., f64::NAN, f64::INFINITY, -0.2, 1.1] {
            assert!(matches!(r.quantile(p), Err(Error::InvalidProbability)));
        }
        assert!(r.cdf(f64::NAN).is_err());
        let same = m.region(a, a).unwrap();
        assert_eq!(same.quantile(0.1).unwrap().width(), 0.);
        assert_eq!(same.cdf(1.).unwrap().width(), 0.);
    }

    fn verify(
        r: &Region<'_>,
        all: &[Forecast],
        inside: &[Forecast],
        obtained: Extrema,
        eval: impl Fn(&Forecast) -> f64,
        tol: f64,
    ) {
        let (low, high) = (obtained.low.value, obtained.high.value);
        assert!(low <= high);
        let l = all.iter().map(&eval).fold(f64::INFINITY, f64::min);
        let h = all.iter().map(&eval).fold(f64::NEG_INFINITY, f64::max);
        assert!(
            (l - low).abs() <= tol && (h - high).abs() <= tol,
            "{l} vs {low}, {h} vs {high}"
        );
        for item in inside {
            let v = eval(item);
            assert!(v >= low - tol && v <= high + tol);
        }
        for w in [obtained.low, obtained.high] {
            let input = Input::new(r.model.schema(), r.stamp(), w.pilot, &w.features).unwrap();
            assert_eq!(eval(&r.model.forecast(input).unwrap()), w.value);
            assert!(r
                .pilots
                .iter()
                .any(|p| p.center() == w.pilot.center() && p.sd() == w.pilot.sd()));
            for (d, x) in r.dimensions.iter().zip(&w.features) {
                assert!(*x == d.low || *x == d.high);
            }
        }
    }

    #[test]
    fn every_vertex_sign_switch_knot_tie_tail_and_nondegenerate_pilot() {
        // The integrated coefficients switch sign *inside* several cells.
        let model = make(
            (0..5)
                .map(|k| std::array::from_fn(|j| [1., -2., 2., -1.][(j + k) % 4] * (k + 1) as f64 / 34.))
                .collect(),
        );
        let a = input(&model, &[-1., 0.2, 0.5, 0.2, 0.], -0.2, 1.7);
        let b = input(&model, &[0.9, -1., -0.4, 0.8, 0.7], 1.1, 0.4);
        let r = model.region(a, b).unwrap();
        let sample = |s: [f64; 7]| {
            let lerp = |i: usize, l: f64, h: f64| l * (1. - s[i]) + h * s[i];
            let x: [f64; 5] = std::array::from_fn(|i| lerp(i, a.features()[i], b.features()[i]));
            model
                .forecast(input(&model, &x, lerp(5, -0.2, 1.1), lerp(6, 1.7, 0.4)))
                .unwrap()
        };
        let corners: Vec<_> = (0..128)
            .map(|bits| sample(std::array::from_fn(|i| ((bits >> i) & 1) as f64)))
            .collect();
        let random: Vec<_> = (0..61)
            .map(|j| sample(std::array::from_fn(|i| ((j + 1) * (7 + i * 3) % 71) as f64 / 71.)))
            .collect();
        for p in (1..500)
            .map(|i| i as f64 / 500.)
            .chain([f64::from_bits(1), 1e-100, 1e-10, 1. - 1e-12, 1. - f64::EPSILON / 2.])
            .chain(
                corners
                    .iter()
                    .take(4)
                    .flat_map(|f| f.boundaries()[1..CELLS].iter().copied()),
            )
        {
            let extremes = r.quantile(p).unwrap();
            verify(&r, &corners, &random, extremes, |f| f.quantile(p).unwrap(), 1e-8);
        }
        for i in -200..=200 {
            let y = i as f64 / 17.;
            verify(&r, &corners, &random, r.cdf(y).unwrap(), |f| f.cdf(y).unwrap(), 1e-9);
        }
        for i in 1..CELLS {
            let y = a.pilot().baseline().quantile(risk::knot(i)).unwrap();
            verify(&r, &corners, &random, r.cdf(y).unwrap(), |f| f.cdf(y).unwrap(), 1e-9);
        }
    }
}
