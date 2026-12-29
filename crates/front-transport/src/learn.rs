//! Conditional-gradient optimization over a positive simplex and an L1 ball.
//! The unconstrained reference has no spatial response. The output is a location
//! plus a positive scale, and the loss never treats rounded temperatures as exact latent values.
use crate::{Clock, Error, Evidence, Hour, Reading, Variant, X, Z};
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::OnceLock,
};

pub const MAX_SHIFT: f64 = 2.5;
pub const MAX_SCALE_CHANGE: f64 = 0.35;
const L2: f64 = 0.001;
const ITER: usize = 128;
const INV_SQRT_PI: f64 = std::f64::consts::FRAC_2_SQRT_PI * 0.5;
const INV_SQRT_2PI: f64 = 0.3989422804014327;

/// A baseline must be known by the query time and match the target and station.
#[derive(Debug, Clone, Copy)]
pub struct Anchor {
    pub station: u32,
    pub valid: Hour,
    pub made: Hour,
    pub received: Hour,
    pub celsius: f64,
    pub scale: f64,
}

#[derive(Debug, Clone, Copy)]
pub struct Case {
    field: Evidence,
    base: f64,
    scale: f64,
}
#[derive(Debug, Clone, Copy)]
pub struct Sample {
    case: Case,
    y: f64,
    received: Hour,
}
#[derive(Debug, Clone, Copy)]
pub struct Forecast {
    pub station: u32,
    pub issue: Hour,
    pub valid: Hour,
    pub celsius: f64,
    pub scale: f64,
    pub active_paths: usize,
}
impl Evidence {
    fn case(self, base: f64, scale: f64) -> Result<Case, Error> {
        if base.abs() > 100. || !base.is_finite() || !(0.01..=50.).contains(&scale) {
            return Err(Error::Value);
        }
        Ok(Case {
            field: self,
            base,
            scale,
        })
    }
    pub fn recorded(self, base: Anchor) -> Result<Case, Error> {
        if self.clock != Clock::Recorded
            || self.station != base.station
            || self.valid != base.valid
            || base.made > base.received
            || base.received > self.issue
        {
            return Err(Error::Clock);
        }
        self.case(base.celsius, base.scale)
    }
    #[cfg(feature = "research")]
    pub fn nominal(self, celsius: f64, scale: f64) -> Result<Case, Error> {
        if self.clock != Clock::Nominal {
            return Err(Error::Clock);
        }
        self.case(celsius, scale)
    }
}
impl Case {
    pub fn label(self, station: u32, label: Reading) -> Result<Sample, Error> {
        if label.valid != self.field.valid || label.received < label.valid || station != self.field.station {
            return Err(Error::Clock);
        }
        if !label.celsius.is_finite() || label.celsius.abs() > 100. {
            return Err(Error::Value);
        }
        Ok(Sample {
            case: self,
            y: label.celsius,
            received: label.received,
        })
    }
}

/// Evaluate 2Φ−1 and φ. At grid points, integrate via the positive series
/// φ(t)·(t+t³/3+t⁵/15+...). The residual after rounding to the grid is ≤1/256.
fn normal(x: f64) -> (f64, f64) {
    const N: usize = 1025;
    static TABLE: OnceLock<[(f64, f64); N]> = OnceLock::new();
    let z = x.abs();
    if z >= 8. {
        return (x.signum(), 0.);
    }
    let table = TABLE.get_or_init(|| {
        std::array::from_fn(|i| {
            let t = i as f64 / 128.;
            let phi = INV_SQRT_2PI * (-0.5 * t * t).exp();
            let mut term = t;
            let mut total = t;
            for j in 1..=160 {
                term *= t * t / f64::from(2 * j + 1);
                total += term;
                if term <= total * 1e-17 {
                    break;
                }
            }
            ((2. * phi * total).min(1.), phi)
        })
    });
    let j = (z * 128.).round() as usize;
    let t = j as f64 / 128.;
    let (integral, phi) = table[j];
    let d = z - t;
    let tt = t * t;
    let p6 = t * (-tt * tt + 10. * tt - 15.) / 720.;
    let p5 = (tt * tt - 6. * tt + 3.) / 120. + d * p6;
    let p4 = t * (3. - tt) / 24. + d * p5;
    let p3 = (tt - 1.) / 6. + d * p4;
    let p2 = -t / 2. + d * p3;
    let center = (integral + 2. * phi * d * (1. + d * p2)).clamp(0., 1.).copysign(x);
    (center, INV_SQRT_2PI * (-0.5 * z * z).exp())
}

fn risk(e: f64, s: f64) -> (f64, f64, f64) {
    let (g, p) = normal(e / s);
    let h = 2. * p - INV_SQRT_PI;
    let mae = if e.abs() <= 0.5 { e * e + 0.25 } else { e.abs() };
    (
        0.5 * (e * g + s * h) + 0.4 * mae + 0.05 * e * e,
        0.5 * g + 0.4 * (2. * e).clamp(-1., 1.) + 0.1 * e,
        0.5 * h,
    )
}

#[derive(Debug, Clone, Copy)]
struct Coeff {
    b: [f64; X],
    c: [f64; Z],
}
fn dot<const K: usize>(x: &[f64; K], y: &[f64; K]) -> f64 {
    x.iter().zip(y).map(|(a, b)| a * b).sum()
}
impl Coeff {
    const ZERO: Self = Self { b: [0.; X], c: [0.; Z] };
    fn valid(&self) -> bool {
        self.b.iter().all(|x| *x >= 0.)
            && self.b.iter().sum::<f64>() <= MAX_SHIFT + 1e-12
            && self.c.iter().map(|v| v.abs()).sum::<f64>() <= MAX_SCALE_CHANGE + 1e-12
    }
    fn response(&self, case: &Case) -> (f64, f64) {
        (
            case.base + dot(&self.b, &case.field.x),
            case.scale * (1. + dot(&self.c, &case.field.z)),
        )
    }
    fn gradient_value(&self, other: &Self) -> f64 {
        dot(&self.b, &other.b) + dot(&self.c, &other.c)
    }
    fn blend(&self, vertex: &Self, alpha: f64) -> Self {
        Self {
            b: std::array::from_fn(|j| (1. - alpha) * self.b[j] + alpha * vertex.b[j]),
            c: std::array::from_fn(|j| (1. - alpha) * self.c[j] + alpha * vertex.c[j]),
        }
    }
    // Linear minimizer over the product of feasible sets. Ties keep the lowest index.
    fn minimizer(&self) -> Self {
        let mut v = Self::ZERO;
        let mut best = 0.;
        for j in 0..X {
            if self.b[j] < best {
                best = self.b[j];
                v.b.fill(0.);
                v.b[j] = MAX_SHIFT;
            }
        }
        best = 0.;
        for j in 0..Z {
            if self.c[j].abs() > best {
                best = self.c[j].abs();
                v.c.fill(0.);
                v.c[j] = -MAX_SCALE_CHANGE * self.c[j].signum();
            }
        }
        v
    }
    fn objective<const GRAD: bool>(&self, rows: &[Sample], weights: &[f64]) -> (f64, Self) {
        let mut value = L2 * self.gradient_value(self);
        let mut grad = Self::ZERO;
        if GRAD {
            grad.b = self.b.map(|v| v * 2. * L2);
            grad.c = self.c.map(|v| v * 2. * L2);
        }
        for (r, w) in rows.iter().zip(weights) {
            let (m, s) = self.response(&r.case);
            let (f, g, h) = risk(m - r.y, s);
            value += w * f;
            if GRAD {
                let g = w * g;
                let h = w * h * r.case.scale;
                for (v, x) in grad.b.iter_mut().zip(&r.case.field.x) {
                    *v += g * x;
                }
                for (v, z) in grad.c.iter_mut().zip(&r.case.field.z) {
                    *v += h * z;
                }
            }
        }
        (value, grad)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Diagnostics {
    pub groups: usize,
    pub examples: usize,
    pub initial_loss: f64,
    pub final_loss: f64,
    pub gap: f64,
    pub steps: usize,
}

/// One fitted response may be used at every covered station and horizon.
#[derive(Debug, Clone)]
pub struct Model {
    clock: Clock,
    variant: Variant,
    before: Hour,
    coef: Coeff,
}

impl Model {
    /// Each nonempty (station, horizon) group contributes equally, irrespective of missingness.
    /// The cutoff is exclusive for target times and inclusive for actual delivery of labels.
    pub fn fit(rows: &[Sample], before: Hour) -> Result<(Self, Diagnostics), Error> {
        let first = rows.first().ok_or(Error::Missing)?.case.field;
        let mut count = BTreeMap::new();
        let mut keys = BTreeSet::new();
        let key = |s: &Sample| {
            let q = s.case.field;
            (q.station, q.valid - q.issue)
        };
        for row in rows {
            let f = row.case.field;
            if f.valid >= before || row.received > before || f.clock != first.clock || f.variant != first.variant {
                return Err(Error::Clock);
            }
            if !keys.insert((f.station, f.issue, f.valid)) {
                return Err(Error::Duplicate);
            }
            *count.entry(key(row)).or_insert(0usize) += 1;
        }
        let groups = count.len();
        let weights: Vec<_> = rows
            .iter()
            .map(|row| 1. / groups as f64 / count[&key(row)] as f64)
            .collect();
        let mut coef = Coeff::ZERO;
        let (mut value, mut grad) = coef.objective::<true>(rows, &weights);
        let initial_loss = value;
        let mut steps = 0;
        loop {
            let vertex = grad.minimizer();
            let gap = grad.gradient_value(&coef) - grad.gradient_value(&vertex);
            if !gap.is_finite() || gap < -1e-11 || !value.is_finite() || !coef.valid() {
                return Err(Error::Numerical);
            }
            if steps == ITER || gap <= 1e-7 {
                return Ok((
                    Self {
                        clock: first.clock,
                        variant: first.variant,
                        before,
                        coef,
                    },
                    Diagnostics {
                        groups,
                        examples: rows.len(),
                        initial_loss,
                        final_loss: value,
                        gap: gap.max(0.),
                        steps,
                    },
                ));
            }
            let mut alpha = (4. / (steps + 4) as f64).min(1.);
            // Bounded backtracking, always compare to the previous iterate.
            let mut accepted = None;
            for _ in 0..48 {
                let p = coef.blend(&vertex, alpha);
                let v = p.objective::<false>(rows, &weights).0;
                if v.is_finite() && v <= value - 0.25 * alpha * gap {
                    accepted = Some(p);
                    break;
                }
                alpha *= 0.5;
            }
            coef = accepted.ok_or(Error::Numerical)?;
            (value, grad) = coef.objective::<true>(rows, &weights);
            steps += 1;
        }
    }

    pub fn predict(&self, case: &Case) -> Result<Forecast, Error> {
        let f = case.field;
        if self.clock != f.clock || self.variant != f.variant || self.before > f.issue {
            return Err(Error::Clock);
        }
        let (celsius, scale) = self.coef.response(case);
        if !celsius.is_finite() || !scale.is_finite() || scale <= 0. {
            return Err(Error::Numerical);
        }
        Ok(Forecast {
            station: f.station,
            issue: f.issue,
            valid: f.valid,
            celsius,
            scale,
            active_paths: f.active_paths(),
        })
    }
    pub fn trained_before(&self) -> Hour {
        self.before
    }
    pub fn clock(&self) -> Clock {
        self.clock
    }
    pub fn variant(&self) -> Variant {
        self.variant
    }
    pub fn location_weights(&self) -> &[f64; X] {
        &self.coef.b
    }
    pub fn scale_weights(&self) -> &[f64; Z] {
        &self.coef.c
    }

    /// Versioned little-endian coefficients. Store integrity checks alongside the model.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut v = b"FTRANS01".to_vec();
        v.push(self.clock as u8);
        v.push(self.variant as u8);
        v.extend(self.before.to_le_bytes());
        for x in self.coef.b.iter().chain(&self.coef.c) {
            v.extend(x.to_le_bytes());
        }
        v
    }
    pub fn from_bytes(v: &[u8]) -> Result<Self, Error> {
        if v.len() != 18 + 8 * (X + Z) || &v[..8] != b"FTRANS01" {
            return Err(Error::Format);
        }
        let (clock, variant) = match (v[8], v[9]) {
            (0, 0) => (Clock::Recorded, Variant::Directed),
            #[cfg(feature = "research")]
            (1, k) if k < 4 => (
                Clock::Nominal,
                [Variant::Directed, Variant::Radial, Variant::Permuted, Variant::Old][k as usize],
            ),
            _ => return Err(Error::Format),
        };
        let before = i64::from_le_bytes(v[10..18].try_into().map_err(|_| Error::Format)?);
        let mut coef = Coeff::ZERO;
        for (out, s) in coef.b.iter_mut().chain(&mut coef.c).zip(v[18..].chunks_exact(8)) {
            *out = f64::from_le_bytes(s.try_into().map_err(|_| Error::Format)?);
        }
        if !coef.valid() {
            return Err(Error::Format);
        }
        Ok(Self {
            clock,
            variant,
            before,
            coef,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn normal_matches_checkpoints_at_extreme_and_fractional_inputs() {
        for (x, y) in [
            (0., 0.),
            (0.1, 0.07965567455405796),
            (1., 0.6826894921370859),
            (2., 0.9544997361036416),
            (3.5, 0.9995347418419289),
            (6., 0.9999999980268247),
            (8., 1.),
        ] {
            assert!((normal(x).0 - y).abs() < 5e-15);
            assert_eq!(normal(-x).0, -normal(x).0);
        }
    }
    #[test]
    fn exact_piecewise_loss_gradients_and_tangent() {
        for e in [-4., -0.501, -0.5, -0.4, 0., 0.5, 0.899, 12.] {
            for s in [0.2, 0.7, 2.] {
                let (y, g, h) = risk(e, s);
                let d = 1e-6;
                let a = (risk(e + d, s).0 - risk(e - d, s).0) / (2. * d);
                let b = (risk(e, s + d).0 - risk(e, s - d).0) / (2. * d);
                assert!((a - g).abs() < 3e-7 && (b - h).abs() < 1e-7);
                for (a, b) in [(-2., 0.01), (0.1, 3.), (2., 1.1)] {
                    assert!(risk(a, b).0 + 1e-12 >= y + g * (a - e) + h * (b - s));
                }
            }
        }
    }
    #[test]
    fn linear_oracle_beats_feasible_choices() {
        let c = Coeff {
            b: std::array::from_fn(|i| i as f64 - 5.),
            c: std::array::from_fn(|i| 10. - i as f64),
        };
        let v = c.minimizer();
        assert!(v.valid());
        assert_eq!(v.b[0], 2.5);
        assert_eq!(v.c[0], -0.35);
        assert!(c.gradient_value(&v) < c.gradient_value(&Coeff::ZERO));
    }
}
