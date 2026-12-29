use crate::{
    basis::{Basis, Variant, NEWEST, POS, WID},
    risk::loss,
    Case, Clock, Error, Geometry, Hour, Sample, FIRST_GAP, LAST_GAP,
};
use std::{array::from_fn, collections::BTreeSet};
const REG: f64 = 0.001;
const LIMIT: f64 = 6.;
const WIDTH: f64 = 0.85;
const ITERATIONS: usize = 80;
const FORMAT: &[u8; 8] = b"TBRDG001";

#[derive(Debug, Clone, Copy)]
pub struct FitReport {
    pub rows: usize,
    pub iterations: usize,
    pub initial_objective: f64,
    pub final_objective: f64,
    pub gradient_mapping_norm: f64,
    pub location_budget: f64,
    pub scale_budget: f64,
}

#[derive(Debug, Clone, Copy)]
pub struct Revision {
    pub celsius: f64,
    pub scale: f64,
    pub geometry: Geometry,
    pub scale_clamped: bool,
}

#[derive(Debug, Clone, Copy)]
struct Weights {
    x: [f64; POS],
    z: [f64; WID],
}

#[derive(Debug, Clone)]
pub struct Model {
    weights: Weights,
    clock: Clock,
    variant: Variant,
    gap: u8,
    before: Hour,
}

#[inline(always)]
fn dot<const N: usize>(a: &[f64; N], b: &[f64; N]) -> f64 {
    let mut accum = [0.; 8];
    for (x, y) in a.chunks_exact(8).zip(b.chunks_exact(8)) {
        for i in 0..8 {
            accum[i] += x[i] * y[i];
        }
    }
    accum.into_iter().sum()
}

fn norm1(a: &[f64]) -> f64 {
    a.iter().map(|v| v.abs()).sum()
}
fn project<const N: usize>(x: &mut [f64; N], cap: f64) {
    if norm1(x) <= cap {
        return;
    }
    let mut values = x.map(f64::abs);
    values.sort_unstable_by(|a, b| b.total_cmp(a));
    let mut running = 0.;
    let mut level = 0.;
    for (i, u) in values.into_iter().enumerate() {
        running += u;
        let cut = (running - cap) / (i + 1) as f64;
        if u > cut {
            level = cut;
        } else {
            break;
        }
    }
    for w in x.iter_mut() {
        *w = w.signum() * (w.abs() - level).max(0.);
    }
    // Leave a rounding margin inside the certified budget.
    let n = norm1(x);
    if n > cap * (1. - 1e-13) {
        let a = cap * (1. - 1e-13) / n;
        for v in x.iter_mut() {
            *v *= a;
        }
    }
}

impl Weights {
    const ZERO: Self = Self {
        x: [0.; POS],
        z: [0.; WID],
    };
    fn prior(gap: u8) -> Self {
        let mut b = Self::ZERO;
        b.x[NEWEST] = 4. * 0.7_f64.powi(gap as i32);
        b
    }
    fn inner(&self, q: &Self) -> f64 {
        dot(&self.x, &q.x) + dot(&self.z, &q.z)
    }
    fn plus(&self, gain: f64, rhs: &Self) -> Self {
        Self {
            x: from_fn(|i| self.x[i] + gain * rhs.x[i]),
            z: from_fn(|i| self.z[i] + gain * rhs.z[i]),
        }
    }
    fn scale(&mut self, a: f64) {
        for b in self.x.iter_mut().chain(&mut self.z) {
            *b *= a;
        }
    }
    fn projected(mut self) -> Self {
        project(&mut self.x, LIMIT);
        project(&mut self.z, WIDTH);
        self
    }
    fn valid(&self) -> bool {
        norm1(&self.x) <= LIMIT && norm1(&self.z) <= WIDTH
    }
    #[inline(always)]
    fn evaluate(&self, f: &Basis) -> (f64, f64) {
        (dot(&f.x, &self.x), f.scale * (1. + dot(&f.z, &self.z)))
    }
    fn objective<const GRAD: bool>(&self, samples: &[Sample], prior: &Self) -> (f64, Self) {
        let mut obj = 0.;
        let mut g = Self::ZERO;
        for r in samples {
            let f = &r.case.basis;
            let (shift, s) = self.evaluate(f);
            // Extrapolated optimization points can leave the feasible scale cone.
            if s <= 0. {
                return (f64::INFINITY, g);
            }
            let (value, m, u) = loss(shift + (r.case.anchor - r.truth), s);
            obj += value;
            if GRAD {
                let k = u * f.scale;
                for (a, b) in g.x.iter_mut().zip(&f.x) {
                    *a += m * b;
                }
                for (a, b) in g.z.iter_mut().zip(&f.z) {
                    *a += k * b;
                }
            }
        }
        let rate = 1. / samples.len() as f64;
        let offset = self.plus(-1., prior);
        obj = obj * rate + REG * offset.inner(&offset);
        if GRAD {
            g.scale(rate);
            g = g.plus(2. * REG, &offset);
        }
        (obj, g)
    }
}

impl Model {
    /// Fit on forecasts with outcomes received strictly before `before`, one key per station and target.
    /// All examples must share the report-to-target gap, predictor set and clock mode.
    pub fn fit(data: &[Sample], before: Hour) -> Result<(Self, FitReport), Error> {
        if data.len() < 32 {
            return Err(Error::InsufficientData);
        }
        let first = &data[0].case;
        let mut keys = BTreeSet::new();
        for s in data {
            let c = &s.case;
            if c.clock != first.clock {
                return Err(Error::MixedClocks);
            }
            if c.variant != first.variant {
                return Err(Error::WrongVariant);
            }
            if c.gap != first.gap {
                return Err(Error::WrongGap);
            }
            if s.received >= before {
                return Err(Error::FutureTraining);
            }
            if !keys.insert((c.station, c.valid)) {
                return Err(Error::Duplicate);
            }
        }
        let prior = Weights::prior(first.gap);
        let mut x = prior;
        let mut y = x;
        let mut step = 0.5_f64;
        let mut t = 1.;
        let initial = prior.objective::<false>(data, &prior).0;
        let mut best = (initial, x);
        let mut iterations = 0;
        for i in 0..ITERATIONS {
            let mut at = y.objective::<true>(data, &prior);
            if !at.0.is_finite() {
                y = x;
                t = 1.;
                at = y.objective::<true>(data, &prior);
            }
            let (obj, g) = at;
            if !obj.is_finite() || !g.inner(&g).is_finite() {
                return Err(Error::NumericalFailure);
            }
            step = (1.10 * step).min(10.);
            let (next, shift2) = loop {
                let next = y.plus(-step, &g).projected();
                let d = next.plus(-1., &y);
                let s = d.inner(&d);
                let value = next.objective::<false>(data, &prior).0;
                if value <= obj + g.inner(&d) + 0.5 * s / step + 1e-10 {
                    if value < best.0 {
                        best = (value, next);
                    }
                    break (next, s);
                }
                step *= 0.5;
                if step < 1e-9 {
                    return Err(Error::NumericalFailure);
                }
            };
            iterations = i + 1;
            let next_t = (1. + (1.0_f64 + 4. * t * t).sqrt()) / 2.;
            y = next.plus((t - 1.) / next_t, &next.plus(-1., &x));
            t = next_t;
            x = next;
            if shift2 <= 1e-14 * step * step {
                break;
            }
        }
        let (final_objective, weights) = best;
        if !weights.valid() || !final_objective.is_finite() {
            return Err(Error::NumericalFailure);
        }
        let g = weights.objective::<true>(data, &prior).1;
        let map = weights.plus(-step, &g).projected().plus(-1., &weights);
        let report = FitReport {
            rows: data.len(),
            iterations,
            initial_objective: initial,
            final_objective,
            gradient_mapping_norm: map.inner(&map).sqrt() / step,
            location_budget: norm1(&weights.x),
            scale_budget: norm1(&weights.z),
        };
        Ok((
            Self {
                weights,
                before,
                clock: first.clock,
                gap: first.gap,
                variant: first.variant,
            },
            report,
        ))
    }

    pub fn predict(&self, case: &Case) -> Result<Revision, Error> {
        if self.before > case.issued {
            return Err(Error::FutureTraining);
        }
        if self.clock != case.clock {
            return Err(Error::MixedClocks);
        }
        if self.variant != case.variant {
            return Err(Error::WrongVariant);
        }
        if self.gap != case.gap {
            return Err(Error::WrongGap);
        }
        let (shift, scale) = self.weights.evaluate(&case.basis);
        let width = scale / case.basis.scale;
        if !(-6.0000000001..=6.0000000001).contains(&shift) || !(0.1499999999..=1.8500000001).contains(&width) {
            return Err(Error::NumericalFailure);
        }
        Ok(Revision {
            celsius: case.anchor + shift,
            scale,
            geometry: case.geometry(),
            scale_clamped: case.scale_clamped,
        })
    }

    pub fn gap(&self) -> u8 {
        self.gap
    }
    pub fn trained_before(&self) -> Hour {
        self.before
    }
    pub fn variant(&self) -> Variant {
        self.variant
    }
    pub fn clock(&self) -> Clock {
        self.clock
    }

    /// Canonical binary format. A distribution manifest must carry its digest separately.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut bytes = FORMAT.to_vec();
        bytes.push(self.gap);
        bytes.push(u8::from(self.clock != Clock::Recorded));
        bytes.push(match self.variant {
            Variant::Full => 0,
            Variant::LevelOnly => 1,
            Variant::Rotated => 2,
            Variant::Null => 3,
        });
        bytes.extend_from_slice(&self.before.to_le_bytes());
        for a in self.weights.x.iter().chain(&self.weights.z) {
            bytes.extend_from_slice(&a.to_le_bytes());
        }
        bytes
    }
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, Error> {
        if bytes.len() != 19 + 8 * (POS + WID) || &bytes[..8] != FORMAT || !(FIRST_GAP..=LAST_GAP).contains(&bytes[8]) {
            return Err(Error::InvalidEncoding);
        }
        let gap = bytes[8];
        let clock = match bytes[9] {
            0 => Clock::Recorded,
            #[cfg(feature = "research")]
            1 => Clock::Nominal,
            _ => return Err(Error::InvalidEncoding),
        };
        let variant = match bytes[10] {
            0 => Variant::Full,
            1 => Variant::LevelOnly,
            2 => Variant::Rotated,
            3 => Variant::Null,
            _ => return Err(Error::InvalidEncoding),
        };
        if clock == Clock::Recorded && variant != Variant::Full {
            return Err(Error::InvalidEncoding);
        }
        let before = Hour::from_le_bytes(bytes[11..19].try_into().unwrap());
        let mut weights = Weights::ZERO;
        for (a, b) in weights
            .x
            .iter_mut()
            .chain(&mut weights.z)
            .zip(bytes[19..].chunks_exact(8))
        {
            *a = f64::from_le_bytes(b.try_into().unwrap());
        }
        if !weights.valid() {
            return Err(Error::InvalidEncoding);
        }
        Ok(Self {
            weights,
            clock,
            variant,
            gap,
            before,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn projection_has_a_common_threshold_and_a_budget() {
        let mut x = [2., -1., 0.1, 0., 0.65];
        project(&mut x, 1.5);
        assert!(norm1(&x) <= 1.5 && (x[0] - 1.25).abs() < 1e-10 && (x[1] + 0.25).abs() < 1e-10);
        assert_eq!(x[2..], [0., 0., 0.]);
    }
}
