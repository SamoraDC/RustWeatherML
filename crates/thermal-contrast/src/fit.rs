use super::{
    features::{Row, DIM},
    Case, Error, Hour, Inputs, Mode, Report, Stamp, MAX_LEAD,
};
use std::array::from_fn;

pub(crate) const RIDGE: f64 = 150.;
const DELETION: f64 = 2.;
const PASSES: usize = 4;
const MIN_PAIRS: usize = 4;
const CAP: f64 = 1.;
const MAGIC: &[u8; 8] = b"THPAIR01";

#[derive(Clone, Copy, Debug)]
pub struct Sample {
    pub case: Case,
    pub report: Report,
}

#[derive(Debug, Clone)]
pub struct Model {
    inputs: Inputs,
    mode: Mode,
    lead: u8,
    through: Hour,
    parameters: Row,
    identity: u64,
}

// In-process identity for matching bands, not a signature for untrusted model files.
fn identity(parameters: &Row, inputs: Inputs) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    (inputs == Inputs::Paired).hash(&mut h);
    for x in parameters {
        x.to_bits().hash(&mut h);
    }
    h.finish()
}

#[derive(Clone, Copy, Debug)]
pub struct TrainingReport {
    pub used: usize,
    pub skipped: usize,
    /// Full penalized objective per example, starting at zero coefficients.
    pub risk: [f64; PASSES + 1],
    pub min_pivot: f64,
    pub max_relative_residual: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct Estimate {
    pub(crate) stamp: Stamp,
    pub(crate) mode: Mode,
    pub(crate) through: Hour,
    pub(crate) identity: u64,
    pub(crate) anchor: f64,
    pub(crate) full: f64,
    pub(crate) shift: f64,
    pub(crate) range: [f64; 2],
    pub(crate) enough: bool,
}
impl Estimate {
    pub fn temperature(self) -> f64 {
        self.anchor + self.shift
    }
    pub fn correction(self) -> f64 {
        self.shift
    }
    pub fn envelope(self) -> [f64; 2] {
        self.range
    }
    pub fn unprotected(self) -> f64 {
        self.anchor + self.full.clamp(-CAP, CAP)
    }
    pub fn sufficient_sources(self) -> bool {
        self.enough
    }
    pub fn abstained(self) -> bool {
        self.shift == 0.
    }
    pub fn stamp(self) -> Stamp {
        self.stamp
    }
}

/// Return the least absolute shift supported by every member-deletion scenario, capped at 1 °C.
/// If both signs are possible, keep the anchor. See formal/Formal/Contrast.lean.
pub fn decision(low: f64, high: f64) -> Result<f64, Error> {
    if !low.is_finite() || !high.is_finite() || low > high {
        return Err(Error::InvalidParameters);
    }
    Ok(0.0f64.clamp(low, high).clamp(-CAP, CAP))
}

type Matrix = [[f64; DIM]; DIM];

#[inline]
fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

fn add_outer(matrix: &mut Matrix, x: &Row, weight: f64) {
    for (j, row) in matrix.iter_mut().enumerate() {
        let f = x[j] * weight;
        for (a, b) in row[..=j].iter_mut().zip(x) {
            *a += f * b;
        }
    }
}

/// Solve lower-triangle symmetric normal equations. Validate both the pivots and
/// the residual of the ORIGINAL system. A failed solve never produces a forecast.
fn solve(a: &Matrix, rhs: &Row) -> Result<(Row, f64, f64), Error> {
    let mut l = [[0.; DIM]; DIM];
    let mut out = *rhs;
    let mut smallest = f64::INFINITY;
    for i in 0..DIM {
        for j in 0..=i {
            let pivot = a[i][j] - dot(&l[i][..j], &l[j][..j]);
            if i == j {
                if !pivot.is_finite() || pivot <= 0. {
                    return Err(Error::NumericalFailure);
                }
                smallest = smallest.min(pivot);
                l[i][i] = pivot.sqrt();
            } else {
                l[i][j] = pivot / l[j][j];
            }
        }
        out[i] = (out[i] - dot(&l[i][..i], &out[..i])) / l[i][i];
    }
    for i in (0..DIM).rev() {
        out[i] /= l[i][i];
        for j in 0..i {
            out[j] -= l[i][j] * out[i];
        }
    }
    let mut norm = 0.;
    for i in 0..DIM {
        let value = (0..DIM).map(|j| a[i.max(j)][i.min(j)] * out[j]).sum::<f64>();
        norm += (value - rhs[i]).powi(2);
    }
    let residual = norm.sqrt() / (1. + dot(rhs, rhs).sqrt());
    if !residual.is_finite() || residual > 1e-8 || smallest < RIDGE * (1. - 1e-8) {
        return Err(Error::NumericalFailure);
    }
    Ok((out, smallest, residual))
}

fn objective(data: &[(Row, f64)], penalty: &Matrix, coef: &Row) -> f64 {
    let likelihood: f64 = data
        .iter()
        .map(|(x, y)| {
            let a = (y - dot(x, coef)).abs();
            if a <= 1. {
                a * a
            } else {
                2. * a - 1.
            }
        })
        .sum();
    let mut quadratic = 0.;
    for i in 0..DIM {
        quadratic += coef[i] * (coef[i] * penalty[i][i] + 2. * dot(&penalty[i][..i], &coef[..i]));
    }
    (likelihood + quadratic) / (data.len() as f64)
}

impl Model {
    /// Fit one nominal lead. The caller must put any embargo before a future forecast.
    /// Reject even a skipped example when its label is unavailable at the cutoff.
    pub fn fit(samples: &[Sample], through: Hour, inputs: Inputs) -> Result<(Self, TrainingReport), Error> {
        let first = &samples.first().ok_or(Error::InadequateSample)?.case;
        let lead = first.stamp.lead()?;
        let mode = first.mode;
        let mut penalty = [[0.; DIM]; DIM];
        for (i, row) in penalty.iter_mut().enumerate() {
            row[i] = RIDGE;
        }
        let mut data = Vec::with_capacity(samples.len());
        let mut keys = std::collections::BTreeSet::new();
        for Sample { case, report } in samples {
            report.check(case.stamp, through)?;
            if !keys.insert((case.stamp.station, case.stamp.valid)) {
                return Err(Error::RepeatedReport);
            }
            if case.mode != mode {
                return Err(Error::MixedClocks);
            }
            if case.stamp.lead()? != lead {
                return Err(Error::MismatchedKey);
            }
            let n = case.members();
            if n < MIN_PAIRS {
                continue;
            }
            let x = case.row(inputs);
            for (i, source) in case.corrected.iter().enumerate() {
                if source.is_none() {
                    continue;
                }
                let reduced = case.without(i)?.row(inputs);
                let dx = from_fn(|j| x[j] - reduced[j]);
                add_outer(&mut penalty, &dx, DELETION / (n as f64));
            }
            data.push((x, report.temperature - case.anchor));
        }
        if data.len() < DIM {
            return Err(Error::InadequateSample);
        }
        let mut coef = [0.; DIM];
        let mut stats = TrainingReport {
            used: data.len(),
            skipped: samples.len() - data.len(),
            risk: [0.; PASSES + 1],
            min_pivot: f64::INFINITY,
            max_relative_residual: 0.,
        };
        stats.risk[0] = objective(&data, &penalty, &coef);
        for pass in 0..PASSES {
            let mut matrix = penalty;
            let mut rhs = [0.; DIM];
            for (x, y) in &data {
                let weight = 1. / (y - dot(x, &coef)).abs().max(1.);
                add_outer(&mut matrix, x, weight);
                for (r, v) in rhs.iter_mut().zip(x) {
                    *r += weight * y * v;
                }
            }
            let (next, pivot, residual) = solve(&matrix, &rhs)?;
            stats.min_pivot = stats.min_pivot.min(pivot);
            stats.max_relative_residual = stats.max_relative_residual.max(residual);
            let v = objective(&data, &penalty, &next);
            if !v.is_finite() || v > stats.risk[pass] + 1e-9 {
                return Err(Error::NumericalFailure);
            }
            stats.risk[pass + 1] = v;
            coef = next;
        }
        Ok((
            Self {
                inputs,
                mode,
                lead,
                through,
                parameters: coef,
                identity: identity(&coef, inputs),
            },
            stats,
        ))
    }

    pub fn predict(&self, case: &Case) -> Result<Estimate, Error> {
        if self.mode != case.mode {
            return Err(Error::MixedClocks);
        }
        if self.lead != case.stamp.lead()? {
            return Err(Error::MismatchedKey);
        }
        if self.through >= case.stamp.issued {
            return Err(Error::FutureFit);
        }
        let enough = case.members() >= MIN_PAIRS;
        let value = |c: &Case| dot(&self.parameters, &c.row(self.inputs));
        let full = if enough { value(case) } else { 0. };
        let (mut lo, mut hi) = (full, full);
        if enough {
            for (i, p) in case.corrected.iter().enumerate() {
                if p.is_some() {
                    let v = value(&case.without(i)?);
                    lo = lo.min(v);
                    hi = hi.max(v);
                }
            }
        }
        Ok(Estimate {
            stamp: case.stamp,
            mode: case.mode,
            through: self.through,
            identity: self.identity,
            anchor: case.anchor,
            full,
            range: [lo, hi],
            shift: decision(lo, hi)?,
            enough,
        })
    }

    pub fn coefficients(&self) -> &[f64] {
        &self.parameters
    }
    pub fn through(&self) -> Hour {
        self.through
    }
    pub fn lead(&self) -> u8 {
        self.lead
    }
    pub fn mode(&self) -> Mode {
        self.mode
    }

    /// Portable little-endian parameter format. No serialized code, model-dependent lengths or recursion.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = MAGIC.to_vec();
        out.extend([
            self.lead,
            u8::from(self.inputs == Inputs::Paired),
            u8::from(self.mode != Mode::Recorded),
        ]);
        out.extend(self.through.to_le_bytes());
        for v in self.parameters {
            out.extend(v.to_le_bytes());
        }
        out
    }

    pub fn from_bytes(data: &[u8]) -> Result<Self, Error> {
        if data.len() != 19 + DIM * 8 || &data[..8] != MAGIC {
            return Err(Error::WrongFormat);
        }
        let lead = data[8];
        if !(1..=MAX_LEAD).contains(&lead) {
            return Err(Error::BadLead);
        }
        let inputs = match data[9] {
            0 => Inputs::Temperature,
            1 => Inputs::Paired,
            _ => return Err(Error::WrongFormat),
        };
        let mode = match data[10] {
            0 => Mode::Recorded,
            #[cfg(feature = "research")]
            1 => Mode::Nominal,
            _ => return Err(Error::WrongFormat),
        };
        let through = i64::from_le_bytes(data[11..19].try_into().unwrap());
        let parameters: Row = from_fn(|i| f64::from_le_bytes(data[19 + 8 * i..27 + 8 * i].try_into().unwrap()));
        if parameters.iter().any(|x| !x.is_finite() || x.abs() > 1e6) {
            return Err(Error::InvalidParameters);
        }
        Ok(Self {
            inputs,
            mode,
            lead,
            through,
            parameters,
            identity: identity(&parameters, inputs),
        })
    }
}
