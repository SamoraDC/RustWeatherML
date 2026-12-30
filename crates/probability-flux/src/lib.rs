//! A conditional distribution learner. Probability moves between fixed rank intervals.
//! The input is a center and standard deviation in the target units, plus bounded
//! features. The output is a strictly increasing law with no quantile crossings.
//!
//! A fitted model stores its ordered schema and training cutoff. Issuance data
//! and observed outcomes use separate types. Caller-supplied timestamps must
//! be supported by receipts. They cannot be recovered from a forecast value.
//!
//! See the README for a complete training and prediction example.
#![forbid(unsafe_code)]
#![doc = include_str!("../README.md")]

mod distribution;
mod envelope;
mod format;
mod labels;
mod learn;
mod parts;
mod risk;
mod shift;
mod stability;

pub use distribution::{Forecast, Pilot};
pub use envelope::{Extrema, Region, Witness};
pub use labels::{LabelChange, LabelFit, LabelImpact, LabelTrainer};
pub use learn::{Model, Report, Trainer};
pub use parts::Breakdown;
pub use shift::{GainRange, Sensitivity};
pub use stability::{OptimumBand, StableFit};

/// Number of equal-width cells on the pilot's probability axis.
pub const CELLS: usize = 20;
/// Maximum total amplitude of the rank-density adjustment.
pub const BUDGET: f64 = 0.9;
/// Coefficient in target units for the mean squared bin penalty.
pub const RIDGE: f64 = 0.001;
pub const STEPS: usize = 512;
pub const TOLERANCE: f64 = 1e-8;
const EDGES: usize = CELLS - 1;
const MAX_WIDTH: usize = 128;
type Profile = [f64; CELLS];
type Flux = [f64; EDGES];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    Schema,
    Predictors,
    Pilot,
    InvalidOutcome,
    InvalidProbability,
    InvalidRevision,
    ClockMismatch,
    DifferentCase,
    FutureInput,
    FutureLabel,
    MixedOutcome,
    KeyOrder,
    Weight,
    NoExamples,
    NotReady,
    BadModel,
    Numerical,
}
impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Schema => "missing, invalid, duplicated or reordered feature names",
            Self::Predictors => "features must be finite and in [-1,1]",
            Self::Pilot => "a finite center and a positive finite standard deviation are required",
            Self::InvalidOutcome => "invalid value, timestamp or key for the verifying outcome",
            Self::InvalidRevision => "invalid training revision budget, magnitude or optimization gap",
            Self::InvalidProbability => "probability outside the domain for this operation",
            Self::ClockMismatch => "incompatible timestamp conventions",
            Self::DifferentCase => "the two scenarios describe different series, issue or valid times",
            Self::FutureInput => "a predictor was not yet available, or issuance is not before the target",
            Self::FutureLabel => "verification is not available before the training cutoff",
            Self::MixedOutcome => "different outcomes for leads verifying at the same instant",
            Self::KeyOrder => "keys must be unique, ordered by series, valid time and increasing horizon",
            Self::Weight => "invalid or unrepresentable sample weight",
            Self::NoExamples => "no verified examples",
            Self::NotReady => "attempted to apply a model before the training cutoff",
            Self::BadModel => "invalid or incompatible probability model",
            Self::Numerical => "numerical range or optimization check failed",
        })
    }
}
impl std::error::Error for Error {}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Clock {
    /// Actual recorded receipt times, supplied by the caller.
    Receipts,
    /// Proxy only. This variant cannot be instantiated or decoded by a default build.
    #[cfg(feature = "research")]
    Nominal,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Schema(Vec<String>);
impl Schema {
    pub fn new<S: AsRef<str>>(names: &[S]) -> Result<Self, Error> {
        if names.is_empty() || names.len() > MAX_WIDTH {
            return Err(Error::Schema);
        }
        let mut checked = Vec::with_capacity(names.len());
        for item in names {
            let name = item.as_ref();
            if name.is_empty()
                || name.len() > 100
                || !name.bytes().all(|c| c.is_ascii_alphanumeric() || b"._-".contains(&c))
                || checked.iter().any(|k| k == name)
            {
                return Err(Error::Schema);
            }
            checked.push(name.to_owned());
        }
        Ok(Self(checked))
    }
    pub fn names(&self) -> &[String] {
        &self.0
    }
    pub fn width(&self) -> usize {
        self.0.len()
    }
}

/// Times use a common integer clock chosen by the caller. Forecast lead is valid minus issued.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Stamp {
    pub series: u32,
    pub issued: i64,
    pub valid: i64,
    /// Latest receipt time across the pilot and every predictor.
    pub received: i64,
    pub clock: Clock,
}
impl Stamp {
    fn key(self) -> Result<(u32, i64, i64), Error> {
        let lead = self.valid.checked_sub(self.issued).ok_or(Error::FutureInput)?;
        if self.received > self.issued || lead <= 0 {
            return Err(Error::FutureInput);
        }
        Ok((self.series, self.valid, lead))
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Input<'a> {
    schema: &'a Schema,
    stamp: Stamp,
    pilot: Pilot,
    x: &'a [f64],
}
impl<'a> Input<'a> {
    pub fn new(schema: &'a Schema, stamp: Stamp, pilot: Pilot, x: &'a [f64]) -> Result<Self, Error> {
        stamp.key()?;
        if x.len() != schema.width() {
            return Err(Error::Schema);
        }
        if !x.iter().all(|v| (-1.0..=1.0).contains(v)) {
            return Err(Error::Predictors);
        }
        Ok(Self {
            schema,
            stamp,
            pilot,
            x,
        })
    }
    pub fn stamp(&self) -> Stamp {
        self.stamp
    }
    pub fn features(&self) -> &[f64] {
        self.x
    }
    pub fn pilot(&self) -> Pilot {
        self.pilot
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Outcome {
    pub series: u32,
    pub valid: i64,
    pub received: i64,
    pub value: f64,
}
