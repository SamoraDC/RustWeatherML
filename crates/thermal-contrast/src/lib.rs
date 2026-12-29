//! Station calibration from paired temperature and relative humidity forecasts.
//!
//! This library has no network, filesystem, third-party ML or random-number dependencies.
//! Times are integer UTC hours. Providers occupy stable positions in an array. Keep one
//! history per station and lead, and one fitted model per lead.
//!
//! Chronology: form a panel, obtain a case from past reports, predict, then learn from the
//! corresponding observation only after its reported availability. For future issues the
//! history checks the timestamps again. See the README for the statistical assumptions.
#![forbid(unsafe_code)]

mod bands;
mod features;
mod fit;
mod state;

pub use bands::{Bands, Interval, Verification};
pub use fit::{decision, Estimate, Model, Sample, TrainingReport};
pub use state::{Case, History, Mode, Panel, Report, Source, Stamp, Weather};

/// Fixed source identities, in the order chosen by the caller.
pub const PROVIDERS: usize = 7;
/// First and last lead in days.
pub const MAX_LEAD: u8 = 3;
pub type Hour = i64;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    BadReading,
    BadLead,
    LateAnchor,
    ImpossibleClock,
    MixedClocks,
    MismatchedKey,
    RepeatedReport,
    FutureReport,
    FutureFit,
    InadequateSample,
    InvalidParameters,
    NumericalFailure,
    WrongFormat,
}

impl std::fmt::Display for Error {
    fn fmt(&self, w: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        w.write_str(match self {
            Self::BadReading => "invalid weather value or measurement",
            Self::BadLead => "lead must be between one and 72 hours",
            Self::LateAnchor => "anchor unavailable at issue",
            Self::ImpossibleClock => "impossible timestamps",
            Self::MixedClocks => "cannot mix nominal and recorded issue times",
            Self::MismatchedKey => "different station, valid time or lead",
            Self::RepeatedReport => "reports must have strictly increasing valid times",
            Self::FutureReport => "unavailable report at the requested cutoff",
            Self::FutureFit => "parameters fitted after issue",
            Self::InadequateSample => "too few usable pairs or training examples",
            Self::InvalidParameters => "invalid model parameters",
            Self::NumericalFailure => "finite positive solve required",
            Self::WrongFormat => "unexpected parameter format",
        })
    }
}
impl std::error::Error for Error {}

/// The input family is fixed before fitting. Temperature uses identical provider masks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Inputs {
    Paired,
    Temperature,
}
