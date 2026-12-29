//! Short-term temperature revisions. Standard library only.
//!
//! Recent discrepancies can match a displaced transition, a persistent level error or both.
//! The learner determines what to carry forward along with the uncertainty of that answer.
//! Supply predictions that were actually available at issue, one verified history and one
//! prediction target. Fit one model per gap from the latest report. All timestamps are UTC hours.
//! The research feature permits explicitly marked nominal replay on historical grids.
#![forbid(unsafe_code)]

mod basis;
mod fit;
mod input;
mod risk;

pub use basis::{Geometry, Variant};
pub use fit::{FitReport, Model, Revision};
pub use input::{Case, Clock, Guide, Input, Observation, Sample, Slot};
pub use risk::{correction_score, gaussian_crps};
pub type Hour = i64;
pub const HISTORY: usize = 24;
pub const FIRST_GAP: u8 = 2;
pub const LAST_GAP: u8 = 7;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    NonFiniteOrOutOfRange,
    BadClock,
    BadKey,
    LastReportAbsent,
    ForecastTooLate,
    LateReport,
    FutureTraining,
    Duplicate,
    MixedClocks,
    WrongGap,
    WrongVariant,
    InsufficientData,
    InvalidEncoding,
    NumericalFailure,
}
impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::NonFiniteOrOutOfRange => "invalid temperature, scale or solar hour",
            Self::BadClock => "inconsistent issue, target, measurement or arrival times",
            Self::BadKey => "different station or valid time",
            Self::LastReportAbsent => "most recent observation is required",
            Self::ForecastTooLate => "forecast unavailable at the allowed cutoff",
            Self::LateReport => "report arrived after the cutoff",
            Self::FutureTraining => "training cutoff or verification is in the future",
            Self::Duplicate => "duplicate station and target",
            Self::MixedClocks => "nominal and recorded clocks cannot be mixed",
            Self::WrongGap => "unknown or wrong interval after a report",
            Self::WrongVariant => "the case and model use different predictors",
            Self::InsufficientData => "insufficient training examples",
            Self::InvalidEncoding => "unknown or unsafe model encoding",
            Self::NumericalFailure => "nonfinite objective or invalid projected step",
        })
    }
}
impl std::error::Error for Error {}
