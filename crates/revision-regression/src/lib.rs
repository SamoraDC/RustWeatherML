//! Estimate the response to information in an earlier forecast, conditional on
//! what is currently known. The numerical learner is independent of the adapter
//! for weather, of the filesystem and of any machine learning framework.
//!
//! Time is in whole UTC hours. Round availability up, never down. Archive each
//! vintage and every change in the thermometer before an as-issued evaluation.
#![forbid(unsafe_code)]
mod algebra;
mod encoding;
mod fit;
mod input;
pub mod weather;

pub use fit::{Correction, Diagnostics, Fit, Model, Solution};
pub use input::{Case, Clock, Dataset, Estimate, Key, Label, Layout};
pub type Hour = i64;

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum Error {
    Shape,
    Bounds,
    Key,
    Timing,
    MixedClocks,
    Duplicate,
    InsufficientData,
    NotPositive,
    Residual,
    InvalidModel,
}
impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Shape => "incompatible feature layout or number of rows",
            Self::Bounds => "nonfinite input or physical bound exceeded",
            Self::Key => "station, group, verification time or lead mismatch",
            Self::Timing => "time stamp is inconsistent or data not yet available",
            Self::MixedClocks => "cannot mix recorded and nominal evidence",
            Self::Duplicate => "training rows must be strictly ordered for each station",
            Self::InsufficientData => "two populated groups and sufficient training hours are required",
            Self::NotPositive => "matrix cannot be safely factored",
            Self::Residual => "too much numerical error in the fitted equations",
            Self::InvalidModel => "invalid or incompatible model bytes",
        })
    }
}
impl std::error::Error for Error {}
