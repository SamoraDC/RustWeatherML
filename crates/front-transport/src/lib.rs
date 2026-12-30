//! A finite set of possible propagation paths, fitted to errors of earlier forecasts.
//! Standard library only. Prototypes stay private to the local workspace.
#![forbid(unsafe_code)]

mod field;
mod learn;
pub use field::{Evidence, Field, Reading, Source, Trace};
pub use learn::{Anchor, Case, Diagnostics, Forecast, Model, Sample, MAX_SCALE_CHANGE, MAX_SHIFT};
pub type Hour = i64;
pub const MAX_AHEAD: u8 = 6;
pub const X: usize = 18;
pub const Z: usize = 12;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Clock {
    Recorded = 0,
    Nominal = 1,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Variant {
    Directed = 0,
    Radial = 1,
    Permuted = 2,
    Old = 3,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    Clock,
    Station,
    Value,
    Missing,
    Duplicate,
    Numerical,
    Format,
}
impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let msg = match self {
            Self::Clock => "wrong clock, late input, label or fitted model",
            Self::Station => "invalid station network",
            Self::Value => "invalid temperature or uncertainty",
            Self::Missing => "missing local report or empty sample",
            Self::Duplicate => "repeated forecast target in a training group",
            Self::Numerical => "infeasible or nonfinite numerical result",
            Self::Format => "incompatible model encoding",
        };
        f.write_str(msg)
    }
}
impl std::error::Error for Error {}
