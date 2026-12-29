//! Leak-free features, computed by the same code during training and forecasting.

pub mod daily;
pub mod hourly;
pub mod rain;
pub mod raw;

use crate::{
    clock::{to_utc, Hour},
    stations::Station,
};
use chrono::{Datelike, Timelike};

/// Mean of the finite values, or NaN when fewer than `min` are available.
pub(crate) fn mean(values: impl Iterator<Item = f32>, min: usize) -> f32 {
    let (sum, n) = values
        .filter(|v| !v.is_nan())
        .fold((0f64, 0usize), |(s, n), v| (s + f64::from(v), n + 1));
    if n >= min.max(1) {
        (sum / n as f64) as f32
    } else {
        f32::NAN
    }
}

/// Local solar hour (0–24) and position in the year (0–1, shifted by half a
/// year in the southern hemisphere so that "summer" is the same number everywhere).
pub(crate) fn sun(station: &Station, hour: Hour) -> (f32, f32) {
    let t = to_utc(hour);
    let solar = (f64::from(t.hour()) + station.lon / 15.0).rem_euclid(24.0);
    let shift = if station.lat < 0.0 { 182.6 } else { 0.0 };
    (solar as f32, ((f64::from(t.ordinal()) + shift) / 365.25) as f32)
}
