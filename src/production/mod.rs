//! The scheduled job: fetch, forecast, verify and publish.

pub mod alerts;
pub mod charts;
pub mod forecast;
pub mod live;
pub mod metrics;
pub mod readme;
pub mod release;
pub mod store;

/// Whole degrees as people write them: "−3°", never "-0°".
fn degrees(value: f64) -> String {
    match value.round() {
        v if v < 0.0 => format!("−{:.0}°", -v),
        v => format!("{:.0}°", v.abs()),
    }
}
