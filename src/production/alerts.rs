//! Changes worth a warning: storms, sharp swings in temperature and the return of rain.
//!
//! There is no wind alert on purpose: on the hold-out only 2 of 10 warnings of gusts above
//! 60 km/h came true in Brazil, and 40 of 42 such days would have passed without one.

use super::forecast::{DayForecast, STORMY};
use serde::{Deserialize, Serialize};

/// Forecast change in the daily maximum that triggers a warning. On the hold-out, 4 °C
/// caught about three out of four real changes of 5 °C or more one day ahead.
const SWING: f64 = 4.0;
const RAIN: f64 = 0.65;
const DRY: f64 = 0.35;

/// Most important first.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AlertKind {
    Storm,
    Cooling,
    RainReturns,
    Warming,
}

#[derive(Debug, Clone)]
pub struct Alert {
    pub kind: AlertKind,
    /// 0 for today, 1 for tomorrow, 2 for the day after.
    pub ahead: usize,
    pub text: String,
}

pub const WHEN: [&str; 3] = ["today", "tomorrow", "in 2 days"];

/// `days` starts with today; `rained_24h` tells whether the station reported rain lately.
pub fn alerts(days: &[DayForecast], rained_24h: Option<bool>) -> Vec<Alert> {
    let mut out = Vec::new();
    for (n, (day, when)) in days.iter().zip(WHEN).enumerate() {
        let mut add = |kind, text| out.push(Alert { kind, ahead: n, text });
        if day.thunder_probability.is_some_and(|p| p >= STORMY) {
            add(AlertKind::Storm, format!("⛈️ storms {when}"));
        }
        let Some(before) = n.checked_sub(1).map(|p| &days[p]) else {
            continue;
        };
        if let (Some(max), Some(previous)) = (day.max_c, before.max_c) {
            let change = max - previous;
            if change <= -SWING {
                add(AlertKind::Cooling, format!("📉 −{:.0}° {when}", -change));
            } else if change >= SWING {
                add(AlertKind::Warming, format!("📈 +{change:.0}° {when}"));
            }
        }
        if let (Some(rain), Some(previous)) = (day.rain_probability, before.rain_probability) {
            // Today's chance only covers the hours that are left, so what already fell counts too.
            let dry_until_now = n > 1 || rained_24h == Some(false);
            if rain >= RAIN && previous <= DRY && dry_until_now {
                add(AlertKind::RainReturns, format!("🌧️ rain returns {when}"));
            }
        }
    }
    out.sort_by_key(|a| a.kind);
    out
}
