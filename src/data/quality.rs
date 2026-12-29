//! Ingesting station thermometers without knowledge of the following reports.
//! Thresholds belong to this research protocol. They are not physical laws.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Reading {
    Missing,
    OutOfRange,
    Jump,
    Repeated,
    Use(f32),
}

impl Reading {
    pub fn value(self) -> Option<f32> {
        match self {
            Self::Use(x) => Some(x),
            _ => None,
        }
    }
}

#[derive(Default, Debug, Clone, Copy)]
pub struct TemperatureFilter {
    previous_raw: Option<f32>,
    previous_used: Option<f32>,
    repeated: u8,
}

impl TemperatureFilter {
    /// Call once per UTC hour in order, passing None for every gap.
    /// The first 17 equal readings are never revised after the 18th arrives.
    pub fn hour(&mut self, value: Option<f32>) -> Reading {
        let previous = self.previous_used.take();
        let Some(raw) = value else {
            self.repeated = 0;
            self.previous_raw = None;
            return Reading::Missing;
        };
        self.repeated = if self.previous_raw == Some(raw) {
            self.repeated.saturating_add(1)
        } else {
            1
        };
        self.previous_raw = Some(raw);
        if !(-60.0..=56.0).contains(&raw) {
            return Reading::OutOfRange;
        }
        if self.repeated >= 18 {
            return Reading::Repeated;
        }
        if previous.is_some_and(|x| (raw - x).abs() > 15.0) {
            return Reading::Jump;
        }
        self.previous_used = Some(raw);
        Reading::Use(raw)
    }
}

/// Only explicitly recognized sources of measurements. New sources require review.
/// Rain totals from GHCNh are handled separately by the rain reader.
pub fn thermometer(source: &str) -> bool {
    matches!(
        source,
        "isd_lite" | "ghcnh" | "metar" | "synop" | "dwd_poi" | "metno_blindern" | "metno"
    )
}

/// The calendar itself is checked by the archive reader. This accumulator
/// makes the result insensitive to the order of duplicate reports.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum HourlyReading {
    #[default]
    Missing,
    Measured(f32),
    Conflict,
}
impl HourlyReading {
    pub fn add(&mut self, v: f32) {
        if v.is_finite() {
            *self = match *self {
                Self::Missing => Self::Measured(v),
                Self::Measured(x) if x == v => *self,
                _ => Self::Conflict,
            };
        }
    }
    pub fn value(self) -> Option<f32> {
        match self {
            Self::Measured(v) => Some(v),
            _ => None,
        }
    }
}
