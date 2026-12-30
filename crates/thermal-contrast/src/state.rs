use super::{Error, Hour, MAX_LEAD, PROVIDERS};
use std::array::from_fn;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    Recorded,
    #[cfg(feature = "research")]
    Nominal,
}

#[derive(Clone, Copy, Debug)]
pub struct Stamp {
    pub station: u32,
    pub issued: Hour,
    pub valid: Hour,
}

impl Stamp {
    pub fn lead(self) -> Result<u8, Error> {
        match self.valid.checked_sub(self.issued) {
            Some(h @ 1..=72) => Ok(((h - 1) / 24 + 1) as u8),
            _ => Err(Error::BadLead),
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Weather {
    pub(crate) t: f64,
    pub(crate) d: f64,
}

impl Weather {
    /// Magnus approximation over liquid water. This is a predictor coordinate even below
    /// freezing, not an observation of saturation over ice.
    pub fn new(temperature_c: f64, humidity_pct: f64) -> Result<Self, Error> {
        if !(-80.0..=65.0).contains(&temperature_c) || !(0.01..=100.0).contains(&humidity_pct) {
            return Err(Error::BadReading);
        }
        let (a, b) = (17.625, 243.04);
        let alpha = (humidity_pct / 100.0).ln() + (a * temperature_c) / (b + temperature_c);
        let d = (b * alpha / (a - alpha)).min(temperature_c);
        Ok(Self { t: temperature_c, d })
    }
    pub fn dew_point(self) -> f64 {
        self.d
    }
    pub fn temperature(self) -> f64 {
        self.t
    }
}

/// A published forecast for a particular station and valid hour. Round availability UP
/// to whole hours if the publication clock is more precise.
#[derive(Clone, Copy, Debug)]
pub struct Source {
    pub station: u32,
    pub valid: Hour,
    pub available: Hour,
    pub weather: Weather,
}

#[derive(Clone, Copy, Debug)]
pub struct Panel {
    pub(crate) stamp: Stamp,
    pub(crate) mode: Mode,
    pub(crate) anchor: f64,
    weather: [Option<Weather>; PROVIDERS],
    late: u8,
}

impl Panel {
    /// Build the operational input. Late members are explicitly counted and excluded.
    pub fn recorded(
        stamp: Stamp,
        anchor_c: f64,
        anchor_available: Hour,
        sources: [Option<Source>; PROVIDERS],
    ) -> Result<Self, Error> {
        stamp.lead()?;
        if !(-100.0..=75.0).contains(&anchor_c) {
            return Err(Error::BadReading);
        }
        if anchor_available > stamp.issued {
            return Err(Error::LateAnchor);
        }
        let mut weather = [None; PROVIDERS];
        let mut late = 0;
        for (i, member) in sources.into_iter().enumerate() {
            if let Some(m) = member {
                if m.station != stamp.station || m.valid != stamp.valid {
                    return Err(Error::MismatchedKey);
                }
                if m.available > stamp.issued {
                    late += 1;
                } else {
                    weather[i] = Some(m.weather);
                }
            }
        }
        Ok(Self {
            stamp,
            mode: Mode::Recorded,
            anchor: anchor_c,
            weather,
            late,
        })
    }
    /// Historical research only. The nominal clock is persisted in the model.
    #[cfg(feature = "research")]
    pub fn nominal(stamp: Stamp, anchor_c: f64, weather: [Option<Weather>; PROVIDERS]) -> Result<Self, Error> {
        stamp.lead()?;
        if !(-100.0..=75.0).contains(&anchor_c) {
            return Err(Error::BadReading);
        }
        Ok(Self {
            stamp,
            mode: Mode::Nominal,
            anchor: anchor_c,
            weather,
            late: 0,
        })
    }
    pub fn late(self) -> u8 {
        self.late
    }
    pub fn stamp(&self) -> Stamp {
        self.stamp
    }
    pub fn anchor(&self) -> f64 {
        self.anchor
    }
    pub fn source_count(&self) -> usize {
        self.weather.iter().flatten().count()
    }
    pub fn without(&self, index: usize) -> Result<Self, Error> {
        let mut reduced = *self;
        *reduced.weather.get_mut(index).ok_or(Error::InvalidParameters)? = None;
        Ok(reduced)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Report {
    pub station: u32,
    pub valid: Hour,
    pub available: Hour,
    pub temperature: f64,
    pub dew_point: Option<f64>,
}

impl Report {
    pub(crate) fn check(&self, stamp: Stamp, as_of: Hour) -> Result<(), Error> {
        if self.station != stamp.station || self.valid != stamp.valid {
            return Err(Error::MismatchedKey);
        }
        if self.available < self.valid {
            return Err(Error::ImpossibleClock);
        }
        if self.available > as_of {
            return Err(Error::FutureReport);
        }
        if !(-90.0..=65.0).contains(&self.temperature)
            || self
                .dew_point
                .is_some_and(|d| !(-110.0..=self.temperature + 0.5).contains(&d))
        {
            return Err(Error::BadReading);
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct Statistic {
    mass: f64,
    sum: f64,
}
impl Statistic {
    fn add(&mut self, decay: f64, value: Option<f64>) {
        self.mass *= decay;
        self.sum *= decay;
        if let Some(v) = value {
            self.mass += 1.;
            self.sum += v.clamp(-8., 8.);
        }
    }
    fn mean(&self, decay: f64, prior: f64) -> f64 {
        self.sum * decay / (self.mass * decay + prior)
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct PairMemory {
    slow: [Statistic; 2],
    fast: [Statistic; 2],
}

/// One station, one lead and a single clock convention. It is safe to clone a state
/// before issuing a batch. No placeholder labels are required for missing reports.
#[derive(Clone, Debug)]
pub struct History {
    station: u32,
    lead: u8,
    mode: Mode,
    last_valid: Option<Hour>,
    newest: Option<Hour>,
    sources: [PairMemory; PROVIDERS],
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Corrected {
    pub raw: Weather,
    pub slow: [f64; 2],
    pub fast: [f64; 2],
}

#[derive(Clone, Copy, Debug)]
pub struct Case {
    pub(crate) stamp: Stamp,
    pub(crate) mode: Mode,
    pub(crate) anchor: f64,
    pub(crate) corrected: [Option<Corrected>; PROVIDERS],
}
impl Case {
    pub fn stamp(&self) -> Stamp {
        self.stamp
    }
    pub fn anchor(&self) -> f64 {
        self.anchor
    }
    pub fn members(&self) -> usize {
        self.corrected.iter().flatten().count()
    }
    pub fn without(&self, index: usize) -> Result<Self, Error> {
        let mut out = *self;
        *out.corrected.get_mut(index).ok_or(Error::InvalidParameters)? = None;
        Ok(out)
    }
}

fn fades(hours: Hour) -> (f64, f64) {
    ((-(hours as f64) / (30. * 24.)).exp2(), (-(hours as f64) / 6.).exp2())
}

impl History {
    pub fn new(station: u32, lead: u8, mode: Mode) -> Result<Self, Error> {
        if !(1..=MAX_LEAD).contains(&lead) {
            return Err(Error::BadLead);
        }
        Ok(Self {
            station,
            lead,
            mode,
            last_valid: None,
            newest: None,
            sources: [PairMemory::default(); PROVIDERS],
        })
    }
    fn check(&self, p: &Panel) -> Result<(), Error> {
        if self.mode != p.mode {
            return Err(Error::MixedClocks);
        }
        if self.station != p.stamp.station || self.lead != p.stamp.lead()? {
            return Err(Error::MismatchedKey);
        }
        Ok(())
    }
    /// Record only a report already available. Source errors are prediction minus observation.
    pub fn observe(&mut self, p: &Panel, report: Report, as_of: Hour) -> Result<(), Error> {
        self.check(p)?;
        report.check(p.stamp, as_of)?;
        if self.last_valid.is_some_and(|last| report.valid <= last) {
            return Err(Error::RepeatedReport);
        }
        let age = report
            .valid
            .checked_sub(self.last_valid.unwrap_or(report.valid))
            .ok_or(Error::ImpossibleClock)?;
        let (slow, fast) = fades(age);
        for (memory, weather) in self.sources.iter_mut().zip(p.weather) {
            let errors = [
                weather.map(|w| w.t - report.temperature),
                weather.zip(report.dew_point).map(|(w, d)| w.d - d),
            ];
            for (k, e) in errors.into_iter().enumerate() {
                memory.slow[k].add(slow, e);
                memory.fast[k].add(fast, e);
            }
        }
        self.last_valid = Some(report.valid);
        self.newest = Some(report.available.max(self.newest.unwrap_or(report.available)));
        Ok(())
    }
    /// Produce an immutable example without access to its future outcome.
    pub fn case(&self, p: &Panel) -> Result<Case, Error> {
        self.check(p)?;
        if self.newest.is_some_and(|h| h > p.stamp.issued) {
            return Err(Error::FutureReport);
        }
        let age = p
            .stamp
            .issued
            .checked_sub(self.last_valid.unwrap_or(p.stamp.issued))
            .ok_or(Error::ImpossibleClock)?;
        let (slow, fast) = fades(age);
        let corrected = from_fn(|i| {
            p.weather[i].map(|raw| {
                let m = self.sources[i];
                Corrected {
                    raw,
                    slow: from_fn(|j| m.slow[j].mean(slow, 24.)),
                    fast: from_fn(|j| m.fast[j].mean(fast, 3.)),
                }
            })
        });
        Ok(Case {
            stamp: p.stamp,
            mode: p.mode,
            anchor: p.anchor,
            corrected,
        })
    }
}
