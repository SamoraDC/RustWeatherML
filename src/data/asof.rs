//! Recorded availability for a single physical variable (temperature).
//!
//! Store every source revision. Never infer the publication time from the model run.
//! UTC seconds are retained until the caller explicitly requests an hourly interface.
//! The historical "previous day" research arrays do not populate this store.
use crate::clock::Hour;
use std::collections::BTreeMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct Second(pub i64);

impl Second {
    pub fn from_hour(h: Hour) -> Option<Self> {
        h.checked_mul(3600).map(Self)
    }
    pub fn first_whole_hour(self) -> Hour {
        self.0.div_euclid(3600) + i64::from(self.0.rem_euclid(3600) != 0)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Source {
    /// Provider and processing edition must be stable. This channel is never truth.
    Forecast(u16),
    /// Use a distinct identity for each measurement installation.
    Instrument(u16),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct Key {
    pub station: u32,
    pub source: Source,
    pub valid: Hour,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Version {
    pub key: Key,
    /// Actual measurement or model initialization.
    pub origin: Second,
    /// Publication by the upstream provider.
    pub released: Second,
    /// First reception of this exact edition by our system.
    pub received: Second,
    pub revision: u32,
    /// An absent value is a retraction, not permission to use an earlier edition.
    pub celsius: Option<f64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    BadOrder,
    BadTime,
    BadValue,
    Conflict,
    NotInstrument,
    NotForecast,
    Unverified,
}

impl Version {
    fn validate(self) -> Result<(), Error> {
        let valid = Second::from_hour(self.key.valid).ok_or(Error::BadTime)?;
        if !(self.origin <= self.released && self.released <= self.received) {
            return Err(Error::BadOrder);
        }
        match self.key.source {
            Source::Forecast(_) if self.origin >= valid => return Err(Error::BadTime),
            // Same convention as METAR: closest instant within 20 minutes.
            Source::Instrument(_) if self.origin.0.abs_diff(valid.0) > 1200 => return Err(Error::BadTime),
            _ => (),
        }
        if self.celsius.is_some_and(|x| !(-100.0..=80.0).contains(&x)) {
            return Err(Error::BadValue);
        }
        Ok(())
    }
    fn rank(self) -> (Second, u32) {
        (self.origin, self.revision)
    }
}

#[derive(Debug, Clone, Default)]
pub struct Archive {
    entries: BTreeMap<Key, Vec<Version>>,
}

impl Archive {
    /// Reject ambiguity at ingest. Repeated downloads never move an edition back in time.
    pub fn record(&mut self, v: Version) -> Result<(), Error> {
        v.validate()?;
        let records = self.entries.entry(v.key).or_default();
        if let Some(old) = records.iter().find(|item| item.rank() == v.rank()) {
            return if *old == v { Ok(()) } else { Err(Error::Conflict) };
        }
        records.push(v);
        Ok(())
    }

    /// A delayed older cycle cannot overwrite a newer, already received one.
    /// Valid time also bounds the use of forecasts for historical verification.
    pub fn available(&self, key: Key, at: Second) -> Option<Version> {
        let valid = Second::from_hour(key.valid)?;
        self.entries
            .get(&key)?
            .iter()
            .copied()
            .filter(|v| {
                v.received <= at
                    && match key.source {
                        Source::Forecast(_) => v.received < valid,
                        Source::Instrument(_) => valid <= at,
                    }
            })
            .max_by_key(|v| {
                // Forecasts prefer the newest initialization. Thermometers prefer
                // the nearest timestamp, with the earlier one winning ties.
                // A retraction wins over the corresponding original in both.
                let origin = i128::from(v.origin.0);
                match key.source {
                    Source::Forecast(_) => (0, origin, v.revision),
                    Source::Instrument(_) => (-(origin - i128::from(valid.0)).abs(), -origin, v.revision),
                }
            })
            .filter(|v| v.celsius.is_some())
    }

    /// Verified label available strictly before the start of the embargo.
    /// The first excluded observation must not enter by way of a rounded timestamp.
    pub fn label(&self, key: Key, stop: Second) -> Result<f64, Error> {
        if !matches!(key.source, Source::Instrument(_)) {
            return Err(Error::NotInstrument);
        }
        let cutoff = Second(stop.0.checked_sub(1).ok_or(Error::BadTime)?);
        self.available(key, cutoff)
            .and_then(|v| v.celsius)
            .ok_or(Error::Unverified)
    }

    pub fn bridge_guide(&self, key: Key, issue: Hour, scale: f64) -> Result<thermal_bridge::Guide, Error> {
        if !matches!(key.source, Source::Forecast(_)) {
            return Err(Error::NotForecast);
        }
        if !(scale > 0. && scale <= 50.) {
            return Err(Error::BadValue);
        }
        let v = self
            .available(key, Second::from_hour(issue).ok_or(Error::BadTime)?)
            .ok_or(Error::Unverified)?;
        let received = v.received.first_whole_hour();
        if received >= key.valid {
            return Err(Error::BadTime);
        }
        Ok(thermal_bridge::Guide {
            station: key.station,
            valid: key.valid,
            made: v.released.first_whole_hour(),
            received,
            celsius: v.celsius.ok_or(Error::Unverified)?,
            scale,
        })
    }

    pub fn bridge_report(&self, key: Key, issue: Hour) -> Result<thermal_bridge::Observation, Error> {
        if !matches!(key.source, Source::Instrument(_)) {
            return Err(Error::NotInstrument);
        }
        let v = self
            .available(key, Second::from_hour(issue).ok_or(Error::BadTime)?)
            .ok_or(Error::Unverified)?;
        Ok(thermal_bridge::Observation {
            station: key.station,
            valid: key.valid,
            received: v.received.first_whole_hour().max(key.valid),
            celsius: v.celsius.ok_or(Error::Unverified)?,
        })
    }
}
