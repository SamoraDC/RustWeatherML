//! Inputs: numerical weather prediction (NWP) models and station readings,
//! aligned on one gap-free hourly grid per city.

pub mod asof;
pub mod http;
pub mod observations;
pub mod open_meteo;
pub mod quality;
pub mod vintage;

use crate::clock::Hour;
use observations::Obs;

/// Forecast ages used everywhere: one, two and three days ahead.
pub const LEADS: usize = 3;
pub const N_MODELS: usize = open_meteo::MODELS.len();
pub const N_PHYS: usize = open_meteo::PHYS.len();

// Positions inside `CitySeries::phys`, matching `open_meteo::PHYS`.
pub const DEW: usize = 0;
pub const CLOUD: usize = 1;
pub const WIND: usize = 2;
pub const WIND_DIR: usize = 3;
pub const GUST: usize = 4;
pub const PRESSURE: usize = 5;
pub const RADIATION: usize = 6;
pub const CAPE: usize = 7;
pub const GFS_CLOUD: usize = 8;

/// Everything known about one city, one slot per hour. Missing values are NaN.
///
/// Because the grid has no gaps, "24 positions back" is always "24 hours ago".
/// Version 2 shifted table rows instead, so its targets jumped across missing
/// months and the resulting fake bias was then added to every forecast.
#[derive(Debug, Clone)]
pub struct CitySeries {
    pub start: Hour,
    /// Minimum age of a report at nominal issue, in hours. Zero is historical replay only.
    report_delay: u8,
    /// Temperature, `[hour][lead][model]`, °C.
    pub temp: Vec<[[f32; N_MODELS]; LEADS]>,
    /// Precipitation in the preceding hour, `[hour][lead][model]`, mm.
    pub precip: Vec<[[f32; N_MODELS]; LEADS]>,
    /// Physical drivers, `[hour][lead][variable]`.
    pub phys: Vec<[[f32; N_PHYS]; LEADS]>,
    pub obs: Vec<Obs>,
}

impl CitySeries {
    pub fn new(start: Hour, len: usize) -> Self {
        Self {
            start,
            report_delay: 0,
            temp: vec![[[f32::NAN; N_MODELS]; LEADS]; len],
            precip: vec![[[f32::NAN; N_MODELS]; LEADS]; len],
            phys: vec![[[f32::NAN; N_PHYS]; LEADS]; len],
            obs: vec![Obs::MISSING; len],
        }
    }

    /// A deliberately delayed query cannot read reports that arrived in the last few hours.
    pub fn with_report_delay(mut self, hours: u8) -> Self {
        assert!(hours <= 24, "at most a day of historical delivery stress");
        self.report_delay = hours;
        self
    }

    pub fn report_delay(&self) -> usize {
        usize::from(self.report_delay)
    }

    /// Materialize an upper-exclusive slice. The first excluded hour is never copied, even for warm-up.
    pub fn before(&self, until: Hour) -> Self {
        let end = until
            .checked_sub(self.start)
            .and_then(|n| usize::try_from(n).ok())
            .filter(|&n| n <= self.len())
            .expect("upper bound on the grid");
        Self {
            start: self.start,
            report_delay: self.report_delay,
            temp: self.temp[..end].to_vec(),
            precip: self.precip[..end].to_vec(),
            phys: self.phys[..end].to_vec(),
            obs: self.obs[..end].to_vec(),
        }
    }

    pub fn len(&self) -> usize {
        self.obs.len()
    }

    pub fn is_empty(&self) -> bool {
        self.obs.is_empty()
    }

    pub fn index(&self, hour: Hour) -> Option<usize> {
        usize::try_from(hour.checked_sub(self.start)?)
            .ok()
            .filter(|&i| i < self.len())
    }

    pub fn hour(&self, index: usize) -> Hour {
        self.start + index as Hour
    }

    /// The same city as seen by a download that starts at `hour`.
    pub fn since(&self, hour: Hour) -> Self {
        let first = self.index(hour).expect("the hour is on the grid");
        Self {
            start: hour,
            report_delay: self.report_delay,
            temp: self.temp[first..].to_vec(),
            precip: self.precip[first..].to_vec(),
            phys: self.phys[first..].to_vec(),
            obs: self.obs[first..].to_vec(),
        }
    }
}
