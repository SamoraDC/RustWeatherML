//! Features for the daily maximum and minimum.
//!
//! The peak of an hourly forecast is systematically too low (each hour is an
//! average guess), so the extremes get their own models on top of the hourly one.

use super::{hourly::Hourly, mean};
use crate::{
    clock::local_date,
    data::{
        open_meteo::MODELS, vintage::Window, CitySeries, CLOUD, DEW, GUST, LEADS, N_MODELS, PRESSURE, RADIATION, WIND,
        WIND_DIR,
    },
    models::workshop::Estimate,
};
use chrono::{NaiveDate, Timelike};
use chrono_tz::Tz;
use std::{f32::consts::TAU, ops::Range};

/// Forecast hours that must be present for a day's extremes to be trusted.
pub const MIN_HOURS: usize = 20;
/// Availability of a reported extreme. Stations silent overnight can miss the actual minimum.
/// A stricter complete-report mask is required for full-day scientific verification.
const MIN_REPORTS: usize = 17;
const ICON: usize = 2;

pub const N: usize = 28 + N_MODELS;

pub fn names() -> Vec<String> {
    let own = [
        "lead",
        "city",
        "base",
        "amplitude",
        "spread_day",
        "spread_night",
        "cloud_day",
        "cloud_night",
        "radiation_sum",
        "radiation_max",
        "wind_day",
        "wind_night",
        "wind_u",
        "wind_v",
        "dew_gap_day",
        "dew_gap_night",
        "dp24",
        "gust_max",
        "season_sin",
        "season_cos",
        "lat",
        "elevation",
        "bias_3d",
        "bias_7d",
        "bias_28d",
        "last_observed",
        "normal_28d",
        "mean_gap",
    ];
    own.iter()
        .map(|s| s.to_string())
        .chain(MODELS.iter().map(|m| format!("d_{}", m.key)))
        .collect()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Extreme {
    Max,
    Min,
}

impl Extreme {
    pub const BOTH: [Extreme; 2] = [Extreme::Max, Extreme::Min];

    /// The largest or smallest finite value, or NaN when fewer than `min` exist.
    pub fn of(self, values: impl Iterator<Item = f32>, min: usize) -> f32 {
        let (mut best, mut n) = (f32::NAN, 0);
        for v in values.filter(|v| !v.is_nan()) {
            n += 1;
            best = match self {
                Extreme::Max => best.max(v),
                Extreme::Min => best.min(v),
            };
        }
        if n >= min {
            best
        } else {
            f32::NAN
        }
    }
}

/// One local calendar day and the grid positions it covers.
#[derive(Debug, Clone)]
pub struct Day {
    pub date: NaiveDate,
    pub hours: Range<usize>,
}

impl Day {
    /// Both endpoints are local midnights. A clock change can yield 23 or 25 valid hours.
    pub fn complete(&self, series: &CitySeries, tz: Tz) -> bool {
        let midnight = |i| crate::clock::to_local(series.hour(i), tz).hour() == 0;
        (23..=25).contains(&self.hours.len()) && midnight(self.hours.start) && midnight(self.hours.end)
    }
    pub fn reports(&self, series: &CitySeries) -> usize {
        series.obs[self.hours.clone()]
            .iter()
            .filter(|o| o.temp.is_finite())
            .count()
    }
}

/// Splits the grid at local midnight.
pub fn local_days(series: &CitySeries, tz: Tz) -> Vec<Day> {
    let mut days: Vec<Day> = Vec::new();
    for i in 0..series.len() {
        let date = local_date(series.hour(i), tz);
        match days.last_mut() {
            Some(day) if day.date == date => day.hours.end = i + 1,
            _ => days.push(Day { date, hours: i..i + 1 }),
        }
    }
    days
}

/// What the station measured over a whole day; NaN when too few hours were reported.
#[derive(Debug, Clone, Copy)]
pub struct Truth {
    pub max: f32,
    pub min: f32,
}

impl Truth {
    pub fn measured(series: &CitySeries, hours: Range<usize>) -> Self {
        let [max, min] = Extreme::BOTH.map(|side| {
            let reports = series.obs[hours.clone()].iter().map(|o| o.temp);
            side.of(reports, MIN_REPORTS)
        });
        Self { max, min }
    }

    pub fn of(&self, side: Extreme) -> f32 {
        match side {
            Extreme::Max => self.max,
            Extreme::Min => self.min,
        }
    }
}

pub struct Row {
    /// Extreme of the hourly forecast, corrected by the daily model.
    pub base: f32,
    pub x: [f32; N],
}

pub struct Daily<'a> {
    hourly: &'a Hourly<'a>,
    /// Hourly temperature forecast, `[hour][lead]`.
    forecast: &'a [[Estimate; LEADS]],
    days: Vec<Day>,
    truth: Vec<Truth>,
    /// Local hour of each grid position.
    clock: Vec<u32>,
    captured: bool,
}

impl<'a> Daily<'a> {
    pub fn new(hourly: &'a Hourly<'a>, forecast: &'a [[Estimate; LEADS]]) -> Self {
        let (series, tz) = (hourly.series(), hourly.station().tz);
        let days = local_days(series, tz);
        let truth = days
            .iter()
            .map(|day| Truth::measured(series, day.hours.clone()))
            .collect();
        let clock = (0..series.len())
            .map(|i| crate::clock::to_local(series.hour(i), tz).hour())
            .collect();
        Self {
            hourly,
            forecast,
            days,
            truth,
            clock,
            captured: false,
        }
    }

    /// The caller bounded every input by a single live receipt time.
    pub(crate) fn issued(hourly: &'a Hourly<'a>, forecast: &'a [[Estimate; LEADS]]) -> Self {
        let mut out = Self::new(hourly, forecast);
        out.captured = true;
        out
    }
    fn window(&self, day: usize, lead: usize) -> Window {
        Window::new(self.days[day].hours.start, lead, self.captured)
    }
    pub fn days(&self) -> &[Day] {
        &self.days
    }

    pub fn city(&self) -> usize {
        self.hourly.city()
    }

    /// A calendar-day forecast under the common nominal horizon band.
    /// The 25th hour, when present, must use an older archived age.
    pub fn hours(&self, day: usize, lead: usize) -> Vec<Estimate> {
        let w = self.window(day, lead);
        self.days[day]
            .hours
            .clone()
            .map(|i| {
                w.column(i).map_or(
                    Estimate {
                        value: f32::NAN,
                        spread: f32::NAN,
                    },
                    |a| self.forecast[i][a],
                )
            })
            .collect()
    }

    pub fn truth(&self, day: usize) -> Truth {
        self.truth[day]
    }

    /// The baseline and fitted extreme must use exactly the same ages.
    fn extreme_by(&self, day: usize, lead: usize, side: Extreme, value: impl Fn(usize, usize) -> f32) -> f32 {
        let w = self.window(day, lead);
        let span = self.days[day].hours.clone();
        if span.is_empty() || w.column(span.end - 1).is_none() {
            return f32::NAN;
        }
        side.of(span.map(|i| value(i, w.column(i).unwrap())), MIN_HOURS)
    }
    pub fn guess(&self, day: usize, lead: usize, side: Extreme) -> f32 {
        self.extreme_by(day, lead, side, |i, a| self.forecast[i][a].value)
    }
    pub fn unadjusted(&self, day: usize, lead: usize, side: Extreme) -> f32 {
        self.extreme_by(day, lead, side, |i, a| self.hourly.mean(i, a))
    }

    pub fn row(&self, day: usize, lead: usize, side: Extreme) -> Option<Row> {
        let series = self.hourly.series();
        let hours = || self.days[day].hours.clone();
        let base = self.guess(day, lead, side);
        if base.is_nan() {
            return None;
        }
        let plan = self.window(day, lead);
        let age = |i: usize| plan.column(i).expect("window checked by guess");
        let daytime = |i: &usize| (9..=17).contains(&self.clock[*i]);
        let average = |light: bool, f: &dyn Fn(usize) -> f32| mean(hours().filter(|i| daytime(i) == light).map(f), 1);
        let phys = |k: usize| move |i: usize| series.phys[i][age(i)][k];
        let dew_gap = |i: usize| series.temp[i][age(i)][ICON] - series.phys[i][age(i)][DEW];
        let wind = |sine: bool| {
            average(true, &|i| {
                let direction = series.phys[i][age(i)][WIND_DIR].to_radians();
                -series.phys[i][age(i)][WIND] * if sine { direction.sin() } else { direction.cos() }
            })
        };
        let pressure_change = mean(
            hours().map(|i| {
                i.checked_sub(24).map_or(f32::NAN, |j| {
                    series.phys[i][age(i)][PRESSURE] - series.phys[j][age(j)][PRESSURE]
                })
            }),
            1,
        );
        let radiation: Vec<f32> = hours().map(phys(RADIATION)).collect();

        // Use the earliest nominal issue in this local day. The previous local date can
        // still be open then, including at DST transitions. Do not use its final extreme.
        let station = self.hourly.station();
        let issue = series.hour(self.days[day].hours.start) - 24 * (lead as i64 + 1);
        let lag = station.report_lag().max(series.report_delay());
        let past = |n: usize| {
            (0..day)
                .rev()
                .filter(move |&d| {
                    let part = &self.days[d];
                    series.hour(part.hours.end - 1) + lag as i64 <= issue && part.complete(series, station.tz)
                })
                .take(n)
        };
        let bias = |n: usize| {
            mean(
                past(n).map(|d| self.truth[d].of(side) - self.guess(d, 0, side)),
                (n / 4).max(2),
            )
        };
        let observed = |n: usize, min: usize| mean(past(n).map(|d| self.truth[d].of(side)), min);

        let (_, season) = self.hourly.sun(self.days[day].hours.start);
        let (top, bottom) = (self.guess(day, lead, Extreme::Max), self.guess(day, lead, Extreme::Min));

        let mut x = [f32::NAN; N];
        x[..28].copy_from_slice(&[
            (lead + 1) as f32,
            self.hourly.city() as f32,
            base,
            top - bottom,
            average(true, &|i| self.hourly.spread(i, age(i))),
            average(false, &|i| self.hourly.spread(i, age(i))),
            average(true, &phys(CLOUD)),
            average(false, &phys(CLOUD)),
            mean(radiation.iter().copied(), 1) * radiation.len() as f32,
            Extreme::Max.of(radiation.iter().copied(), 1),
            average(true, &phys(WIND)),
            average(false, &phys(WIND)),
            wind(true),
            wind(false),
            average(true, &dew_gap),
            average(false, &dew_gap),
            pressure_change,
            Extreme::Max.of(hours().map(phys(GUST)), 1),
            (season * TAU).sin(),
            (season * TAU).cos(),
            station.lat as f32,
            station.elevation_m as f32,
            bias(3),
            bias(7),
            bias(28),
            observed(1, 1) - base,
            observed(28, 7) - base,
            mean(hours().map(|i| self.forecast[i][age(i)].value), 1) - base,
        ]);
        for (m, cell) in x[28..].iter_mut().enumerate() {
            *cell = side.of(hours().map(|i| series.temp[i][age(i)][m]), MIN_HOURS) - base;
        }
        Some(Row { base, x })
    }
}
