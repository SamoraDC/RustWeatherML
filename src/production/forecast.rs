//! Turns aligned inputs and the trained bundle into the published forecast.

use crate::{
    clock::{hour_of, to_local, to_utc, Hour},
    data::{
        observations::{Reading, Sky},
        CitySeries, CLOUD, GFS_CLOUD, LEADS,
    },
    features::{
        daily::{Daily, Extreme},
        hourly::Hourly,
        mean,
        rain::{Outcome, Rain},
    },
    models::{bundle::Bundle, nowcast::REACH, paths::Paths, workshop::Estimate},
    stations::{Station, STATIONS},
};
use chrono::{DateTime, Days, SecondsFormat, Timelike, Utc};
use serde::{Deserialize, Serialize};
use std::ops::Range;

pub const SCHEMA: u32 = 3;
/// Hours published per city.
pub const HORIZON: usize = 24 * LEADS;
/// Calendar days published per city, today included.
pub const DAYS: u64 = 3;
/// Hours covered by each value of `HourlyForecast::rain_3h`.
pub const SLOT: usize = 3;
/// Chance of thunder from which a day is called stormy. On the hold-out this caught 62 % of the
/// stormy days in Brazil one day ahead, and 59 % of the warnings came true. The balance is almost
/// the same anywhere between 0.2 and 0.35; the upper end has fewer false alarms.
pub const STORMY: f64 = 0.35;
/// Chance of rain from which a day is drawn as rainy, and from which it is not drawn as sunny.
const RAINY: f64 = 0.5;
const UNSETTLED: f64 = 0.3;
/// A station reading older than this is no longer "now".
const FRESH_MINUTES: i64 = 180;

/// Everything known when the forecast is issued.
pub struct Inputs {
    pub issue: DateTime<Utc>,
    /// One grid per station, in `STATIONS` order.
    pub series: Vec<CitySeries>,
    pub latest: Vec<Option<Reading>>,
    /// Human-readable notes about sources that failed in this run.
    pub problems: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Forecast {
    pub schema_version: u32,
    pub generated_at_utc: String,
    /// Last day of data the models were trained on.
    pub trained_through: String,
    pub problems: Vec<String>,
    pub cities: Vec<CityForecast>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CityForecast {
    pub city: String,
    pub label: String,
    pub country_code: String,
    pub flag: String,
    pub timezone: String,
    pub station: String,
    pub now: Option<Now>,
    /// Whether the station reported any rain in the last 24 hours.
    pub rained_24h: Option<bool>,
    /// Station temperature over the last 24 full hours, oldest first.
    pub measured_c: Vec<Option<f64>>,
    pub daily: Vec<DayForecast>,
    pub hourly: HourlyForecast,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Now {
    pub local_time: String,
    pub temperature_c: f64,
    /// True when it comes from the station, false when it is the model's estimate.
    pub measured: bool,
    pub humidity_pct: Option<f64>,
    pub condition: Condition,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct DayForecast {
    /// Local calendar date.
    pub date: String,
    pub max_c: Option<f64>,
    pub max_low_c: Option<f64>,
    pub max_high_c: Option<f64>,
    pub min_c: Option<f64>,
    pub min_low_c: Option<f64>,
    pub min_high_c: Option<f64>,
    /// Chance of any rain at the station during the day (for today: during what is left of it).
    pub rain_probability: Option<f64>,
    /// Chance of a thunderstorm being reported at the station.
    pub thunder_probability: Option<f64>,
    /// Mean of the NWP models.
    pub rain_mm: Option<f64>,
    pub condition: Condition,
}

/// One value per hour, starting at `first_hour_utc`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HourlyForecast {
    pub first_hour_utc: String,
    pub temperature_c: Vec<Option<f64>>,
    /// 80 % range.
    pub low_c: Vec<Option<f64>>,
    pub high_c: Vec<Option<f64>>,
    /// Chance of rain in each three-hour slot, the first one starting at `first_hour_utc`.
    pub rain_3h: Vec<Option<f64>>,
    /// Uncorrected mean of the NWP models, kept for verification.
    pub models_mean_c: Vec<Option<f64>>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Condition {
    Clear,
    PartlyCloudy,
    Cloudy,
    Rain,
    Thunderstorm,
    Snow,
    #[default]
    Unknown,
}

/// Rounds to one decimal; NaN becomes `None`.
fn tenth(value: f32) -> Option<f64> {
    (!value.is_nan()).then(|| (f64::from(value) * 10.0).round() / 10.0)
}

/// Same for a chance, with two decimals.
fn percent(chance: f32) -> Option<f64> {
    (!chance.is_nan()).then(|| (f64::from(chance) * 100.0).round() / 100.0)
}

fn stamp(time: DateTime<Utc>) -> String {
    time.to_rfc3339_opts(SecondsFormat::Secs, true)
}

pub fn build(bundle: &Bundle, inputs: &Inputs) -> Forecast {
    let paths = bundle.workshop.paths();
    let cities = STATIONS
        .iter()
        .enumerate()
        .map(|(id, station)| {
            city(
                bundle,
                &paths,
                id,
                station,
                &inputs.series[id],
                inputs.latest[id].as_ref(),
                inputs.issue,
            )
        })
        .collect();
    Forecast {
        schema_version: SCHEMA,
        generated_at_utc: stamp(inputs.issue),
        trained_through: bundle.trained_through.clone(),
        problems: inputs.problems.clone(),
        cities,
    }
}

/// The state of one city's forecast while it is being assembled.
struct Outlook<'a> {
    bundle: &'a Bundle,
    paths: &'a [Paths; LEADS],
    series: &'a CitySeries,
    features: &'a Hourly<'a>,
    rain: &'a Rain<'a>,
    /// Forecast `[hour][lead]`, before the last report is taken into account.
    hourly: &'a [[Estimate; LEADS]],
    /// Errors of the day-ahead forecasts, by position. NaN without a report.
    errors: &'a [f32],
    issue: Hour,
    /// Position of the newest hourly observation.
    newest: Option<usize>,
    /// Position of the newest hour for which the station told whether it rained.
    last_report: Option<usize>,
}

impl Outlook<'_> {
    fn lead(&self, i: usize) -> usize {
        (((self.series.hour(i) - self.issue).max(1) - 1) / 24).min(LEADS as i64 - 1) as usize
    }

    /// Temperature at position `i` and one standard deviation of its error, knowing the last reports.
    fn hour(&self, i: usize) -> Estimate {
        let Estimate { value, spread } = self.hourly[i][self.lead(i)];
        let (shift, left) = match self.newest.filter(|last| *last <= i) {
            Some(last) => (self.bundle.nowcast).after(self.errors, last, self.features.sun(last).0 as usize, i - last),
            None => (0.0, 1.0),
        };
        Estimate {
            value: value + shift,
            spread: spread * left,
        }
    }

    /// 80 % range of the temperature at position `i`.
    fn range(&self, i: usize) -> [f32; 2] {
        let Estimate { value, spread } = self.hour(i);
        let reach = self.bundle.workshop.school.reach[self.lead(i)] * spread;
        [value - reach, value + reach]
    }

    /// Chances of rain and thunder in a window that is still ahead.
    fn chance(&self, window: Range<usize>) -> Option<Outcome> {
        let lead = self.lead(window.start + window.len() / 2);
        match self.last_report {
            Some(last) if window.len() <= SLOT => self.bundle.chances.after(last, self.rain, window, lead),
            _ => self.bundle.chances.of(self.rain, window, lead),
        }
    }

    /// Icon for a day, from the hours that are still ahead.
    fn condition(&self, window: Range<usize>, chance: Outcome, max: f32) -> Condition {
        // Compared as published, so that the icon never contradicts the number next to it.
        let reaches = |chance: f32, limit: f64| percent(chance).is_some_and(|p| p >= limit);
        if reaches(chance.thunder, STORMY) {
            return Condition::Thunderstorm;
        }
        if reaches(chance.rain, RAINY) {
            return if max <= 2.0 { Condition::Snow } else { Condition::Rain };
        }
        let cover = |i: usize| {
            let phys = &self.series.phys[i][self.lead(i)];
            mean([phys[CLOUD], phys[GFS_CLOUD]].into_iter(), 1)
        };
        let daytime = window
            .clone()
            .filter(|&i| (6.0..18.0).contains(&self.features.sun(i).0));
        let cover = match mean(daytime.map(cover), 1) {
            v if v.is_nan() => mean(window.map(cover), 1),
            v => v,
        };
        match cover {
            c if c.is_nan() => Condition::Unknown,
            c if c < 30.0 && !reaches(chance.rain, UNSETTLED) => Condition::Clear,
            c if c < 75.0 => Condition::PartlyCloudy,
            _ => Condition::Cloudy,
        }
    }

    /// Maximum or minimum of a day with its 80 % range, as `[low, value, high]`.
    fn extreme(&self, daily: &Daily, day: usize, side: Extreme) -> [f32; 3] {
        let hours = daily.days()[day].hours.clone();
        let lead = self.lead(hours.start + 15);
        let Some([_, value, _]) = self.bundle.daily(daily, self.paths, day, lead, side) else {
            return [f32::NAN; 3];
        };
        // What the daily models add to the hours. It does not concern hours that were measured, and the possible days
        // take what was measured as certain, so the range closes as the day goes by.
        let paths = &self.paths[lead];
        let extra = value - paths.extreme(&daily.hours(day, lead), side)[1];
        let hour = |i: usize| {
            let measured = self.series.obs[i].temp;
            if !measured.is_nan() {
                return Estimate {
                    value: measured,
                    spread: 0.0,
                };
            }
            let ahead = self.hour(i);
            Estimate {
                value: ahead.value + extra,
                ..ahead
            }
        };
        paths.extreme(&hours.map(hour).collect::<Vec<_>>(), side)
    }
}

fn city(
    bundle: &Bundle,
    paths: &[Paths; LEADS],
    id: usize,
    station: &Station,
    series: &CitySeries,
    latest: Option<&Reading>,
    issue: DateTime<Utc>,
) -> CityForecast {
    let now = hour_of(issue);
    let here = series.index(now).expect("the grid covers the present");
    let features = Hourly::new(id, station, series);
    let trees = bundle.hourly.forecast(&features);
    let forecasts = bundle.workshop.forecast(id, station, series, &trees, now);
    let errors: Vec<f32> = series
        .obs
        .iter()
        .zip(&forecasts)
        .map(|(o, f)| o.temp - f[0].value)
        .collect();
    // A report issued at 20:50 already describes 21:00, hence the extra hour.
    let newest = (here.saturating_sub(REACH)..=here + 1)
        .rev()
        .find(|&i| !errors[i].is_nan());
    let rain = Rain::issued(&features);
    let outlook = Outlook {
        bundle,
        paths,
        series,
        features: &features,
        rain: &rain,
        hourly: &forecasts,
        errors: &errors,
        issue: now,
        newest,
        last_report: (here.saturating_sub(24)..=here + 1)
            .rev()
            .find(|&i| !series.obs[i].rain.is_nan()),
    };

    let hours = || here + 1..here + 1 + HORIZON;
    let slots: Vec<(Range<usize>, Outcome)> = hours()
        .step_by(SLOT)
        .map(|start| start..start + SLOT)
        .map(|slot| (slot.clone(), outlook.chance(slot).unwrap_or(Outcome::UNKNOWN)))
        .collect();
    let hourly = HourlyForecast {
        first_hour_utc: stamp(to_utc(now + 1)),
        temperature_c: hours().map(|i| tenth(outlook.hour(i).value)).collect(),
        low_c: hours().map(|i| tenth(outlook.range(i)[0])).collect(),
        high_c: hours().map(|i| tenth(outlook.range(i)[1])).collect(),
        rain_3h: slots.iter().map(|(_, chance)| percent(chance.rain)).collect(),
        models_mean_c: hours().map(|i| tenth(features.mean(i, outlook.lead(i)))).collect(),
    };

    let days = Daily::issued(&features, &forecasts);
    let today = to_local(now, station.tz).date_naive();
    let daily = (0..DAYS)
        .filter_map(|offset| {
            let date = today + Days::new(offset);
            let day = days.days().iter().position(|d| d.date == date)?;
            let [[max_low, max, max_high], [min_low, min, min_high]] =
                Extreme::BOTH.map(|side| outlook.extreme(&days, day, side));

            let hours = days.days()[day].hours.clone();
            let ahead = hours.start.max(here + 1)..hours.end;
            let chance = outlook.chance(ahead.clone()).map(|c| c.agreeing_with(&slots, &ahead));
            Some(DayForecast {
                date: date.to_string(),
                max_c: tenth(max),
                max_low_c: tenth(max_low),
                max_high_c: tenth(max_high),
                min_c: tenth(min),
                min_low_c: tenth(min_low),
                min_high_c: tenth(min_high),
                rain_probability: chance.and_then(|c| percent(c.rain)),
                thunder_probability: chance.and_then(|c| percent(c.thunder)),
                rain_mm: chance.and_then(|_| {
                    let lead = outlook.lead(ahead.start + ahead.len() / 2);
                    tenth(mean(rain.models(&ahead, lead).into_iter(), 1))
                }),
                condition: chance.map_or(Condition::Unknown, |c| outlook.condition(ahead, c, max)),
            })
        })
        .collect();

    CityForecast {
        city: station.city.into(),
        label: station.label.into(),
        country_code: station.country_code.into(),
        flag: station.flag.into(),
        timezone: station.tz.name().into(),
        station: station.site.into(),
        now: current(station, latest, issue, outlook.hour(here).value),
        rained_24h: match rain.truth(here.saturating_sub(23)..here + 1).rain {
            r if r.is_nan() => None,
            r => Some(r > 0.5),
        },
        measured_c: (here.saturating_sub(23)..=here)
            .map(|i| tenth(series.obs[i].temp))
            .collect(),
        daily,
        hourly,
    }
}

fn current(station: &Station, latest: Option<&Reading>, issue: DateTime<Utc>, estimate: f32) -> Option<Now> {
    let minute = issue.timestamp().div_euclid(60);
    let local = |minute: i64| {
        let t = DateTime::from_timestamp(minute * 60, 0)
            .expect("valid time")
            .with_timezone(&station.tz);
        format!("{}T{:02}:{:02}", t.date_naive(), t.hour(), t.minute())
    };
    if let Some(r) = latest.filter(|r| minute - r.minute <= FRESH_MINUTES) {
        let condition = match (r.thunder, r.rain, r.sky) {
            (Some(true), ..) => Condition::Thunderstorm,
            (_, Some(true), _) if r.temp <= 1.0 => Condition::Snow,
            (_, Some(true), _) => Condition::Rain,
            (.., Sky::Clear) => Condition::Clear,
            (.., Sky::Partly) => Condition::PartlyCloudy,
            (.., Sky::Cloudy) => Condition::Cloudy,
            (.., Sky::Unknown) => Condition::Unknown,
        };
        return Some(Now {
            local_time: local(r.minute),
            temperature_c: tenth(r.temp)?,
            measured: true,
            humidity_pct: relative_humidity(r.temp, r.dew),
            condition,
        });
    }
    Some(Now {
        local_time: local(minute),
        temperature_c: tenth(estimate)?,
        measured: false,
        humidity_pct: None,
        condition: Condition::Unknown,
    })
}

/// Magnus formula, in percent.
fn relative_humidity(temp: f32, dew: f32) -> Option<f64> {
    let vapour = |t: f32| (17.625 * f64::from(t) / (243.04 + f64::from(t))).exp();
    let rh = 100.0 * vapour(dew) / vapour(temp);
    (!rh.is_nan()).then(|| rh.clamp(0.0, 100.0).round())
}
