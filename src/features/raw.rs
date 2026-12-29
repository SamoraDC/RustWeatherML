//! Inputs of the shared network: public forecasts, the clock and the station's own past errors.
//!
//! Nothing here names a place, so the same network serves any station. The past is read as it is known when the
//! forecast is issued: the weather of `k` hours before the target comes from the newest run of that moment, and the
//! station's errors are those of forecasts of the same age as the one being corrected.

use super::{mean, sun};
use crate::{
    clock::Hour,
    data::{
        open_meteo::MODELS, CitySeries, CAPE, CLOUD, DEW, GFS_CLOUD, GUST, LEADS, N_MODELS, PRESSURE, RADIATION, WIND,
        WIND_DIR,
    },
    stations::Station,
};
use serde::{Deserialize, Serialize};
use std::{array::from_fn, f32::consts::TAU};

const ICON: usize = 2; // position of DWD ICON in `MODELS`
const DAY: usize = 24;
/// The AI model comes last in `MODELS`; its archived rain holds impossible values.
const RAIN_MODELS: usize = N_MODELS - 1;
/// Days in which each memory of the station's errors loses half of its weight. The last one remembers their size.
const HALF_LIVES: [f64; 4] = [3.0, 12.0, 40.0, 20.0];
/// How many observations the error of all hours, and then no error at all, are worth in a memory.
const TRUST_HOUR: f64 = 3.0;
const TRUST_ALL: f64 = 48.0;
/// Days that say what is usual at this hour.
const USUAL_DAYS: usize = 14;

const WEATHER: [&str; 8] = ["gap", "cloud", "rad", "pres", "ws", "u", "v", "gust"];
const PRES: usize = 3;
const SPEED: usize = 4;
/// Position of the mean temperature after the eight columns of `WEATHER`.
const BASE: usize = 8;

pub const N: usize = N_MODELS + 53;

pub fn names() -> Vec<String> {
    let own = |list: &'static [&'static str]| list.iter().map(|s| s.to_string());
    let weather = |prefix: &'static str| WEATHER.iter().map(move |s| format!("{prefix}{s}"));
    (MODELS.iter().map(|m| format!("d_{}", m.api)))
        .chain(own(&["std", "range"]))
        .chain(own(&[
            "mem_h3",
            "mem_all3",
            "mem_h12",
            "mem_all12",
            "mem_h40",
            "mem_all40",
        ]))
        .chain(own(&["err_size", "err_day"]))
        .chain(own(&[
            "hour_sin",
            "hour_cos",
            "hour_sin2",
            "hour_cos2",
            "season_sin",
            "season_cos",
            "solar_hour",
        ]))
        .chain(own(&["base", "db24", "db3", "temp", "dt24"]))
        .chain(weather(""))
        .chain(weather("dev_"))
        .chain(own(&["dev_b", "dp24", "rad_6h", "cape", "gfs_cloud"]))
        .chain(own(&[
            "temp_24h",
            "temp_max_24h",
            "temp_min_24h",
            "sun_24h",
            "cloud_24h",
            "wind_24h",
        ]))
        .chain(own(&["humidity_24h", "rain_24h", "rain_72h", "lead"]))
        .collect()
}

/// Fading sum of past values and of their number.
type Sum = [f64; 2];

/// Fading sums of a station's errors: over the same hour of every day, and over all hours.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct Trace {
    /// The last 24 hours, oldest first.
    same_hour: Vec<Sum>,
    all: Sum,
}

/// What a station's errors left behind at a given hour.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Past {
    /// Last hour included.
    hour: Hour,
    /// `[lead][half-life]`.
    traces: [Vec<Trace>; LEADS],
}

impl Past {
    pub(crate) fn valid(&self, expected_end: Hour) -> bool {
        let ok = |s: &Sum| s.iter().all(|v| v.is_finite()) && s[1] >= 0.;
        self.hour == expected_end
            && self.traces.iter().all(|lead| {
                lead.len() == HALF_LIVES.len()
                    && lead
                        .iter()
                        .all(|t| t.same_hour.len() == DAY && ok(&t.all) && t.same_hour.iter().all(ok))
            })
    }

    /// The same past some days later, had the station been silent since.
    fn aged(&self, days: i64) -> Self {
        let fade = |(trace, half): (&Trace, f64)| {
            let keep = 0.5f64.powf(days as f64 / half);
            Trace {
                same_hour: trace.same_hour.iter().map(|s| s.map(|v| v * keep)).collect(),
                all: trace.all.map(|v| v * keep),
            }
        };
        Self {
            hour: self.hour + days * DAY as i64,
            traces: from_fn(|lead| self.traces[lead].iter().zip(HALF_LIVES).map(fade).collect()),
        }
    }
}

/// Fading sums at every hour of the grid.
struct Memory {
    keep: f64,
    same_hour: Vec<Sum>,
    all: Vec<Sum>,
}

impl Memory {
    /// `resume` is the position of a stored past and the past itself.
    fn new(errors: &[f32], half_life: f64, resume: Option<(usize, &Trace)>) -> Self {
        let keep = 0.5f64.powf(1.0 / half_life);
        let hourly = keep.powf(1.0 / DAY as f64);
        let mut same_hour: Vec<Sum> = Vec::with_capacity(errors.len());
        let mut all: Vec<Sum> = Vec::with_capacity(errors.len());
        let mut running = [0.0; 2];
        for (i, e) in errors.iter().enumerate() {
            let seen = if e.is_nan() { [0.0; 2] } else { [f64::from(*e), 1.0] };
            let before = i.checked_sub(DAY).map_or([0.0; 2], |j| same_hour[j]);
            same_hour.push([keep * before[0] + seen[0], keep * before[1] + seen[1]]);
            running = [hourly * running[0] + seen[0], hourly * running[1] + seen[1]];
            if let Some((_, trace)) = resume.filter(|(at, _)| *at == i) {
                same_hour[i + 1 - DAY..].copy_from_slice(&trace.same_hour);
                running = trace.all;
            }
            all.push(running);
        }
        Self { keep, same_hour, all }
    }

    fn trace(&self, i: usize) -> Trace {
        Trace {
            same_hour: self.same_hour[i + 1 - DAY..=i].to_vec(),
            all: self.all[i],
        }
    }

    /// Usual error at this hour of the day, and at any hour, `known` hours before position `i`.
    fn recall(&self, i: usize, known: usize, delay: usize) -> [f32; 2] {
        let at = |list: &[Sum], back: usize| i.checked_sub(back).map_or([0.0; 2], |j| list[j]);
        let every = at(&self.all, known + delay);
        let any = every[0] / (every[1] + TRUST_ALL);
        // The hours just before and just after count half.
        // Shift each phase independently. If an observation is missing, its
        // preceding trace is attenuated by one day instead of receiving fresh weight.
        let [now, before, after] = [known, known + 1, known + DAY - 1].map(|back| {
            if back < known + delay {
                at(&self.same_hour, back + DAY).map(|v| v * self.keep)
            } else {
                at(&self.same_hour, back)
            }
        });
        let [sum, count] = [0, 1].map(|k| now[k] + 0.5 * before[k] + 0.5 * self.keep * after[k]);
        [((sum + TRUST_HOUR * any) / (count + TRUST_HOUR)) as f32, any as f32]
    }
}

/// One forecast hour.
#[derive(Clone, Copy)]
struct Weather {
    /// The columns of `WEATHER`, then the mean temperature.
    now: [f32; BASE + 1],
    humidity: f32,
    cover: f32,
    rain: f32,
}

impl Weather {
    fn read(temp: &[f32; N_MODELS], rain: &[f32; N_MODELS], phys: &[f32]) -> Self {
        let icon = temp[ICON];
        let vapour = |t: f32| 17.625 * t / (243.04 + t);
        let humidity = (100.0 * (vapour(phys[DEW]) - vapour(icon)).exp()).clamp(1.0, 100.0);
        let g = (humidity / 100.0).ln() + vapour(icon);
        let direction = phys[WIND_DIR].to_radians();
        let speed = phys[WIND] / 3.6; // km/h to m/s
        let percent = |c: f32| if c.is_nan() { c } else { c.clamp(0.0, 100.0) / 100.0 };
        let now = [
            icon - 243.04 * g / (17.625 - g),
            phys[CLOUD],
            phys[RADIATION],
            phys[PRESSURE],
            if direction.is_nan() { f32::NAN } else { speed },
            -speed * direction.sin(),
            -speed * direction.cos(),
            phys[GUST] / 3.6,
            mean(temp.iter().copied(), 1),
        ];
        Self {
            now,
            humidity,
            cover: mean([phys[CLOUD], phys[GFS_CLOUD]].map(percent).into_iter(), 1),
            rain: mean(
                rain[..RAIN_MODELS]
                    .iter()
                    .map(|r| if r.is_nan() { *r } else { r.clamp(0.0, 60.0) }),
                1,
            ),
        }
    }
}

/// Builds the inputs for one station.
pub struct Raw<'a> {
    station: &'a Station,
    series: &'a CitySeries,
    /// `[lead][hour]`.
    weather: [Vec<Weather>; LEADS],
    /// Station minus the mean of the models, `[lead][hour]`.
    errors: [Vec<f32>; LEADS],
    /// `[lead][half-life]`.
    memories: [Vec<Memory>; LEADS],
}

impl<'a> Raw<'a> {
    /// `past` is what earlier data left behind; without it the memories start empty.
    pub fn new(station: &'a Station, series: &'a CitySeries, past: Option<&Past>) -> Self {
        let weather: [Vec<Weather>; LEADS] = from_fn(|l| {
            let hours = series.temp.iter().zip(&series.precip).zip(&series.phys);
            hours.map(|((t, p), x)| Weather::read(&t[l], &p[l], &x[l])).collect()
        });
        let errors: [Vec<f32>; LEADS] = from_fn(|l| {
            let hours = weather[l].iter().zip(&series.obs);
            hours.map(|(w, o)| o.temp - w.now[BASE]).collect()
        });
        let resume = past.and_then(|p| resume(p, series));
        let memories = from_fn(|l| {
            let sizes: Vec<f32> = errors[l].iter().map(|e| e.abs()).collect();
            let memory = |(k, half): (usize, f64)| {
                let source = if k + 1 == HALF_LIVES.len() { &sizes } else { &errors[l] };
                Memory::new(
                    source,
                    half,
                    resume.as_ref().map(|(at, past)| (*at, &past.traces[l][k])),
                )
            };
            HALF_LIVES.into_iter().enumerate().map(memory).collect()
        });
        Self {
            station,
            series,
            weather,
            errors,
            memories,
        }
    }

    pub fn series(&self) -> &'a CitySeries {
        self.series
    }

    /// Plain mean of the models: what the network corrects.
    pub fn mean(&self, i: usize, lead: usize) -> f32 {
        self.weather[lead][i].now[BASE]
    }

    /// Station minus [`Self::mean`].
    pub fn error(&self, i: usize, lead: usize) -> f32 {
        self.errors[lead][i]
    }

    /// Everything the errors up to position `i` left behind.
    pub fn past(&self, i: usize) -> Past {
        Past {
            hour: self.series.hour(i),
            traces: from_fn(|lead| self.memories[lead].iter().map(|m| m.trace(i)).collect()),
        }
    }

    /// Inputs for hour `i` as forecast `lead + 1` days ahead, or `None` without any model.
    pub fn row(&self, i: usize, lead: usize) -> Option<[f32; N]> {
        let now = &self.weather[lead][i].now;
        let base = now[BASE];
        if base.is_nan() {
            return None;
        }
        let known = DAY * (lead + 1);
        let delay = self.series.report_delay();
        let models = &self.series.temp[i][lead];
        let valid = || models.iter().copied().filter(|t| !t.is_nan());
        let spread = mean(valid().map(|t| (t - base).powi(2)), 1).sqrt();
        let range = valid().fold(f32::MIN, f32::max) - valid().fold(f32::MAX, f32::min);
        let [short, middle, long, size] = [0, 1, 2, 3].map(|k| self.memories[lead][k].recall(i, known, delay));

        // What was forecast for an earlier hour, by the newest run known at the moment of issue.
        let ago = |hours: usize| {
            let j = i.checked_sub(hours)?;
            Some(&self.weather[lead.saturating_sub(hours / DAY)][j])
        };
        let then = |hours: usize, k: usize| ago(hours).map_or(f32::NAN, |w| w.now[k]);
        let last = |hours: usize, f: fn(&Weather) -> f32, least: usize| mean((0..hours).filter_map(ago).map(f), least);
        let today = |f| last(DAY, f, DAY / 2);
        let temperatures = || (0..DAY).map(|h| then(h, BASE)).filter(|t| !t.is_nan());
        let unusual = |k: usize| now[k] - mean((1..=USUAL_DAYS).map(|d| then(DAY * d, k)), 3);

        let (solar, season) = sun(self.station, self.series.hour(i));
        let (h, s) = (solar * TAU / 24.0, season * TAU);
        let phys = &self.series.phys[i][lead];

        let mut row = [f32::NAN; N];
        let mut at = 0;
        let mut put = |values: &[f32]| {
            row[at..at + values.len()].copy_from_slice(values);
            at += values.len();
        };
        put(&models.map(|t| t - base));
        put(&[spread, range]);
        put(&[short, middle, long].concat());
        let yesterday = (known + delay..known + delay + DAY).filter_map(|back| i.checked_sub(back));
        put(&[size[0], mean(yesterday.map(|j| self.errors[lead][j]), 8)]);
        put(&[
            h.sin(),
            h.cos(),
            (2.0 * h).sin(),
            (2.0 * h).cos(),
            s.sin(),
            s.cos(),
            solar,
        ]);
        let since_yesterday = base - then(DAY, BASE);
        put(&[base, since_yesterday, base - then(3, BASE), base, since_yesterday]);
        put(&now[..BASE]);
        put(&from_fn::<f32, { BASE + 1 }, _>(unusual));
        put(&[
            now[PRES] - then(DAY, PRES),
            last(6, |w| w.now[2], 1),
            phys[CAPE],
            phys[GFS_CLOUD],
        ]);
        put(&[
            today(|w| w.now[BASE]),
            temperatures().fold(f32::NAN, f32::max),
            temperatures().fold(f32::NAN, f32::min),
            today(|w| w.now[2]),
            today(|w| w.cover),
            today(|w| w.now[SPEED]),
            today(|w| w.humidity),
            today(|w| w.rain) * DAY as f32,
            last(3 * DAY, |w| w.rain, 3 * DAY / 2) * 3.0 * DAY as f32,
        ]);
        put(&[(lead + 1) as f32 / 2.0]);
        debug_assert_eq!(at, N);
        Some(row)
    }
}

/// Where a stored past enters the grid. One that ends before the grid does is aged until it fits.
fn resume(past: &Past, series: &CitySeries) -> Option<(usize, Past)> {
    let first = series.start + DAY as i64 - 1;
    let days = (first - past.hour + DAY as i64 - 1).div_euclid(DAY as i64).max(0);
    let past = past.aged(days);
    Some((series.index(past.hour)?, past))
}
