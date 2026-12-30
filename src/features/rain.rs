//! Features for the chance of rain and of thunderstorms in any time window.
//!
//! One model answers "from 3 to 6 pm", "tomorrow" and "the rest of today",
//! because the length of the window is itself a feature.

use super::{daily::Extreme, hourly::Hourly, mean};
use crate::data::{
    open_meteo::MODELS, vintage::Window, CitySeries, CAPE, CLOUD, DEW, GFS_CLOUD, GUST, LEADS, N_MODELS, PRESSURE,
    RADIATION, WIND, WIND_DIR,
};
use std::{f32::consts::TAU, ops::Range};

const ICON: usize = 2;
/// Rain in a window that counts as "this model sees rain", mm.
const WET: f32 = 0.2;
const SOAKED: f32 = 2.0;
/// Hours before and after the window that show how certain its timing is.
const MARGIN: usize = 6;

const OWN: [&str; 35] = [
    "lead",
    "city",
    "hours",
    "solar_hour",
    "season_sin",
    "season_cos",
    "lat",
    "elevation",
    "mm_mean",
    "mm_max",
    "mm_min",
    "wet_models",
    "soaked_models",
    "wet_hours",
    "peak",
    "mm_before",
    "mm_after",
    "cape_max",
    "cape_mean",
    "dew",
    "dew_gap",
    "cloud",
    "gfs_cloud",
    "radiation",
    "pressure",
    "dp24",
    "wind_u",
    "wind_v",
    "gust",
    "temp_max",
    "dt24",
    "seen_1d",
    "seen_7d",
    "seen_28d",
    "said_28d",
];
pub const N: usize = OWN.len() + N_MODELS;

pub fn names() -> Vec<String> {
    let per_model = MODELS.iter().map(|m| format!("mm_{}", m.key));
    OWN.iter().map(|s| s.to_string()).chain(per_model).collect()
}

/// Running totals of a series with gaps: the mean of any range in constant time.
struct Running(Vec<(f64, u32)>);

impl Running {
    fn new(values: impl Iterator<Item = f32>) -> Self {
        let mut totals = vec![(0.0, 0)];
        for v in values {
            let (sum, n) = totals[totals.len() - 1];
            totals.push(if v.is_nan() {
                (sum, n)
            } else {
                (sum + f64::from(v), n + 1)
            });
        }
        Self(totals)
    }

    /// Sum and count of the known values.
    fn total(&self, range: &Range<usize>) -> (f64, usize) {
        let (a, b) = (self.0[range.start], self.0[range.end]);
        (b.0 - a.0, (b.1 - a.1) as usize)
    }

    /// Total over the range, scaled up for gaps; NaN when less than half is known.
    fn amount(&self, range: &Range<usize>) -> f32 {
        let (sum, n) = self.total(range);
        if n == 0 || 2 * n < range.len() {
            return f32::NAN;
        }
        (sum.max(0.0) * range.len() as f64 / n as f64) as f32
    }

    /// 1 if it happened, 0 if it did not, NaN when less than 70 % of the hours were reported.
    /// The rule must not depend on the outcome: accepting wet days with few reports but
    /// not dry ones would make a station that closes at night look twice as rainy.
    fn happened(&self, range: &Range<usize>) -> f32 {
        let (sum, n) = self.total(range);
        if n == 0 || 10 * n < 7 * range.len() {
            return f32::NAN;
        }
        f32::from(u8::from(sum > 0.5))
    }
}

/// Rain and thunder in a window: 1, 0 or NaN when observed, a chance when forecast.
#[derive(Debug, Clone, Copy)]
pub struct Outcome {
    pub rain: f32,
    pub thunder: f32,
}

impl Outcome {
    pub const UNKNOWN: Self = Self {
        rain: f32::NAN,
        thunder: f32::NAN,
    };

    /// Makes the chances of a day agree with those of its parts: at least as high as any part
    /// inside it, and at most as high as all the parts that touch it put together.
    pub fn agreeing_with(self, parts: &[(Range<usize>, Outcome)], day: &Range<usize>) -> Self {
        let limit = |chance: f32, of: fn(&Outcome) -> f32| {
            let touching = parts.iter().filter(|(p, _)| p.start < day.end && day.start < p.end);
            let inside = parts.iter().filter(|(p, _)| day.start <= p.start && p.end <= day.end);
            // The union bound needs a cover, not just some available parts.
            // Keep the child lower bounds even when another part is unknown.
            let mut covered = day.start;
            let mut total = 0.;
            let mut spans: Vec<_> = touching.collect();
            spans.sort_unstable_by_key(|(w, _)| w.start);
            for (w, child) in spans {
                let p = of(child);
                if w.start <= covered && p.is_finite() {
                    covered = covered.max(w.end);
                    total += p;
                }
            }
            let upper = if covered >= day.end && !day.is_empty() {
                total.min(1.)
            } else {
                1.
            };
            inside
                .filter(|(w, _)| !w.is_empty())
                .map(|(_, c)| of(c))
                .fold(chance.min(upper), f32::max)
        };
        Self {
            rain: limit(self.rain, |c| c.rain),
            thunder: limit(self.thunder, |c| c.thunder),
        }
    }
}

/// What a station reported, by time window.
pub struct Reports {
    rain: Running,
    thunder: Running,
}

impl Reports {
    pub fn new(series: &CitySeries) -> Self {
        Self {
            rain: Running::new(series.obs.iter().map(|o| o.rain)),
            thunder: Running::new(series.obs.iter().map(|o| o.thunder)),
        }
    }

    pub fn during(&self, window: &Range<usize>) -> Outcome {
        Outcome {
            rain: self.rain.happened(window),
            thunder: self.thunder.happened(window),
        }
    }
}

pub struct Rain<'a> {
    hourly: &'a Hourly<'a>,
    /// Precipitation of each model, `[lead][model]`.
    amounts: Vec<[Running; N_MODELS]>,
    reports: Reports,
    captured: bool,
}

impl<'a> Rain<'a> {
    pub fn new(hourly: &'a Hourly<'a>) -> Self {
        let series = hourly.series();
        Self {
            hourly,
            amounts: (0..LEADS)
                .map(|lead| std::array::from_fn(|m| Running::new(series.precip.iter().map(|p| p[lead][m]))))
                .collect(),
            reports: Reports::new(series),
            captured: false,
        }
    }

    pub(crate) fn issued(hourly: &'a Hourly<'a>) -> Self {
        let mut out = Self::new(hourly);
        out.captured = true;
        out
    }
    pub(crate) fn report_usable(&self, last: usize, first: usize, lead: usize) -> bool {
        if last >= first {
            return false;
        }
        let lag = self
            .hourly
            .station()
            .report_lag()
            .max(self.hourly.series().report_delay());
        self.captured || (lead < LEADS && first - last > lag + 24 * lead)
    }

    pub fn truth(&self, window: Range<usize>) -> Outcome {
        self.reports.during(&window)
    }

    /// Millimetres in the window according to each model.
    pub fn models(&self, window: &Range<usize>, lead: usize) -> [f32; N_MODELS] {
        self.models_at(window, Window::new(window.start, lead, self.captured))
    }

    /// Do not reset the clock at the start of a subwindow. For example
    /// the last six hours of context after a 24-hour day require the
    /// next older archived age. An unsupported interval stays missing.
    fn models_at(&self, window: &Range<usize>, plan: Window) -> [f32; N_MODELS] {
        if window.is_empty() || window.end > self.hourly.series().len() {
            return [f32::NAN; N_MODELS];
        }
        let Some(end_age) = plan.column(window.end - 1) else {
            return [f32::NAN; N_MODELS];
        };
        if plan.column(window.start) == Some(end_age) {
            return self.amounts[end_age].each_ref().map(|m| m.amount(window));
        }
        let mut total = [(0.0_f64, 0usize); N_MODELS];
        let mut i = window.start;
        while i < window.end {
            let col = plan.column(i).unwrap();
            let mut end = i + 1;
            while end < window.end && plan.column(end) == Some(col) {
                end += 1;
            }
            for (x, m) in total.iter_mut().zip(&self.amounts[col]) {
                let (v, n) = m.total(&(i..end));
                x.0 += v;
                x.1 += n;
            }
            i = end;
        }
        total.map(|(sum, n)| {
            if n == 0 || 2 * n < window.len() {
                f32::NAN
            } else {
                (sum.max(0.) * window.len() as f64 / n as f64) as f32
            }
        })
    }

    /// Share of the models with at least `threshold` mm in the window.
    pub fn agreement(&self, window: &Range<usize>, lead: usize, threshold: f32) -> f32 {
        Self::votes(self.models(window, lead), threshold)
    }
    fn votes(amounts: [f32; N_MODELS], threshold: f32) -> f32 {
        let vote = |mm: f32| {
            if mm.is_nan() {
                f32::NAN
            } else {
                f32::from(u8::from(mm >= threshold))
            }
        };
        mean(amounts.into_iter().map(vote), 1)
    }

    /// Features under one horizon band. Without supported guidance, return None.
    pub fn row(&self, window: Range<usize>, lead: usize) -> Option<[f32; N]> {
        self.row_at(window.clone(), lead, window.start)
    }

    /// The same nominal information cutoff for a parent and each of its subwindows.
    pub fn row_at(&self, window: Range<usize>, lead: usize, first: usize) -> Option<[f32; N]> {
        let series = self.hourly.series();
        if first > window.start || window.is_empty() || window.end > series.len() || lead >= LEADS {
            return None;
        }
        let plan = Window::new(first, lead, self.captured);
        plan.column(window.end - 1)?;
        let age = |i: usize| plan.column(i).expect("end checked");
        let models = self.models_at(&window, plan);
        let mm_mean = mean(models.into_iter(), 1);
        if mm_mean.is_nan() {
            return None;
        }
        let hours = || window.clone();
        let phys = |k: usize| hours().map(move |i| series.phys[i][age(i)][k]);
        let highest = |values: &mut dyn Iterator<Item = f32>| Extreme::Max.of(values, 1);
        let wind = |sine: bool| {
            let part = |i: usize| {
                let direction = series.phys[i][age(i)][WIND_DIR].to_radians();
                -series.phys[i][age(i)][WIND] * if sine { direction.sin() } else { direction.cos() }
            };
            mean(hours().map(part), 1)
        };
        let yesterday = |i: usize, f: &dyn Fn(usize) -> f32| i.checked_sub(24).map_or(f32::NAN, |j| f(i) - f(j));
        let hourly_mean = |i: usize| mean(series.precip[i][age(i)].into_iter(), 1);
        let wet_share = |i: usize| {
            let vote = |mm: f32| {
                if mm.is_nan() {
                    f32::NAN
                } else {
                    f32::from(u8::from(mm >= 0.1))
                }
            };
            mean(series.precip[i][age(i)].map(vote).into_iter(), 1)
        };
        let around = |range: Range<usize>| {
            if range.len() != MARGIN {
                f32::NAN
            } else {
                mean(self.models_at(&range, plan).into_iter(), 1)
            }
        };

        // By the earliest nominal issue of a window the whole historical
        // comparison window must have ended and its last report arrived.
        let lag = self.hourly.station().report_lag().max(series.report_delay());
        let extra = (window.end - first - 1 + lag).div_ceil(24);
        let same_hours = |day: usize| {
            let back = 24 * (lead + 1 + day + extra);
            (window.start >= back).then(|| window.start - back..window.end - back)
        };
        let seen = |days: usize| {
            mean(
                (0..days).filter_map(same_hours).map(|w| self.reports.during(&w).rain),
                1,
            )
        };
        let said = mean((0..28).filter_map(same_hours).map(|w| self.agreement(&w, 0, WET)), 1);

        let (solar, season) = self.hourly.sun(window.start);
        let station = self.hourly.station();
        let mut x = [f32::NAN; N];
        x[..OWN.len()].copy_from_slice(&[
            (lead + 1) as f32,
            self.hourly.city() as f32,
            window.len() as f32,
            (solar + window.len() as f32 / 2.0).rem_euclid(24.0),
            (season * TAU).sin(),
            (season * TAU).cos(),
            station.lat as f32,
            station.elevation_m as f32,
            mm_mean,
            highest(&mut models.into_iter()),
            Extreme::Min.of(models.into_iter(), 1),
            Self::votes(models, WET),
            Self::votes(models, SOAKED),
            mean(hours().map(wet_share), 1),
            highest(&mut hours().map(hourly_mean)),
            around(window.start.saturating_sub(MARGIN)..window.start),
            around(window.end..(window.end + MARGIN).min(series.len())),
            highest(&mut phys(CAPE)),
            mean(phys(CAPE), 1),
            mean(phys(DEW), 1),
            Extreme::Min.of(
                hours().map(|i| series.temp[i][age(i)][ICON] - series.phys[i][age(i)][DEW]),
                1,
            ),
            mean(phys(CLOUD), 1),
            mean(phys(GFS_CLOUD), 1),
            mean(phys(RADIATION), 1),
            mean(phys(PRESSURE), 1),
            mean(hours().map(|i| yesterday(i, &|i| series.phys[i][age(i)][PRESSURE])), 1),
            wind(true),
            wind(false),
            highest(&mut phys(GUST)),
            highest(&mut hours().map(|i| self.hourly.mean(i, age(i)))),
            mean(hours().map(|i| yesterday(i, &|i| self.hourly.mean(i, age(i)))), 1),
            seen(1),
            seen(7),
            seen(28),
            said,
        ]);
        x[OWN.len()..].copy_from_slice(&models);
        Some(x)
    }
}
