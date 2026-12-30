//! Live scoreboard: published forecasts against the readings that came later.
//!
//! This replaces the v2 drift monitor, which compared three days of weather with
//! a pool of three unrelated months and therefore reported "severe" forever.
//! The question that matters is whether the forecasts are getting worse.

use super::{chance, score, Chance, Score};
use crate::{
    clock::{local_date, Hour},
    data::{CitySeries, LEADS},
    features::{
        daily::{local_days, Truth},
        rain::Reports,
    },
    stations::STATIONS,
};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;

/// The part of a published forecast that can be verified.
pub struct Run {
    pub first_hour: Hour,
    /// A legacy archive can only support a nominal reconstruction.
    pub as_issued: Option<Persistence>,
    /// `[city][hour]`.
    pub temperature: Vec<Vec<Option<f64>>>,
    pub models_mean: Vec<Vec<Option<f64>>>,
    pub tomorrow: Vec<Option<Tomorrow>>,
}

/// This reference must be computed from the same input snapshot as the model.
/// Hours repeat over three lead days. Missing data stays missing after issue.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Persistence {
    pub issue: Hour,
    pub cities: Vec<Prior>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Prior {
    pub city: String,
    pub last: Hour,
    pub hourly: [Option<f32>; 24],
    pub day: Tomorrow,
    pub first_temperature_seen: bool,
    pub first_weather_seen: bool,
}

fn known_day(last: Hour, tz: chrono_tz::Tz) -> String {
    local_date(last + 1, tz).pred_opt().expect("valid date").to_string()
}

impl Persistence {
    /// Use only the observation grid after the live reception and minute cutoffs.
    /// Allow a report rounded to the next hour but mark the affected target.
    pub fn capture(issue: Hour, series: &[CitySeries]) -> anyhow::Result<Self> {
        anyhow::ensure!(!series.is_empty() && series.len() <= STATIONS.len(), "wrong grid size");
        let mut snapshot = Self::nominal(issue, series);
        for ((s, record), station) in series.iter().zip(&mut snapshot.cities).zip(STATIONS) {
            let first = s.index(issue + 1).ok_or_else(|| anyhow::anyhow!("missing next hour"))?;
            let slow = station.report_lag() > 1;
            let end = if slow {
                s.index(issue - station.report_lag() as i64)
                    .ok_or_else(|| anyhow::anyhow!("short grid"))?
                    + 1
            } else {
                first + 1
            };
            anyhow::ensure!(
                s.obs[end..]
                    .iter()
                    .all(|o| [o.temp, o.dew, o.rain, o.thunder].iter().all(|v| v.is_nan())),
                "future observation in {}",
                station.slug
            );
            let o = s.obs[first];
            record.first_temperature_seen = o.temp.is_finite();
            record.first_weather_seen = o.rain.is_finite() || o.thunder.is_finite();
        }
        Ok(snapshot)
    }

    fn nominal(issue: Hour, series: &[CitySeries]) -> Self {
        let number = |v: f32| v.is_finite().then_some(f64::from(v));
        let cities = series
            .iter()
            .zip(STATIONS)
            .map(|(s, station)| {
                let last = issue - station.report_lag().max(s.report_delay()) as Hour;
                let hourly = std::array::from_fn(|k| {
                    let target = issue + 1 + k as Hour;
                    s.index(last - (last - target).rem_euclid(24))
                        .map(|i| s.obs[i].temp)
                        .filter(|x| x.is_finite())
                });
                let date = known_day(last, station.tz);
                let mut day = Tomorrow {
                    date,
                    max_c: None,
                    min_c: None,
                    rain: None,
                };
                if let Some(d) = local_days(s, station.tz).into_iter().find(|d| {
                    d.date.to_string() == day.date && d.complete(s, station.tz) && s.hour(d.hours.end - 1) <= last
                }) {
                    let measured = Truth::measured(s, d.hours.clone());
                    day.max_c = number(measured.max);
                    day.min_c = number(measured.min);
                    day.rain = number(Reports::new(s).during(&d.hours).rain);
                }
                Prior {
                    city: station.city.to_owned(),
                    last,
                    hourly,
                    day,
                    first_temperature_seen: false,
                    first_weather_seen: false,
                }
            })
            .collect();
        Self { issue, cities }
    }

    pub fn aligned(&self, issue: Hour, n: usize) -> bool {
        self.issue == issue
            && n <= STATIONS.len()
            && self.cities.len() == n
            && self.cities.iter().zip(STATIONS).all(|(p, s)| {
                p.city == s.city
                    && (issue - 24..=issue - s.report_lag() as Hour).contains(&p.last)
                    && p.day.date == known_day(p.last, s.tz)
                    && p.hourly.iter().flatten().all(|x| (-100.0..=80.0).contains(x))
                    && [p.day.max_c, p.day.min_c]
                        .into_iter()
                        .flatten()
                        .all(|x| (-100.0..=80.).contains(&x))
                    && p.day.max_c.zip(p.day.min_c).is_none_or(|(hi, lo)| lo <= hi)
                    && (s.report_lag() <= 1 || !(p.first_temperature_seen || p.first_weather_seen))
                    && p.day.rain.is_none_or(|x| x == 0. || x == 1.)
            })
    }
}

/// What a run said about the next local day of a city.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Tomorrow {
    pub date: String,
    pub max_c: Option<f64>,
    pub min_c: Option<f64>,
    /// Chance of any rain.
    pub rain: Option<f64>,
}

/// Availability on the population defined by the verifying observations.
/// A comparison only scores shared rows. Never hide the loss of coverage.
#[derive(Default, Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Availability {
    /// The forecast window already had a report at issue time.
    pub already_seen: usize,
    pub observed: usize,
    pub issued: usize,
    pub reference: usize,
    pub paired: usize,
}
impl Availability {
    /// Eligible comparator rows with no matching prediction.
    pub fn omitted(&self) -> usize {
        self.reference.saturating_sub(self.paired)
    }

    fn include(&mut self, valid: bool, ours: bool, reference: bool) -> bool {
        if valid {
            self.observed += 1;
            self.issued += usize::from(ours);
            self.reference += usize::from(reference);
            self.paired += usize::from(ours && reference);
        }
        valid && ours && reference
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LeadScore {
    pub lead_days: usize,
    pub coverage: Availability,
    /// All predictions with a valid measurement, including missing comparator rows.
    pub all_issued: Option<Score>,
    /// From here on, scores share exactly the same station, hour and run.
    pub forecast: Option<Score>,
    /// Plain average of the NWP models.
    pub models_mean: Option<Score>,
    /// "Same as the last day we know": what you would guess without any model.
    pub same_as_last_known_day: Option<Score>,
}

/// Compare tomorrow with the most recent day complete at nominal issuance.
/// This reconstruction still lacks actual timestamps of provider revisions.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TomorrowScore {
    /// Counts for reported maximum, minimum and rain respectively.
    pub coverage: [Availability; 3],
    pub max: Option<Score>,
    pub max_last_complete_day: Option<Score>,
    pub min: Option<Score>,
    pub min_last_complete_day: Option<Score>,
    pub rain: Option<Chance>,
    pub rain_last_complete_day: Option<Chance>,
}

impl TomorrowScore {
    /// Possible rain Brier averages if the missing model outputs on the
    /// comparator schedule were filled with arbitrary valid probabilities.
    /// These deterministic bounds do not account for absent observations.
    pub fn rain_brier_bounds(&self) -> Option<[f64; 2]> {
        let c = self.coverage[2];
        if c.reference == 0 || c.reference > c.observed || c.paired > c.reference || c.paired > c.issued {
            return None;
        }
        let loss = match self.rain {
            None if c.paired == 0 => 0.,
            Some(s) if s.n == c.paired && s.n > 0 && (0. ..=1.).contains(&s.brier) => s.brier * s.n as f64,
            _ => return None,
        };
        let n = c.reference as f64;
        Some([loss / n, (loss + c.omitted() as f64) / n])
    }
}

/// Predeclared UTC issue slots, separate from the observed verification targets.
/// A change of model can also leave slots uncovered. A gap alone cannot
/// distinguish a missed run from an issue produced by an older generation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IssueCoverage {
    pub start_utc: String,
    pub end_exclusive_utc: String,
    pub expected: usize,
    pub off_cycle: usize,
    pub missing_utc: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Scoreboard {
    /// Absent on historical boards built without an independent issue calendar.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub issues: Option<IssueCoverage>,
    pub runs: usize,
    pub with_recorded_reference: usize,
    pub by_lead: Vec<LeadScore>,
    pub tomorrow: TomorrowScore,
    /// First 24 h only, in station order.
    pub by_city: Vec<CityScore>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CityScore {
    pub forecast: Option<Score>,
    /// Different hours that were verified; runs overlap, so this is less than `n`.
    pub hours: usize,
    /// First-day observed targets absent from the forecast. Different
    /// issues about the same target are counted separately here.
    #[serde(default)]
    pub missing: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Health {
    Good,
    /// An observed target or an entire scheduled issue is missing.
    Incomplete,
    /// Error at least 30 % above what the hold-out promised.
    Watch,
    /// Error at least 75 % above: refit the models.
    Retrain,
    /// Fewer than ten days of verified hours.
    TooEarly,
}

pub fn verify(runs: &[Run], truth: &[CitySeries]) -> Scoreboard {
    // errors[source][lead], and the first day of our own forecast by city
    let mut errors: [[Vec<f32>; LEADS]; 3] = Default::default();
    let mut coverage = [Availability::default(); LEADS];
    let mut all: [Vec<f32>; LEADS] = Default::default();
    let mut by_city = vec![Vec::new(); truth.len()];
    let mut verified = vec![HashSet::new(); truth.len()];
    let mut missing = vec![0; truth.len()];
    // A missing *historical* snapshot can only produce a nominal comparison.
    // Current production uses recent_issued, which never returns a legacy run.
    let legacy: Vec<_> = runs
        .iter()
        .map(|r| {
            r.as_issued
                .is_none()
                .then(|| Persistence::nominal(r.first_hour - 1, truth))
        })
        .collect();
    let refs: Vec<_> = runs
        .iter()
        .zip(&legacy)
        .filter_map(|(r, replay)| {
            let v = r.as_issued.as_ref().or(replay.as_ref())?;
            v.aligned(r.first_hour - 1, truth.len()).then_some((r, v))
        })
        .collect();
    for &(run, recorded) in &refs {
        for (city, series) in truth.iter().enumerate().take(STATIONS.len()) {
            let observed = |hour: Hour| series.index(hour).map_or(f32::NAN, |i| series.obs[i].temp);
            let at = |list: &[Vec<Option<f64>>], k: usize| {
                list.get(city)
                    .and_then(|v| v.get(k))
                    .copied()
                    .flatten()
                    .map_or(f32::NAN, |v| v as f32)
            };
            for k in 0..24 * LEADS {
                let (hour, lead) = (run.first_hour + k as Hour, k / 24);
                if k == 0 && recorded.cities[city].first_temperature_seen {
                    coverage[lead].already_seen += 1;
                    continue;
                }
                let real = observed(hour);
                let ours = at(&run.temperature, k) - real;
                // The last available observation at the same UTC hour. Select its
                // timestamp before inspecting any value. No backfill for missing cases.
                let prior = &recorded.cities[city];
                let mean = at(&run.models_mean, k);
                let persist = prior.hourly[k % 24].unwrap_or(f32::NAN);
                if coverage[lead].include(
                    real.is_finite(),
                    at(&run.temperature, k).is_finite(),
                    mean.is_finite() && persist.is_finite(),
                ) {
                    errors[0][lead].push(ours);
                    errors[1][lead].push(mean - real);
                    errors[2][lead].push(persist - real);
                }
                all[lead].push(ours);
                if lead == 0 && real.is_finite() {
                    if ours.is_finite() {
                        by_city[city].push(ours);
                        verified[city].insert(hour);
                    } else {
                        missing[city] += 1;
                    }
                }
            }
        }
    }
    let of = |source: usize, lead: usize| score(errors[source][lead].iter().copied());
    Scoreboard {
        issues: None,
        runs: refs.len(),
        with_recorded_reference: refs.iter().filter(|(r, _)| r.as_issued.is_some()).count(),
        by_lead: (0..LEADS)
            .map(|lead| LeadScore {
                lead_days: lead + 1,
                coverage: coverage[lead],
                all_issued: score(all[lead].iter().copied()),
                forecast: of(0, lead),
                models_mean: of(1, lead),
                same_as_last_known_day: of(2, lead),
            })
            .collect(),
        tomorrow: verify_tomorrow(&refs, truth),
        by_city: by_city
            .into_iter()
            .zip(verified)
            .zip(missing)
            .map(|((errors, hours), missing)| CityScore {
                forecast: score(errors),
                hours: hours.len(),
                missing,
            })
            .collect(),
    }
}

fn verify_tomorrow(runs: &[(&Run, &Persistence)], truth: &[CitySeries]) -> TomorrowScore {
    let mut max = [Vec::new(), Vec::new()];
    let mut min = [Vec::new(), Vec::new()];
    let mut rain = [Vec::new(), Vec::new()];
    let mut coverage = [Availability::default(); 3];
    for (city, series) in truth.iter().enumerate().take(STATIONS.len()) {
        let station = &STATIONS[city];

        let days = local_days(series, STATIONS[city].tz);
        let reports = Reports::new(series);
        for &(run, reference) in runs {
            let issue = run.first_hour - 1;
            let Some(target) = local_date(issue, station.tz).succ_opt() else {
                continue;
            };
            let Some(d) = days
                .iter()
                .position(|d| d.date == target && d.complete(series, station.tz))
            else {
                continue;
            };
            let day = days[d].hours.clone();
            if series.obs[day.end..]
                .iter()
                .all(|o| !o.temp.is_finite() && !o.rain.is_finite())
            {
                continue;
            }
            let data = &reference.cities[city];
            let touching = series.hour(day.start) == run.first_hour;
            let before = &data.day;
            let real = Truth::measured(series, day.clone());
            // The issue, station and independent reports define the target
            // before we read any candidate output. A wrong date cannot erase it.
            let t = run
                .tomorrow
                .get(city)
                .and_then(Option::as_ref)
                .filter(|t| t.date == target.to_string());
            let value = |v: Option<f64>| v.map_or(f32::NAN, |v| v as f32);
            for (idx, dst, x, y, old) in [
                (0, &mut max, value(t.and_then(|v| v.max_c)), real.max, before.max_c),
                (1, &mut min, value(t.and_then(|v| v.min_c)), real.min, before.min_c),
            ] {
                if touching && data.first_temperature_seen {
                    coverage[idx].already_seen += 1;
                    continue;
                }
                let baseline = value(old);
                if coverage[idx].include(y.is_finite(), x.is_finite(), baseline.is_finite()) {
                    dst[0].push(x - y);
                    dst[1].push(baseline - y);
                }
            }
            if touching && data.first_weather_seen {
                coverage[2].already_seen += 1;
                continue;
            }
            let wet = reports.during(&day).rain;
            let p = value(t.and_then(|v| v.rain));
            let old = value(before.rain);
            if coverage[2].include(wet.is_finite(), (0.0..=1.0).contains(&p), old.is_finite()) {
                rain[0].push((p, wet));
                rain[1].push((old, wet));
            }
        }
    }
    let ([max, max_before], [min, min_before], [rain, rain_before]) = (max, min, rain);
    TomorrowScore {
        coverage,
        max: score(max),
        max_last_complete_day: score(max_before),
        min: score(min),
        min_last_complete_day: score(min_before),
        rain: chance(rain),
        rain_last_complete_day: chance(rain_before),
    }
}

/// Compares each city's live day-ahead error with the MAE measured on the hold-out.
pub fn health(board: &Scoreboard, expected_mae: &[f64]) -> Vec<Health> {
    const TEN_DAYS: usize = 240;
    let missing_issue = board.issues.as_ref().is_some_and(|c| {
        !c.missing_utc.is_empty() || board.runs != c.expected || board.with_recorded_reference != c.expected
    });
    board
        .by_city
        .iter()
        .zip(expected_mae)
        .map(|(live, expected)| match live.forecast {
            _ if live.missing > 0 || missing_issue => Health::Incomplete,
            Some(s) if live.hours >= TEN_DAYS && expected.is_finite() && *expected > 0. => match s.mae / expected {
                r if r >= 1.75 => Health::Retrain,
                r if r >= 1.3 => Health::Watch,
                _ => Health::Good,
            },
            _ => Health::TooEarly,
        })
        .collect()
}
