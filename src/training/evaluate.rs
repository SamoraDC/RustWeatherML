//! Judges fitted models on days they never saw.

use super::{parallel, pipeline::Fitted};
use crate::{
    clock::{to_local, to_utc, Hour},
    data::{open_meteo::MODELS, CitySeries, LEADS},
    evaluation::{chance, score, Chance, Score},
    features::{
        daily::{local_days, Daily, Extreme},
        hourly::Hourly,
        rain::{Outcome, Rain, Reports},
    },
    models::{
        bundle::{Bundle, ChanceModel},
        paths::Paths,
        workshop::{Estimate, School, Workshop},
    },
    production::{
        alerts::{alerts, AlertKind},
        forecast::{DayForecast, SLOT},
        live::HISTORY_DAYS,
        metrics::{Chances, Comparison, Metrics, RainMetrics, Warned, WarningScore, OURS, PLAIN, VOTE},
    },
    stations::STATIONS,
};
use anyhow::{ensure, Context, Result};
use chrono::{Datelike, Timelike};
use std::{
    array::from_fn,
    collections::HashMap,
    fs::File,
    io::{BufWriter, Write},
    ops::Range,
    path::Path,
};

/// The first four stations.
const BRAZIL: usize = 4;
/// What the README compares with [`OURS`].
const OWN: &str = "Our networks and memories, without the trees";
const TREES: &str = "The trees alone";

/// What the forecast job would have published for one city after the training.
pub struct Run {
    city: usize,
    /// From the first hour of the download on the day of the training.
    series: CitySeries,
    /// Position of the first hour to be judged.
    first: usize,
    trees: Vec<[f32; LEADS]>,
    /// Without the trees.
    own: Vec<[Estimate; LEADS]>,
    published: Vec<[Estimate; LEADS]>,
}

impl Run {
    fn hourly(&self) -> Hourly<'_> {
        Hourly::new(self.city, &STATIONS[self.city], &self.series)
    }

    /// Positions to be judged.
    fn hours(&self) -> Range<usize> {
        self.first..self.series.len()
    }
}

/// Runs the bundle over everything from midnight `from` on, exactly as the forecast job would.
pub fn replay(cities: &[CitySeries], fitted: &Fitted, from: Hour, threads: usize) -> Vec<Run> {
    let Fitted { bundle, trees } = fitted;
    let workshop = &bundle.workshop;
    let alone = School {
        trees: [0.0; LEADS],
        ..workshop.school.clone()
    };
    let alone = Workshop {
        school: alone,
        stations: workshop.stations.clone(),
    };
    let numbers: Vec<usize> = (0..cities.len()).collect();
    parallel(&numbers, threads, |&city| {
        let (station, whole) = (&STATIONS[city], &cities[city]);
        let start = whole.start.max(from - 24 * Hour::from(HISTORY_DAYS));
        let series = whole.since(start);
        let (first, before) = ((from - start) as usize, (start - whole.start) as usize);
        // Cross-fitted forecasts stop with the physical training slice. Leave the
        // embargo empty, just as in the original blocked replay.
        let mut trees = trees[city][before..].to_vec();
        assert!(trees.len() <= series.len());
        trees.resize(series.len(), [f32::NAN; LEADS]);
        let coming = bundle
            .hourly
            .forecast_range(&Hourly::new(city, station, &series), first..series.len());
        trees[first..].copy_from_slice(&coming[first..]);
        let end = series.hour(series.len() - 1);
        let [published, own] = [workshop, &alone].map(|w| w.forecast(city, station, &series, &trees, end));
        Run {
            city,
            series,
            first,
            trees,
            own,
            published,
        }
    })
}

/// Writes every judged hour, for other programs to look at.
pub fn save(runs: &[Run], path: &Path) -> Result<()> {
    let mut file = BufWriter::new(File::create_new(path)?);
    writeln!(
        file,
        "city,hour,lead,truth,models,trees,own,own_spread,published,published_spread"
    )?;
    for run in runs {
        let (city, hourly) = (STATIONS[run.city].slug, run.hourly());
        for (i, lead) in run.hours().flat_map(|i| (0..LEADS).map(move |lead| (i, lead))) {
            let (truth, models) = (run.series.obs[i].temp, hourly.mean(i, lead));
            let (hour, trees) = (to_utc(run.series.hour(i)).format("%FT%H"), run.trees[i][lead]);
            let (own, ours) = (run.own[i][lead], run.published[i][lead]);
            write!(file, "{city},{hour},{},{truth},{models},{trees},", lead + 1)?;
            writeln!(file, "{},{},{},{}", own.value, own.spread, ours.value, ours.spread)?;
        }
    }
    Ok(file.flush()?)
}

/// An error: city, lead, °C.
type Miss = (usize, usize, f32);

/// Descriptive station averages. The same inclusion rule is applied to
/// both sides before reduction. n counts pairs, it never weights stations.
fn temperature(cases: &[Miss], limit: usize, lead: usize) -> Option<Score> {
    let mut rows: Vec<Vec<f32>> = vec![Vec::new(); limit.min(STATIONS.len())];
    for &(c, d, e) in cases {
        if d == lead && c < rows.len() {
            rows[c].push(e);
        }
    }
    let items: Vec<_> = rows.into_iter().filter_map(score).collect();
    let mean = |f: fn(&Score) -> f64| items.iter().map(f).sum::<f64>() / items.len() as f64;
    (!items.is_empty()).then(|| Score {
        n: items.iter().map(|v| v.n).sum(),
        mae: mean(|s| s.mae),
        rmse: mean(|s| s.rmse),
        bias: mean(|s| s.bias),
        within_2c: mean(|s| s.within_2c),
    })
}

fn probability(rows: impl Iterator<Item = (usize, (f32, f32))>, limit: usize) -> Option<Chance> {
    let mut grouped = vec![Vec::new(); limit.min(STATIONS.len())];
    for (c, pair) in rows {
        if c < grouped.len() {
            grouped[c].push(pair);
        }
    }
    let items: Vec<_> = grouped.into_iter().filter_map(chance).collect();
    let mean = |f: fn(&Chance) -> f64| items.iter().map(f).sum::<f64>() / items.len() as f64;
    (!items.is_empty()).then(|| Chance {
        n: items.iter().map(|v| v.n).sum(),
        frequency: mean(|v| v.frequency),
        brier: mean(|v| v.brier),
        right: mean(|v| v.right),
    })
}

fn compare(name: &str, errors: &[Miss]) -> Comparison {
    Comparison {
        name: name.into(),
        scores: [STATIONS.len(), BRAZIL].map(|limit| from_fn(|lead| temperature(errors, limit, lead))),
    }
}

#[derive(Clone, Copy, Default)]
struct Inside([(usize, usize); STATIONS.len()]);

impl Inside {
    /// Called only after the calendar, the observation and the reference
    /// have determined the denominator. Missing candidate rows invalidate it.
    fn count(&mut self, city: usize, truth: f32, [low, point, high]: [f32; 3]) -> Result<()> {
        ensure!(
            truth.is_finite() && low.is_finite() && high.is_finite() && low <= point && point <= high,
            "invalid or absent forecast at an eligible target in station {city}"
        );
        let (hits, all) = &mut self.0[city];
        *hits += usize::from((low..=high).contains(&truth));
        *all += 1;
        Ok(())
    }
    fn share(self) -> f64 {
        let mut n = 0;
        let mut sum = 0.;
        for (hits, count) in self.0 {
            if count > 0 {
                sum += hits as f64 / count as f64;
                n += 1;
            }
        }
        sum / n.max(1) as f64
    }
}

/// The stream supplied for evaluation has no authority over the calendar,
/// the labels or the input source. A run is only a view of the supplied
/// independent grid and a row of predictions at every scheduled position.
fn match_input(city: usize, original: &CitySeries, run: &Run, from: Hour) -> Result<()> {
    let view = &run.series;
    let offset = original.index(view.start).context("missing view start")?;
    ensure!(
        run.city == city
            && original.index(from).is_some()
            && view.index(from) == Some(run.first)
            && offset + view.len() == original.len()
            && view.report_delay() == original.report_delay()
            && run.trees.len() == view.len()
            && run.own.len() == view.len()
            && run.published.len() == view.len(),
        "incomplete or misaligned panel for station {city}"
    );
    let flat = |s: &CitySeries| s.temp.len() == s.len() && s.phys.len() == s.len() && s.precip.len() == s.len();
    ensure!(flat(view) && flat(original), "station grid shape");
    let equal = |a: &[f32], b: &[f32]| a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits());
    for i in 0..view.len() {
        let j = i + offset;
        let (a, b) = (view.obs[i], original.obs[j]);
        ensure!(
            equal(&[a.temp, a.dew, a.rain, a.thunder], &[b.temp, b.dew, b.rain, b.thunder])
                && equal(view.temp[i].as_flattened(), original.temp[j].as_flattened())
                && equal(view.phys[i].as_flattened(), original.phys[j].as_flattened())
                && equal(view.precip[i].as_flattened(), original.precip[j].as_flattened()),
            "changed observation or reference at station {city}, UTC hour {}",
            view.hour(i)
        );
    }
    Ok(())
}

/// Judges what [`replay`] gave for the days from midnight `from` on.
pub fn evaluate(cities: &[CitySeries], bundle: &Bundle, runs: &[Run], from: Hour, threads: usize) -> Result<Metrics> {
    ensure!(
        threads > 0
            && cities.len() == STATIONS.len()
            && runs.len() == cities.len()
            && cities
                .iter()
                .all(|s| s.start == cities[0].start && s.len() == cities[0].len()),
        "incomplete forecast calendar"
    );
    for (c, (station, run)) in cities.iter().zip(runs).enumerate() {
        match_input(c, station, run, from)?;
    }
    let paths = bundle.workshop.paths();
    let mut errors: Vec<Vec<Miss>> = vec![Vec::new(); 4 + MODELS.len()];
    let mut hours = Inside::default();
    for run in runs {
        let features = run.hourly();
        for (i, lead) in run.hours().flat_map(|i| (0..LEADS).map(move |lead| (i, lead))) {
            let (truth, ours) = (run.series.obs[i].temp, run.published[i][lead]);
            if !truth.is_finite() || !features.mean(i, lead).is_finite() {
                continue;
            }
            ensure!(ours.spread > 0. && ours.spread.is_finite(), "missing predictive scale");
            let values = [
                ours.value,
                run.own[i][lead].value,
                run.trees[i][lead],
                features.mean(i, lead),
            ];
            for (list, value) in errors
                .iter_mut()
                .zip(values.into_iter().chain(run.series.temp[i][lead]))
            {
                list.push((run.city, lead, value - truth));
            }
            let reach = bundle.workshop.school.reach[lead] * ours.spread;
            hours.count(run.city, truth, [ours.value - reach, ours.value, ours.value + reach])?;
        }
    }
    let names = [OURS, OWN, TREES, PLAIN]
        .into_iter()
        .chain(MODELS.iter().map(|m| m.label));
    let hourly = names.zip(&errors).map(|(name, errors)| compare(name, errors)).collect();
    let by_city =
        (0..cities.len()).map(|city| score(errors[0].iter().filter(|e| e.0 == city && e.1 == 0).map(|e| e.2)));
    let (max, highs) = judge_days(bundle, runs, &paths, Extreme::Max)?;
    let (min, lows) = judge_days(bundle, runs, &paths, Extreme::Min)?;
    let last = cities
        .iter()
        .map(|c| c.start + c.len() as Hour - 1)
        .max()
        .unwrap_or(from);
    Ok(Metrics {
        holdout_start: to_utc(from).format("%F").to_string(),
        holdout_end: to_utc(last).format("%F").to_string(),
        hourly,
        max,
        min,
        by_city: by_city.collect(),
        coverage: [hours, highs, lows].map(Inside::share),
        rain: judge_rain(cities, &bundle.chances, from, threads)?,
        warnings: judge_warnings(bundle, runs, &paths, threads)?,
    })
}

fn judge_days(
    bundle: &Bundle,
    runs: &[Run],
    paths: &[Paths; LEADS],
    side: Extreme,
) -> Result<(Vec<Comparison>, Inside)> {
    let mut errors: [Vec<Miss>; 5] = Default::default();
    let mut inside = Inside::default();
    for run in runs {
        let features = run.hourly();
        let daily = Daily::new(&features, &run.published);
        for (d, day) in daily
            .days()
            .iter()
            .enumerate()
            .filter(|(_, day)| day.hours.start >= run.first && day.complete(&run.series, STATIONS[run.city].tz))
        {
            let truth = daily.truth(d).of(side);
            for lead in 0..LEADS {
                let plain = daily.unadjusted(d, lead, side);
                if !plain.is_finite() || !truth.is_finite() {
                    continue;
                }
                let (row, [low, value, high]) = daily
                    .row(d, lead, side)
                    .zip(bundle.daily(&daily, paths, d, lead, side))
                    .with_context(|| {
                        format!(
                            "missing eligible {side:?}, station {}, day {}, lead {}",
                            run.city,
                            day.date,
                            lead + 1
                        )
                    })?;
                let [_, middle, _] = paths[lead].extreme(&daily.hours(d, lead), side);
                let [trees, days] = bundle.extreme(side).opinions(run.city, lead, &row, middle);
                for (list, value) in errors.iter_mut().zip([value, trees, days, row.base, plain]) {
                    list.push((run.city, lead, value - truth));
                }
                inside.count(run.city, truth, [low, value, high])?;
            }
        }
    }
    let names = [
        OURS,
        "The daily trees alone",
        "The possible days alone",
        "Extreme of our hourly forecast",
        PLAIN,
    ];
    Ok((
        names
            .iter()
            .zip(&errors)
            .map(|(name, errors)| compare(name, errors))
            .collect(),
        inside,
    ))
}

/// One verified window: city, lead, whole day or not, what happened, and three opinions.
struct Case {
    city: usize,
    lead: usize,
    day: bool,
    truth: Outcome,
    ours: Outcome,
    /// Ours for the next hours, knowing what the station has just reported.
    soon: f32,
    models: f32,
    usual: Outcome,
}

impl Case {
    fn verify(&self) -> Result<()> {
        let ok = |v: f32| (0.0..=1.).contains(&v);
        if self.truth.rain.is_finite() {
            ensure!(
                ok(self.ours.rain) && (self.day || self.lead > 0 || ok(self.soon)),
                "missing eligible rain forecast, station {}, lead {}",
                self.city,
                self.lead + 1
            );
        }
        if self.truth.thunder.is_finite() {
            ensure!(
                ok(self.ours.thunder),
                "missing eligible storm forecast, station {}, lead {}",
                self.city,
                self.lead + 1
            );
        }
        Ok(())
    }
}

/// Chances for a whole day as they are published: in agreement with its three-hour parts.
fn day_chance(model: &ChanceModel, rain: &Rain, day: Range<usize>, lead: usize) -> Option<Outcome> {
    model.of(rain, day, lead)
}

/// Judges the models on everything from `from` on.
fn judge_rain(cities: &[CitySeries], model: &ChanceModel, from: Hour, threads: usize) -> Result<RainMetrics> {
    let numbers: Vec<usize> = (0..cities.len()).collect();
    let cases = parallel(&numbers, threads, |&city| {
        let series = &cities[city];
        let hourly = Hourly::new(city, &STATIONS[city], series);
        let rain = Rain::new(&hourly);
        let days = local_days(series, STATIONS[city].tz)
            .into_iter()
            .filter(|d| d.complete(series, STATIONS[city].tz))
            .map(|d| d.hours);
        let short = (0..series.len() / SLOT).map(|k| k * SLOT..(k + 1) * SLOT);
        let all: Vec<(Range<usize>, bool)> = days.map(|w| (w, true)).chain(short.map(|w| (w, false))).collect();

        // What is usual for the city, the month and the time of day, from the training period.
        let key = |w: &Range<usize>, day: bool| {
            let t = to_local(series.hour(w.start), STATIONS[city].tz);
            (day, t.month(), if day { 0 } else { t.hour() })
        };
        let mut usual: HashMap<_, [(f32, f32); 2]> = HashMap::new();
        for (w, day) in all
            .iter()
            .filter(|(w, _)| series.hour(w.end - 1) < from - super::hourly::BEFORE)
        {
            let truth = rain.truth(w.clone());
            let cell = usual.entry(key(w, *day)).or_default();
            for (c, v) in cell
                .iter_mut()
                .zip([truth.rain, truth.thunder])
                .filter(|(_, v)| !v.is_nan())
            {
                *c = (c.0 + v, c.1 + 1.0);
            }
        }
        let mut out = Vec::new();
        for (w, day) in all.into_iter().filter(|(w, _)| series.hour(w.start) >= from) {
            let truth = rain.truth(w.clone());
            let [r, t] = usual
                .get(&key(&w, day))
                .copied()
                .unwrap_or_default()
                .map(|(sum, n)| sum / n);
            for lead in 0..LEADS {
                let ours = match day {
                    true => day_chance(model, &rain, w.clone(), lead),
                    false => model.of(&rain, w.clone(), lead),
                };
                let models = rain.agreement(&w, lead, 0.1);
                if !models.is_finite() {
                    continue;
                }
                let ours = ours.unwrap_or(Outcome::UNKNOWN);
                out.push(Case {
                    city,
                    lead,
                    day,
                    truth,
                    ours,
                    soon: match w
                        .start
                        .checked_sub(1 + STATIONS[city].report_lag().max(series.report_delay()))
                    {
                        Some(last) if !day && lead == 0 => model.after(last, &rain, w.clone(), 0),
                        _ => None,
                    }
                    .map_or(f32::NAN, |c| c.rain),
                    models,
                    usual: Outcome { rain: r, thunder: t },
                });
            }
        }
        out
    });
    let cases: Vec<Case> = cases.into_iter().flatten().collect();

    for case in &cases {
        case.verify()?;
    }
    let compare = |name: &str, day: bool, pair: fn(&Case) -> (f32, f32)| Chances {
        name: name.into(),
        scores: [usize::MAX, BRAZIL].map(|limit| {
            std::array::from_fn(|lead| {
                probability(
                    cases
                        .iter()
                        .filter(|c| c.day == day && c.lead == lead)
                        .map(|c| (c.city, pair(c))),
                    limit,
                )
            })
        }),
    };
    let rain = |day: bool| {
        vec![
            compare(OURS, day, |c| (c.ours.rain, c.truth.rain)),
            compare(VOTE, day, |c| (c.models, c.truth.rain)),
            compare("Usual for the month", day, |c| (c.usual.rain, c.truth.rain)),
        ]
    };
    let mut three_hours = rain(false);
    three_hours.push(compare("This project, right after a station report", false, |c| {
        (c.soon, c.truth.rain)
    }));
    Ok(RainMetrics {
        day: rain(true),
        three_hours,
        thunder_day: vec![
            compare(OURS, true, |c| (c.ours.thunder, c.truth.thunder)),
            compare("Usual for the month", true, |c| (c.usual.thunder, c.truth.thunder)),
        ],
        reliability: std::array::from_fn(|bin| {
            let inside = |c: &&Case| c.day && c.lead == 0 && (c.ours.rain * 10.0).min(9.0) as usize == bin;
            chance(cases.iter().filter(inside).map(|c| (c.ours.rain, c.truth.rain))).map(|s| (s.n, s.frequency))
        }),
    })
}

/// Descriptive historical alerts. The day being completed uses an earlier
/// forecast. The last row of that day's truth is not an issued forecast.
fn judge_warnings(bundle: &Bundle, runs: &[Run], paths: &[Paths; LEADS], threads: usize) -> Result<Vec<WarningScore>> {
    let by_city = parallel(runs, threads, |run| {
        let hourly = run.hourly();
        let daily = Daily::new(&hourly, &run.published);
        let (rain, reports) = (Rain::new(&hourly), Reports::new(&run.series));
        let days: Vec<usize> = (0..daily.days().len())
            .filter(|&d| {
                daily.days()[d].hours.start >= run.first && daily.days()[d].complete(&run.series, STATIONS[run.city].tz)
            })
            .collect();
        let hours = |d: usize| daily.days()[d].hours.clone();
        let forecast = |d: usize, lead: usize| {
            let Outcome { rain, thunder } =
                day_chance(&bundle.chances, &rain, hours(d), lead).unwrap_or(Outcome::UNKNOWN);
            let max = bundle
                .daily(&daily, paths, d, lead, Extreme::Max)
                .map_or(f32::NAN, |[_, v, _]| v);
            Seen { max, rain, thunder }
        };
        let lag = STATIONS[run.city].report_lag().max(run.series.report_delay());
        let mut issued = Vec::new();
        for (n, &today) in days.iter().enumerate() {
            let start = hours(today).end;
            let mut future = Vec::new();
            for (k, &d) in days.iter().skip(n + 1).take(2).enumerate() {
                ensure!(
                    d == today + 1 + k
                        && hours(d - 1).end == hours(d).start
                        && daily.days()[d - 1].date.succ_opt() == Some(daily.days()[d].date),
                    "nonconsecutive warning dates"
                );
                let age = alert_age(start, hours(d).start)?;
                future.push(forecast(d, age));
            }
            issued.push(issue_alerts(forecast(today, 0), &future, recent(&reports, start, lag))?);
        }
        // Only the score below receives subsequently observed complete days.
        let truth: Vec<Seen> = days
            .iter()
            .map(|&d| {
                let Outcome { rain, thunder } = reports.during(&hours(d));
                Seen {
                    max: daily.truth(d).max,
                    rain,
                    thunder,
                }
            })
            .collect();
        warnings(&truth, &issued)
    })
    .into_iter()
    .collect::<Result<Vec<_>>>()?;
    let sum = |k: usize, limit: usize| {
        let mut sum = [Warned::default(); 2];
        for city in by_city.iter().take(limit) {
            for (total, w) in sum.iter_mut().zip(&city[k].1) {
                total.events += w.events;
                total.caught += w.caught;
                total.issued += w.issued;
                total.right += w.right;
            }
        }
        sum
    };
    let kinds = by_city[0].iter().map(|(kind, _)| *kind).enumerate();
    Ok(kinds
        .map(|(k, kind)| WarningScore {
            kind,
            scores: [usize::MAX, BRAZIL].map(|limit| sum(k, limit)),
        })
        .collect())
}

/// One day in a city: measured (`rain` and `thunder` are 0 or 1) or forecast (chances).
#[derive(Debug, Clone, Copy)]
pub struct Seen {
    pub max: f32,
    pub rain: f32,
    pub thunder: f32,
}

/// A change in the daily maximum that everybody notices, °C.
const REAL_SWING: f32 = 5.0;

/// Latest eligible whole band at the common issue, one hour before
/// tomorrow's first slot. If tomorrow lasts 25 hours, band 2 would be
/// issued one hour too late for the day after; band 3 is used instead.
fn alert_age(start: usize, target: usize) -> Result<usize> {
    let age = target
        .checked_sub(start)
        .context("warning before the issue")?
        .div_ceil(24);
    ensure!(age < LEADS, "unsupported alert lead");
    Ok(age)
}

fn recent(reports: &Reports, start: usize, lag: usize) -> Option<bool> {
    let end = start.checked_sub(lag)?;
    let begin = end.checked_sub(24)?;
    let v = reports.during(&(begin..end)).rain;
    v.is_finite().then_some(v > 0.5)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Bulletin {
    horizons: usize,
    issued: Vec<(AlertKind, usize)>,
}

/// Seal the actual decisions before joining any verification labels.
pub fn issue_alerts(today: Seen, future: &[Seen], rain: Option<bool>) -> Result<Bulletin> {
    ensure!(future.len() <= 2, "at most two future days");
    let day = |s: Seen| {
        let known = |v: f32| v.is_finite().then_some(f64::from(v));
        DayForecast {
            max_c: known(s.max),
            rain_probability: known(s.rain),
            thunder_probability: known(s.thunder),
            ..DayForecast::default()
        }
    };
    let days: Vec<_> = std::iter::once(today).chain(future.iter().copied()).map(day).collect();
    let issued = alerts(&days, rain)
        .into_iter()
        .filter(|a| a.ahead > 0)
        .map(|a| (a.kind, a.ahead))
        .collect();
    Ok(Bulletin {
        horizons: future.len(),
        issued,
    })
}

/// Judge sealed warnings, including all misses. An omitted bulletin or
/// horizon cannot remove a hard target from the event counts.
pub fn warnings(truth: &[Seen], bulletins: &[Bulletin]) -> Result<Vec<(AlertKind, [Warned; 2])>> {
    ensure!(truth.len() == bulletins.len(), "warning calendar length mismatch");
    let kinds = [
        AlertKind::Storm,
        AlertKind::Cooling,
        AlertKind::RainReturns,
        AlertKind::Warming,
    ];
    let mut result = kinds.map(|kind| (kind, [Warned::default(); 2]));
    for (today, b) in bulletins.iter().enumerate() {
        ensure!(
            b.horizons == (truth.len() - 1 - today).min(2),
            "missing warning horizon"
        );
        for (kind, scores) in &mut result {
            for ahead in 1..=b.horizons {
                let (before, on) = (truth[today + ahead - 1], truth[today + ahead]);
                let measure = match kind {
                    AlertKind::Storm => on.thunder - 0.5,
                    AlertKind::Cooling => before.max - on.max - REAL_SWING,
                    AlertKind::Warming => on.max - before.max - REAL_SWING,
                    AlertKind::RainReturns => on.rain - before.rain - 0.5,
                };
                if measure.is_nan() {
                    continue;
                }
                let happened = measure >= 0.0;
                let announced = b.issued.contains(&(*kind, ahead));
                let s = &mut scores[ahead - 1];
                s.events += usize::from(happened);
                s.issued += usize::from(announced);
                s.caught += usize::from(happened && announced);
                s.right += usize::from(happened && announced);
            }
        }
    }
    Ok(result.to_vec())
}

/// Full local-day mask, both definitions of the verification target and both
/// component forecasts. Keep hours with an unobserved temperature visible.
pub fn save_days(bundle: &Bundle, runs: &[Run], path: &Path) -> Result<()> {
    let paths = bundle.workshop.paths();
    let mut out = BufWriter::new(File::create_new(path)?);
    writeln!(
        out,
        "city,date,first,lead,side,hours,reports,complete,truth,models,hourly,trees,paths,low,point,high"
    )?;
    for run in runs {
        let hourly = run.hourly();
        let daily = Daily::new(&hourly, &run.published);
        for (d, day) in daily
            .days()
            .iter()
            .enumerate()
            .filter(|(_, d)| d.hours.start >= run.first && d.complete(&run.series, STATIONS[run.city].tz))
        {
            let first = run.series.hour(day.hours.start);
            let n = day.reports(&run.series);
            let complete = u8::from(day.hours.len() == n);
            for lead in 0..LEADS {
                for side in Extreme::BOTH {
                    let truth = daily.truth(d).of(side);
                    let plain = daily.unadjusted(d, lead, side);
                    let values = daily
                        .row(d, lead, side)
                        .and_then(|row| {
                            let [low, point, high] = bundle.daily(&daily, &paths, d, lead, side)?;
                            let middle = paths[lead].extreme(&daily.hours(d, lead), side)[1];
                            let [trees, analogues] = bundle.extreme(side).opinions(run.city, lead, &row, middle);
                            Some([row.base, trees, analogues, low, point, high])
                        })
                        .unwrap_or([f32::NAN; 6]);
                    let label = match side {
                        Extreme::Max => "max",
                        Extreme::Min => "min",
                    };
                    write!(
                        out,
                        "{},{},{first},{},{label},{},{n},{complete},{truth},{plain}",
                        STATIONS[run.city].slug,
                        day.date,
                        lead + 1,
                        day.hours.len()
                    )?;
                    for v in values {
                        write!(out, ",{v}")?;
                    }
                    writeln!(out)?;
                }
            }
        }
    }
    Ok(out.flush()?)
}

/// Compare the raw probability with the coherent probability under a common
/// nominal horizon band (first−1−24·lead). Rows retain unsupported days as missing.
pub fn save_events(bundle: &Bundle, runs: &[Run], path: &Path) -> Result<()> {
    let mut out = BufWriter::new(File::create_new(path)?);
    writeln!(
        out,
        "city,date,first,lead,len,rain,rain_raw,rain_coherent,storm,storm_raw,storm_coherent"
    )?;
    for run in runs {
        let hourly = run.hourly();
        let rain = Rain::new(&hourly);
        for day in local_days(&run.series, STATIONS[run.city].tz)
            .into_iter()
            .filter(|d| d.hours.start >= run.first && d.complete(&run.series, STATIONS[run.city].tz))
        {
            let w = day.hours;
            let truth = rain.truth(w.clone());
            for lead in 0..LEADS {
                let raw = bundle
                    .chances
                    .unconstrained(&rain, w.clone(), lead, w.start)
                    .unwrap_or(Outcome::UNKNOWN);
                let coherent = bundle.chances.of(&rain, w.clone(), lead).unwrap_or(Outcome::UNKNOWN);
                writeln!(
                    out,
                    "{},{},{},{},{},{},{},{},{},{},{}",
                    STATIONS[run.city].slug,
                    day.date,
                    run.series.hour(w.start),
                    lead + 1,
                    w.len(),
                    truth.rain,
                    raw.rain,
                    coherent.rain,
                    truth.thunder,
                    raw.thunder,
                    coherent.thunder
                )?;
            }
        }
    }
    Ok(out.flush()?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_are_counted_but_station_weights_are_fixed() {
        let mut errors = vec![(0, 0, 10.)];
        errors.extend([(1, 0, 0.); 9]);
        let scored = temperature(&errors, 2, 0).unwrap();
        assert_eq!(
            (scored.n, scored.mae, scored.rmse, scored.bias, scored.within_2c),
            (10, 5., 5., 5., 0.5)
        );
        let p = probability(errors.into_iter().map(|(city, _, e)| (city, (0., e / 10.))), 2).unwrap();
        assert_eq!((p.n, p.frequency, p.brier, p.right), (10, 0.5, 0.5, 0.5));
        let mut inside = Inside::default();
        inside.count(0, 10., [-1., 0., 1.]).unwrap();
        for _ in 0..9 {
            inside.count(1, 0., [-1., 0., 1.]).unwrap();
        }
        assert_eq!(inside.share(), 0.5);
        assert!(inside.count(0, 10., [-1., f32::NAN, 1.]).is_err());
        assert!(inside.count(1, 0., [1., 0., -1.]).is_err());
    }

    #[test]
    fn losing_a_storm_or_a_wet_day_cannot_improve_the_denominator() {
        let mut row = Case {
            city: 0,
            lead: 0,
            day: true,
            truth: Outcome { rain: 1., thunder: 1. },
            ours: Outcome { rain: 0., thunder: 0. },
            soon: f32::NAN,
            models: 0.6,
            usual: Outcome::UNKNOWN,
        };
        assert!(row.verify().is_ok());
        row.ours.thunder = f32::NAN;
        assert!(row.verify().is_err());
        row.ours.thunder = 0.;
        row.ours.rain = f32::NAN;
        assert!(row.verify().is_err());
        row.ours.rain = 0.;
        row.day = false;
        assert!(row.verify().is_err());
        row.soon = 0.;
        assert!(row.verify().is_ok());
        row.ours.rain = 1.1;
        assert!(row.verify().is_err());
    }

    #[test]
    fn both_forecasts_use_a_single_issue_across_clock_changes() {
        let start = 50;
        for (hours, wanted) in [(0, 0), (23, 1), (24, 1), (25, 2)] {
            let begin = start + hours;
            let age = alert_age(start, begin).unwrap();
            assert_eq!(age, wanted);
            let issued = crate::data::vintage::band_issue(begin as Hour, age).unwrap();
            assert!(issued < start as Hour);
            if age > 0 {
                assert!(crate::data::vintage::band_issue(begin as Hour, age - 1).unwrap() >= start as Hour);
            }
        }
        assert!(alert_age(start, start - 1).is_err());
        assert!(alert_age(start, start + 49).is_err());
    }

    #[test]
    fn corrupting_the_final_unreceived_report_cannot_change_an_alert() {
        for lag in [1, 24] {
            let start = 72;
            let mut s = CitySeries::new(0, 120);
            for o in &mut s.obs {
                o.rain = 0.;
            }
            let issue = |s: &CitySeries| {
                let seen = recent(&Reports::new(s), start, lag);
                let today = Seen {
                    max: 20.,
                    rain: 0.,
                    thunder: 0.,
                };
                let tomorrow = Seen { rain: 1., ..today };
                issue_alerts(today, &[tomorrow], seen).unwrap()
            };
            let original = issue(&s);
            assert!(original.issued.contains(&(AlertKind::RainReturns, 1)));
            for o in &mut s.obs[start - lag..] {
                o.temp = 42.;
                o.rain = 1.;
            }
            assert_eq!(issue(&s), original);
            s.obs[start - lag - 1].rain = 1.;
            assert!(!issue(&s).issued.contains(&(AlertKind::RainReturns, 1)));
            s.obs.fill(crate::data::observations::Obs::MISSING);
            assert_eq!(recent(&Reports::new(&s), start, lag), None);
            assert!(!issue(&s).issued.contains(&(AlertKind::RainReturns, 1)));
        }
    }
}
