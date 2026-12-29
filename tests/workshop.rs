//! The shared networks and one station working together, against the code of the study (tests/fixtures/workshop.json).

#[path = "common/city.rs"]
mod artificial;
#[path = "common/network.rs"]
mod small;

use artificial::{city, spoil, HOURS};
use rust_weather_ml::{
    data::{observations::Obs, CitySeries, LEADS},
    features::{
        daily::Extreme,
        raw::{self, Raw},
    },
    models::{
        logbook::{Likeness, Logbook},
        master::{plan, Master, Scales},
        workshop::{enrol, Apprentice, Estimate, School, Workshop},
    },
    stations::STATIONS,
};
use serde::Deserialize;
use std::slice::from_ref;

#[derive(Deserialize)]
struct Fixture {
    #[serde(flatten)]
    scales: Scales,
    /// Forecasts of days that are over: day `D` at lead `l` knows the days up to `D - l - 2`.
    honest: Vec<Answer>,
    /// Position of the hour of issue. Observations after it are hidden and the station knows every complete day.
    now: usize,
    live: Vec<Answer>,
}

#[derive(Deserialize)]
struct Answer {
    hour: usize,
    lead: usize,
    value: f32,
    spread: f32,
}

fn fixture() -> Fixture {
    serde_json::from_str(include_str!("fixtures/workshop.json")).unwrap()
}

impl Fixture {
    /// A network whose stations forget half in 20 days and whose spread starts at `softplus(spread)`.
    fn drawn(&self, seed: u64, spread: f32) -> Master {
        let forget = (std::f64::consts::LN_2 / 20.0).ln() as f32;
        let mut numbers = small::numbers(raw::N, seed, forget, 0.3f64.ln() as f32);
        numbers[plan(raw::N)[5].start + 1] += spread;
        Master::new(raw::names(), self.scales.clone(), numbers)
    }

    /// The network of the study.
    fn network(&self) -> Master {
        self.drawn(5, 0.0)
    }
}

/// Everything besides the networks: similar weather is similar gap, radiation and wind.
fn school(masters: Vec<Master>) -> School {
    let matters = |name: &String| match name.as_str() {
        "gap" | "rad" | "u" => 0.8,
        "season_cos" => 0.3,
        _ => 0.0,
    };
    let weight = raw::names().iter().map(matters).collect();
    let likeness = Likeness {
        weight,
        worth: 0.2,
        noise: 0.8,
        half_life: 40.0,
    };
    School {
        masters,
        likeness,
        trust: [1.3, 1.1, 0.9],
        trees: [0.2, 0.3, 0.4],
        usual: 0.9,
        reach: [1.3; LEADS],
    }
}

/// The trees of these tests always say 21 °C, and nothing at all at one hour of the day.
fn trees(series: &CitySeries) -> Vec<[f32; LEADS]> {
    (0..series.len())
        .map(|i| [if series.hour(i) % 24 == 7 { f32::NAN } else { 21.0 }; LEADS])
        .collect()
}

/// Forecasts issued at position `now` by a station that starts with the grid.
fn work(school: &School, series: &CitySeries, now: usize) -> Vec<[Estimate; LEADS]> {
    let raw = Raw::new(&STATIONS[0], series, None);
    Apprentice::new(school, series.start)
        .forecast(school, &raw, &trees(series), series.start + now as i64)
        .0
}

/// The same, by the networks alone.
fn networks(master: &Master, series: &CitySeries, now: usize) -> Vec<[Estimate; LEADS]> {
    let raw = Raw::new(&STATIONS[0], series, None);
    let new = Apprentice::new(&school(vec![master.clone()]), series.start);
    new.networks(from_ref(master), &raw, series.start + now as i64)
}

/// Forecasts issued at position `now` of the whole city, from a download that starts at position `first` and a bundle
/// written at position `trained`.
fn resume(school: &School, whole: &CitySeries, trained: usize, first: usize, now: usize) -> Vec<[Estimate; LEADS]> {
    let mut seen = whole.clone();
    seen.obs[now + 1..].fill(Obs::MISSING);
    let end = whole.start + trained as i64;
    let (station, _) = enrol(school, &STATIONS[0], whole, &trees(whole), end);
    let bundle = Workshop {
        school: school.clone(),
        stations: vec![station],
    };
    let packed = serde_json::to_string(&bundle).unwrap();
    let bundle: Workshop = serde_json::from_str(&packed).unwrap();
    let recent = seen.since(seen.hour(first));
    bundle.forecast(0, &STATIONS[0], &recent, &trees(&recent), whole.start + now as i64)
}

#[track_caller]
fn close(a: Estimate, b: Estimate, place: &str) {
    let near = |a: f32, b: f32| (a.is_nan() && b.is_nan()) || (a - b).abs() < 2e-3;
    assert!(
        near(a.value, b.value) && near(a.spread, b.spread),
        "{place}: {a:?} instead of {b:?}"
    );
}

#[test]
fn past_days_are_forecast_like_in_the_study() {
    let f = fixture();
    let forecasts = networks(&f.network(), &city(), HOURS);
    assert!(f.honest.len() > 90);
    for Answer {
        hour,
        lead,
        value,
        spread,
    } in f.honest
    {
        close(
            forecasts[hour][lead],
            Estimate { value, spread },
            &format!("hour {hour} lead {lead}"),
        );
    }
}

#[test]
fn coming_days_use_everything_the_station_knows() {
    let f = fixture();
    let mut series = city();
    series.obs[f.now + 1..].fill(Obs::MISSING);
    let forecasts = networks(&f.network(), &series, f.now);
    assert!(f.live.len() > 50);
    for Answer {
        hour,
        lead,
        value,
        spread,
    } in f.live
    {
        close(
            forecasts[hour][lead],
            Estimate { value, spread },
            &format!("hour {hour} lead {lead}"),
        );
    }
}

/// The error of past forecasts is an honest measure only if none of them saw the future.
#[test]
fn the_future_never_reaches_a_forecast() {
    let school = school(vec![fixture().network()]);
    let before = city();
    let (hour, lead) = (1500, 1);
    let issued = hour - 24 * (lead + 1);
    let mut after = before.clone();
    after.obs[issued + 1..].iter_mut().for_each(|o| o.temp = -40.0);
    for j in 0..HOURS {
        (0..LEADS)
            .filter(|l| j > issued + 24 * (l + 1))
            .for_each(|l| spoil(&mut after, j, l));
    }
    let [a, b] = [&before, &after].map(|series| work(&school, series, HOURS)[hour][lead]);
    assert_eq!(
        (a.value.to_bits(), a.spread.to_bits()),
        (b.value.to_bits(), b.spread.to_bits())
    );
}

/// The training job sees years, the forecast job two months: both must give the same forecasts.
#[test]
fn the_bundle_carries_what_a_short_download_has_lost() {
    let school = school(vec![fixture().network()]);
    let whole = city();
    let (trained, now, first) = (80 * 24, 90 * 24 + 7, 60 * 24);
    let mut seen = whole.clone();
    seen.obs[now + 1..].fill(Obs::MISSING);
    let expected = work(&school, &seen, now);

    let forecasts = resume(&school, &whole, trained, first, now);
    // All ages of the coming hours are published; of the past, the daily models need the value one day ahead.
    for hour in now..HOURS {
        for lead in 0..LEADS {
            close(
                forecasts[hour - first][lead],
                expected[hour][lead],
                &format!("hour {hour} lead {lead}"),
            );
        }
    }
    for hour in first..now {
        let (a, b) = (forecasts[hour - first][0].value, expected[hour][0].value);
        assert!((a - b).abs() < 2e-3, "hour {hour}: {a} instead of {b}");
    }
}

/// JSON has no NaN: an hour that no model covered must not spoil the file.
#[test]
fn a_gap_in_the_forecasts_survives_the_bundle() {
    let (gap, first) = (78 * 24, 60 * 24);
    let mut whole = city();
    whole.temp[gap][0].fill(f32::NAN);
    let forecasts = resume(&school(vec![fixture().network()]), &whole, 80 * 24, first, 90 * 24);
    assert!(forecasts[gap - first][0].value.is_nan());
    assert!(!forecasts[gap - first + 1][0].value.is_nan());
}

/// Without a monthly refresh the download no longer reaches the last lesson: what is known fades, nothing breaks.
#[test]
fn a_station_that_was_away_forgets_as_if_it_had_been_silent() {
    let school = school(vec![fixture().network()]);
    let mut whole = city();
    let (trained, first, now) = (30 * 24, 70 * 24, 95 * 24);
    // The first two weeks of a download lack the days that say what is usual, so the reports return after them.
    // What travels in the bundle is up to seven days behind, and the reports of those days are lost with the rest.
    whole.obs[trained - 7 * 24..first + 15 * 24].fill(Obs::MISSING);
    whole.obs[now + 1..].fill(Obs::MISSING);
    let expected = work(&school, &whole, now);

    let forecasts = resume(&school, &whole, trained, first, now);
    for hour in now..HOURS {
        for lead in 0..LEADS {
            close(
                forecasts[hour - first][lead],
                expected[hour][lead],
                &format!("hour {hour} lead {lead}"),
            );
        }
    }
}

#[test]
fn an_hour_without_any_model_is_left_blank() {
    let school = school(vec![fixture().network()]);
    let mut series = city();
    series.temp[1800][1].fill(f32::NAN);
    let forecasts = work(&school, &series, HOURS);
    assert!(forecasts[1800][1].value.is_nan() && forecasts[1800][1].spread.is_nan());
    assert!(!forecasts[1800][0].value.is_nan());
}

/// Networks trained from different starting points differ by chance; their average is a better forecast than any of them.
#[test]
fn networks_are_averaged_and_their_spreads_too() {
    let f = fixture();
    let masters = [f.network(), f.drawn(6, 1.5)];
    let (series, now) = (city(), HOURS as i64);
    let [a, b] = [0, 1].map(|k| networks(&masters[k], &series, HOURS));
    let raw = Raw::new(&STATIONS[0], &series, None);
    let together =
        Apprentice::new(&school(masters.to_vec()), series.start).networks(&masters, &raw, series.start + now);
    for hour in [85 * 24 + 5, 99 * 24] {
        for lead in 0..LEADS {
            let (a, b) = (a[hour][lead], b[hour][lead]);
            assert!((a.value - b.value).abs() > 0.02 && (a.spread - b.spread).abs() > 0.1);
            let expected = Estimate {
                value: (a.value + b.value) / 2.0,
                spread: ((a.spread.powi(2) + b.spread.powi(2)) / 2.0).sqrt(),
            };
            close(together[hour][lead], expected, &format!("hour {hour} lead {lead}"));
        }
    }
}

/// The published forecast, taken apart: networks, then the logbook, then the trees, then the size of the last errors.
#[test]
fn the_logbook_the_trees_and_the_last_errors_have_their_say() {
    let school = school(vec![fixture().network()]);
    let series = city();
    let (plain, published) = (
        networks(&school.masters[0], &series, HOURS),
        work(&school, &series, HOURS),
    );
    let (raw, trees) = (Raw::new(&STATIONS[0], &series, None), trees(&series));
    let place = |i: usize, lead: usize| {
        school
            .likeness
            .place(&school.masters[0].scales.apply(&raw.row(i, lead).unwrap()))
    };

    let mut book = Logbook::new(&school.likeness, series.start);
    let (mut moved, mut stretched) = (0.0f32, 0.0f32);
    for i in 0..HOURS {
        let hour = series.hour(i);
        for lead in (0..LEADS).filter(|l| !plain[i][*l].value.is_nan()) {
            let (Estimate { value, spread }, place) = (plain[i][lead], place(i, lead));
            let shift = school.trust[lead] * spread * book.shift(&school.likeness, hour, lead, &place);
            let own = value + shift;
            let tree = if trees[i][lead].is_nan() { own } else { trees[i][lead] };
            let expected = own + school.trees[lead] * (tree - own);
            let stretch = book.stretch(&school.likeness, school.usual, hour, lead, &place);
            let label = format!("hour {i} lead {lead}");
            close(
                published[i][lead],
                Estimate {
                    value: expected,
                    spread: spread * stretch,
                },
                &label,
            );
            (moved, stretched) = (moved.max(shift.abs()), stretched.max((stretch - 1.0).abs()));
            let truth = series.obs[i].temp;
            book.write(
                hour,
                lead,
                &place,
                (truth - value) / spread,
                (truth - expected) / spread,
            );
        }
    }
    assert!(
        moved > 0.1 && stretched > 0.05,
        "the example is too tame: {moved} °C, {stretched}"
    );
}

/// The possible days are made of whole days that were measured, at the local clock of the station.
#[test]
fn the_errors_of_whole_days_are_collected_from_the_logbooks() {
    let school = school(vec![fixture().network()]);
    let mut series = city();
    // This station never sleeps on the last days.
    let warm = |i: usize| 20.0 + (i % 24) as f32 / 4.0;
    (90 * 24..HOURS).for_each(|i| series.obs[i].temp = warm(i));
    let (station, published) = enrol(
        &school,
        &STATIONS[0],
        &series,
        &trees(&series),
        series.start + HOURS as i64,
    );
    let workshop = Workshop {
        school,
        stations: vec![station],
    };
    let paths = workshop.paths();
    // Midnight in São Paulo is 3 UTC, so ten nights in a row hold nine whole days.
    assert_eq!(paths.each_ref().map(|p| p.len()), [9; LEADS]);
    let spread = networks(&workshop.school.masters[0], &series, HOURS);
    let error = |i: usize| (warm(i) - published[i][1].value) / spread[i][1].spread;
    let largest = |midnight: usize| (midnight..midnight + 24).map(error).fold(f32::MIN, f32::max);
    let all: Vec<f32> = (0..9).map(|night| largest((90 + night) * 24 + 3)).collect();
    let [low, _, high] = paths[1].extreme(
        &[Estimate {
            value: 0.0,
            spread: 1.0,
        }; 24],
        Extreme::Max,
    );
    assert!(
        low >= all.iter().copied().fold(f32::MAX, f32::min) - 0.03,
        "{low} {all:?}"
    );
    assert!(
        high <= all.iter().copied().fold(f32::MIN, f32::max) + 0.03,
        "{high} {all:?}"
    );
}

#[test]
fn the_first_excluded_report_cannot_change_the_saved_station() {
    let school = school(vec![fixture().drawn(2, 0.0)]);
    let mut series = city();
    let end = 80 * 24;
    let frozen = |s: &CitySeries| {
        let trained = enrol(&school, &STATIONS[0], s, &trees(s), s.hour(end)).0;
        serde_json::to_vec(&trained).unwrap()
    };
    series.obs[end].temp = -2.0;
    let a = frozen(&series);
    series.obs[end].temp = 50.0;
    let b = frozen(&series);
    assert!(a == b, "a held-out observation entered the stored station");
    series.obs[end - 1].temp = -30.0;
    assert!(b != frozen(&series), "the final known hour should matter");
}

#[test]
fn available_through_the_previous_hour_or_previous_day_includes_all_memory_layers() {
    let school = school(vec![fixture().network()]);
    for delay in [1u8, 24] {
        let before = city().with_report_delay(delay);
        let issued = 60 * 24 + 10;
        let mut after = before.clone();
        // This includes the boundary at issue for one-hour reports and the
        // preceding 23 hours for slow reports, also across a UTC midnight.
        after.obs[issued + 1 - usize::from(delay)..]
            .iter_mut()
            .for_each(|o| o.temp = -42.);
        let one = work(&school, &before, HOURS);
        let two = work(&school, &after, HOURS);
        for lead in 0..LEADS {
            let t = issued + 24 * (lead + 1);
            let get = |v: Estimate| [v.value.to_bits(), v.spread.to_bits()];
            assert!(one[t][lead].value.is_finite());
            assert_eq!(get(one[t][lead]), get(two[t][lead]), "lead {lead}, delay {delay}");
        }
    }
}
