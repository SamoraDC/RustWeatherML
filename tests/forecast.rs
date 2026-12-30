//! The live forecast, from aligned inputs to the published structure.

use chrono::{DateTime, Utc};
use rust_weather_ml::{
    clock::{hour_of, Hour},
    data::{
        observations::{Reading, Sky},
        CitySeries, CAPE, CLOUD, GUST, LEADS, N_MODELS,
    },
    features::{daily, hourly, rain, raw},
    models::{
        bundle::{Bundle, ChanceModel, Echo, ExtremeModel, HourlyModel},
        gbdt::{Forest, Node},
        logbook::Likeness,
        master::{plan, Master, Scales},
        nowcast::{Nowcast, REACH},
        workshop::{enrol, Apprentice, School, Workshop},
    },
    production::forecast::{build, CityForecast, Condition, Forecast, Inputs, HORIZON},
    stations::STATIONS,
};

/// Log-odds of -2 (12 %) below the threshold of a rain feature and +2 (88 %) above it.
fn switch(feature: &str, threshold: f32) -> Forest {
    let k = rain::names().iter().position(|n| n == feature).unwrap() as u16;
    let tree = vec![Node::split(k, threshold, 1, 2, 1), Node::leaf(-2.0), Node::leaf(2.0)];
    Forest::new(0.0, vec![tree])
}

/// A shared network that adds `change` °C at every hour, with a spread of 1.05 °C, and has nothing to learn.
fn stubborn(change: f32) -> Master {
    let plan = plan(raw::N);
    let mut numbers = vec![0.0; plan[9].end];
    numbers[plan[5].start] = change;
    Master::new(
        raw::names(),
        Scales {
            mean: vec![0.0; raw::N],
            scale: vec![1.0; raw::N],
            unit: 1.0,
        },
        numbers,
    )
}

/// Networks that add these °C and trees that add nothing, with stations that opened in October.
fn workshop(changes: &[f32], trees: f32) -> Workshop {
    let likeness = Likeness {
        weight: vec![0.0; raw::N],
        worth: 0.1,
        noise: 0.9,
        half_life: 50.0,
    };
    let masters = changes.iter().map(|c| stubborn(*c)).collect();
    let school = School {
        masters,
        likeness,
        trust: [0.0; LEADS],
        trees: [trees; LEADS],
        usual: 1.0,
        reach: [1.28; LEADS],
    };
    let stations = vec![Apprentice::new(&school, hour_of(at("2026-10-01T00:00:00Z"))); STATIONS.len()];
    Workshop { school, stations }
}

/// A bundle that changes nothing except through the newest error, of which half is left after each hour.
fn bundle() -> Bundle {
    let extreme = || ExtremeModel {
        forest: Forest::constant(0.0),
        surplus: [1.0; LEADS],
        offset: vec![[0.0; LEADS]; STATIONS.len()],
    };
    let left = |ahead: usize| 0.5f32.powi(ahead as i32);
    Bundle {
        trained_through: "2026-12-01".into(),
        hourly_features: hourly::names(),
        daily_features: daily::names(),
        hourly: HourlyModel {
            teacher: Forest::constant(0.0),
            students: vec![None; STATIONS.len()],
        },
        workshop: workshop(&[0.0], 1.0),
        nowcast: Nowcast {
            weights: (1..=REACH).map(|k| [[left(k), 0.0, 0.0, 0.0, 0.0]; 24]).collect(),
            left: (1..=REACH).map(|k| (1.0 - left(2 * k)).sqrt()).collect(),
        },
        max: extreme(),
        min: extreme(),
        rain_features: rain::names(),
        chances: ChanceModel {
            rain: switch("wet_models", 0.5),
            thunder: switch("cape_max", 1000.0),
            echo: Vec::new(),
        },
    }
}

fn at(stamp: &str) -> DateTime<Utc> {
    stamp.parse().unwrap()
}

/// Models forecast a clean cycle, 17–27 °C, peaking at 18:00 UTC. The station agrees until `issue`.
fn world(issue: DateTime<Utc>) -> Inputs {
    let now: Hour = hour_of(issue);
    let start = now - 62 * 24;
    let len = (62 + 5) * 24;
    let cycle = |h: Hour| 22.0 + 5.0 * ((h.rem_euclid(24) as f32 - 12.0) * std::f32::consts::TAU / 24.0).sin();
    let mut city = CitySeries::new(start, len);
    for i in 0..len {
        let h = city.hour(i);
        city.temp[i] = [[cycle(h); N_MODELS]; LEADS];
        city.precip[i] = [[0.0; N_MODELS]; LEADS];
        city.phys[i] = [[0.0; 10]; LEADS];
        if h <= now {
            city.obs[i].temp = cycle(h);
            city.obs[i].rain = 0.0;
        }
    }
    let reading = Reading {
        minute: now * 60,
        temp: cycle(now),
        dew: 15.0,
        rain: Some(false),
        thunder: Some(false),
        sky: Sky::Partly,
    };
    Inputs {
        issue,
        series: vec![city; STATIONS.len()],
        latest: vec![Some(reading); STATIONS.len()],
        problems: Vec::new(),
    }
}

/// Makes the São Paulo thermometer read `temp` in the current hour.
fn measure(inputs: &mut Inputs, temp: f32) {
    let i = inputs.series[0].index(hour_of(inputs.issue)).unwrap();
    inputs.series[0].obs[i].temp = temp;
    inputs.latest[0].as_mut().unwrap().temp = temp;
}

fn city<'a>(f: &'a Forecast, name: &str) -> &'a CityForecast {
    f.cities.iter().find(|c| c.city == name).unwrap()
}

#[test]
fn now_is_the_latest_reading_and_not_last_nights_23h() {
    // Regression for the main v2 bug: at 17:17 in São Paulo it published the 23:00 value of the
    // day before, 3-5 °C too cold through every Brazilian afternoon.
    let mut inputs = world(at("2026-12-23T20:17:00Z"));
    measure(&mut inputs, 31.0);
    let f = build(&bundle(), &inputs);
    let now = city(&f, "Sao Paulo").now.as_ref().unwrap();
    assert_eq!(now.temperature_c, 31.0);
    assert_eq!(now.local_time, "2026-12-23T17:00");
    assert!(now.measured);
    assert_eq!(f.generated_at_utc, "2026-12-23T20:17:00Z");
}

#[test]
fn hours_start_after_the_run_and_cover_three_days() {
    let f = build(&bundle(), &world(at("2026-12-23T20:17:00Z")));
    let h = &city(&f, "Sao Paulo").hourly;
    assert_eq!(h.first_hour_utc, "2026-12-23T21:00:00Z");
    assert_eq!(
        (HORIZON, h.temperature_c.len(), h.low_c.len(), h.models_mean_c.len()),
        (72, 72, 72, 72)
    );
    assert!(h.temperature_c.iter().all(Option::is_some));
}

#[test]
fn the_first_hours_lean_on_the_thermometer_and_then_let_go() {
    let mut inputs = world(at("2026-12-23T20:17:00Z"));
    let calm = build(&bundle(), &inputs);
    let model = calm.cities[0].now.as_ref().unwrap().temperature_c as f32;
    measure(&mut inputs, model + 4.0);
    let f = build(&bundle(), &inputs);
    let change = |k: usize| {
        f.cities[0].hourly.temperature_c[k - 1].unwrap() - calm.cities[0].hourly.temperature_c[k - 1].unwrap()
    };
    assert!((change(1) - 2.0).abs() < 0.11, "{}", change(1));
    assert!((change(2) - 1.0).abs() < 0.11);
    assert!(change(30).abs() < 0.11);
    let width = |k: usize| f.cities[0].hourly.high_c[k - 1].unwrap() - f.cities[0].hourly.low_c[k - 1].unwrap();
    assert!(width(1) < width(30), "a fresh reading makes the next hour more certain");
}

#[test]
fn the_networks_and_the_trees_each_have_their_say() {
    let inputs = world(at("2026-12-23T20:17:00Z"));
    let hours = |workshop: Workshop| build(&Bundle { workshop, ..bundle() }, &inputs).cities.remove(0).hourly;
    // The networks add 2 °C on average, the trees nothing. By then the last reading no longer matters.
    let (plain, both) = (hours(workshop(&[0.0], 1.0)), hours(workshop(&[1.0, 3.0], 0.25)));
    for k in 30..HORIZON {
        let change = both.temperature_c[k].unwrap() - plain.temperature_c[k].unwrap();
        assert!((change - 1.5).abs() < 0.11, "hour {k}: {change}");
        let [below, above] = [both.low_c[k], both.high_c[k]].map(|v| v.unwrap() - both.temperature_c[k].unwrap());
        assert!(below < -0.3 && above > 0.3, "hour {k}: from {below} to {above}");
    }
}

#[test]
fn networks_without_a_single_report_still_forecast() {
    let mut inputs = world(at("2026-12-23T20:17:00Z"));
    inputs.series[0].obs.iter_mut().for_each(|o| o.temp = f32::NAN);
    let bundle = Bundle {
        workshop: workshop(&[2.0], 0.5),
        ..bundle()
    };
    let hours = build(&bundle, &inputs).cities.remove(0).hourly;
    assert!(hours
        .temperature_c
        .iter()
        .chain(&hours.low_c)
        .chain(&hours.high_c)
        .all(Option::is_some));
}

/// The highest of 24 uncertain hours is higher than the highest forecast, and the range says how much is not known.
#[test]
fn tomorrows_range_comes_from_the_errors_of_past_days() {
    let mut inputs = world(at("2026-12-23T20:17:00Z"));
    // Only already-enrolled errors form the distribution of daily trajectories.
    // A short live download alone cannot fill an empty bundle.
    let prepared = |inputs: &Inputs| {
        let mut fitted = bundle();
        let series = &inputs.series[0];
        let trees: Vec<_> = series.temp.iter().map(|t| t.map(|row| row[0])).collect();
        let end = hour_of(inputs.issue).div_euclid(24) * 24;
        fitted.workshop.stations[0] = enrol(&fitted.workshop.school, &STATIONS[0], series, &trees, end).0;
        assert!(fitted.workshop.paths().iter().all(|paths| paths.len() >= 50));
        fitted
    };
    let calm = build(&prepared(&inputs), &inputs).cities[0].daily[1].clone();
    assert_eq!(
        (calm.max_low_c, calm.max_c, calm.max_high_c),
        (Some(27.0), Some(27.0), Some(27.0))
    );
    let series = &mut inputs.series[0];
    let now = series.index(hour_of(inputs.issue)).unwrap();
    for i in 0..now - 24 {
        // Full São Paulo days, avoiding the ambiguous median of two equal point masses.
        series.obs[i].temp += [-2.0, 0.0, 2.0][(series.hour(i) - 3).div_euclid(24).rem_euclid(3) as usize];
    }
    assert!(bundle().workshop.paths().iter().all(|p| p.is_empty()));
    let day = build(&prepared(&inputs), &inputs).cities[0].daily[1].clone();
    let [low, value, high] = [day.max_low_c, day.max_c, day.max_high_c].map(Option::unwrap);
    assert!(low < value - 0.5 && value + 0.5 < high, "{low} {value} {high}");
}

#[test]
fn todays_maximum_is_never_below_what_was_already_measured() {
    let mut inputs = world(at("2026-12-23T20:17:00Z"));
    measure(&mut inputs, 34.0);
    let today = build(&bundle(), &inputs).cities[0].daily[0].clone();
    assert_eq!((today.date.as_str(), today.max_c), ("2026-12-23", Some(34.0)));
    assert!(today.max_low_c.unwrap() >= 34.0);
}

#[test]
fn an_extreme_that_can_no_longer_change_is_reported_as_settled() {
    let inputs = world(at("2026-12-24T01:10:00Z")); // 22:10 in São Paulo
    let today = build(&bundle(), &inputs).cities[0].daily[0].clone();
    assert_eq!((today.date.as_str(), today.max_c), ("2026-12-23", Some(27.0)));
    assert_eq!((today.max_low_c, today.max_high_c), (Some(27.0), Some(27.0)));
}

#[test]
fn each_city_gets_its_own_calendar() {
    let f = build(&bundle(), &world(at("2026-12-23T20:17:00Z")));
    let dates = |name: &str| city(&f, name).daily.iter().map(|d| d.date.clone()).collect::<Vec<_>>();
    assert_eq!(dates("Tokyo"), ["2026-12-24", "2026-12-25", "2026-12-26"]);
    assert_eq!(dates("Los Angeles"), ["2026-12-23", "2026-12-24", "2026-12-25"]);
    assert!(f
        .cities
        .iter()
        .all(|c| c.daily.iter().all(|d| d.max_c.is_some() && d.min_c.is_some())));
}

#[test]
fn a_city_without_a_recent_reading_says_that_now_is_an_estimate() {
    let mut inputs = world(at("2026-12-23T20:17:00Z"));
    inputs.latest[8] = None;
    let now = hour_of(inputs.issue);
    for i in 0..inputs.series[8].len() {
        if inputs.series[8].hour(i) > now - 20 {
            inputs.series[8].obs[i].temp = f32::NAN;
        }
    }
    let f = build(&bundle(), &inputs);
    let oslo = city(&f, "Oslo").now.as_ref().unwrap();
    assert!(!oslo.measured);
    assert!((oslo.temperature_c - 26.3).abs() < 0.11, "{}", oslo.temperature_c);
}

#[test]
fn losing_a_model_or_a_driver_never_removes_a_city() {
    // Regression: one null column used to drop London from the whole run.
    let mut inputs = world(at("2026-12-23T20:17:00Z"));
    for i in 0..inputs.series[6].len() {
        for lead in 0..LEADS {
            inputs.series[6].temp[i][lead][3] = f32::NAN;
            inputs.series[6].phys[i][lead][GUST] = f32::NAN;
        }
    }
    let f = build(&bundle(), &inputs);
    assert_eq!(f.cities.len(), STATIONS.len());
    assert!(city(&f, "London").hourly.temperature_c.iter().all(Option::is_some));
}

#[test]
fn the_published_json_can_be_read_back() {
    let f = build(&bundle(), &world(at("2026-12-23T20:17:00Z")));
    let text = serde_json::to_string(&f).unwrap();
    let back: Forecast = serde_json::from_str(&text).unwrap();
    assert_eq!(back.schema_version, 3);
    assert_eq!(serde_json::to_string(&back).unwrap(), text);
    assert!(text.len() < 90_000, "{} bytes", text.len());
}

#[test]
fn an_hour_that_was_already_reported_is_published_as_measured() {
    // METAR issued at 20:50 is the 21:00 observation, which is the first published hour.
    let mut inputs = world(at("2026-12-23T20:55:00Z"));
    let next = inputs.series[0].index(hour_of(inputs.issue)).unwrap() + 1;
    inputs.series[0].obs[next].temp = 30.4;
    let h = build(&bundle(), &inputs).cities.remove(0).hourly;
    assert_eq!(
        (h.temperature_c[0], h.low_c[0], h.high_c[0]),
        (Some(30.4), Some(30.4), Some(30.4))
    );
}

/// Every model expects 5 mm in the hour that starts at `stamp`.
fn rain_at(inputs: &mut Inputs, stamp: &str) -> usize {
    let i = inputs.series[0].index(hour_of(at(stamp))).unwrap();
    inputs.series[0].precip[i] = [[5.0; N_MODELS]; LEADS];
    i
}

#[test]
fn todays_chance_of_rain_is_about_what_is_left_of_the_day() {
    let issue = "2026-12-23T20:17:00Z"; // 17:17 in São Paulo
    let mut inputs = world(at(issue));
    rain_at(&mut inputs, "2026-12-23T15:00:00Z");
    let day = |inputs: &Inputs, d: usize| build(&bundle(), inputs).cities[0].daily[d].clone();
    assert_eq!(day(&inputs, 0).rain_probability, Some(0.12), "that shower is over");
    rain_at(&mut inputs, "2026-12-23T23:00:00Z");
    assert_eq!(day(&inputs, 0).rain_probability, Some(0.88));
    assert_eq!(day(&inputs, 1).rain_probability, Some(0.12));
    assert_eq!(
        (day(&inputs, 0).rain_mm, day(&inputs, 0).condition),
        (Some(5.0), Condition::Rain)
    );

    assert_eq!(build(&bundle(), &inputs).cities[0].rained_24h, Some(false));
    let earlier = inputs.series[0].index(hour_of(at("2026-12-23T01:00:00Z"))).unwrap();
    inputs.series[0].obs[earlier].rain = 1.0;
    assert_eq!(build(&bundle(), &inputs).cities[0].rained_24h, Some(true));

    let late = build(&bundle(), &world(at("2026-12-24T02:10:00Z"))).cities[0].daily[0].clone(); // 23:10
    assert_eq!(
        (late.date.as_str(), late.rain_probability),
        ("2026-12-23", None),
        "nothing left to forecast"
    );
}

#[test]
fn a_day_is_at_least_as_likely_to_be_wet_as_any_of_its_parts() {
    let mut inputs = world(at("2026-12-23T20:17:00Z"));
    rain_at(&mut inputs, "2026-12-24T18:00:00Z");
    let mut picky = bundle();
    picky.chances.rain = switch("peak", 4.0);
    let c = build(&picky, &inputs).cities.remove(0);
    assert_eq!(c.hourly.rain_3h.len(), HORIZON / 3);
    // 18:00 UTC is 21 hours after the first published hour: the eighth slot.
    assert_eq!(c.hourly.rain_3h.iter().position(|p| *p == Some(0.88)), Some(7));
    assert_eq!(c.daily[1].rain_probability, Some(0.88));

    // A daily model that disagrees must not contradict the slots.
    let hours = rain::names().iter().position(|n| n == "hours").unwrap() as u16;
    picky.chances.rain = Forest::new(
        0.0,
        vec![vec![
            Node::split(hours, 4.0, 1, 2, 1),
            Node::leaf(1.0),
            Node::leaf(-1.0),
        ]],
    );
    let c = build(&picky, &inputs).cities.remove(0);
    assert_eq!(
        (c.hourly.rain_3h[7], c.daily[1].rain_probability),
        (Some(0.73), Some(0.73))
    );
}

#[test]
fn rain_at_the_station_now_raises_the_chance_of_the_next_hours_only() {
    let mut inputs = world(at("2026-12-23T20:17:00Z"));
    let now = inputs.series[0].index(hour_of(inputs.issue)).unwrap();
    let mut b = bundle();
    b.chances.echo = vec![
        Echo {
            rain: [-1.0, 3.0],
            thunder: [0.0, 4.0],
        },
        Echo {
            rain: [0.0, 2.0],
            thunder: [0.0, 0.0],
        },
    ];
    let look = |inputs: &Inputs| {
        let c = build(&b, inputs).cities.remove(0);
        (c.hourly.rain_3h[0], c.hourly.rain_3h[1], c.daily[0].clone())
    };
    let (first, second, _) = look(&inputs);
    assert_eq!((first, second), (Some(0.05), Some(0.12)), "dry now: log-odds -2 - 1");

    inputs.series[0].obs[now].rain = 1.0;
    inputs.series[0].obs[now].thunder = 1.0;
    let (first, second, today) = look(&inputs);
    assert_eq!((first, second), (Some(0.73), Some(0.12)), "wet now: log-odds -2 + 3");
    assert_eq!(
        (today.rain_probability, today.thunder_probability, today.condition),
        (Some(0.73), Some(0.88), Condition::Thunderstorm),
        "a storm that is going on belongs in what is left of today"
    );

    inputs.series[0].obs[now].rain = f32::NAN;
    inputs.series[0].obs[now - 1].rain = 1.0;
    assert_eq!(look(&inputs).0, Some(0.5), "a report one hour old counts for less");
    for i in now - 6..=now {
        inputs.series[0].obs[i].rain = f32::NAN;
    }
    assert_eq!(look(&inputs).0, Some(0.12), "old reports say nothing");
}

#[test]
fn a_day_is_never_wetter_than_all_its_parts_together() {
    let mut picky = bundle();
    // Any whole day: 88 %. Any three hours: 1.8 %.
    let hours = rain::names().iter().position(|n| n == "hours").unwrap() as u16;
    picky.chances.rain = Forest::new(
        0.0,
        vec![vec![
            Node::split(hours, 4.0, 1, 2, 1),
            Node::leaf(-4.0),
            Node::leaf(2.0),
        ]],
    );
    let c = build(&picky, &world(at("2026-12-23T20:17:00Z"))).cities.remove(0);
    assert_eq!(c.hourly.rain_3h[5], Some(0.02));
    // Tomorrow in São Paulo has eight slots: 8 * 1.8 %.
    assert_eq!(c.daily[1].rain_probability, Some(0.14));
}

#[test]
fn an_even_chance_of_rain_is_not_drawn_as_a_sunny_day() {
    let inputs = world(at("2026-12-23T20:17:00Z"));
    let tomorrow = |odds: f32| {
        let mut b = bundle();
        b.chances.rain = Forest::constant(odds);
        let day = build(&b, &inputs).cities[0].daily[1].clone();
        (day.rain_probability, day.condition)
    };
    assert_eq!(
        tomorrow(-0.016),
        (Some(0.5), Condition::Rain),
        "49.6 % is shown as 50 %"
    );
    assert_eq!(tomorrow(-0.6), (Some(0.35), Condition::PartlyCloudy));
    assert_eq!(tomorrow(-2.0), (Some(0.12), Condition::Clear));
}

#[test]
fn the_icon_of_a_day_shows_storms_then_rain_then_clouds() {
    let mut inputs = world(at("2026-12-23T20:17:00Z"));
    let tomorrow = |inputs: &Inputs| build(&bundle(), inputs).cities[0].daily[1].clone();
    assert_eq!(tomorrow(&inputs).condition, Condition::Clear);
    let noon = inputs.series[0].index(hour_of(at("2026-12-24T15:00:00Z"))).unwrap();
    for i in noon - 3..noon + 3 {
        inputs.series[0].phys[i].iter_mut().for_each(|p| p[CLOUD] = 100.0);
        inputs.series[0].phys[i].iter_mut().for_each(|p| p[CLOUD + 7] = 100.0);
    }
    assert_eq!(tomorrow(&inputs).condition, Condition::PartlyCloudy);
    rain_at(&mut inputs, "2026-12-24T15:00:00Z");
    assert_eq!(tomorrow(&inputs).condition, Condition::Rain);
    inputs.series[0].phys[noon][0][CAPE] = 2500.0;
    let day = tomorrow(&inputs);
    assert_eq!(
        (day.condition, day.thunder_probability),
        (Condition::Thunderstorm, Some(0.88))
    );
}

#[test]
fn a_bad_bundle_cannot_be_written_over_a_known_good_one() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("candidate.gz");
    let mut b = bundle();
    b.save(&path).unwrap();
    let previous = std::fs::read(&path).unwrap();
    Bundle::load(&path).unwrap();
    b.workshop.school.usual = 0.;
    assert!(b.save(&path).is_err());
    assert_eq!(std::fs::read(&path).unwrap(), previous);
    b.workshop.school.usual = 1.;
    b.workshop.school.masters[0].scales.scale[0] = 0.;
    assert!(b.validate().is_err());
    b.workshop.school.masters[0].scales.scale[0] = 1.;
    b.nowcast.left[0] = 0.;
    assert!(b.validate().is_err());
    b.nowcast.left[0] = 1.;
    b.min.offset.pop();
    assert!(b.validate().is_err());
    let mut missing = bundle();
    missing.workshop.school.masters.clear();
    assert!(missing.validate().is_err());
    let mut incompatible = bundle();
    incompatible.chances.rain = Forest::new(
        0.,
        vec![vec![Node::split(500, 0., 1, 2, 2), Node::leaf(1.), Node::leaf(-1.)]],
    );
    assert!(incompatible.validate().is_err());
}

mod common;

#[test]
fn a_release_depends_on_bytes_dates_and_out_of_time_evidence() {
    use rust_weather_ml::production::release::{sha256, Release};
    use serde_json::json;
    use std::fs;
    let tmp = tempfile::tempdir().unwrap();
    let p = tmp.path();
    let today = "2026-12-28".parse().unwrap();
    let file = p.join("bundle.json.gz");
    bundle().save(&file).unwrap();
    let weights = fs::read(&file).unwrap();
    let mut metrics = common::metrics();
    metrics.holdout_start = "2026-12-09".into();
    metrics.holdout_end = "2026-12-22".into();
    let summary = serde_json::to_vec(&metrics).unwrap();
    fs::write(p.join("metrics.json"), &summary).unwrap();
    // Fictitious data in an isolated temporary directory. Only the checks are being tested.
    let evidence = json!({
        "study_gain_percent":1.25,"winning_cities":11,"blocks":18,"winning_blocks":14,
        "negative_control_percent": -0.1, "confirmation_gain_percent":0.86,
        "paired_lower_95_percent":0.22,"holm_p":0.031
    });
    let review = json!({
        "format":1,"bundle_sha256":sha256(&weights),"metrics_sha256":sha256(&summary),
        "reference_sha256":sha256(b"baseline"), "protocol_sha256":sha256(b"protocol"),
        "receipts_sha256":sha256(b"timestamps"),"planned_keys_sha256":sha256(b"keys"),
        "evaluated_keys_sha256":sha256(b"keys"),"holdout_start":"2026-12-09",
        "holdout_end":"2026-12-22","eligible":12000,"verified_receipts":12000,"missing":0,
        "family_size":4,"release_as_issued":true,"mae":evidence,"crps":evidence
    });
    let put = |v: &serde_json::Value| fs::write(p.join("review.json"), serde_json::to_vec(v).unwrap()).unwrap();
    assert!(Release::load(p, today).is_err());
    put(&review);
    assert_eq!(Release::load(p, today).unwrap().model_id, sha256(&weights));
    assert!(Release::load(p, "2026-12-22".parse().unwrap()).is_err());
    for (ptr, value) in [
        ("/release_as_issued", json!(false)),
        ("/family_size", json!(0)),
        ("/mae/holm_p", json!(0.05001)),
        ("/crps/paired_lower_95_percent", json!(0.0)),
        ("/mae/negative_control_percent", json!(0.001)),
        ("/crps/winning_cities", json!(9)),
        ("/evaluated_keys_sha256", json!(sha256(b"other keys"))),
        ("/reference_sha256", json!(sha256(&weights))),
        ("/missing", json!(1)),
        ("/verified_receipts", json!(11999)),
        ("/metrics_sha256", json!(sha256(&weights))),
        ("/holdout_start", json!("2026-12-08")),
    ] {
        let mut bad = review.clone();
        *bad.pointer_mut(ptr).unwrap() = value;
        put(&bad);
        assert!(Release::load(p, today).is_err(), "{ptr}");
    }
    put(&review);
    let mut invalid = weights.clone();
    invalid.push(0);
    fs::write(&file, invalid).unwrap();
    assert!(Release::load(p, today).is_err());
    let late = Bundle {
        trained_through: "2026-12-02".into(),
        ..bundle()
    };
    late.save(&file).unwrap();
    let mut revised = review;
    revised["bundle_sha256"] = json!(sha256(&fs::read(file).unwrap()));
    put(&revised);
    assert!(format!("{:#}", Release::load(p, today).err().unwrap()).contains("embargo"));
}

#[test]
fn guard_validates_the_forecast_before_any_publication() {
    use rust_weather_ml::production::release::check_forecast;
    let mut f = build(&bundle(), &world(at("2026-12-23T20:17:00Z")));
    check_forecast(&f).unwrap();
    let mut f1 = f.clone();
    f1.cities[3].hourly.low_c[0] = Some(100.);
    assert!(check_forecast(&f1).is_err());
    let mut f2 = f.clone();
    f2.cities[0].daily[1].rain_probability = Some(f64::NAN);
    assert!(check_forecast(&f2).is_err());
    let mut f3 = f.clone();
    f3.cities[0].daily[1].min_c = Some(99.);
    assert!(check_forecast(&f3).is_err());
    let mut f4 = f.clone();
    f4.cities[1].daily.swap(0, 1);
    assert!(check_forecast(&f4).is_err());
    let mut f5 = f.clone();
    f5.cities[7].hourly.first_hour_utc = "2026-12-23T22:00:00Z".into();
    assert!(check_forecast(&f5).is_err());
    f.cities.swap(0, 1);
    assert!(check_forecast(&f).is_err());
}

#[test]
fn unreviewed_live_request_stops_before_network_and_writes() {
    let tmp = tempfile::tempdir().unwrap();
    for flag in ["--dry-run", "--validate-only"] {
        let output = std::process::Command::new(env!("CARGO_BIN_EXE_daily_predictions"))
            .arg("--project-root")
            .arg(tmp.path())
            .arg(flag)
            .output()
            .unwrap();
        assert!(!output.status.success());
        assert!(String::from_utf8_lossy(&output.stderr).contains("review.json"));
        assert_eq!(std::fs::read_dir(tmp.path()).unwrap().count(), 0);
    }
}

#[cfg(feature = "train")]
#[test]
fn changing_ineligible_runs_cannot_change_an_archived_whole_forecast() {
    use rust_weather_ml::data::vintage::snapshot;
    // Synthetic only. Historical age is not a real receipt.
    let stamp = at("2026-12-23T20:00:00Z");
    let at = hour_of(stamp);
    let m = bundle();
    let replay = |poison: bool, positive: bool| {
        let mut inputs = world(stamp);
        inputs.latest.fill(None);
        for (st, s) in STATIONS.iter().zip(&mut inputs.series) {
            let here = s.index(at).unwrap();
            if poison {
                for i in 0..s.len() {
                    if s.hour(i) + st.report_lag() as i64 > at {
                        s.obs[i].temp = 99.;
                        s.obs[i].rain = 1.;
                        s.obs[i].thunder = 1.;
                    }
                    for k in 0..LEADS {
                        if s.hour(i) - 24 * (k as i64 + 1) > at {
                            s.temp[i][k].fill(-80.);
                            s.precip[i][k].fill(80.);
                            s.phys[i][k].fill(80.);
                        }
                    }
                }
            }
            if positive {
                // The eligible age at exactly 24 hours must still matter.
                s.temp[here + 24][0].fill(38.);
            }
            *s = snapshot(s, st, at, 0).unwrap();
        }
        let out = build(&m, &inputs);
        assert_eq!(out.cities.len(), STATIONS.len());
        assert!(out
            .cities
            .iter()
            .all(|c| c.hourly.temperature_c.iter().all(Option::is_some)));
        serde_json::to_vec(&out).unwrap()
    };
    let clean = replay(false, false);
    assert_eq!(clean, replay(true, false));
    assert_ne!(clean, replay(false, true));
}
