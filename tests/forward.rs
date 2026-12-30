//! Mutation tests on synthetic inputs only.
#![cfg(feature = "train")]
#[path = "common/city.rs"]
mod artificial;
#[path = "common/network.rs"]
mod small;
use rust_weather_ml::{
    data::{CitySeries, LEADS},
    features::{
        daily::Extreme,
        raw::{self, Raw},
    },
    models::{
        master::{Master, Scales},
        workshop::{Apprentice, Estimate},
    },
    stations::STATIONS,
    training::{
        forward::{calendar, rehearse_forward, Forward},
        hourly::{Table, BEFORE},
        pipeline::crossfit,
        Forecasts,
    },
};
use std::array::from_fn;
fn masters(seed: u64) -> Vec<Master> {
    let scale = Scales {
        mean: vec![10.; raw::N],
        scale: vec![20.; raw::N],
        unit: 1.5,
    };
    vec![Master::new(
        raw::names(),
        scale,
        small::numbers(raw::N, seed, -4.4, -1.5),
    )]
}
fn grid(lag: u8) -> CitySeries {
    let mut s = artificial::city().with_report_delay(lag);
    for (i, o) in s.obs.iter_mut().enumerate() {
        if !o.temp.is_finite() {
            o.temp = 18. + (i % 12) as f32 / 8.;
        }
    }
    s
}
fn tree(s: &CitySeries) -> Forecasts {
    let raw = Raw::new(&STATIONS[0], s, None);
    vec![(0..s.len()).map(|i| from_fn(|d| raw.mean(i, d) + 0.4)).collect()]
}
fn run(s: &CitySeries, trees: &Forecasts) -> Forward {
    rehearse_forward(
        masters(3),
        std::slice::from_ref(s),
        trees,
        s.start + 20 * 24..s.hour(s.len()),
        1,
    )
    .unwrap()
}
fn same(a: &Estimate, b: &Estimate) {
    assert_eq!(a.value.to_bits(), b.value.to_bits());
    assert_eq!(a.spread.to_bits(), b.spread.to_bits());
}

#[test]
fn dates_are_fixed_even_for_a_nondivisible_span() {
    let a = calendar(111..111 + 232 * 24).unwrap();
    assert!(a.iter().all(|b| b.end - b.start == 58 * 24));
    let b = calendar(111..122).unwrap();
    assert_eq!(b, [111..113, 113..116, 116..119, 119..122]);
    assert!(calendar(1..2).is_err());
    assert!(calendar(i64::MIN..0).is_err());
}

#[test]
fn a_newer_network_cannot_rewrite_preserved_errors_and_historical_outputs() {
    let s = grid(24);
    let trees = tree(&s);
    let mut f = run(&s, &trees);
    let end = s.hour(s.len());
    assert!(f.published[0][..20 * 24].iter().flatten().all(|q| q.value.is_nan()));
    assert_eq!(f.history[0].usual, 1.);
    assert_eq!(f.history[0].trees, [0.; LEADS]);
    assert!(f.history[0].paths.iter().all(|p| p.is_empty()));
    assert!(f.history[1].paths.iter().all(|p| !p.is_empty()));
    let book = f.books.remove(0);
    let mut school = f.school;
    school.masters = masters(111);
    let state = Apprentice::from_rehearsal(&school, &STATIONS[0], &s, end, &f.published[0], book.clone());
    let stored: Apprentice = serde_json::from_slice(&serde_json::to_vec(&state).unwrap()).unwrap();
    assert_eq!(state, stored);
    let raw = Raw::new(&STATIONS[0], &s, None);
    let poison = vec![[200.; LEADS]; s.len()];
    let (out, after) = stored.forecast(&school, &raw, &poison, end - 1);
    assert_eq!(after, book);
    for (rows, replayed) in f.published[0].iter().zip(&out).skip(s.len() - 35 * 24) {
        for (a, b) in rows.iter().zip(replayed) {
            same(a, b);
        }
    }
    assert!(out[s.len() - 35 * 24 - 1].iter().all(|p| p.value.is_nan()));
}

#[test]
fn teacher_uses_neither_labels_nor_bins_from_the_future() {
    let series = grid(1);
    let days = series.start + 20 * 24..series.hour(series.len());
    let blocks = calendar(days.clone()).unwrap();
    let estimate = |s: CitySeries| {
        let cities = [s];
        let table = Table::build(&cities);
        crossfit(&cities, &table, days.clone()).unwrap().0.remove(0)
    };
    let mut changed = series.clone();
    for i in 40 * 24..series.len() {
        changed.obs[i].temp += 30.;
    }
    let base = estimate(series.clone());
    let spoilt = estimate(changed);
    assert!(base[..20 * 24].iter().flatten().all(|q| q.is_nan()));
    assert!(base[20 * 24..40 * 24].iter().flatten().all(|q| q.is_finite()));
    assert_eq!(base[20 * 24..40 * 24], spoilt[20 * 24..40 * 24]);
    assert!(base[70 * 24..]
        .iter()
        .zip(&spoilt[70 * 24..])
        .any(|(a, b)| a[0] != b[0]));
    assert_eq!(blocks[1].start, series.start + 40 * 24);
}

#[test]
fn rules_and_daily_paths_ignore_all_post_cutoff_labels() {
    let s = grid(1);
    let tree = tree(&s);
    let f = run(&s, &tree);
    let stage = &f.history[2];
    let stop = (stage.hours.start - BEFORE - s.start) as usize;
    let mut spoiled = s.clone();
    for o in &mut spoiled.obs[stop..] {
        o.temp += 50.;
    }
    let g = run(&spoiled, &tree);
    assert_eq!(stage.trees, g.history[2].trees);
    assert_eq!(stage.usual, g.history[2].usual);
    let sample = &f.published[0][60 * 24..61 * 24];
    for d in 0..LEADS {
        let day: Vec<_> = sample.iter().map(|r| r[d]).collect();
        let a = &stage.paths[d];
        let b = &g.history[2].paths[d];
        assert!(!a.is_empty());
        assert_eq!(a.len(), b.len());
        for side in Extreme::BOTH {
            assert_eq!(a.extreme(&day, side), b.extreme(&day, side));
        }
    }
    assert_ne!(f.history[3].usual, g.history[3].usual);
    let mut changed = s.clone();
    changed.obs[stop - 1].temp += 150.;
    let h = run(&changed, &tree);
    assert_ne!(stage.usual, h.history[2].usual);
}

#[test]
fn online_memory_still_respects_report_delay_at_the_rehearsal_boundary() {
    for delay in [1, 24] {
        let s = grid(delay);
        let t = tree(&s);
        let f = run(&s, &t);
        let anchor = 60 * 24;
        let first_excluded = anchor - 24 - delay as usize + 1;
        let mut spoilt = s.clone();
        for o in &mut spoilt.obs[first_excluded..] {
            o.temp += 30.;
        }
        let g = run(&spoilt, &t);
        for d in 0..LEADS {
            same(&f.published[0][anchor][d], &g.published[0][anchor][d]);
        }
        assert_ne!(f.school.usual, g.school.usual);
    }
}

#[test]
fn missing_events_are_not_silent_zeroes_and_cuts_are_physical() {
    use rust_weather_ml::training::rain::fit_chances;
    let mut s = grid(1);
    let limit = s.start + 19 * 24;
    let n = (limit - s.start) as usize;
    let check = |s: &CitySeries| fit_chances(std::slice::from_ref(s), limit);
    for o in &mut s.obs {
        o.rain = f32::NAN;
        o.thunder = f32::NAN;
    }
    assert!(check(&s).is_err());
    for (i, o) in s.obs.iter_mut().enumerate() {
        o.thunder = if i % 61 == 9 { 1. } else { 0. };
    }
    assert!(check(&s).err().unwrap().to_string().contains("rain windows"));
    for (i, o) in s.obs.iter_mut().enumerate() {
        o.rain = if i % 13 == 5 { 1. } else { 0. };
        o.thunder = f32::NAN;
    }
    assert!(check(&s).err().unwrap().to_string().contains("thunder windows"));
    for (i, o) in s.obs.iter_mut().enumerate() {
        o.thunder = if i % 61 == 9 { 1. } else { 0. };
    }
    let expected = serde_json::to_vec(&check(&s.before(limit)).unwrap()).unwrap();
    // A future corrupted label, storm and thermometer must be unreachable,
    // including at the last admissible forecast and within its context.
    for i in n..s.len() {
        s.obs[i].thunder = -1.;
        s.obs[i].rain = f32::INFINITY;
        s.obs[i].temp += 99.;
        s.precip[i] = [[200.; rust_weather_ml::data::N_MODELS]; LEADS];
    }
    assert_eq!(expected, serde_json::to_vec(&check(&s).unwrap()).unwrap());
    s.obs[n - 1].thunder = 3.;
    assert!(check(&s).err().unwrap().to_string().contains("indicator"));
}

#[test]
fn invalid_nowcast_diaries_are_rejected_before_solving() {
    use rust_weather_ml::training::nowcast::{fit_forward, Record};
    let mut r = Record {
        errors: vec![f32::NAN; 160],
        solar: vec![0; 160],
    };
    let check = |r: &Record, delay| fit_forward(std::slice::from_ref(r), &[delay], 40);
    assert!(check(&r, 24).is_ok());
    assert!(check(&r, 25).is_err());
    r.solar[52] = 24;
    assert!(check(&r, 24).is_err());
    r.solar[52] = 6;
    r.errors[80] = f32::INFINITY;
    assert!(check(&r, 1).is_err());
    r.errors[80] = 0.;
    r.errors[39] = 0.;
    assert!(check(&r, 1).is_err());
}

/// Exercise the actual secondary models, book serialization, embargo replay
/// and scoring on a generated world. Never open a station file or start a
/// network fit. The initial and replacement weights are test fixtures.
#[test]
#[ignore = "fits four chronological teachers and a full synthetic weather bundle"]
fn all_secondary_learners_fit_and_replay_past_the_embargo() {
    use rust_weather_ml::{
        models::bundle::Bundle,
        production::metrics::{scores, OURS},
        training::{
            evaluate::{evaluate, replay, save},
            pipeline::{fit_all, Networks, HONEST},
        },
    };
    const WARM: usize = 36 * 24;
    const HOLD: usize = 8 * 24;
    let size = WARM + HONEST as usize + BEFORE as usize + HOLD;
    let original = grid(1);
    let until = original.start + WARM as i64 + HONEST;
    let from = until + BEFORE;
    let cities: Vec<_> = STATIONS
        .iter()
        .enumerate()
        .map(|(city, meta)| {
            let mut s = CitySeries::new(original.start, size).with_report_delay(meta.report_lag() as u8);
            for i in 0..size {
                let p = (i + 24 * city) % original.len();
                s.temp[i] = original.temp[p];
                s.precip[i] = original.precip[p];
                s.phys[i] = original.phys[p];
                s.obs[i] = original.obs[p];
                s.obs[i].temp += city as f32 / 5.;
                s.obs[i].dew = s.obs[i].temp - 2.;
                s.obs[i].rain = if (i + city) % 53 < 5 { 1. } else { 0. };
                s.obs[i].thunder = if (i + city).is_multiple_of(53) && (i / 53) % 3 == 1 {
                    1.
                } else {
                    0.
                };
            }
            s
        })
        .collect();
    let train: Vec<_> = cities.iter().map(|s| s.before(until)).collect();
    let weights = Networks {
        early: masters(3),
        last: masters(111),
    };
    let mut model = fit_all(&train, weights, until, 1).unwrap();
    assert!(model
        .trees
        .iter()
        .all(|rows| rows[..WARM].iter().flatten().all(|v| v.is_nan())));
    assert!(model
        .trees
        .iter()
        .all(|rows| rows[WARM..].iter().flatten().all(|v| v.is_finite())));
    model.bundle.validate().unwrap();
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("model.gz");
    model.bundle.save(&path).unwrap();
    let restored = Bundle::load(&path).unwrap();
    assert_eq!(restored.workshop, model.bundle.workshop);
    model.bundle = restored;
    let runs = replay(&cities, &model, from, 1);
    let metrics = evaluate(&cities, &model.bundle, &runs, from, 1).unwrap();
    assert!(evaluate(&cities, &model.bundle, &runs[..runs.len() - 1], from, 1).is_err());
    for row in [&metrics.hourly, &metrics.max, &metrics.min] {
        assert!(scores(row, OURS).iter().flatten().all(|v| v.is_some()));
    }
    let all = tmp.path().join("rows.csv");
    save(&runs, &all).unwrap();
    let values = std::fs::read_to_string(&all).unwrap();
    assert_eq!(values.lines().count(), 1 + cities.len() * HOLD * LEADS);
    // Corrupt everything from the first verifying hour. The first delayed
    // forecast of each city/lead, made before that hour, cannot change.
    let mut noisy = cities;
    for s in &mut noisy {
        for row in &mut s.obs[size - HOLD..] {
            row.temp -= 30.;
        }
    }
    assert!(evaluate(&noisy, &model.bundle, &runs, from, 1).is_err());
    let mutated = replay(&noisy, &model, from, 1);
    let alt = tmp.path().join("stress.csv");
    save(&mutated, &alt).unwrap();
    let altered = std::fs::read_to_string(&alt).unwrap();
    let first_stamp = rust_weather_ml::clock::to_utc(from).format("%FT%H").to_string();
    assert_eq!(altered.lines().count(), values.lines().count());
    let mut checks = 0;
    let mut protected = 0;
    let mut changed = 0;
    let mut responsive = [[false; LEADS]; STATIONS.len()];
    for (row, (x, y)) in values.lines().skip(1).zip(altered.lines().skip(1)).enumerate() {
        let a: Vec<_> = x.split(',').collect();
        let b: Vec<_> = y.split(',').collect();
        assert_eq!(a[..3], b[..3]);
        assert_ne!(a[3], b[3]);
        let city = row / (HOLD * LEADS);
        let t = row / LEADS % HOLD;
        let d = row % LEADS;
        assert_eq!(a[0], STATIONS[city].slug);
        assert_eq!(a[2], (d + 1).to_string());
        if a[1] == first_stamp {
            checks += 1;
        }
        // Every issuance earlier than the first possible receipt must
        // remain unchanged, including the hours immediately next to it.
        if t < 24 * (d + 1) + STATIONS[city].report_lag() {
            assert_eq!(a[4..], b[4..], "city {city} hour {t} lead {d}");
            protected += 1;
        } else if a[4..] != b[4..] {
            changed += 1;
            responsive[city][d] = true;
        }
    }
    assert_eq!(checks, STATIONS.len() * LEADS);
    let expected: usize = STATIONS.iter().map(|s| 24 * 6 + LEADS * s.report_lag()).sum();
    assert_eq!(protected, expected);
    assert!(responsive.iter().flatten().all(|&yes| yes));
    eprintln!(
        "synthetic {} rows, protected {protected} forecasts including {checks} first, {changed} later forecasts changed",
        STATIONS.len() * HOLD * LEADS
    );
}
