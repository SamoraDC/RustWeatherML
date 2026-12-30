//! The lessons of the shared networks: which hours they hold, and which they must not hold.
#![cfg(feature = "train")]

#[path = "common/city.rs"]
mod artificial;

use artificial::{city, HOURS};
use rust_weather_ml::{
    data::{CitySeries, LEADS},
    features::raw::{self, Raw},
    models::master::Master,
    stations::STATIONS,
    training::{
        network::{newborn, SLOTS},
        school::{fingerprint, lessons, train, Pool, Scales},
    },
};
use std::io::Write;

/// Inputs in units of ten, targets in units of two.
fn scales() -> Scales {
    Scales {
        mean: vec![1.0; raw::N],
        scale: vec![10.0; raw::N],
        unit: 2.0,
    }
}

#[test]
fn a_city_gives_one_diary_for_each_age_of_the_forecast_and_each_third_of_the_hours() {
    let series = city();
    let raw = Raw::new(&STATIONS[0], &series, None);
    let end = series.start + 60 * 24;
    let lessons = lessons(&scales(), std::slice::from_ref(&raw));
    assert_eq!(lessons.len(), LEADS);
    for (lead, lessons) in lessons.iter().enumerate() {
        let diaries = lessons.before(end);
        assert_eq!(diaries.len(), 3);
        for (phase, diary) in diaries.iter().enumerate() {
            assert_eq!(
                (diary.target.len(), diary.delay),
                (60 * SLOTS, lead + 2),
                "nothing after the end"
            );
            assert_eq!(diary.rows.len(), 60 * SLOTS * raw::N);
            for (day, slot) in [(0, 0), (31, 4), (59, 7)] {
                let i = day * 24 + 3 * slot + phase;
                let row = raw.row(i, lead).unwrap();
                let at = day * SLOTS + slot;
                let inputs = &diary.rows[at * raw::N..][..raw::N];
                let expected = |v: f32| {
                    if v.is_nan() {
                        0.0
                    } else {
                        ((v - 1.0) / 10.0).clamp(-5.0, 5.0)
                    }
                };
                assert!(row.iter().zip(inputs).all(|(v, x)| (expected(*v) - x).abs() < 1e-5));
                let (truth, target) = (raw.error(i, lead) / 2.0, diary.target[at]);
                assert!(truth.is_nan() && target.is_nan() || (truth - target).abs() < 1e-6);
            }
        }
    }
}

#[test]
fn an_hour_without_any_model_teaches_nothing() {
    let mut series = city();
    series.temp[30 * 24 + 1][0].fill(f32::NAN);
    let lessons = lessons(&scales(), &[Raw::new(&STATIONS[0], &series, None)]);
    let blank = &lessons[0].before(series.start + HOURS as i64)[1];
    assert!(blank.target[30 * SLOTS].is_nan());
    assert!(blank.rows[30 * SLOTS * raw::N..][..raw::N].iter().all(|x| *x == 0.0));
}

/// Two stations, three days, written like the exporter of the study does.
#[test]
fn every_training_slot_uses_a_complete_day_available_at_its_issue() {
    let source = city();
    let end = source.start + 48 * 24;
    for lag in 0..=24_u8 {
        let s = source.clone().with_report_delay(lag);
        let fast = source.clone().with_report_delay(1);
        let rows = [Raw::new(&STATIONS[0], &fast, None), Raw::new(&STATIONS[8], &s, None)];
        let x = lessons(&scales(), &rows);
        for (day, block) in x.iter().enumerate() {
            let books = block.before(end);
            assert_eq!(books.len(), 6);
            assert!(books[..3].iter().all(|d| d.delayed_slots == 0));
            for (phase, diary) in books[3..].iter().enumerate() {
                for j in 0..SLOTS {
                    let target = 24 * 20 + 3 * j + phase;
                    let issued = target - 24 * (day + 1);
                    let days = diary.delay + usize::from(j < diary.delayed_slots);
                    let last = 24 * (20 + 1 - days) - 1;
                    assert!(last + lag as usize <= issued);
                    // At zero lag and 23 UTC the last report can be visible,
                    // but midnight's daily memory transition has not happened.
                    let eligible = usize::from(lag.max(1));
                    assert!(last + eligible <= issued && last + 24 + eligible > issued);
                    if lag == 0 && phase == 2 && j == 7 {
                        assert_eq!(last + 24, issued);
                    }
                }
            }
        }
    }
}

fn pool_file() -> std::path::PathBuf {
    let names = &raw::names()[..raw::N - 1];
    let head = serde_json::json!({
        "inputs": names, "mean": vec![0.5; raw::N - 1], "scale": vec![2.0; raw::N - 1], "unit": 1.5,
        "stations": 2, "days": 3, "first": "2024-02-01",
    });
    let path = std::env::temp_dir().join(format!(
        "pool-{}-{:?}.bin",
        std::process::id(),
        std::thread::current().id()
    ));
    let mut file = std::fs::File::create(&path).unwrap();
    writeln!(file, "{head}").unwrap();
    let cells = 2 * 3 * SLOTS;
    let inputs = (0..cells * (raw::N - 1)).map(|k| (k % 4000) as i16 - 2000);
    let targets = (0..cells).map(|k| if k % 5 == 0 { i16::MIN } else { k as i16 * 100 });
    let bytes: Vec<u8> = inputs.chain(targets).flat_map(i16::to_le_bytes).collect();
    file.write_all(&bytes).unwrap();
    path
}

#[test]
fn the_pool_is_read_as_it_was_written() {
    let path = pool_file();
    let pool = Pool::load(&path).unwrap();
    assert_eq!((pool.scales.unit, pool.scales.mean.len()), (1.5, raw::N));
    // The age of the forecast is an input too: zero for the pool, unscaled for the others.
    assert_eq!(
        (pool.scales.mean[raw::N - 1], pool.scales.scale[raw::N - 1]),
        (0.0, 1.0)
    );
    let all = pool.lessons.before(i64::MAX);
    assert_eq!((all.len(), all[0].target.len(), all[0].delay), (2, 3 * SLOTS, 2));
    let second = &all[1];
    let cell = 3 * SLOTS + SLOTS + 2; // station 1, day 1, slot 2
    let row = &second.rows[(SLOTS + 2) * raw::N..][..raw::N];
    assert!((row[3] - (((cell * (raw::N - 1) + 3) % 4000) as f32 - 2000.0) / 1000.0).abs() < 1e-6);
    assert_eq!(row[raw::N - 1], 0.0);
    assert_eq!(second.target[SLOTS + 2], cell as f32 / 10.0);
    assert!(second.target[1].is_nan(), "cell 25 was silent");
    // Lessons end before the day of the cut.
    let start = rust_weather_ml::clock::date_start("2024-02-03".parse().unwrap());
    assert_eq!(pool.lessons.before(start)[0].target.len(), 2 * SLOTS);
    std::fs::remove_file(path).unwrap();
}

#[test]
fn a_checkpoint_cannot_be_swapped_repaired_in_place_or_relabelled() {
    use rust_weather_ml::training::school::{restore_checkpoint, save_checkpoint};
    let original = some_network();
    let id = "d".repeat(64);
    let bytes = save_checkpoint(&id, &original).unwrap();
    let load = |x: &[u8]| restore_checkpoint(x, &id, &original);
    let mut legacy: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(legacy["recipe"], 4);
    legacy["recipe"] = 3.into();
    assert!(load(&serde_json::to_vec(&legacy).unwrap()).is_err());
    assert_eq!(load(&bytes).unwrap(), original);
    assert!(load(&bytes[..bytes.len() - 1]).is_err());
    assert!(restore_checkpoint(&bytes, &"e".repeat(64), &original).is_err());
    let mut other = original.clone();
    other.scales.scale[4] = 7.;
    assert!(restore_checkpoint(&bytes, &id, &other).is_err());
    let mut edited: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    assert!(edited["network"]["numbers"][0].is_number());
    edited["network"]["numbers"][0] = 0.125.into();
    assert!(load(&serde_json::to_vec(&edited).unwrap()).is_err());
    let mut extra = bytes.clone();
    extra.push(b' ');
    assert!(load(&extra).is_err());
}

fn some_network() -> Master {
    Master::new(raw::names(), scales(), newborn(raw::N, 1))
}

#[test]
fn a_network_goes_on_from_where_the_last_one_stopped() {
    let series = city();
    let end = series.start + 60 * 24;
    let cities = lessons(&scales(), &[Raw::new(&STATIONS[0], &series, None)]);
    let read: Vec<_> = cities.iter().map(|l| (l, 2)).collect();
    let before = some_network();
    let teach = |steps| train(&read, &before, 1, end, steps, 2);
    let after = teach(3);
    assert_ne!(after, before);
    assert_eq!(teach(3), after, "the same lessons again");
    assert_eq!(teach(0), before);
}

/// The last week before the cut is left out, and nothing after it is ever read.
#[test]
fn a_network_never_sees_the_days_it_will_be_judged_on() {
    let honest = city();
    let mut spoiled = honest.clone();
    let end = 60 * 24;
    for i in end - 7 * 24..HOURS {
        spoiled.obs[i].temp = 60.0;
        (0..LEADS).for_each(|lead| artificial::spoil(&mut spoiled, i, lead));
    }
    let [a, b] = [&honest, &spoiled].map(|series| {
        let cities = lessons(&scales(), &[Raw::new(&STATIONS[0], series, None)]);
        let read: Vec<_> = cities.iter().map(|l| (l, 4)).collect();
        let until = series.start + end as i64;
        (
            train(&read, &some_network(), 1, until, 3, 2),
            fingerprint(&read, &some_network(), 1, until, 3),
        )
    });
    assert_eq!(a, b);
}

/// A finished network is only taken from the shelf if everything that made it is still the same.
#[test]
fn any_change_in_the_lessons_changes_the_fingerprint() {
    let mark = |change: fn(&mut CitySeries), read: usize, seed: u64, steps: usize| {
        let mut series = city();
        change(&mut series);
        let cities = lessons(&scales(), &[Raw::new(&STATIONS[0], &series, None)]);
        fingerprint(
            &[(&cities[0], read)],
            &some_network(),
            seed,
            series.start + 60 * 24,
            steps,
        )
    };
    let nothing: fn(&mut CitySeries) = |_| ();
    let first = mark(nothing, 2, 1, 3);
    assert_eq!(mark(nothing, 2, 1, 3), first);
    let others = [
        mark(|s| s.obs[500].temp += 0.1, 2, 1, 3),
        mark(nothing, 3, 1, 3),
        mark(nothing, 2, 2, 3),
        mark(nothing, 2, 1, 4),
    ];
    assert!(others.iter().all(|m| *m != first), "{others:?} and {first}");
}

#[test]
fn an_absent_aifs_anomaly_stays_inactive_even_after_aifs_comes_online() {
    let names = &raw::names()[..raw::N - 1];
    let j = names.iter().position(|n| n == "d_ecmwf_aifs025_single").unwrap();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("legacy.bin");
    let write = |column: usize, fill: i16| {
        let mut m = vec![Some(1.); names.len()];
        m[column] = None;
        let head = serde_json::json!({
            "inputs": names, "mean": m, "scale": m, "unit": 1.5,
            "stations": 1, "days": 1, "first": "2024-02-01",
        })
        .to_string()
        .replace("null", "NaN");
        let mut file = std::fs::File::create(&path).unwrap();
        writeln!(file, "{head}").unwrap();
        let mut body = vec![0_i16; raw::N * SLOTS];
        body[column] = fill;
        for cell in body {
            file.write_all(&cell.to_le_bytes()).unwrap();
        }
    };
    write(j, 0);
    let pool = Pool::load(&path).unwrap();
    let v = pool.scales.apply(&[3.5; raw::N]);
    assert_eq!(v[j], 0.);
    assert_eq!(v[j - 1], 2.5);
    let s: Scales = serde_json::from_str(&serde_json::to_string(&pool.scales).unwrap()).unwrap();
    assert_eq!(s.apply(&[f32::NAN; raw::N])[j], 0.);
    write(j, 1);
    assert!(Pool::load(&path).is_err());
    write(0, 0);
    assert!(Pool::load(&path).is_err());
}
