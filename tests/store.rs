//! Runs are archived small and read back for verification.

mod common;

use common::sample;
use rust_weather_ml::production::store::{recent, save};

#[test]
fn archived_runs_come_back_and_foreign_files_are_ignored() {
    let dir = tempfile::tempdir().unwrap();
    let issue: chrono::DateTime<chrono::Utc> = "2026-12-23T20:17:00Z".parse().unwrap();
    let f = sample();
    save(dir.path(), &f, issue).unwrap();
    std::fs::write(
        dir.path().join("2026-12-22T09Z.json"),
        r#"{"generated_at_utc":"v2 file"}"#,
    )
    .unwrap();
    std::fs::write(dir.path().join("index.json"), "{}").unwrap();

    let runs = recent(dir.path(), issue + chrono::TimeDelta::days(1), 30).unwrap();
    assert_eq!(runs.len(), 1);
    assert_eq!(runs[0].temperature[0], f.cities[0].hourly.temperature_c);
    let tomorrow = runs[0].tomorrow[0].as_ref().unwrap();
    assert_eq!(
        (tomorrow.date.as_str(), tomorrow.max_c, tomorrow.rain),
        ("2026-12-24", Some(30.4), Some(0.45))
    );
    assert!(recent(dir.path(), issue + chrono::TimeDelta::days(31), 30)
        .unwrap()
        .is_empty());

    let size = std::fs::metadata(dir.path().join("2026-12-23T20Z.json")).unwrap().len();
    assert!(size < 25_000, "archive file has {size} bytes");
    assert!(recent(&dir.path().join("missing"), issue, 30).unwrap().is_empty());
}

#[test]
fn station_order_clock_and_truncation_cannot_shift_scores() {
    let issue: chrono::DateTime<chrono::Utc> = "2026-12-23T20:17:00Z".parse().unwrap();
    let dir = tempfile::tempdir().unwrap();
    let f = sample();
    save(dir.path(), &f, issue).unwrap();
    let file = dir.path().join("2026-12-23T20Z.json");
    let original: serde_json::Value = serde_json::from_slice(&std::fs::read(&file).unwrap()).unwrap();
    for i in 0..5 {
        let mut v = original.clone();
        match i {
            0 => v["cities"].as_array_mut().unwrap().swap(0, 1),
            1 => v["generated_at_utc"] = "2026-12-23T21:00:00Z".into(),
            2 => {
                v["cities"][0]["temperature_c"].as_array_mut().unwrap().pop();
            }
            3 => v["first_hour_utc"] = "2026-12-23T21:20:00Z".into(),
            _ => v["generated_at_utc"] = "2026-12-23T20:59:00Z".into(),
        }
        std::fs::write(&file, serde_json::to_vec(&v).unwrap()).unwrap();
        assert!(recent(dir.path(), issue, 30).unwrap().is_empty(), "corruption {i}");
    }
}

#[test]
fn as_issued_benchmarks_are_never_recomputed_from_revised_history() {
    use rust_weather_ml::{
        clock::hour_of,
        data::CitySeries,
        evaluation::verification::{verify, Persistence},
        production::store::{recent_issued, save_issued},
        stations::STATIONS,
    };
    let issue: chrono::DateTime<chrono::Utc> = "2026-12-23T20:17:00Z".parse().unwrap();
    let h = hour_of(issue);
    let dir = tempfile::tempdir().unwrap();
    let mut observations = vec![CitySeries::new(h - 96, 96 + 96); STATIONS.len()];
    for s in &mut observations {
        for (i, o) in s.obs.iter_mut().enumerate() {
            o.temp = if i <= 96 { 10. } else { 12. };
            o.rain = 0.;
        }
    }
    let f = sample();
    let mut at_issue = observations.clone();
    assert!(Persistence::capture(h, &at_issue).is_err());
    for (s, station) in at_issue.iter_mut().zip(STATIONS) {
        let start = if station.report_lag() > 1 { 96 - 24 + 1 } else { 97 };
        s.obs[start..].fill(rust_weather_ml::data::observations::Obs::MISSING);
    }
    let prior = Persistence::capture(h, &at_issue).unwrap();
    assert_eq!(prior.cities[8].last, h - 24);
    assert_eq!(prior.cities[0].last, h - 1);
    save_issued(dir.path(), &f, issue, "recipe1", prior.clone()).unwrap();
    assert!(save_issued(dir.path(), &f, issue, "recipe2", prior).is_err());
    let read = |recipe| recent_issued(dir.path(), issue, 30, recipe).unwrap();
    assert!(read("recipe2").is_empty());
    for s in &mut observations {
        for o in &mut s.obs[..=96] {
            o.temp = 35.;
            o.rain = 1.;
        }
    }
    let runs = read("recipe1");
    let board = verify(&runs, &observations);
    assert_eq!(board.with_recorded_reference, 1);
    assert_eq!(board.by_lead[0].same_as_last_known_day.unwrap().mae, 2.);
    assert_eq!(board.tomorrow.max_last_complete_day.unwrap().mae, 2.);
    assert_eq!(board.tomorrow.min_last_complete_day.unwrap().mae, 2.);
    assert_eq!(board.tomorrow.rain_last_complete_day.unwrap().brier, 0.);

    let path = dir.path().join("2026-12-23T20Z.json");
    let original: serde_json::Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    for i in 0..7 {
        let mut v = original.clone();
        match i {
            0 => {
                v["cities"][0]["temperature_c"].as_array_mut().unwrap().pop();
            }
            1 => v["as_issued"]["cities"][0]["last"] = h.into(),
            2 => v["generated_at_utc"] = "2026-12-23T19:59:00Z".into(),
            3 => v["as_issued"] = serde_json::Value::Null,
            4 => v["model_id"] = serde_json::Value::Null,
            5 => v["first_hour_utc"] = "bad".into(),
            _ => v["as_issued"]["cities"][8]["first_weather_seen"] = true.into(),
        }
        std::fs::write(&path, serde_json::to_vec(&v).unwrap()).unwrap();
        assert!(
            recent_issued(dir.path(), issue, 30, "recipe1").is_err(),
            "silently ignored {i}"
        );
        if i != 4 {
            assert!(read("recipe2").is_empty());
        }
    }
    std::fs::write(&path, b"{").unwrap();
    assert!(recent_issued(dir.path(), issue, 30, "recipe1").is_err());
}
