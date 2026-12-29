//! The schedule comes from a UTC clock and a fixed cadence, never a directory listing.
mod common;

use chrono::{DateTime, Days, TimeDelta, Utc};
use rust_weather_ml::{
    clock::{hour_of, local_date, to_utc},
    data::CitySeries,
    evaluation::verification::{health, Health, Persistence, Scoreboard},
    production::{
        readme,
        store::{save_issued, verify_scheduled},
    },
    stations::STATIONS,
};
use std::path::Path;

fn at(t: &str) -> DateTime<Utc> {
    t.parse().unwrap()
}

fn period(end: DateTime<Utc>) -> Vec<CitySeries> {
    let mut s = CitySeries::new(hour_of(end) - 72, 73);
    for o in &mut s.obs {
        o.temp = 10.;
        o.rain = 0.;
    }
    vec![s; STATIONS.len()]
}

fn archive(dir: &Path, time: DateTime<Utc>, model: &str, error: f64) {
    let mut f = common::sample();
    f.generated_at_utc = time.to_rfc3339();
    f.trained_through = "1999-01-01".into();
    let h = hour_of(time);
    for (c, s) in f.cities.iter_mut().zip(STATIONS) {
        c.hourly.first_hour_utc = to_utc(h + 1).to_rfc3339();
        c.hourly.temperature_c.fill(Some(10. + error));
        c.hourly.low_c.fill(Some(9. + error));
        c.hourly.high_c.fill(Some(11. + error));
        for (k, d) in c.daily.iter_mut().enumerate() {
            d.date = local_date(h, s.tz)
                .checked_add_days(Days::new(k as u64))
                .unwrap()
                .to_string();
        }
    }
    // All teaching readings are available before the slowest station's cutoff.
    let mut snapshot = CitySeries::new(h - 96, 98);
    for o in &mut snapshot.obs[..73] {
        o.temp = 10.;
        o.rain = 0.;
    }
    let prior = Persistence::capture(h, &vec![snapshot; STATIONS.len()]).unwrap();
    save_issued(dir, &f, time, model, prior).unwrap();
}

fn text(b: &Scoreboard) -> String {
    readme::block(&common::sample(), Some(&common::metrics()), Some(b))
}

#[test]
fn same_count_with_one_replacement_cannot_look_complete() {
    let dir = tempfile::tempdir().unwrap();
    let end = at("2024-03-01T00:58:00Z");
    let start = at("2024-02-29T00:00:00Z");
    let truth = period(end);
    let score = || verify_scheduled(dir.path(), end, 1, "new", &truth).unwrap();
    // Even though 00:01 is more than 24 hours before 00:58, it belongs to
    // the oldest complete UTC hour. A new file at the open hour is not due.
    for h in [0, 3, 6, 9, 12, 15, 18, 21] {
        let minute = if h == 0 { 1 } else { 59 };
        archive(
            dir.path(),
            start + TimeDelta::minutes(h * 60 + minute),
            "new",
            if h == 0 { 7. } else { 0. },
        );
    }
    archive(dir.path(), at("2024-03-01T00:06:00Z"), "new", 20.);
    archive(dir.path(), at("2024-02-28T23:59:59Z"), "new", 20.);
    let before = score();
    assert_eq!(before.runs, 8);
    let plan = before.issues.as_ref().unwrap();
    assert_eq!((plan.expected, plan.off_cycle, plan.missing_utc.len()), (8, 0, 0));
    assert_eq!(plan.start_utc, start.to_rfc3339());
    assert_eq!(plan.end_exclusive_utc, "2024-03-01T00:00:00+00:00");
    // One hard run contains 24 of 108 verifiable first-day hours per city.
    assert_eq!(before.by_city[0].forecast.unwrap().n, 108);
    assert!((before.by_city[0].forecast.unwrap().mae - 7. * 24. / 108.).abs() < 1e-10);
    assert!(!text(&before).contains("Partial coverage"));

    std::fs::remove_file(dir.path().join("2024-02-29T00Z.json")).unwrap();
    archive(dir.path(), start + TimeDelta::minutes(61), "new", 50.);
    let mut after = score();
    assert_eq!(after.runs, 7);
    let p = after.issues.clone().unwrap();
    assert_eq!((p.expected, p.off_cycle), (8, 1));
    assert_eq!(p.missing_utc, [start.to_rfc3339()]);
    assert_eq!(after.by_city[0].forecast.unwrap().mae, 0.);
    assert!(text(&after).contains("7 of 8 scheduled UTC hours"));
    assert!(text(&after).contains("Partial coverage"));
    // Make the evidence threshold moot so the gap is the only obstacle to Good.
    after.by_city[0].hours = 250;
    assert_eq!(health(&after, &[1.])[0], Health::Incomplete);
    after.issues = None;
    assert_eq!(health(&after, &[1.])[0], Health::Good);

    archive(dir.path(), start, "old", 7.);
    assert_eq!(score().issues.unwrap(), p);
}

#[test]
fn independent_wall_calendar_covers_empty_directory_and_all_phases() {
    let dir = tempfile::tempdir().unwrap();
    let now = at("2026-01-01T00:33:01Z");
    let truth = period(now);
    for offset in 0..24 {
        let when = now + TimeDelta::hours(offset);
        let b = verify_scheduled(dir.path(), when, 30, "new", &truth).unwrap();
        let p = b.issues.as_ref().unwrap();
        let mut dates = Vec::new();
        // Enumerate calendar dates and explicit UTC hours, without epoch arithmetic.
        for back in (0..=30).rev() {
            let d = when.date_naive().checked_sub_days(Days::new(back)).unwrap();
            for hh in [0, 3, 6, 9, 12, 15, 18, 21] {
                if (back == 30 && hh < offset as u32) || (back == 0 && hh >= offset as u32) {
                    continue;
                }
                dates.push(d.and_hms_opt(hh, 0, 0).unwrap().and_utc().to_rfc3339());
            }
        }
        assert_eq!(dates, p.missing_utc);
        assert_eq!((p.expected, p.missing_utc.len(), b.runs), (240, 240, 0));
        assert_eq!(health(&b, &[1.])[0], Health::Incomplete);
        assert!(text(&b).contains("0 of 240 scheduled UTC hours"));
    }
}

#[test]
fn invalid_grid_duration_and_ambiguous_hour_do_not_enter_scores() {
    let dir = tempfile::tempdir().unwrap();
    let now = at("2024-03-02T00:10:00Z");
    let truth = period(now);
    let check = |days, model: &str, grid: &[CitySeries]| verify_scheduled(dir.path(), now, days, model, grid);
    for n in [-1, 0, 36501, i64::MAX] {
        assert!(check(n, "m", &truth).is_err());
    }
    assert!(check(1, "", &truth).is_err());
    assert!(check(1, "m", &truth[..1]).is_err());
    archive(dir.path(), at("2024-03-01T03:23:00Z"), "m", 0.);
    let original = dir.path().join("2024-03-01T03Z.json");
    let alias = dir.path().join("2024-3-1T3Z.json");
    std::fs::copy(&original, &alias).unwrap();
    assert!(check(1, "m", &truth).is_err());
    std::fs::remove_file(original).unwrap();
    assert!(check(1, "m", &truth).is_err());
}
