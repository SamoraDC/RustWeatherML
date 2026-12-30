//! Published forecasts are judged later by what the stations measured.

use rust_weather_ml::{
    clock::parse_hour,
    data::{CitySeries, LEADS},
    evaluation::verification::{health, verify, Health, Run, Tomorrow},
};

const START: &str = "2026-12-01T00:00";

/// Two cities whose thermometers follow `10 + day` °C (so each day is 1 °C warmer).
fn truth(days: usize) -> Vec<CitySeries> {
    let mut s = CitySeries::new(parse_hour(START).unwrap(), days * 24);
    for i in 0..s.len() {
        s.obs[i].temp = 10.0 + (i / 24) as f32;
        s.obs[i].rain = 0.0;
    }
    vec![s.clone(), s]
}

/// A run issued at the start of `day` that is off by `error`, next to models off by `error + 1`.
fn run(day: i64, error: f64) -> Run {
    let first = parse_hour(START).unwrap() + day * 24;
    let truth = |k: usize| 10.0 + (day + k as i64 / 24) as f64;
    let shifted = |by: f64| (0..24 * LEADS).map(|k| Some(truth(k) + by)).collect::<Vec<_>>();
    Run {
        first_hour: first,
        as_issued: None,
        temperature: vec![shifted(error); 2],
        models_mean: vec![shifted(error + 1.0); 2],
        tomorrow: vec![None; 2],
    }
}

#[test]
fn scores_are_split_by_lead_and_compared_with_simple_alternatives() {
    let board = verify(&[run(5, 0.5), run(6, 0.5)], &truth(20));
    assert_eq!(board.runs, 2);
    for lead in 0..LEADS {
        let s = &board.by_lead[lead];
        assert_eq!(s.forecast.unwrap().n, 2 * 2 * 24);
        assert!((s.forecast.unwrap().mae - 0.5).abs() < 1e-6);
        assert!((s.models_mean.unwrap().mae - 1.5).abs() < 1e-6);
        // For hour 24 the previous day's measurement is still pending at issue.
        let days_old = lead as f64 + 1.0 + 1.0 / 24.0;
        assert!(
            (s.same_as_last_known_day.unwrap().mae - days_old).abs() < 1e-6,
            "persistence is {days_old} °C behind"
        );
    }
}

#[test]
fn hours_that_have_not_happened_yet_are_not_scored() {
    let board = verify(&[run(5, 0.5)], &truth(6)); // the truth ends 24 h after the run
    assert_eq!(board.by_lead[0].forecast.unwrap().n, 2 * 24);
    assert!(board.by_lead[1].forecast.is_none());
}

#[test]
fn health_compares_live_error_with_the_hold_out() {
    let board = |error: f64| verify(&(3..15).map(|d| run(d, error)).collect::<Vec<_>>(), &truth(20));
    let expected = [0.8, 0.8];
    assert_eq!(health(&board(0.8), &expected)[0], Health::Good);
    assert_eq!(health(&board(1.2), &expected)[0], Health::Watch);
    assert_eq!(health(&board(1.8), &expected)[0], Health::Retrain);
    assert_eq!(
        health(&verify(&[run(5, 9.0)], &truth(20)), &expected)[0],
        Health::TooEarly,
        "one run proves nothing"
    );
    let same_day: Vec<Run> = (0..12).map(|_| run(5, 9.0)).collect();
    assert_eq!(
        health(&verify(&same_day, &truth(20)), &expected)[0],
        Health::TooEarly,
        "neither do twelve runs about the same day"
    );
}

#[test]
fn tomorrow_is_judged_by_the_local_day_and_against_last_complete_day() {
    // 00:00 UTC on 6 December is 21:00 on the 5th in both cities, so tomorrow is the 6th. That local day
    // ends at 03:00 UTC on the 7th: it goes from 15 °C to 16 °C, one more than the 5th.
    let mut r = run(5, 0.0);
    let tomorrow = |chance: f64| Tomorrow {
        date: "2026-12-06".into(),
        max_c: Some(17.0),
        min_c: Some(14.5),
        rain: Some(chance),
    };
    r.tomorrow = vec![Some(tomorrow(0.2)), Some(tomorrow(0.6))];
    let mut truth = truth(20);
    truth[1].obs[5 * 24 + 12].rain = 1.0;
    let t = verify(&[r], &truth).tomorrow;
    let mae = |s: Option<rust_weather_ml::evaluation::Score>| s.unwrap().mae;
    assert!((mae(t.max) - 1.0).abs() < 1e-6 && (mae(t.min) - 0.5).abs() < 1e-6);
    assert!((mae(t.max_last_complete_day) - 2.0).abs() < 1e-6 && (mae(t.min_last_complete_day) - 2.0).abs() < 1e-6);
    assert_eq!(t.rain.unwrap().right, 1.0);
    assert!((t.rain.unwrap().brier - (0.04 + 0.16) / 2.0).abs() < 1e-6);
    assert_eq!(
        t.rain_last_complete_day.unwrap().right,
        0.5,
        "it was dry in both cities on the last fully available local day"
    );
}

#[test]
fn a_day_that_is_not_over_yet_is_not_judged() {
    let mut r = run(5, 0.0);
    r.tomorrow[0] = Some(Tomorrow {
        date: "2026-12-06".into(),
        max_c: Some(17.0),
        min_c: Some(14.5),
        rain: Some(0.2),
    });
    let t = verify(&[r], &truth(6)).tomorrow; // the truth ends at 21:00 on the 6th
    assert!(t.max.is_none() && t.rain.is_none());
}

// A change made after issue is allowed to affect the target, never the comparator.
#[test]
fn the_end_of_today_is_unknown_when_tomorrow_is_issued() {
    let evaluate = |grid: &[CitySeries]| {
        let mut r = run(5, 0.);
        r.tomorrow[0] = Some(Tomorrow {
            date: "2026-12-06".into(),
            max_c: Some(16.),
            min_c: Some(15.),
            rain: Some(0.),
        });
        let t = verify(&[r], grid).tomorrow;
        (
            t.max_last_complete_day.unwrap().mae,
            t.min_last_complete_day.unwrap().mae,
            t.rain_last_complete_day.unwrap().brier,
        )
    };
    let mut grid = truth(20);
    let before = evaluate(&grid);
    grid[0].obs[121].temp = 43.;
    grid[0].obs[122].temp = -20.;
    grid[0].obs[121].rain = 1.;
    assert_eq!(before, evaluate(&grid));
}

#[test]
fn a_baseline_never_scores_extra_rows_when_predictions_are_missing() {
    let mut r = run(5, 0.);
    r.temperature[0][12] = None;
    r.models_mean[1][13] = None;
    let board = verify(&[r], &truth(20));
    let lead = &board.by_lead[0];
    assert_eq!(lead.forecast.unwrap().n, 46);
    assert_eq!(lead.all_issued.unwrap().n, 47);
    assert_eq!(lead.coverage.observed, 48);
    assert_eq!(lead.coverage.paired, 46);
    assert_eq!(lead.models_mean.unwrap().n, 46);
    assert_eq!(lead.same_as_last_known_day.unwrap().n, 46);
    assert_eq!(board.by_city[1].hours, 24, "health is on all issued predictions");
}

#[test]
fn the_last_report_cannot_be_used_before_it_arrives() {
    let mut s = truth(20);
    let sample = |v: &[CitySeries]| verify(&[run(5, 0.)], v).by_lead[0].same_as_last_known_day.unwrap().mae;
    let clean = sample(&s);
    s[0].obs[119].temp = 40.;
    assert_eq!(sample(&s), clean);
}

#[test]
fn a_measurement_rounded_into_tomorrow_is_excluded_from_forecast_accuracy() {
    use rust_weather_ml::{data::observations::Obs, evaluation::verification::Persistence};
    let mut r = run(5, 0.);
    r.first_hour += 3; // 03 UTC is midnight in São Paulo
    r.tomorrow[0] = Some(Tomorrow {
        date: "2026-12-06".into(),
        max_c: Some(16.),
        min_c: Some(15.),
        rain: Some(0.),
    });
    let grid = truth(20);
    let mut available = grid.clone();
    for s in &mut available {
        s.obs[123..].fill(Obs::MISSING);
    }
    available[0].obs[123] = grid[0].obs[123];
    r.as_issued = Some(Persistence::capture(r.first_hour - 1, &available).unwrap());
    let board = verify(&[r], &grid);
    assert_eq!(board.by_lead[0].coverage.already_seen, 1);
    assert_eq!(board.by_lead[0].forecast.unwrap().n, 47);
    assert_eq!((board.by_city[0].hours, board.by_city[1].hours), (23, 24));
    assert!(board.tomorrow.max.is_none() && board.tomorrow.rain.is_none());
    assert!(board.tomorrow.coverage.iter().all(|q| q.already_seen == 1));
}

#[test]
fn missing_daily_predictions_cannot_remove_an_observed_target() {
    let grid = truth(20);
    let judge = |mode| {
        let mut r = run(5, 0.);
        let prediction = |max| Tomorrow {
            date: "2026-12-06".into(),
            max_c: Some(max),
            min_c: Some(15.),
            rain: Some(0.2),
        };
        r.tomorrow = vec![Some(prediction(17.)), Some(prediction(22.))];
        match mode {
            1 => r.tomorrow[1] = None,
            2 => r.tomorrow[1].as_mut().unwrap().date = "2026-12-07".into(),
            3 => r.tomorrow.truncate(1),
            4 => r.tomorrow[1].as_mut().unwrap().max_c = None,
            5 => r.tomorrow[1].as_mut().unwrap().rain = Some(1.1),
            6 => r.tomorrow.clear(),
            _ => {}
        }
        verify(&[r], &grid).tomorrow
    };
    let complete = judge(0);
    assert_eq!(complete.max.unwrap().mae, 3.5);
    assert_eq!(complete.max_last_complete_day.unwrap().mae, 2.);
    assert!(complete.coverage.iter().all(|c| c.omitted() == 0));
    for mode in 1..=6 {
        let partial = judge(mode);
        for (j, c) in partial.coverage.iter().enumerate() {
            assert_eq!((c.observed, c.reference), (2, 2));
            let absent = match mode {
                4 => usize::from(j == 0),
                5 => usize::from(j == 2),
                6 => 2,
                _ => 1,
            };
            assert_eq!(c.omitted(), absent);
            assert_eq!(c.paired, 2 - absent);
            assert_eq!(c.issued, c.paired);
        }
        let [low, high] = partial.rain_brier_bounds().unwrap();
        let c = partial.coverage[2];
        assert!((high - low - c.omitted() as f64 / 2.).abs() < 1e-14);
        if c.paired == 0 {
            assert_eq!([low, high], [0., 1.]);
        } else {
            assert!((low - 0.04 * c.paired as f64 / 2.).abs() < 1e-7);
        }
        if mode <= 4 {
            assert_eq!(partial.max.unwrap().mae, 1.);
            assert_eq!(partial.max_last_complete_day.unwrap().mae, 2.);
        } else if mode == 6 {
            assert!(partial.max.is_none() && partial.min.is_none() && partial.rain.is_none());
        }
    }
}

#[test]
fn losing_a_single_hour_cannot_leave_health_good() {
    let mut runs = (3..15).map(|d| run(d, 0.1)).collect::<Vec<_>>();
    runs[0].temperature[0][0] = None;
    let board = verify(&runs, &truth(20));
    assert_eq!(board.by_city[0].missing, 1);
    assert_eq!(health(&board, &[1., 1.]), vec![Health::Incomplete, Health::Good]);
}
