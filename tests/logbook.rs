//! The second memory of a station: past errors looked up by weather.

use rust_weather_ml::models::{
    logbook::{Likeness, Logbook, DAYS, TWINS},
    numeric::Dice,
};

/// Three inputs: the first counts twice as much as the last, the one between them does not count.
fn likeness() -> Likeness {
    Likeness {
        weight: vec![1.0, 0.0, 0.5],
        worth: 0.1,
        noise: 0.9,
        half_life: 50.0,
    }
}

/// In steps of 1/25, the precision of the logbook.
fn weather(dice: &mut Dice) -> Vec<f32> {
    (0..3).map(|_| (dice.below(101) as f32 - 50.0) / 25.0).collect()
}

/// What the errors of two hours have in common, by definition.
fn common(a: &[f32], b: &[f32], days: usize) -> f64 {
    let apart = f64::from((a[0] - b[0]).powi(2) + (0.5 * (a[2] - b[2])).powi(2));
    0.1 * (-0.5 * apart).exp() * 0.5f64.powf(days as f64 / 50.0)
}

#[test]
fn the_answer_is_the_one_of_the_gaussian_process() {
    let (like, mut dice) = (likeness(), Dice::new(1));
    let ask = weather(&mut dice);
    let past: Vec<(usize, Vec<f32>)> = (1..=40).map(|age| (age, weather(&mut dice))).collect();
    let places: Vec<_> = past.iter().map(|(age, w)| (*age, like.place(w))).collect();
    let voices = like.weigh(&like.place(&ask), places.iter().map(|(age, p)| (*age, p.as_slice())));
    assert_eq!(voices.len(), 40);
    for &(i, _) in &voices {
        let (age, w) = &past[i];
        let said: f64 = voices
            .iter()
            .map(|&(j, v)| v * common(w, &past[j].1, age.abs_diff(past[j].0)))
            .sum();
        let own = voices.iter().find(|v| v.0 == i).unwrap().1;
        assert!((said + 0.9 * own - common(w, &ask, *age)).abs() < 1e-7, "page {i}");
    }
}

#[test]
fn only_the_most_alike_days_have_a_say() {
    let (like, mut dice) = (likeness(), Dice::new(2));
    let ask = weather(&mut dice);
    let past: Vec<(usize, Vec<f32>)> = (1..DAYS).map(|age| (age, weather(&mut dice))).collect();
    let places: Vec<_> = past.iter().map(|(age, w)| (*age, like.place(w))).collect();
    let voices = like.weigh(&like.place(&ask), places.iter().map(|(age, p)| (*age, p.as_slice())));
    assert_eq!(voices.len(), TWINS);
    let of = |i: usize| common(&past[i].1, &ask, past[i].0);
    let heard: Vec<usize> = voices.iter().map(|v| v.0).collect();
    let least = heard.iter().map(|&i| of(i)).fold(f64::MAX, f64::min);
    let missed = (0..past.len())
        .filter(|i| !heard.contains(i))
        .map(of)
        .fold(0.0, f64::max);
    assert!(missed <= least * (1.0 + 1e-6), "{missed} was left out, {least} was not");
}

/// A logbook in which the forecasts of `lead` missed by `errors` spreads, the last one an hour ago, always in the same weather.
fn book(lead: usize, errors: &[f32]) -> Logbook {
    let mut book = Logbook::new(&likeness(), 0);
    for (hour, error) in (0..).zip(errors) {
        book.write(hour, lead, &likeness().place(&[1.0, 7.0, -1.0]), *error, *error);
    }
    book
}

#[test]
fn the_same_weather_is_believed_in_part() {
    // One error, 48 hours before the hour of interest: it shares 0.1 · 2^(-2/50) and carries noise of 0.9.
    let mut errors = vec![f32::NAN; 30];
    errors[5] = 1.6;
    let shift = book(1, &errors).shift(&likeness(), 5 + 48, 1, &likeness().place(&[1.0, 0.0, -1.0]));
    let expected = 1.6 * 0.1 * 0.5f64.powf(2.0 / 50.0) / (0.1 + 0.9);
    assert!(
        (f64::from(shift) - expected).abs() < 1e-6,
        "{shift} instead of {expected}"
    );
}

#[test]
fn other_weather_says_nothing() {
    let shift = book(0, &[2.0; 24]).shift(&likeness(), 24, 0, &likeness().place(&[-4.0, 0.0, 4.0]));
    assert!(shift.abs() < 1e-4, "{shift}");
    assert_eq!(
        Logbook::new(&likeness(), 0).shift(&likeness(), 24, 0, &likeness().place(&[0.0; 3])),
        0.0
    );
}

/// A forecast for `lead + 1` days ahead was issued when the errors of the last `lead + 1` days were still unknown.
#[test]
fn errors_that_were_not_known_yet_are_never_read() {
    let place = likeness().place(&[1.0, 0.0, -1.0]);
    let calm = vec![0.5; 100 * 24];
    let mut wild = calm.clone();
    let hour = 90 * 24 + 7;
    wild[hour - 2 * 24 + 1..].fill(3.0);
    let [a, b] = [calm, wild].map(|errors| book(1, &errors).shift(&likeness(), hour as i64, 1, &place));
    assert!(a > 0.1);
    assert_eq!(a.to_bits(), b.to_bits());
}

#[test]
fn one_absurd_error_counts_as_three_spreads() {
    let place = likeness().place(&[1.0, 0.0, -1.0]);
    let of = |error: f32| book(0, &[error]).shift(&likeness(), 24, 0, &place);
    assert_eq!(of(40.0), of(3.0));
}

#[test]
fn the_logbook_survives_the_trip_in_the_bundle() {
    let mut book = book(2, &[0.4, f32::NAN, -1.2]);
    let packed = serde_json::to_string(&book).unwrap();
    assert_eq!(serde_json::from_str::<Logbook>(&packed).unwrap(), book);
    // Only the days that can still be asked for are kept.
    let before = book.shift(&likeness(), 72, 2, &likeness().place(&[1.0, 0.0, -1.0]));
    book.forget(0);
    assert_eq!(
        book.shift(&likeness(), 72, 2, &likeness().place(&[1.0, 0.0, -1.0])),
        before
    );
    book.forget(3);
    assert_eq!(
        book.shift(&likeness(), 72, 2, &likeness().place(&[1.0, 0.0, -1.0])),
        0.0
    );
}

/// `(Σ w · size + trust) / (Σ w + trust)` for sizes that are all the same.
fn believed(size: f64, weight: f64, trust: f64) -> f64 {
    (weight * size + trust) / (weight + trust)
}

#[test]
fn the_spread_follows_the_errors_of_similar_hours_and_of_the_station() {
    let place = likeness().place(&[1.0, 0.0, -1.0]);
    // Every hour of the last 90 days missed by two spreads, always in the same weather.
    let (hour, errors) = (90 * 24, vec![-2.0; 90 * 24]);
    let factor = book(0, &errors).stretch(&likeness(), 0.8, hour, 0, &place);
    let fade = |half: f64, days: f64| 0.5f64.powf(days / half);
    let alike: f64 = (1..=90).map(|day| fade(50.0, f64::from(day))).sum();
    let all: f64 = (24..=90 * 24).map(|age| fade(60.0, f64::from(age) / 24.0) / 3.0).sum();
    let expected = (believed(4.0 / 0.8, alike, 20.0) * believed(4.0 / 0.8, all, 200.0)).sqrt();
    assert!(
        (f64::from(factor) - expected).abs() < 1e-4,
        "{factor} instead of {expected}"
    );
    // In other weather only the station as a whole has something to say.
    let factor = book(0, &errors).stretch(&likeness(), 0.8, hour, 0, &likeness().place(&[-4.0, 0.0, 4.0]));
    assert!(
        (f64::from(factor) - believed(4.0 / 0.8, all, 200.0).sqrt()).abs() < 1e-3,
        "{factor}"
    );
}

#[test]
fn without_past_errors_the_promised_spread_stands() {
    let place = likeness().place(&[1.0, 0.0, -1.0]);
    assert_eq!(
        Logbook::new(&likeness(), 0).stretch(&likeness(), 0.9, 500, 1, &place),
        1.0
    );
    // Errors of the usual size change nothing, and errors that came after the forecast are not read.
    let mut errors = vec![1.0; 60 * 24];
    let hour = 50 * 24 + 7;
    errors[hour - 2 * 24 + 1..].fill(4.0);
    let factor = book(1, &errors).stretch(&likeness(), 1.0, hour as i64, 1, &place);
    assert!((factor - 1.0).abs() < 1e-6, "{factor}");
}

#[test]
fn a_whole_day_of_errors_can_be_read_back() {
    let errors: Vec<f32> = (0..48)
        .map(|h| if h == 30 { f32::NAN } else { h as f32 / 25.0 })
        .collect();
    let book = book(1, &errors);
    let day = book.day(3, 1).unwrap();
    assert!(
        day.iter().zip(&errors[3..]).all(|(a, b)| (a - b).abs() < 1e-6),
        "{day:?}"
    );
    assert_eq!(book.day(20, 1), None, "one hour is missing");
    assert_eq!((book.day(3, 0), book.day(-1, 1), book.day(30, 1)), (None, None, None));
    assert_eq!(book.hours(), 0..48);
}

#[test]
fn postponed_report_changes_neither_location_nor_spread() {
    let model = likeness();
    let place = model.place(&[0., 2., 3.]);
    for lead in 0..3 {
        let t = 24 * 50;
        let mut book = Logbook::new(&model, 0);
        let edge = t - 24 * (lead + 1) as i64;
        for i in 0..edge {
            book.write(i, lead, &place, 0.5, 0.5);
        }
        let read = |b: &Logbook, d| {
            (
                b.shift_with_lag(&model, t, lead, &place, d),
                b.stretch_with_lag(&model, 1., t, lead, &place, d),
            )
        };
        let prev = read(&book, 1);
        let slow = read(&book, 24);
        let old = read(&book, 0);
        book.write(edge, lead, &place, -1., 2.);
        assert_ne!(read(&book, 0), old);
        assert_eq!(read(&book, 1), prev);
        assert_eq!(read(&book, 24), slow);
    }
}

#[test]
fn malformed_similarity_queries_cannot_reach_the_solver() {
    let mut k = likeness();
    let ask = vec![0, 0];
    let query = |age| std::iter::once((age, ask.as_slice()));
    assert!(k.try_weigh(&ask[..1], query(1)).is_err());
    assert!(k.try_weigh(&ask, query(DAYS + 1)).is_err());
    assert!(k.try_weigh(&ask, query(0)).is_err());
    let answer = k.try_weigh(&ask, query(1)).unwrap();
    assert!(answer.diagnostic.residual_norm < 1e-12);
    assert_eq!(answer.selected.len(), 1);
    k.noise = 0.;
    assert!(k.try_weigh(&ask, query(1)).is_err());
    k.noise = 1e-30;
    assert!(k.try_weigh(&ask, query(1)).is_err());
}
