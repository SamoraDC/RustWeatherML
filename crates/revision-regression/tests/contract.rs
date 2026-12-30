use revision_regression::{weather::*, Case, Clock, Dataset, Error, Estimate, Fit, Key, Label, Layout, Model};

const LAYOUT: Layout = Layout {
    schema: 1,
    current: 2,
    revision: 2,
    horizon: 24,
    clock: Clock::Recorded,
};
fn case(i: i64, site: u32, group: u32, signal: f64) -> Case {
    let key = Key {
        station: site,
        group,
        issue: i - 24,
        target: i,
    };
    let x = if i % 4 < 2 { -1. } else { 1. };
    Case::new(
        LAYOUT,
        key,
        i - 24,
        Estimate { mean: 10., scale: 1. },
        &[1., x],
        &[signal, 0.5 * signal],
    )
    .unwrap()
}
fn label(i: i64, station: u32, y: f64) -> Label {
    Label {
        station,
        target: i,
        received: i + 1,
        value: y,
        clock: Clock::Recorded,
    }
}

fn train(odd: bool, extra: bool) -> Dataset {
    let mut d = Dataset::new(LAYOUT, 200).unwrap();
    for id in 0..=if extra { 3 } else { 2 } {
        let g = id.min(2);
        let sign = if g == 0 && odd { -1. } else { 1. };
        for j in 0..if id == 3 { 64 } else { 32 } {
            let z = if j % 2 == 0 { 1. } else { -1. };
            let x = if j % 4 < 2 { -1. } else { 1. };
            d.push(&case(j, id, g, z), label(j, id, 10. + 0.5 * x + sign * 0.6 * z))
                .unwrap();
        }
    }
    d
}

#[test]
fn recovers_a_known_effect_despite_collinearity() {
    let (fit, diagnostics) = train(false, false).fit(Fit::default()).unwrap();
    let test = case(225, 44, 0, 1.);
    assert!((fit.predict(&test).unwrap().mean - 10.1).abs() < 0.003);
    assert!((fit.correction(&test).unwrap().location - 0.6).abs() < 0.002);
    assert!(diagnostics.location.unbounded_gain > 0.35);
    assert!(diagnostics.worst_scaled_residual < 1e-7);
    assert!(diagnostics.location.identity_error < 1e-12);
    assert!(diagnostics.scale.identity_error < 1e-12);
    assert!(diagnostics.location.smallest_pivot > 0.);
}

#[test]
fn disagreement_between_groups_reduces_the_step() {
    let d = train(true, false);
    let (a, r) = d.fit(Fit::default()).unwrap();
    let (b, _) = d.fit(Fit { group_penalty: 0. }).unwrap();
    let t = case(225, 44, 5, 1.);
    assert!(a.correction(&t).unwrap().location < b.correction(&t).unwrap().location);
    assert!(r.location.geographic_variance > 0.);
    let (replicated, _) = train(true, true).fit(Fit::default()).unwrap();
    assert!((a.predict(&t).unwrap().mean - replicated.predict(&t).unwrap().mean).abs() < 1e-12);
}

#[test]
fn stale_data_and_label_ambiguity_are_rejected_before_fitting() {
    let mut d = Dataset::new(LAYOUT, 32).unwrap();
    let y = label(30, 4, 11.);
    let a = case(30, 4, 0, 0.);
    assert_eq!(d.push(&a, Label { received: 32, ..y }), Err(Error::Timing));
    assert_eq!(d.push(&a, Label { received: 29, ..y }), Err(Error::Timing));
    assert_eq!(d.push(&a, Label { value: f64::NAN, ..y }), Err(Error::Bounds));
    assert_eq!(d.push(&a, Label { station: 0, ..y }), Err(Error::Key));
    assert!(d.is_empty());
    d.push(&a, y).unwrap();
    assert_eq!(d.push(&a, y), Err(Error::Duplicate));
    assert_eq!(d.len(), 1);
    assert!(matches!(d.fit(Fit::default()), Err(Error::InsufficientData)));
    let (model, _) = train(false, false).fit(Fit::default()).unwrap();
    assert_eq!(model.predict(&a), Err(Error::Timing));
    assert_eq!(
        model.revise(&case(225, 0, 0, 0.), a.reference(), 202),
        Err(Error::Timing)
    );
}

#[test]
fn persisted_model_is_immutable_and_fails_closed_on_damaged_bytes() {
    let (model, _) = train(true, false).fit(Fit::default()).unwrap();
    let bytes = model.to_bytes();
    assert_eq!(Model::from_bytes(&bytes).unwrap(), model);
    for i in 0..bytes.len() {
        assert!(Model::from_bytes(&bytes[..i]).is_err());
        let mut bad = bytes.clone();
        bad[i] ^= 128;
        assert!(Model::from_bytes(&bad).is_err());
    }
    let mut extra = bytes;
    extra.push(1);
    assert!(Model::from_bytes(&extra).is_err());
}

#[derive(Default)]
struct Store {
    late: bool,
    changed_after: Option<i64>,
    hole: Option<i64>,
    broken: bool,
}
impl Archive for Store {
    fn cycle(&self, t: i64, d: u8) -> Option<Cycle> {
        if self.hole == Some(t) {
            return None;
        }
        let a = t - 24 * i64::from(d);
        let e = if self.changed_after.is_some_and(|h| a > h) {
            50.
        } else {
            0.
        };
        Some(Cycle {
            station: 3,
            target: t,
            age_days: d,
            clock: Clock::Recorded,
            initialized: a - 3,
            received: a + i64::from(self.late),
            fields: Fields {
                degrees: [11. + e + f64::from(d); 6],
                speed: 3.,
                from_degrees: 180.,
                gust: 4.,
                dew: 8.,
                cloud_percent: 80.,
                shortwave: 0.,
                pressure: 1000.,
            },
        })
    }
    fn thermometer(&self, h: i64, _: i64) -> Option<Report> {
        let e = if self.changed_after.is_some_and(|t| h + 24 > t) {
            50.
        } else {
            0.
        };
        Some(Report {
            station: 3,
            valid: h,
            clock: Clock::Recorded,
            degrees: 12. + e,
            received: h + 24 + i64::from(self.broken),
        })
    }
}
const SITE: Station = Station {
    station: 3,
    group: 4,
    longitude: -46.,
    clock: Clock::Recorded,
};
#[test]
fn later_runs_and_not_yet_available_temperatures_do_not_change_any_feature() {
    for days in 1u8..=3 {
        let issue = 900 - 24 * i64::from(days);
        let a = SITE.case(&Store::default(), 900, days, Map::Full).unwrap().unwrap();
        let b = SITE
            .case(
                &Store {
                    changed_after: Some(issue),
                    ..Store::default()
                },
                900,
                days,
                Map::Full,
            )
            .unwrap()
            .unwrap();
        assert_eq!(a.key().issue, issue);
        assert_eq!(a.features(), b.features());
        assert_eq!(a.reference(), b.reference());
        assert_eq!(a.features().1[0], -0.25);
        let missing = Store {
            hole: Some(900),
            ..Store::default()
        };
        assert!(SITE.case(&missing, 900, days, Map::Full).unwrap().is_none());
        for store in [
            Store {
                late: true,
                ..Store::default()
            },
            Store {
                broken: true,
                ..Store::default()
            },
        ] {
            assert!(matches!(SITE.case(&store, 900, days, Map::Full), Err(Error::Timing)));
        }
    }
}

#[test]
fn invalid_dimensions_and_unrepresentable_dates_cannot_produce_a_case() {
    assert!(SITE.case(&Store::default(), i64::MIN, 3, Map::Full).is_err());
    assert!(SITE.case(&Store::default(), 0, 4, Map::Full).is_err());
    let v = case(30, 4, 0, 1.);
    assert!(Case::new(LAYOUT, v.key(), 0, v.reference(), &[1., f64::NAN], &[0., 0.]).is_err());
    assert!(Case::new(LAYOUT, v.key(), 7, v.reference(), &[1., 0.], &[0., 0.]).is_err());
}
#[cfg(feature = "research")]
#[test]
fn historical_weights_cannot_pass_for_a_recorded_fit() {
    let mut old = Dataset::new(
        Layout {
            clock: Clock::Nominal,
            ..LAYOUT
        },
        300,
    )
    .unwrap();
    assert_eq!(
        old.push(&case(30, 4, 0, 1.), label(30, 4, 20.)),
        Err(Error::MixedClocks)
    );
    assert!(matches!(
        Station {
            clock: Clock::Nominal,
            ..SITE
        }
        .case(&Store::default(), 900, 3, Map::Full),
        Err(Error::MixedClocks)
    ));
}
