use std::array::from_fn;
use thermal_contrast::*;

fn panel(hour: i64, humidity: f64, shift: f64) -> Panel {
    let stamp = Stamp {
        station: 23,
        valid: hour,
        issued: hour - 24,
    };
    let sources = from_fn(|i| {
        Some(Source {
            station: 23,
            valid: hour,
            available: hour - 25,
            weather: Weather::new(20. + shift + 0.08 * (i as f64 - 3.), humidity + (i % 3) as f64).unwrap(),
        })
    });
    Panel::recorded(stamp, 20., hour - 24, sources).unwrap()
}
fn obs(hour: i64, y: f64) -> Report {
    Report {
        station: 23,
        valid: hour,
        available: hour + 1,
        temperature: y,
        dew_point: Some(5.),
    }
}
fn history() -> History {
    History::new(23, 1, Mode::Recorded).unwrap()
}

fn samples() -> Vec<Sample> {
    (0..900)
        .map(|h| {
            let s = if h % 2 == 0 { 1. } else { -1. };
            let y = if h == 39 { 60. } else { 20. + s * 0.9 };
            Sample {
                case: history().case(&panel(h, 60. + s * 5., s)).unwrap(),
                report: obs(h, y),
            }
        })
        .collect()
}

#[test]
fn late_values_cannot_enter_the_new_forecast() {
    let stamp = Stamp {
        station: 23,
        issued: 1,
        valid: 25,
    };
    let src = |v| Source {
        station: 23,
        valid: 25,
        available: 2,
        weather: Weather::new(v, 70.).unwrap(),
    };
    assert_eq!(Panel::recorded(stamp, 1., 2, [None; 7]).unwrap_err(), Error::LateAnchor);
    let mut values = [Some(src(23.)); 7];
    values[0].as_mut().unwrap().available = 1;
    let p = Panel::recorded(stamp, 20., 1, values).unwrap();
    assert_eq!((p.source_count(), p.late()), (1, 6));
    values[4] = Some(src(-20.));
    let altered = Panel::recorded(stamp, 20., 1, values).unwrap();
    let (m, _) = Model::fit(&samples(), 1000, Inputs::Paired).unwrap();
    let late_panel = |extreme| {
        let mut sources = from_fn(|i| {
            Some(Source {
                valid: 1100,
                available: 1000,
                station: 23,
                weather: Weather::new(21. + i as f64 * 0.25, 70.).unwrap(),
            })
        });
        sources[1] = Some(Source {
            valid: 1100,
            available: 1077,
            ..src(extreme)
        });
        let p = Panel::recorded(
            Stamp {
                station: 23,
                issued: 1076,
                valid: 1100,
            },
            20.,
            1000,
            sources,
        )
        .unwrap();
        m.predict(&history().case(&p).unwrap()).unwrap().temperature()
    };
    assert_eq!(late_panel(-60.), late_panel(60.));
    assert_eq!(altered.source_count(), 1);
    values[4].as_mut().unwrap().valid = 26;
    assert_eq!(
        Panel::recorded(stamp, 20., 1, values).unwrap_err(),
        Error::MismatchedKey
    );
}
#[test]
fn disclosure_is_point_in_time_even_for_a_past_report_that_arrived_late() {
    let mut state = history();
    let mut report = obs(100, 20.);
    report.available = 120;
    assert_eq!(
        state.observe(&panel(100, 80., 0.), report, 119),
        Err(Error::FutureReport)
    );
    state.observe(&panel(100, 80., 0.), report, 120).unwrap();
    assert_eq!(state.case(&panel(143, 40., 0.)).unwrap_err(), Error::FutureReport);
    assert!(state.case(&panel(144, 40., 0.)).is_ok());
    assert_eq!(
        state.observe(&panel(100, 80., 0.), report, 140),
        Err(Error::RepeatedReport)
    );
    let another = History::new(19, 1, Mode::Recorded).unwrap();
    assert_eq!(another.case(&panel(144, 40., 0.)).unwrap_err(), Error::MismatchedKey);
}
#[test]
fn unavailable_or_repeated_training_labels_never_pass() {
    let mut s = samples();
    assert_eq!(Model::fit(&s, 899, Inputs::Paired).unwrap_err(), Error::FutureReport);
    s.push(s[0]);
    assert_eq!(Model::fit(&s, 900, Inputs::Paired).unwrap_err(), Error::RepeatedReport);
    let (m, _) = Model::fit(&samples(), 900, Inputs::Paired).unwrap();
    assert_eq!(
        m.predict(&history().case(&panel(924, 55., 1.)).unwrap()).unwrap_err(),
        Error::FutureFit
    );
}
#[test]
fn learning_is_stable_under_an_outlier_and_each_surrogate_step_descends() {
    let (m, r) = Model::fit(&samples(), 900, Inputs::Paired).unwrap();
    assert_eq!((r.used, r.skipped), (900, 0));
    assert!(r.min_pivot >= 149.999 && r.max_relative_residual < 1e-10);
    assert!(r.risk.windows(2).all(|v| v[0] >= v[1] - 1e-11));
    assert!(r.risk[4] < r.risk[0] * 0.65);
    let bytes = m.to_bytes();
    let copy = Model::from_bytes(&bytes).unwrap();
    assert_eq!(copy.to_bytes(), bytes);
    for s in [-1., 1.] {
        let case = history().case(&panel(1000, 60. + 5. * s, s)).unwrap();
        let e = m.predict(&case).unwrap();
        assert!(s * e.correction() > 0.4 && s * e.correction() <= 1.);
        assert_eq!(copy.predict(&case).unwrap().temperature(), e.temperature());
        for i in 0..PROVIDERS {
            let reduced = case.without(i).unwrap();
            let other = m.predict(&reduced).unwrap();
            assert!(other.correction() * e.correction() >= 0.);
            assert!(e.correction().abs() <= (other.unprotected() - case.anchor()).abs() + 1e-12);
        }
    }
    let small = (0..4).fold(panel(1000, 60., 1.), |p, i| p.without(i).unwrap());
    assert!(!m
        .predict(&history().case(&small).unwrap())
        .unwrap()
        .sufficient_sources());
    assert_eq!(m.predict(&history().case(&small).unwrap()).unwrap().temperature(), 20.);
    let mut corrupted = bytes.clone();
    corrupted[19..27].copy_from_slice(&f64::NAN.to_le_bytes());
    assert!(Model::from_bytes(&corrupted).is_err());
    assert!(Model::from_bytes(&bytes[1..]).is_err());
}

#[test]
fn temperature_control_cannot_use_any_humidity_value() {
    let (m, _) = Model::fit(&samples(), 900, Inputs::Temperature).unwrap();
    let predict = |rh| {
        m.predict(&history().case(&panel(1300, rh, 0.8)).unwrap())
            .unwrap()
            .temperature()
    };
    assert_eq!(predict(18.), predict(92.));
}
#[test]
fn calibration_has_its_own_cutoff_and_model() {
    let (m, _) = Model::fit(&samples(), 900, Inputs::Paired).unwrap();
    let (other, _) = Model::fit(&samples(), 900, Inputs::Temperature).unwrap();
    let predict = |model: &Model, h| model.predict(&history().case(&panel(h, 55., 0.)).unwrap()).unwrap();
    let checks: Vec<_> = (1000..1100)
        .map(|h| Verification {
            estimate: predict(&m, h),
            report: obs(h, 20. + (h % 20) as f64 / 10.),
        })
        .collect();
    assert_eq!(Bands::fit(&checks, 1099).unwrap_err(), Error::FutureReport);
    let b = Bands::fit(&checks, 1100).unwrap();
    assert_eq!(b.intervals(predict(&m, 1124)), Err(Error::FutureFit));
    assert_eq!(b.intervals(predict(&other, 1125)), Err(Error::MismatchedKey));
    let [a, c] = b.intervals(predict(&m, 1125)).unwrap();
    assert!(c.lower <= a.lower && c.upper >= a.upper && a.upper > a.lower);
    assert!((a.score(a.upper + 1., 0.2).unwrap() - (a.upper - a.lower + 10.)).abs() < 1e-12);
    assert!(a.score(20., 0.).is_err());
}
#[test]
fn exact_envelope_property_on_a_grid_and_an_unconditional_counterexample() {
    for a in -20..=20 {
        for b in a..=20 {
            let (lo, hi) = (f64::from(a) / 10., f64::from(b) / 10.);
            let c = decision(lo, hi).unwrap();
            assert!((-1.0..=1.).contains(&c));
            for truth in [lo, (lo + hi) / 2., hi] {
                assert!((truth - c).abs() <= truth.abs() + 1e-12);
                assert!((truth - c).powi(2) + c * c <= truth * truth + 1e-12);
            }
        }
    }
    assert!(decision(1., -1.).is_err());
    assert!(decision(f64::NAN, 1.).is_err());
    let truth = -0.4;
    assert!((truth - decision(0.3, 0.9).unwrap()).abs() > truth.abs());
}
#[test]
fn humidity_domain_and_saturation() {
    for t in [-50., 0., 30., 50.] {
        assert!((Weather::new(t, 100.).unwrap().dew_point() - t).abs() < 1e-10);
        assert!(Weather::new(t, 20.).unwrap().dew_point() < t);
    }
    for rh in [0., -1., 101., f64::NAN] {
        assert!(Weather::new(20., rh).is_err());
    }
    assert!((Weather::new(20., 50.).unwrap().dew_point() - 9.26).abs() < 0.03);
}
#[cfg(feature = "research")]
#[test]
fn a_nominal_clock_cannot_be_substituted_for_a_recorded_one() {
    let p = Panel::nominal(
        Stamp {
            station: 23,
            valid: 1200,
            issued: 1176,
        },
        21.,
        [None; 7],
    )
    .unwrap();
    assert_eq!(history().case(&p).unwrap_err(), Error::MixedClocks);
    let proxy = History::new(23, 1, Mode::Nominal).unwrap().case(&p).unwrap();
    let (m, _) = Model::fit(&samples(), 900, Inputs::Paired).unwrap();
    assert_eq!(m.predict(&proxy).unwrap_err(), Error::MixedClocks);
}
