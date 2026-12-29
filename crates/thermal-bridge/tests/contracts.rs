use thermal_bridge::{Case, Error, Guide, Input, Model, Observation, Slot, HISTORY};

fn input(last: i64, gap: i64, curve: impl Fn(f64) -> f64, residual: impl Fn(f64) -> f64) -> Input {
    let guide = |t: i64| Guide {
        station: 42,
        valid: t,
        made: t - 24,
        received: t - 18,
        celsius: curve((t - last) as f64),
        scale: 1.,
    };
    Input {
        issued: last + 1,
        history: std::array::from_fn(|k| {
            let t = last - k as i64;
            let g = guide(t);
            Slot {
                guide: g,
                report: Some(Observation {
                    station: 42,
                    valid: t,
                    received: t + 1,
                    celsius: g.celsius + residual(-(k as f64)),
                }),
            }
        }),
        target: guide(last + gap),
        two_hours_before: guide(last + gap - 2),
        solar_hour_at_report: 16,
    }
}
fn normal(t: i64) -> Case {
    input(t, 3, |h| 19. + 0.1 * h, |_| 1.).recorded().unwrap()
}

#[test]
fn constant_slope_cannot_distinguish_offset_and_delay() {
    let a = input(0, 3, |k| 14. + 0.5 * k, |_| 1.).recorded().unwrap();
    let b = input(0, 3, |k| 14. + 0.5 * k, |_| 0.5 * 2.).recorded().unwrap();
    let g = a.geometry();
    assert_eq!(g, b.geometry());
    assert!(g.displacement_hours.abs() < 1e-12 && g.reliability < 1e-15);
    assert!((g.local_level - 1.).abs() < 1e-12);
}
#[test]
fn a_shift_on_a_curved_path_has_a_direction() {
    let curve = |k: f64| 10. + k * k / 10.;
    let shifted = |k: f64| (curve(k) - curve(k - 2.)) / 2.;
    let g = input(0, 4, curve, shifted).recorded().unwrap().geometry();
    assert!(g.displacement_hours > 0. && g.displacement_hours < 1.);
    assert!(g.transported_celsius > 0.);
    assert!((g.displacement_hours - g.reliability).abs() < 1e-12);
}
#[test]
fn availability_precedes_use() {
    let mut a = input(0, 3, |_| 15., |_| 1.);
    a.history[3].report.as_mut().unwrap().received = 2;
    assert_eq!(a.recorded().unwrap_err(), Error::LateReport);
    a.history[3].report = None;
    assert_eq!(a.recorded().unwrap().geometry().reports, 7);
    a.history[2].guide.valid = 0;
    assert_eq!(a.recorded().unwrap_err(), Error::BadKey);
    a.history[2].guide.valid = -2;
    a.target.received = 2;
    assert_eq!(a.recorded().unwrap_err(), Error::ForecastTooLate);
    a.target.received = -1;
    a.history[0].report = None;
    assert_eq!(a.recorded().unwrap_err(), Error::LastReportAbsent);
}
#[test]
fn zero_scale_and_conflicting_anchor_fail() {
    let mut a = input(0, 2, |_| 15., |_| 1.);
    a.history[HISTORY - 1].guide.scale = 0.;
    assert!(a.recorded().is_err());
    a.history[HISTORY - 1].guide.scale = 1.;
    a.two_hours_before.celsius += 1.;
    assert_eq!(a.recorded().unwrap_err(), Error::BadKey);
}
#[test]
fn extreme_timestamps_and_bad_labels() {
    let mut a = input(0, 3, |_| 15., |_| 1.);
    a.target.valid = i64::MAX;
    a.history[0].guide.valid = i64::MIN;
    assert!(a.recorded().is_err());
    assert!(normal(0)
        .label(Observation {
            station: 42,
            valid: 3,
            received: 2,
            celsius: 16.
        })
        .is_err());
    assert!(normal(0)
        .label(Observation {
            station: 41,
            valid: 3,
            received: 4,
            celsius: 16.
        })
        .is_err());
}
#[test]
fn one_report_keeps_scale_and_phase_finite() {
    let mut a = input(0, 5, |_| 11., |_| 0.);
    for p in &mut a.history[1..] {
        p.report = None;
    }
    let g = a.recorded().unwrap().geometry();
    assert!(g.residual_sd.is_finite() && g.displacement_hours == 0. && g.reports == 1);
}
#[test]
fn fitted_estimate_is_reproducible_and_valid_only_after_cutoff() {
    let mut data: Vec<_> = (0..80)
        .map(|t| {
            normal(t)
                .label(Observation {
                    station: 42,
                    valid: t + 3,
                    received: t + 4,
                    celsius: 20.3,
                })
                .unwrap()
        })
        .collect();
    assert_eq!(Model::fit(&data, 83).unwrap_err(), Error::FutureTraining);
    let (model, stats) = Model::fit(&data, 84).unwrap();
    assert!(stats.final_objective < stats.initial_objective);
    assert!(stats.location_budget <= 6. && stats.scale_budget <= 0.85);
    assert_eq!(model.predict(&normal(80)).unwrap_err(), Error::FutureTraining);
    let test = normal(100);
    let revision = model.predict(&test).unwrap();
    assert!((revision.celsius - 20.3).abs() < 0.05);
    assert!((0.14999999..=1.85000001).contains(&revision.scale));
    let bytes = model.to_bytes();
    let loaded = Model::from_bytes(&bytes).unwrap();
    assert_eq!(loaded.to_bytes(), bytes);
    assert_eq!(loaded.predict(&test).unwrap().celsius, revision.celsius);
    for k in 0..bytes.len() {
        assert!(Model::from_bytes(&bytes[..k]).is_err());
    }
    for bad in [f64::INFINITY, f64::NAN, 1e3] {
        let mut corrupt = bytes.clone();
        corrupt[19..27].copy_from_slice(&bad.to_le_bytes());
        assert!(Model::from_bytes(&corrupt).is_err());
    }
    data.push(data[0].clone());
    assert_eq!(Model::fit(&data, 84).unwrap_err(), Error::Duplicate);
}

#[cfg(feature = "research")]
#[test]
fn nominal_training_cannot_be_silently_promoted() {
    use thermal_bridge::Variant;
    let data: Vec<_> = (0..40)
        .map(|t| {
            let c = input(t, 3, |_| 20., |_| 1.).nominal(Variant::Full, None).unwrap();
            c.label(Observation {
                station: 42,
                valid: t + 3,
                received: t + 3,
                celsius: 21.,
            })
            .unwrap()
        })
        .collect();
    let (fit, _) = Model::fit(&data, 50).unwrap();
    assert_eq!(fit.predict(&normal(100)).unwrap_err(), Error::MixedClocks);
}
