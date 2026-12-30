use front_transport::{Anchor, Clock, Error, Field, Model, Reading, Source, Trace, MAX_SCALE_CHANGE, MAX_SHIFT};
const N: usize = 550;
const ISSUE: i64 = 450;

fn trace(id: u32, arrival: i64, lag: u8, late: bool, poison: bool) -> Trace {
    let xs: Vec<_> = (0..N as i64)
        .map(|valid| {
            let known = valid + i64::from(lag);
            let v = if valid >= arrival { 16. } else { 22. };
            let mut celsius = v;
            if poison && known > ISSUE {
                celsius = -50.;
            }
            let received = if late && valid >= arrival { known + 5 } else { known };
            Some(Reading {
                valid,
                received,
                celsius,
            })
        })
        .collect();
    Trace::recorded(id, 0, lag, &xs).unwrap()
}
fn source(t: &Trace, east: f64, north: f64) -> Source<'_> {
    Source { trace: t, east, north }
}
fn anchor(t: i64) -> Anchor {
    Anchor {
        station: 0,
        valid: t + 2,
        made: t - 3,
        received: t,
        celsius: 22.,
        scale: 1.,
    }
}
#[test]
fn propagating_front_reaches_an_unaffected_target() {
    let target = trace(0, 452, 1, false, false);
    let a = trace(1, 447, 2, false, false);
    let b = trace(2, 446, 2, false, false);
    let q = Field::new(&target, &[source(&a, -60., 0.), source(&b, -72., 0.)]).unwrap();
    let e = q.evidence(450, 2).unwrap();
    assert!(e.active_paths() > 0);
    assert!(e.location_features()[0] < 0.);
    assert!(e.location_features().iter().all(|x| x.abs() <= 1.));
    assert!(e.spread_features().iter().all(|x| (0.0..=1.).contains(x)));
    assert_eq!(q.without(450, 2, 1).unwrap().active_paths(), 0);
    assert_eq!(q.without(450, 2, 2).unwrap().location_features(), &[0.; 18]);
}
#[test]
fn changing_late_reports_or_source_order_cannot_change_forecast() {
    let run = |poison: bool, reverse: bool| {
        let local = trace(0, 452, 1, false, poison);
        let a = trace(10, 447, 2, false, poison);
        let b = trace(11, 446, 2, false, poison);
        let c = trace(12, 444, 2, false, poison);
        let mut sites = [source(&a, -60., 10.), source(&b, -72., 12.), source(&c, -90., 3.)];
        if reverse {
            sites.reverse();
        }
        let field = Field::new(&local, &sites).unwrap();
        let e = field.evidence(ISSUE, 2).unwrap();
        (*e.location_features(), *e.spread_features(), e.active_paths())
    };
    assert_eq!(run(false, false), run(true, false));
    assert_eq!(run(false, false), run(false, true));
    assert!(run(false, false).2 > 0);
}
#[test]
fn a_delayed_report_cannot_supply_a_required_second_station() {
    let t = trace(0, 452, 1, false, false);
    let a = trace(1, 1, 2, true, false);
    let b = trace(2, 447, 2, false, false);
    let f = Field::new(&t, &[source(&a, -60., 0.), source(&b, -72., 0.)]).unwrap();
    assert_eq!(f.evidence(450, 2).unwrap().active_paths(), 0);
    assert!(Field::new(&t, &[source(&a, -60., 0.), source(&a, -72., 0.)]).is_err());
    assert!(Field::new(&t, &[source(&t, -60., 0.)]).is_err());
    assert!(Field::new(&t, &[source(&b, f64::NAN, 0.)]).is_err());
    assert!(f.evidence(450, 7).is_err());
    assert!(f.evidence(i64::MIN, 1).is_err());
}
#[test]
fn checks_the_forecast_issue_and_the_training_boundary() {
    let t = trace(0, 452, 1, false, false);
    let a = trace(1, 447, 2, false, false);
    let b = trace(2, 446, 2, false, false);
    let f = Field::new(&t, &[source(&a, -60., 0.), source(&b, -72., 0.)]).unwrap();
    let evidence = f.evidence(450, 2).unwrap();
    for bad in [
        Anchor {
            received: 451,
            ..anchor(450)
        },
        Anchor {
            made: 451,
            ..anchor(450)
        },
        Anchor {
            station: 1,
            ..anchor(450)
        },
        Anchor {
            valid: 453,
            ..anchor(450)
        },
        Anchor {
            scale: 0.,
            ..anchor(450)
        },
    ] {
        assert!(evidence.recorded(bad).is_err());
    }
    let c = evidence.recorded(anchor(450)).unwrap();
    let y = Reading {
        valid: 452,
        received: 453,
        celsius: 16.,
    };
    assert!(c.label(1, y).is_err());
    let sample = c.label(0, y).unwrap();
    assert!(Model::fit(&[sample], 452).is_err());
    assert!(matches!(Model::fit(&[sample, sample], 453), Err(Error::Duplicate)));
    let (fit, diag) = Model::fit(&[sample], 453).unwrap();
    assert_eq!(fit.clock(), Clock::Recorded);
    assert!(diag.final_loss < diag.initial_loss);
    assert!(diag.gap >= 0.);
    assert!(fit.predict(&c).is_err());
    let test = f.evidence(453, 2).unwrap().recorded(anchor(453)).unwrap();
    let z = fit.predict(&test).unwrap();
    assert!((z.celsius - 22.).abs() <= MAX_SHIFT + 1e-12);
    assert!((z.scale - 1.).abs() <= MAX_SCALE_CHANGE + 1e-12);
    let none = Field::new(&t, &[])
        .unwrap()
        .evidence(453, 2)
        .unwrap()
        .recorded(anchor(453))
        .unwrap();
    let base = fit.predict(&none).unwrap();
    assert_eq!((base.celsius, base.scale), (22., 1.));
    let mut bytes = fit.to_bytes();
    assert_eq!(
        Model::from_bytes(&bytes).unwrap().predict(&test).unwrap().celsius,
        z.celsius
    );
    assert!(Model::from_bytes(&bytes[1..]).is_err());
    bytes[18..26].copy_from_slice(&f64::NAN.to_le_bytes());
    assert!(Model::from_bytes(&bytes).is_err());
}

#[test]
fn abusive_clock_and_coordinates_are_rejected() {
    let row = Reading {
        valid: 0,
        received: 1,
        celsius: 20.,
    };
    for x in [
        Reading { valid: 1, ..row },
        Reading { received: -1, ..row },
        Reading {
            celsius: f64::INFINITY,
            ..row
        },
    ] {
        assert!(Trace::recorded(0, 0, 1, &[Some(x)]).is_err());
    }
    assert!(Trace::recorded(0, i64::MAX, 1, &[Some(row)]).is_err());
}

#[cfg(feature = "research")]
#[test]
fn historical_controls_cannot_substitute_for_actual_receipts() {
    use front_transport::Variant;
    let t = trace(0, 452, 1, false, false);
    let a = Trace::nominal(1, 0, 2, &[Some(20.); 500]).unwrap();
    assert!(Field::new(&t, &[source(&a, 66., 6.)]).is_err());
    assert!(Field::research(&t, &[], Variant::Permuted).is_err());
    let nominal = Trace::nominal(0, 0, 1, &[Some(20.); 500]).unwrap();
    let f = Field::research(&nominal, &[], Variant::Old).unwrap();
    assert!(f.evidence(450, 2).unwrap().recorded(anchor(450)).is_err());
}
