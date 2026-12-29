use rust_weather_ml::data::asof::{Archive, Error, Key, Second, Source, Version};

const KEY: Key = Key {
    station: 42,
    source: Source::Forecast(2),
    valid: 24,
};
fn forecast() -> Version {
    Version {
        key: KEY,
        origin: Second(0),
        released: Second(61),
        received: Second(3601),
        revision: 0,
        celsius: Some(12.),
    }
}

#[test]
fn later_editions_do_not_change_a_past_query() {
    let mut a = Archive::default();
    let v = forecast();
    a.record(v).unwrap();
    a.record(v).unwrap();
    assert_eq!(a.available(KEY, Second(3600)), None);
    assert_eq!(a.available(KEY, Second(3601)), Some(v));
    let next = Version {
        received: Second(3900),
        released: Second(3800),
        revision: 1,
        celsius: Some(13.),
        ..v
    };
    let older = Version {
        origin: Second(-3600),
        received: Second(4000),
        celsius: Some(14.),
        ..v
    };
    a.record(next).unwrap();
    a.record(older).unwrap();
    assert_eq!(a.available(KEY, Second(3800)), Some(v));
    assert_eq!(a.available(KEY, Second(4200)), Some(next));
    for t in 0..4000 {
        let expected = if t < 3601 {
            None
        } else if t < 3900 {
            Some(v)
        } else {
            Some(next)
        };
        assert_eq!(a.available(KEY, Second(t)), expected);
    }
    a.record(Version {
        revision: 2,
        celsius: None,
        released: Second(4300),
        received: Second(4500),
        ..v
    })
    .unwrap();
    assert_eq!(a.available(KEY, Second(4200)), Some(next));
    assert_eq!(a.available(KEY, Second(4500)), None);
    assert_eq!(a.available(Key { station: 40, ..KEY }, Second(3800)), None);
}

#[test]
fn reporting_clocks_and_cutoffs_are_strict() {
    let mut a = Archive::default();
    let key = Key {
        source: Source::Instrument(2),
        ..KEY
    };
    let v = Version {
        key,
        origin: Second(24 * 3600 - 900),
        released: Second(24 * 3600 + 5),
        received: Second(24 * 3600 + 60),
        ..forecast()
    };
    a.record(v).unwrap();
    assert_eq!(a.label(key, v.received), Err(Error::Unverified));
    assert_eq!(a.label(key, Second(v.received.0 + 1)), Ok(12.));
    assert_eq!(a.label(KEY, v.received), Err(Error::NotInstrument));
    assert!(a.bridge_report(key, 24).is_err());
    assert_eq!(a.bridge_report(key, 25).unwrap().received, 25);
    assert!(a.bridge_guide(key, 23, 1.).is_err());
    let early = Version {
        key: Key { valid: 25, ..key },
        origin: Second(89400),
        released: Second(89600),
        received: Second(89800),
        ..v
    };
    a.record(early).unwrap();
    assert_eq!(a.label(early.key, Second(90000)), Err(Error::Unverified));
    assert_eq!(a.label(early.key, Second(90001)), Ok(12.));
}

#[test]
fn revisions_and_impossible_clocks_fail_closed() {
    let mut a = Archive::default();
    let v = forecast();
    a.record(v).unwrap();
    assert_eq!(
        a.record(Version {
            celsius: Some(15.),
            ..v
        }),
        Err(Error::Conflict)
    );
    assert_eq!(
        a.record(Version {
            received: Second(50),
            ..v
        }),
        Err(Error::BadOrder)
    );
    assert_eq!(
        a.record(Version {
            celsius: Some(f64::NAN),
            ..v
        }),
        Err(Error::BadValue)
    );
    assert_eq!(
        a.record(Version {
            key: Key { valid: i64::MAX, ..KEY },
            ..v
        }),
        Err(Error::BadTime)
    );
    assert!(a.bridge_guide(KEY, 1, 1.).is_err());
    assert_eq!(a.bridge_guide(KEY, 2, 1.).unwrap().received, 2);
    let changed = Version {
        revision: 5,
        received: Second(24 * 3600),
        celsius: Some(30.),
        ..v
    };
    a.record(changed).unwrap();
    assert_eq!(a.available(KEY, Second(25 * 3600)), Some(v));
    assert_eq!(Second(-1).first_whole_hour(), 0);
    assert_eq!(Second(-3600).first_whole_hour(), -1);
    assert_eq!(Second(3600).first_whole_hour(), 1);
}

#[test]
fn instrument_selection_is_nearest_before_latest_and_revisions_retract() {
    let mut a = Archive::default();
    let key = Key {
        valid: 24,
        source: Source::Instrument(4),
        station: 1,
    };
    let report = |dt: i64, y: f64| Version {
        key,
        origin: Second(86400 + dt),
        released: Second(86400 + dt + 5),
        received: Second(86400 + dt + 6),
        revision: 0,
        celsius: Some(y),
    };
    let near = report(-60, 10.);
    for v in [report(600, 22.), report(60, 17.), near] {
        a.record(v).unwrap()
    }
    assert_eq!(a.available(key, Second(87500)), Some(near));
    a.record(Version {
        revision: 1,
        received: Second(87501),
        released: Second(87500),
        celsius: None,
        ..near
    })
    .unwrap();
    assert_eq!(a.available(key, Second(87501)), None);
}
