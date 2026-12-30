//! No real weather data. Change every value nominally too late for a single issue.
use chrono::NaiveDate;
use rust_weather_ml::{
    clock::date_start,
    data::{observations::Obs, vintage::band_issue, CitySeries, LEADS, N_MODELS, N_PHYS},
    features::{
        daily::{local_days, Daily, Extreme},
        hourly::Hourly,
        rain::{names, Rain},
    },
    models::workshop::Estimate,
    stations::STATIONS,
};

fn synthetic(year: i32, month: u32) -> CitySeries {
    let start = date_start(NaiveDate::from_ymd_opt(year, month, 1).unwrap()) - 24 * 35;
    let mut s = CitySeries::new(start, 24 * 75);
    for t in 0..s.len() {
        s.obs[t] = Obs {
            temp: 18.,
            dew: 13.,
            rain: 0.,
            thunder: 0.,
        };
        for k in 0..LEADS {
            let v = k as f32 + 1.;
            s.temp[t][k] = [10. + v; N_MODELS];
            s.phys[t][k] = [v; N_PHYS];
            s.precip[t][k] = [v; N_MODELS];
        }
    }
    s
}
fn change_unavailable(s: &mut CitySeries, cut: i64, delay: i64, lag: i64) {
    for i in 0..s.len() {
        if s.hour(i) + lag > cut {
            s.obs[i] = Obs {
                temp: 91.,
                dew: 70.,
                rain: 1.,
                thunder: 1.,
            };
        }
        for k in 0..LEADS {
            if s.hour(i) - 24 * (k as i64 + 1) + delay > cut {
                s.temp[i][k] = [83.; N_MODELS];
                s.phys[i][k] = [84.; N_PHYS];
                s.precip[i][k] = [85.; N_MODELS];
            }
        }
    }
}

#[test]
fn a_clock_change_and_context_are_not_permission_to_peek() {
    let station = &STATIONS[4];
    for (month, date, count) in [(3, "2025-03-09", 23), (4, "2025-04-09", 24), (11, "2025-11-02", 25)] {
        let s = synthetic(2025, month);
        let days = local_days(&s, station.tz);
        let d = days.iter().position(|x| x.date.to_string() == date).unwrap();
        let day = days[d].hours.clone();
        assert_eq!(day.len(), count);
        for k in 0..LEADS {
            let issue = band_issue(s.hour(day.start), k).unwrap();
            let mut altered = s.clone();
            change_unavailable(&mut altered, issue, 0, 1);
            let calc = |data: &CitySeries| {
                let h = Hourly::new(4, station, data);
                let r = Rain::new(&h);
                let f = data
                    .temp
                    .iter()
                    .map(|a| {
                        a.map(|m| Estimate {
                            value: m[0],
                            spread: 1.,
                        })
                    })
                    .collect::<Vec<_>>();
                let daily = Daily::new(&h, &f);
                let mut out = Vec::new();
                let full = r.row(day.clone(), k);
                if count == 25 && k == 2 {
                    assert!(full.is_none());
                    assert!(daily.row(d, k, Extreme::Max).is_none());
                    assert!(daily.unadjusted(d, k, Extreme::Min).is_nan());
                    assert!(daily.hours(d, k).last().unwrap().value.is_nan());
                    return out;
                }
                let full = full.unwrap();
                let after = full[names().iter().position(|a| a == "mm_after").unwrap()];
                if k == 2 {
                    assert!(after.is_nan());
                } else {
                    let early = (24_usize).saturating_sub(count);
                    let expected = 6 * (k + 2) - early;
                    assert_eq!(after, expected as f32);
                }
                let first = day.start;
                out.extend(full.map(f32::to_bits));
                // The last three-hour part still belongs to the parent's clock.
                let last = (day.end - 3)..day.end;
                let tail = r.row_at(last, k, first).unwrap();
                out.extend(tail.map(f32::to_bits));
                let level = 11. + k as f32 + f32::from(u8::from(count == 25));
                assert_eq!(daily.guess(d, k, Extreme::Max), level);
                assert_eq!(daily.unadjusted(d, k, Extreme::Max), level);
                assert_eq!(daily.hours(d, k).last().unwrap().value, level);
                assert_eq!(
                    r.models(&day, k),
                    [(count * (k + 1) + usize::from(count == 25)) as f32; N_MODELS]
                );
                for side in Extreme::BOTH {
                    out.extend(daily.row(d, k, side).unwrap().x.map(f32::to_bits));
                }
                out
            };
            assert_eq!(calc(&s), calc(&altered));
        }
    }
}

#[cfg(feature = "train")]
#[test]
fn only_available_information_survives_nominal_projection() {
    use rust_weather_ml::data::vintage::snapshot;
    for idx in [0, 8] {
        let st = &STATIONS[idx];
        let mut s = synthetic(2025, 10);
        let at = 24 * 40;
        let issue = s.hour(at);
        s.temp[at + 25][1][0] = f32::NAN;
        for delay in [0_u8, 5] {
            let mut changed = s.clone();
            change_unavailable(&mut changed, issue, i64::from(delay), st.report_lag() as i64);
            let a = snapshot(&s, st, issue, delay).unwrap();
            let b = snapshot(&changed, st, issue, delay).unwrap();
            let last = at - st.report_lag();
            assert!(a.obs[last].temp.is_finite());
            assert!(a.obs[last + 1].temp.is_nan());
            assert!(a.temp[at + 25][0][0].is_nan());
            let h = at + 72 - usize::from(delay);
            assert_eq!(a.temp[h][0][0], 13.);
            assert!(a.temp[h + 1][0][0].is_nan());
            for i in 0..s.len() {
                assert_eq!(
                    a.temp[i].map(|c| c.map(f32::to_bits)),
                    b.temp[i].map(|c| c.map(f32::to_bits))
                );
                assert_eq!(
                    a.precip[i].map(|c| c.map(f32::to_bits)),
                    b.precip[i].map(|c| c.map(f32::to_bits))
                );
                assert_eq!(
                    a.phys[i].map(|c| c.map(f32::to_bits)),
                    b.phys[i].map(|c| c.map(f32::to_bits))
                );
                let bits = |o: Obs| [o.temp, o.dew, o.rain, o.thunder].map(f32::to_bits);
                assert_eq!(bits(a.obs[i]), bits(b.obs[i]));
            }
        }
        assert!(snapshot(&s, st, s.start - 1, 0).is_err());
        assert!(snapshot(&s, st, i64::MAX, 0).is_err());
        s.phys.pop();
        assert!(snapshot(&s, st, issue, 0).is_err());
    }
}
