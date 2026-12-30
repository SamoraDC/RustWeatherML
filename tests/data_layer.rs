//! Parsing and alignment of the two kinds of input: NWP forecasts and station readings.

use rust_weather_ml::{
    clock::{hour_of, parse_hour},
    data::{
        observations::{self as obs, Sky},
        open_meteo::{self, Group, View},
        CitySeries, CLOUD, GUST,
    },
    stations::STATIONS,
};
use serde_json::json;

fn series(start: &str, len: usize) -> CitySeries {
    CitySeries::new(parse_hour(start).unwrap(), len)
}

const T0: &str = "2026-12-23T00:00";
const TIMES: [&str; 3] = ["2026-12-23T00:00", "2026-12-23T01:00", "2026-12-23T02:00"];

#[test]
fn brazilian_cities_come_first_and_keys_are_unique() {
    assert_eq!(STATIONS.len(), 14);
    assert!(STATIONS[..4].iter().all(|s| s.country_code == "BR"));
    let mut slugs: Vec<_> = STATIONS.iter().map(|s| s.slug).collect();
    slugs.sort_unstable();
    slugs.dedup();
    assert_eq!(slugs.len(), 14);
}

#[test]
fn archived_forecasts_are_stored_under_their_own_lead() {
    let mut s = series(T0, 3);
    let payload = json!({"hourly": {
        "time": TIMES,
        "temperature_2m_previous_day1_ecmwf_ifs025": [20.0, 21.0, 22.0],
        "temperature_2m_previous_day2_ecmwf_ifs025": [18.0, 19.0, null],
    }});
    open_meteo::store(&mut s, &payload, Group::Temp, View::Archive).unwrap();
    assert_eq!(s.temp[1][0][0], 21.0);
    assert_eq!(s.temp[1][1][0], 19.0);
    assert!(s.temp[2][1][0].is_nan());
    assert!(s.temp[1][0][1].is_nan(), "GFS was not in the payload");
}

#[test]
fn live_forecast_replaces_the_future_but_never_the_archived_past() {
    let mut s = series(T0, 3);
    let past = json!({"hourly": {"time": TIMES, "temperature_2m_previous_day1_gfs_seamless": [10.0, 11.0, 12.0]}});
    open_meteo::store(&mut s, &past, Group::Temp, View::Archive).unwrap();
    let live = json!({"hourly": {"time": TIMES, "temperature_2m_gfs_seamless": [30.0, 31.0, 32.0]}});
    open_meteo::store(
        &mut s,
        &live,
        Group::Temp,
        View::Live {
            issue: parse_hour(TIMES[1]).unwrap(),
        },
    )
    .unwrap();
    assert_eq!(
        [s.temp[0][0][1], s.temp[1][0][1]],
        [10.0, 11.0],
        "archive kept up to the issue hour"
    );
    assert_eq!(
        [s.temp[2][0][1], s.temp[2][1][1], s.temp[2][2][1]],
        [32.0; 3],
        "future filled for every lead"
    );
    assert!(s.temp[0][1][1].is_nan(), "a fresh run cannot repair a missing hindcast");
}

#[test]
fn a_null_variable_does_not_discard_the_city() {
    // Regression: London vanished from ~200 published runs because `windgusts_10m` came back null.
    let mut s = series(T0, 3);
    let payload = json!({"hourly": {"time": TIMES, "cloud_cover": [10, 20, 30], "wind_gusts_10m": [null, null, null]}});
    open_meteo::store(&mut s, &payload, Group::Icon, View::Live { issue: 0 }).unwrap();
    assert_eq!(s.phys[2][0][CLOUD], 30.0);
    assert!(s.phys[2][0][GUST].is_nan());
}

#[test]
fn batch_and_single_location_payloads_are_both_accepted() {
    assert_eq!(open_meteo::locations(json!([{"a": 1}, {"a": 2}]), 2).unwrap().len(), 2);
    assert_eq!(open_meteo::locations(json!({"a": 1}), 1).unwrap().len(), 1);
    assert!(
        open_meteo::locations(json!([{"a": 1}]), 2).is_err(),
        "a short batch must not shift cities"
    );
    let err = open_meteo::locations(
        json!({"error": true, "reason": "Minutely API request limit exceeded"}),
        1,
    )
    .unwrap_err();
    assert!(err.to_string().contains("limit exceeded"));
}

const IEM: &str = "station,valid,tmpc,dwpc,p01m,skyc1,skyc2,skyc3,wxcodes\n\
SBSP,2026-12-22 23:58,20.0,18.0,0.00,FEW,,,\n\
SBSP,2026-12-23 00:41,21.0,18.0,0.00,BKN,,,-RA\n\
SBSP,2026-12-23 01:00,22.0,18.0,,SCT,BKN,,\n\
SBSP,2026-12-23 01:25,99.0,18.0,,OVC,,,VCSH\n\
SBSP,2026-12-23 02:05,,18.0,0.0001,CLR,,,\n";

#[test]
fn temperature_is_the_reading_closest_to_the_full_hour() {
    let r = obs::parse_iem(IEM);
    let truth = obs::hourly(&r["SBSP"], parse_hour(T0).unwrap(), 3);
    assert_eq!(truth[0].temp, 20.0);
    assert_eq!(truth[1].temp, 22.0);
    assert!(truth[2].temp.is_nan(), "a reading without temperature is not a reading");
}

#[test]
fn rain_belongs_to_the_hour_that_was_ending_when_it_was_reported() {
    let truth = obs::hourly(&obs::parse_iem(IEM)["SBSP"], parse_hour(T0).unwrap(), 4);
    assert_eq!(truth[1].rain, 1.0, "00:41 report falls in the 00-01 h window");
    assert_eq!(truth[2].rain, 0.0, "VCSH is rain in the vicinity, not at the station");
    assert_eq!(truth[3].rain, 1.0, "trace amounts count");
    assert_eq!(truth[0].rain, 0.0);
}

#[test]
fn weather_codes_are_classified_like_a_forecaster_reads_them() {
    for wet in ["RA", "-DZ", "+TSRA", "SHRA BR", "BR -SHSN", "FZRA"] {
        assert!(obs::is_precipitation(wet), "{wet}");
    }
    for dry in ["", "BR", "HZ", "VCSH", "VCTS", "RERA", "FG", "TS"] {
        assert!(!obs::is_precipitation(dry), "{dry}");
    }
    assert!(obs::is_thunder("+TSRA") && obs::is_thunder("TS") && !obs::is_thunder("VCTS") && !obs::is_thunder("SHRA"));
}

#[test]
fn impossible_jumps_are_discarded() {
    let csv = "station,valid,tmpc,dwpc,p01m,skyc1,skyc2,skyc3,wxcodes\nX,2026-12-23 00:00,20,1,,,,,\nX,2026-12-23 01:00,55,1,,,,,\nX,2026-12-23 02:00,21,1,,,,,\n";
    let truth = obs::hourly(&obs::parse_iem(csv)["X"], parse_hour(T0).unwrap(), 3);
    assert_eq!(truth[0].temp, 20.0);
    assert!(truth[1].temp.is_nan());
    assert_eq!(truth[2].temp, 21.0, "the good reading after the spike survives");
}

#[test]
fn aviation_weather_backup_matches_the_primary_feed() {
    let payload = json!([
        {"icaoId": "SBSP", "obsTime": 1_798_059_600i64, "temp": 27, "dewp": 19, "wxString": "-TSRA", "clouds": [{"cover": "BKN"}]},
        {"icaoId": "SBSP", "obsTime": 1_798_056_000i64, "temp": null, "dewp": null, "clouds": []},
    ]);
    let r = obs::parse_awc(&payload);
    let last = obs::latest(&r["SBSP"], 1_798_059_600 / 60 + 5).unwrap();
    assert_eq!(
        (last.temp, last.rain, last.thunder, last.sky),
        (27.0, Some(true), Some(true), Sky::Cloudy)
    );
    assert_eq!(last.minute, 1_798_059_600 / 60);
}

#[test]
fn latest_reading_ignores_the_future_and_empty_temperatures() {
    let r = &obs::parse_iem(IEM)["SBSP"];
    let at = |s: &str| obs::parse_minute(s).unwrap();
    assert_eq!(obs::latest(r, at("2026-12-23 01:10")).unwrap().temp, 22.0);
    assert_eq!(obs::latest(r, at("2026-12-23 00:50")).unwrap().temp, 21.0);
    assert!(obs::latest(r, at("2026-12-22 20:00")).is_none());
}

#[test]
fn meteostat_rows_filled_by_a_model_are_not_observations() {
    let csv = "year,month,day,hour,temp,temp_source,prcp,prcp_source\n2026,12,23,0,-3.0,metno_blindern,0.2,metno\n2026,12,23,1,-9.0,dwd_mosmix,1.0,dwd_mosmix\n";
    let truth = obs::parse_meteostat(csv, parse_hour(T0).unwrap(), 3);
    assert_eq!((truth[0].temp, truth[0].rain), (-3.0, 1.0));
    assert!(truth[1].temp.is_nan() && truth[1].rain.is_nan());
}

#[test]
fn rain_from_ghcnh_is_not_trusted_but_its_temperature_is() {
    // Since 2026 some Meteostat rows come from GHCNh, whose rain mixes hourly amounts with totals
    // of many hours. It made three days out of four in Oslo look rainy, dry ones included.
    let csv = "year,month,day,hour,temp,temp_source,prcp,prcp_source\n\
               2026,12,23,0,5.0,ghcnh,3.3,ghcnh\n\
               2026,12,23,1,5.0,ghcnh,0.0,ghcnh\n\
               2026,12,23,2,5.0,ghcnh,0.6,dwd_poi\n";
    let truth = obs::parse_meteostat(csv, parse_hour(T0).unwrap(), 3);
    assert!(truth[0].rain.is_nan());
    assert!(truth[1].rain.is_nan(), "keeping only the dry hours would be a bias too");
    assert_eq!((truth[2].rain, truth[0].temp), (1.0, 5.0));
}

#[test]
fn hours_are_utc_and_floor_correctly() {
    let h = parse_hour("1970-01-02T01:00").unwrap();
    assert_eq!(h, 25);
    assert_eq!(
        hour_of(chrono::DateTime::from_timestamp(25 * 3600 + 3599, 0).unwrap()),
        25
    );
}

#[test]
fn physical_slices_preserve_lag_and_exclude_the_boundary_on_every_channel() {
    let mut s = CitySeries::new(300, 48).with_report_delay(24);
    for i in 0..48 {
        s.obs[i].temp = i as f32;
        s.temp[i][0][0] = i as f32;
        s.phys[i][0][0] = i as f32;
        s.precip[i][0][0] = i as f32;
    }
    let z = s.before(324).since(301);
    assert_eq!(z.report_delay(), 24);
    assert_eq!(z.len(), 23);
    assert_eq!(z.index(324), None);
    assert_eq!(z.obs.last().unwrap().temp, 23.);
    assert_eq!(z.temp.last().unwrap()[0][0], 23.);
    assert_eq!(z.phys.last().unwrap()[0][0], 23.);
    assert_eq!(z.precip.last().unwrap()[0][0], 23.);
    assert!(s.before(300).is_empty());
    assert_eq!(s.before(348).len(), 48);
}

#[test]
fn model_outputs_and_reanalysis_are_never_thermometer_labels() {
    let mut csv = String::from("year,month,day,hour,temp,temp_source,prcp,prcp_source\n");
    for (h, source) in ["model", "metno_forecast", "reanalysis", "dwd_mosmix", "", "ghcnh"]
        .into_iter()
        .enumerate()
    {
        csv.push_str(&format!("1970,01,01,{h},22,{source},1.0,{source}\n"));
    }
    let got = rust_weather_ml::data::observations::parse_meteostat(&csv, 0, 6);
    assert!(got[..5].iter().all(|x| x.temp.is_nan() && x.rain.is_nan()));
    assert_eq!(got[5].temp, 22.);
    assert!(got[5].rain.is_nan());
}

#[test]
fn invalid_clock_and_truncated_forecast_columns_fail_before_writing() {
    let mut city = CitySeries::new(0, 3);
    for hourly in [
        json!({"time":["1970-01-01T00:00","1970-01-01T00:00"]}),
        json!({"time":["1970-01-01T01:00","1970-01-01T00:00"]}),
        json!({"time":["1970-01-01T00:05"]}),
        json!({"time":["1970-01-01T00:00","1970-01-01T01:00"],"temperature_2m_previous_day1_ecmwf_ifs025":[12]}),
        json!({"time":["1970-01-01T00:00","1970-01-01T01:00"],"temperature_2m_previous_day1_ecmwf_ifs025":[12,"13"]}),
    ] {
        assert!(open_meteo::store(&mut city, &json!({"hourly":hourly}), Group::Temp, View::Archive).is_err());
        assert!(city.temp[0][0][0].is_nan());
    }
}

#[test]
fn an_unknown_weather_provider_cannot_turn_into_a_thermometer() {
    let csv = "year,month,day,hour,temp,temp_source,prcp,prcp_source\n1970,1,1,0,18.4,future_model,1.9,new_provider\n";
    let o = obs::parse_meteostat(csv, 0, 1);
    assert!(o[0].temp.is_nan() && o[0].rain.is_nan());
}

#[test]
fn a_bad_later_run_does_not_invalidate_the_first_of_eighteen_readings() {
    use rust_weather_ml::data::quality::{Reading, TemperatureFilter};
    let mut qc = TemperatureFilter::default();
    for _ in 0..17 {
        assert_eq!(qc.hour(Some(20.)), Reading::Use(20.))
    }
    assert_eq!(qc.hour(Some(20.)), Reading::Repeated);
    for _ in 0..300 {
        assert_eq!(qc.hour(Some(20.)), Reading::Repeated)
    }
    assert_eq!(qc.hour(None), Reading::Missing);
    assert_eq!(qc.hour(Some(20.)), Reading::Use(20.));
    assert_eq!(qc.hour(Some(35.)), Reading::Use(35.));
    assert_eq!(qc.hour(Some(19.)), Reading::Jump);
    assert_eq!(qc.hour(Some(19.)), Reading::Use(19.));
    assert_eq!(qc.hour(Some(f32::INFINITY)), Reading::OutOfRange);
}

#[test]
fn conflicting_hours_stay_missing_regardless_of_order() {
    use rust_weather_ml::data::quality::HourlyReading;
    for input in [[19., 20., 20.], [20., 20., 19.], [20., 19., 20.]] {
        let mut t = HourlyReading::default();
        for x in input {
            t.add(x)
        }
        assert_eq!(t, HourlyReading::Conflict);
        assert_eq!(t.value(), None);
    }
}

#[test]
fn full_fahrenheit_archive_uses_the_metar_tenths_and_a_rounded_fallback() {
    let csv="station,valid,tmpf,dwpf,p01i,metar\nNYC,1970-01-01 00:00,31,30,0.0,KNYC RMK T10081014\nNYC,1970-01-01 01:00,36,33,0.12,KNYC RMK T0F001003\n";
    let v = obs::parse_iem(csv);
    assert_eq!((v["NYC"][0].temp, v["NYC"][0].dew), (-0.8, -1.4));
    assert_eq!((v["NYC"][1].temp, v["NYC"][1].dew), (2.2, 0.6));
    assert_eq!(v["NYC"][1].rain, Some(true));
}

#[test]
fn unexpected_wind_units_or_non_utc_clock_do_not_change_the_grid() {
    for (wind, offset) in [("mp/h", 0), ("km/h", 3600)] {
        let mut s = series(T0, 3);
        let payload = json!({"utc_offset_seconds":offset,
           "hourly_units":{"time":"iso8601","wind_speed_10m":wind},
           "hourly":{"time":TIMES,"wind_speed_10m":[3.,6.,9.]}});
        assert!(open_meteo::store(&mut s, &payload, Group::Icon, View::Live { issue: 0 }).is_err());
        assert!(s.phys.iter().flatten().flatten().all(|x| x.is_nan()));
    }
}

#[test]
fn unresolved_hourly_measurements_are_not_labels_even_if_the_last_is_plausible() {
    for (a, b) in [(1., 5.), (5., 1.)] {
        let csv=format!("year,month,day,hour,temp,temp_source,prcp,prcp_source\n2026,12,23,0,{a},metno,0,metno\n2026,12,23,0,{b},metno,2,metno\n");
        let row = obs::parse_meteostat(&csv, parse_hour(T0).unwrap(), 3)[0];
        assert!(row.temp.is_nan() && row.rain.is_nan());
        let csv = format!("station,valid,tmpc\nX,2026-12-23 00:00,{a}\nX,2026-12-23 00:00,{b}\n");
        let reports = &obs::parse_iem(&csv)["X"];
        let aligned = obs::hourly(reports, parse_hour(T0).unwrap(), 3)[0];
        assert!(aligned.temp.is_nan() && aligned.rain.is_nan() && aligned.thunder.is_nan());
    }
}

#[test]
fn complete_batch_is_validated_before_committing_a_single_city() {
    let create = |i: usize| {
        let p = STATIONS[i];
        json!({"latitude":p.lat,"longitude":p.lon,"utc_offset_seconds":0,
            "hourly_units":{"time":"iso8601","wind_speed_10m":"m/s"},
            "hourly":{"time":TIMES,"wind_speed_10m":[1.,2.,3.]}})
    };
    let mut grid = vec![series(T0, 3); 2];
    let view = View::Live {
        issue: parse_hour(T0).unwrap(),
    };
    for mode in 0..4 {
        let mut payloads = [create(0), create(1)];
        match mode {
            0 => payloads.swap(0, 1),
            1 => payloads[1]["hourly"]["wind_speed_10m"] = json!([1., 2.]),
            2 => payloads[1]["hourly_units"]["wind_speed_10m"] = json!("kt"),
            _ => payloads[1]["hourly"]["time"][2] = json!("2026-12-23T03:00"),
        }
        assert!(open_meteo::store_batch(&mut grid, &STATIONS[..2], &payloads, Group::Icon, view).is_err());
        assert!(grid
            .iter()
            .flat_map(|s| s.phys.iter().flatten().flatten())
            .all(|x| x.is_nan()));
    }
    open_meteo::store_batch(&mut grid, &STATIONS[..2], &[create(0), create(1)], Group::Icon, view).unwrap();
    for city in grid {
        let k = rust_weather_ml::data::WIND;
        assert!(city.phys[0][0][k].is_nan());
        assert_eq!(city.phys[1][0][k], 7.2);
    }
}

#[test]
fn no_issuance_from_a_truncated_temperature_batch_or_an_empty_hour() {
    use rust_weather_ml::clock::to_utc;
    let h = parse_hour(T0).unwrap();
    let station = STATIONS[0];
    let view = View::Live { issue: h };
    for n in [71, 72] {
        let times: Vec<_> = (1..=n)
            .map(|i| to_utc(h + i).format("%Y-%m-%dT%H:%M").to_string())
            .collect();
        let field = "temperature_2m_gfs_seamless";
        let mut body = json!({"latitude":station.lat,"longitude":station.lon,"utc_offset_seconds":0,
          "hourly_units":{"time":"iso8601",(field):"°C"},"hourly":{"time":times,(field):vec![20.0;n as usize]}});
        let mut grid = vec![series(T0, 73)];
        if n == 72 {
            open_meteo::store_batch(&mut grid, &[station], &[body.clone()], Group::Temp, view).unwrap();
            assert_eq!(grid[0].temp[72][0][1], 20.);
            body["hourly"][field][60] = json!(null);
        }
        assert!(open_meteo::store_batch(&mut grid, &[station], &[body], Group::Temp, view).is_err());
    }
}
