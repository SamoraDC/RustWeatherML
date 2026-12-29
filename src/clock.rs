//! Whole hours since the Unix epoch, in UTC, are the only clock used internally.
//!
//! Local time exists only at the edges: when hours are grouped into calendar
//! days and when something is shown to a person. Version 2 mixed local strings
//! with row offsets, which is how "now" ended up being 23:00 of the previous day.

use chrono::{DateTime, NaiveDate, NaiveDateTime, Utc};
use chrono_tz::Tz;

/// Hours since 1970-01-01T00:00Z.
pub type Hour = i64;

/// The full hour that contains `t`.
pub fn hour_of(t: DateTime<Utc>) -> Hour {
    t.timestamp().div_euclid(3600)
}

pub fn to_utc(hour: Hour) -> DateTime<Utc> {
    DateTime::from_timestamp(hour * 3600, 0).expect("hour within chrono's range")
}

pub fn to_local(hour: Hour, tz: Tz) -> DateTime<Tz> {
    to_utc(hour).with_timezone(&tz)
}

pub fn local_date(hour: Hour, tz: Tz) -> NaiveDate {
    to_local(hour, tz).date_naive()
}

/// Parses the `YYYY-MM-DDTHH:MM` stamps returned by Open-Meteo with `timezone=GMT`.
pub fn parse_hour(stamp: &str) -> Option<Hour> {
    let t = NaiveDateTime::parse_from_str(stamp, "%Y-%m-%dT%H:%M").ok()?;
    Some(hour_of(t.and_utc()))
}

pub fn date_start(date: NaiveDate) -> Hour {
    hour_of(date.and_hms_opt(0, 0, 0).expect("midnight exists in UTC").and_utc())
}
