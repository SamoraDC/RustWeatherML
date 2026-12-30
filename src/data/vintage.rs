//! A single nominal information time for a multi-hour product.
//!
//! All APIs here operate on the provider's fixed-age archive. They cannot
//! establish publication time. Use asof::Archive or a captured response set
//! to establish actual receipt, never infer receipt from this calculation.

use super::LEADS;
use crate::clock::Hour;
#[cfg(feature = "train")]
use crate::{data::CitySeries, stations::Station};

/// Zero-based column whose nominal origin is the latest no later than
/// issue minus the specified delay. Only for strictly future hours.
/// A late or absent value remains missing. Never wrap or clamp to day 3.
pub fn age_at(issue: Hour, valid: Hour, margin: u8) -> Option<usize> {
    let ahead = valid.checked_sub(issue)?;
    if ahead <= 0 {
        return None;
    }
    let age = usize::try_from(ahead.checked_add(i64::from(margin))? - 1).ok()? / 24;
    (age < LEADS).then_some(age)
}

/// The horizon bands 1..24, 25..48, 49..72 are distinct from "24/48/72
/// hours before the first timestamp". For the latter, pass that issue
/// explicitly to age_at or snapshot.
pub fn band_issue(first: Hour, lead: usize) -> Option<Hour> {
    if lead >= LEADS {
        return None;
    }
    first.checked_sub(1 + 24 * lead as Hour)
}

/// A common nominal anchor for a whole window, its subwindows and its
/// context. Earlier history retains its original age. A real live
/// snapshot is already bounded by capture and is not aged a second time.
#[derive(Clone, Copy)]
pub(crate) struct Window {
    first: usize,
    lead: usize,
    captured: bool,
}
impl Window {
    pub(crate) fn new(first: usize, lead: usize, captured: bool) -> Self {
        Self { first, lead, captured }
    }
    pub(crate) fn column(self, i: usize) -> Option<usize> {
        let extra = if self.captured {
            0
        } else {
            i.saturating_sub(self.first) / 24
        };
        let j = self.lead.checked_add(extra)?;
        (j < LEADS).then_some(j)
    }
}

/// Research-only projection of one historical station. Remove unavailable
/// verification before any transformations. Future slots are filled as in a
/// live capture (same guidance across heads), using a single eligible age
/// for the entire slot, including the physical covariates and precipitation.
/// Unsupported tails stay empty. Never blend this back into historical inputs.
#[cfg(feature = "train")]
pub fn snapshot(s: &CitySeries, station: &Station, issue: Hour, margin: u8) -> Result<CitySeries, &'static str> {
    if [s.temp.len(), s.phys.len(), s.precip.len()]
        .iter()
        .any(|&n| n != s.len())
    {
        return Err("misaligned archive");
    }
    if s.is_empty()
        || i64::try_from(s.len() - 1)
            .ok()
            .and_then(|k| s.start.checked_add(k))
            .is_none()
    {
        return Err("invalid archive extent");
    }
    let here = issue
        .checked_sub(s.start)
        .and_then(|i| usize::try_from(i).ok())
        .filter(|i| *i < s.len())
        .ok_or("issue outside archive")?;
    let lag = station.report_lag().max(s.report_delay());
    let mut out = CitySeries::new(s.start, s.len()).with_report_delay(lag as u8);
    if let Some(last) = here.checked_sub(lag) {
        out.obs[..=last].copy_from_slice(&s.obs[..=last]);
    }
    for i in 0..=here {
        for j in 0..LEADS {
            if here - i >= usize::from(margin).saturating_sub(24 * (j + 1)) {
                out.temp[i][j] = s.temp[i][j];
                out.precip[i][j] = s.precip[i][j];
                out.phys[i][j] = s.phys[i][j];
            }
        }
    }
    for i in here + 1..s.len() {
        let Some(age) = age_at(issue, s.hour(i), margin) else {
            break;
        };
        out.temp[i] = [s.temp[i][age]; LEADS];
        out.precip[i] = [s.precip[i][age]; LEADS];
        out.phys[i] = [s.phys[i][age]; LEADS];
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn band_and_latest_eligible_column_agree() {
        for lead in 0..LEADS {
            for first in [0, 1, 720, 9999] {
                let b = Window::new(first, lead, false);
                let issue = band_issue(first as Hour, lead).unwrap();
                for i in first..first + 120 {
                    assert_eq!(b.column(i), age_at(issue, i as Hour, 0));
                }
                assert_eq!(b.column(first.saturating_sub(1)), Some(lead));
            }
        }
        for delay in [0_u8, 1, 5, 24, 200] {
            for h in 1..=83 {
                let expected = (0..LEADS).find(|&a| h + i64::from(delay) <= 24 * (a as i64 + 1));
                assert_eq!(age_at(-5, h - 5, delay), expected);
            }
        }
        assert_eq!(age_at(0, 0, 0), None);
        assert_eq!(age_at(i64::MIN, i64::MAX, 1), None);
        assert_eq!(age_at(0, i64::MAX, 1), None);
        assert_eq!(band_issue(i64::MIN, 0), None);
        assert_eq!(band_issue(0, usize::MAX), None);
    }
}
