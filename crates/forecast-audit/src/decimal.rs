//! Exact decimal input. A tiny crossing must not be hidden by conversion to f64.
use crate::{Result, UNIT};
use std::cmp::Ordering;

#[derive(PartialEq, Eq)]
struct Decimal<'a> {
    negative: bool,
    whole: i64,
    frac: &'a str,
}

impl Ord for Decimal<'_> {
    fn cmp(&self, other: &Self) -> Ordering {
        if self.negative != other.negative {
            return other.negative.cmp(&self.negative);
        }
        let mag = (self.whole, self.frac).cmp(&(other.whole, other.frac));
        if self.negative {
            mag.reverse()
        } else {
            mag
        }
    }
}

impl PartialOrd for Decimal<'_> {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

fn digits(s: &str) -> bool {
    !s.is_empty() && s.bytes().all(|c| c.is_ascii_digit())
}

impl<'a> Decimal<'a> {
    fn parse(s: &'a str) -> Result<Self> {
        let negative = s.starts_with('-');
        let text = s.strip_prefix('-').unwrap_or(s);
        let (int, frac) = if let Some((a, b)) = text.split_once('.') {
            if !digits(b) {
                return Err("expected decimals after point".into());
            }
            (a, b.trim_end_matches('0'))
        } else {
            (text, "")
        };
        if !digits(int) {
            return Err("expected plain decimal".into());
        }
        let whole = int.parse::<i64>().map_err(|_| "decimal out of range")?;
        if whole > 1_000_000 || (whole == 1_000_000 && !frac.is_empty()) {
            return Err("decimal outside ±1000000".into());
        }
        Ok(Self {
            negative: negative && (whole != 0 || !frac.is_empty()),
            whole,
            frac,
        })
    }

    fn rounded(&self) -> i64 {
        let mut it = self.frac.bytes().map(|x| i64::from(x - b'0'));
        let mut v = self.whole;
        for _ in 0..6 {
            v = 10 * v + it.next().unwrap_or(0);
        }
        v += i64::from(it.next().unwrap_or(0) >= 5);
        if self.negative {
            -v
        } else {
            v
        }
    }

    fn exact(&self) -> Result<i64> {
        if self.frac.len() > 6 {
            return Err("reading or tolerance finer than one millionth".into());
        }
        let value = self.rounded();
        debug_assert!(value.abs() <= 1_000_000 * UNIT);
        Ok(value)
    }
}

pub(super) fn actual(text: &str) -> Result<i64> {
    Decimal::parse(text)?.exact()
}

pub(super) fn five(fields: &[&str]) -> Result<[i64; 5]> {
    if fields.len() != 5 {
        return Err("expected five quantiles".into());
    }
    let mut ticks = [0; 5];
    let mut previous = None;
    for (v, out) in fields.iter().zip(&mut ticks) {
        let d = Decimal::parse(v)?;
        if previous.as_ref().is_some_and(|p| p > &d) {
            return Err("crossing quantiles".into());
        }
        *out = d.rounded();
        previous = Some(d);
    }
    Ok(ticks)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn decimal_rounding_and_order() {
        let f = five(&["-1.2000005", "-1.20000049", "-0.0", "0.000000499999", "0001.2000005"]).unwrap();
        assert_eq!(f, [-1_200_001, -1_200_000, 0, 0, 1_200_001]);
        for (a, b) in [
            ("-1.01", "-1.01001"),
            ("0.00000000001", "0.000000000009"),
            ("0", "-0.1"),
            ("-4.50", "-5"),
            ("0.9", "0.89"),
        ] {
            assert!(five(&[a, a, b, b, b]).is_err());
        }
        assert!(five(&["-0.0", "0", "0.1", "0.100", "00.10001"]).is_ok());
        for s in [
            "1e2",
            "+0",
            "-.02",
            "0.",
            " 1",
            "NaN",
            "-inf",
            "--1",
            "-1000000.0000001",
            "4.0000005",
        ] {
            assert!(actual(s).is_err(), "{s}");
        }
        assert_eq!(actual("-1000000.0000").unwrap(), -1_000_000_000_000);
    }
}
