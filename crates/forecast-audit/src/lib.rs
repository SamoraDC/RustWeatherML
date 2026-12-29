//! Candidate-independent, paired verification of five quantiles.
//!
//! All sums, extrema and comparisons use integer arithmetic. The unit of
//! MAE is one millionth. The unit of interval score is one hundredth of
//! that. Extrema use a common latent reading for all leads of one target.
//! There is no access to training, weights, forecast routines or a network.
#![forbid(unsafe_code)]

mod decimal;
mod reading;
pub mod sequential;
use std::collections::BTreeMap;

pub use reading::verify;
pub type Result<T> = std::result::Result<T, String>;
pub const UNIT: i64 = 1_000_000;
pub const WIS_UNIT: i64 = UNIT * 100;
const LEVELS: [i64; 5] = [1, 4, 20, 36, 39];

#[derive(Debug, Clone, Copy)]
pub struct Policy {
    as_of: i64,
    radius: i64,
    tolerance: i64,
}

impl Policy {
    /// The caller must choose both distances before inspecting the results.
    pub fn new(as_of: i64, radius: &str, tolerance: &str) -> Result<Self> {
        let radius = decimal::actual(radius)?;
        let tolerance = decimal::actual(tolerance)?;
        if radius < 0 || tolerance < 0 {
            return Err("negative distance".into());
        }
        Ok(Self {
            as_of,
            radius,
            tolerance,
        })
    }

    pub fn as_of(self) -> i64 {
        self.as_of
    }
    pub fn radius_ticks(self) -> i64 {
        self.radius
    }
    pub fn tolerance_ticks(self) -> i64 {
        self.tolerance
    }
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct Totals {
    pub sum_error: i128,
    pub sum_absolute: i128,
    pub sum_wis: i128,
    pub hits: u64,
    pub inside80: u64,
    pub inside95: u64,
    pub sum_width80: i128,
    pub sum_width95: i128,
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct Cell {
    pub scheduled: u64,
    pub observed: u64,
    pub reference: Totals,
    pub challenger: Totals,
}

/// Reference loss minus challenger loss. Positive means less loss for
/// the challenger. Each endpoint is attainable for this one score.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct Range {
    pub min: i128,
    pub reported: i128,
    pub max: i128,
}

#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct Audit {
    pub all: Cell,
    pub by_series_lead: BTreeMap<(u32, i64), Cell>,
    pub readings: u64,
    pub absent_readings: u64,
    pub absolute_advantage: Range,
    pub wis_advantage: Range,
}

#[derive(Debug, Clone, Copy)]
struct Row {
    lead: i64,
    reference: [i64; 5],
    challenger: [i64; 5],
}

fn quantile_loss(k: i64, q: i64, y: i64) -> i128 {
    // 20 times the doubled pinball loss at level k/40.
    i128::from(if y >= q { k * (y - q) } else { (40 - k) * (q - y) })
}

fn wis(q: &[i64; 5], y: i64) -> i128 {
    LEVELS.iter().zip(q).map(|(&k, &v)| quantile_loss(k, v, y)).sum()
}

impl Totals {
    fn push(&mut self, q: &[i64; 5], y: i64, tolerance: i64) {
        let error = q[2] - y;
        self.sum_error += i128::from(error);
        self.sum_absolute += i128::from(error.abs());
        self.sum_wis += wis(q, y);
        self.hits += u64::from(error.abs() <= tolerance);
        self.inside80 += u64::from(q[1] <= y && y <= q[3]);
        self.inside95 += u64::from(q[0] <= y && y <= q[4]);
        self.sum_width80 += i128::from(q[3] - q[1]);
        self.sum_width95 += i128::from(q[4] - q[0]);
    }
}

impl Cell {
    fn add(&mut self, row: &Row, y: Option<i64>, tolerance: i64) {
        self.scheduled += 1;
        if let Some(y) = y {
            self.observed += 1;
            self.reference.push(&row.reference, y, tolerance);
            self.challenger.push(&row.challenger, y, tolerance);
        }
    }
}

impl Range {
    fn add(&mut self, r: Self) {
        self.min += r.min;
        self.reported += r.reported;
        self.max += r.max;
    }
}

/// The slope of the paired loss is zero before all knots. At a
/// reference knot it increases by 40 (WIS) or 2 (MAE), with opposite
/// jumps at challenger knots. Events outside the allowed interval are
/// projected onto its nearest endpoint. Ties have zero traversal length.
fn bounds(rows: &[Row], y: i64, radius: i64, absolute: bool) -> Range {
    let loss = |q: &[i64; 5], z: i64| {
        if absolute {
            i128::from((q[2] - z).abs())
        } else {
            wis(q, z)
        }
    };
    let at = |z| {
        rows.iter()
            .map(|r| loss(&r.reference, z) - loss(&r.challenger, z))
            .sum::<i128>()
    };
    let reported = at(y);
    let (left, right) = (y - radius, y + radius);
    let mut value = at(left);
    let mut low = value;
    let mut high = value;
    let mut jumps = Vec::with_capacity(rows.len() * if absolute { 2 } else { 10 });
    let jump = if absolute { 2i128 } else { 40i128 };
    for r in rows {
        for j in if absolute { 2..3 } else { 0..5 } {
            jumps.push((r.reference[j].clamp(left, right), jump));
            jumps.push((r.challenger[j].clamp(left, right), -jump));
        }
    }
    jumps.sort_unstable();
    let mut slope = 0i128;
    let mut prev = left;
    for (x, d) in jumps.into_iter().chain([(right, 0)]) {
        value += slope * i128::from(x - prev);
        low = low.min(value);
        high = high.max(value);
        slope += d;
        prev = x;
    }
    debug_assert_eq!(slope, 0);
    debug_assert_eq!(value, at(right));
    debug_assert!(low <= reported && reported <= high);
    Range {
        min: low,
        reported,
        max: high,
    }
}

impl Audit {
    fn add_group(&mut self, series: u32, rows: &[Row], reading: Option<i64>, p: Policy) -> Result<()> {
        self.readings += 1;
        for row in rows {
            self.all.add(row, reading, p.tolerance);
            self.by_series_lead
                .entry((series, row.lead))
                .or_default()
                .add(row, reading, p.tolerance);
            if self.by_series_lead.len() > 1_048_576 {
                return Err("too many distinct strata".into());
            }
        }
        if let Some(y) = reading {
            self.absolute_advantage.add(bounds(rows, y, p.radius, true));
            self.wis_advantage.add(bounds(rows, y, p.radius, false));
        } else {
            self.absent_readings += 1;
        }
        Ok(())
    }
}
