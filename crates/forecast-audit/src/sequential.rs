//! Prospective paired monitoring with a 24-hour reporting allowance.
//!
//! Each UTC day is ONE dependent observation. Close a day at the end
//! of the following UTC day, five midnights after its first forecast.
//! One-sided coverage concerns accumulated conditional expected robust
//! gain, in normalized daily units. It does not predict future advantage.
//! Times and pre-commitment are caller assertions. See the data contract.
use crate::{
    bounds, decimal,
    reading::{number, Table, TARGET},
    Result, Row, UNIT,
};
use std::io::BufRead;

pub const SCALE: i128 = 10_000_000_000;
const PRICE: i128 = 1_931_471_808;
const DAY: i64 = 86_400;
const PLAN: &str = "plan\treference\tchallenger\tregistered\tfirst_valid\tdays\tradius\tfloor\tk\tseries";
const FORECAST: &str = "model\tseries\tissued\tvalid\treceived\tsealed\tmedian";

/// Each row is the end of a complete pre-scheduled UTC day. Temperature sums
/// use millionths. Only the last two fields use the dimensionless SCALE.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ClosedDay {
    pub valid_start: i64,
    pub close: i64,
    pub scheduled: u64,
    pub absent_readings: u64,
    pub sum_absolute_reference: i128,
    pub sum_absolute_challenger: i128,
    pub sum_disagreement: i128,
    pub worst_gain: i128,
    pub denominator: i128,
    pub days_above: u16,
    pub contribution: i128,
    pub running_lower: i128,
}

/// Counts are cumulative only for days_above and running_lower.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Report {
    pub plan: String,
    pub reference: String,
    pub challenger: String,
    pub alpha_denominator: u64,
    pub as_of: i64,
    pub radius: i64,
    pub floor: i64,
    pub planned_days: u16,
    pub schedule: Vec<ClosedDay>,
}

#[derive(Debug)]
struct Contract {
    binding: String,
    plan: String,
    reference: String,
    challenger: String,
    registered: i64,
    start: i64,
    days: u16,
    count: u16,
    radius: i64,
    floor: i64,
    k: u32,
    series: Vec<u32>,
}

fn identifier(s: &str) -> Result<String> {
    if s.is_empty() || s.len() > 128 || !s.bytes().all(|x| x.is_ascii_alphanumeric() || b"_-.".contains(&x)) {
        return Err("invalid plan or model identifier".into());
    }
    Ok(s.to_owned())
}

impl Contract {
    fn load(plan: impl BufRead, as_of: i64) -> Result<Self> {
        let mut t = Table::open("campaign", plan, &[PLAN])?;
        t.required()?;
        let f = t.fields(10)?;
        let binding = f.join("\t");
        let (plan, reference, challenger) = (identifier(f[0])?, identifier(f[1])?, identifier(f[2])?);
        if reference == challenger {
            return Err("the two systems require distinct identifiers".into());
        }
        let registered = number(f[3])?;
        let start: i64 = number(f[4])?;
        let days: u16 = number(f[5])?;
        let radius = decimal::actual(f[6])?;
        let floor = decimal::actual(f[7])?;
        let k: u32 = number(f[8])?;
        let series = f[9].split(',').map(number::<u32>).collect::<Result<Vec<_>>>()?;
        t.end()?;
        if days == 0
            || start.rem_euclid(DAY) != 0
            || registered >= start.checked_sub(3 * DAY).ok_or("first issue overflow")?
            || start.checked_add((i64::from(days) + 1) * DAY).is_none()
        {
            return Err("invalid registration or UTC calendar".into());
        }
        if radius < 0 || floor <= 0 || k > 32 || series.is_empty() || !series.windows(2).all(|w| w[0] < w[1]) {
            return Err("invalid scale, radius, error allocation or series list".into());
        }
        let elapsed = i128::from(as_of) - i128::from(start);
        let count = (elapsed.div_euclid(i128::from(DAY)) - 1).clamp(0, i128::from(days)) as u16;
        if count == 0 {
            return Err("no complete day through this cutoff".into());
        }
        Ok(Self {
            binding,
            plan,
            reference,
            challenger,
            registered,
            start,
            days,
            count,
            radius,
            floor,
            k,
            series,
        })
    }

    fn bind<B: BufRead>(&self, input: B, name: &'static str, header: &str) -> Result<Table<B>> {
        // Repeating the complete policy catches accidental re-interpretation,
        // including a changed k, radius or calendar. This does not authenticate it.
        let mut t = Table::open(name, input, &[&self.binding])?;
        t.required()?;
        if t.fields(header.split('\t').count())?.into_iter().ne(header.split('\t')) {
            return Err(t.err("unexpected column header"));
        }
        Ok(t)
    }
}

fn point(
    t: &mut Table<impl BufRead>,
    model: &str,
    registered: i64,
    series: u32,
    issued: i64,
    valid: i64,
) -> Result<i64> {
    t.required()?;
    let f = t.fields(7)?;
    if f[0] != model || (number(f[1])?, number(f[2])?, number(f[3])?) != (series, issued, valid) {
        return Err(t.err(format!("expected {model}, {series}, {issued}, {valid}")));
    }
    let received: i64 = number(f[4])?;
    let sealed: i64 = number(f[5])?;
    if received > sealed || sealed < registered || sealed >= issued {
        return Err(t.err("invalid input or forecast receipt clock"));
    }
    decimal::actual(f[6]).map_err(|e| t.err(e))
}

// Downward rounding on the gain and upward rounding on its cost. On
// [-1,1] the penalized gain is increasing, including at negative x.
// All arithmetic is integer. The line-length cap bounds station count
// by 65536 and each forecast/reading magnitude by 10^12. Even the
// squared-term numerator is bounded by 4*10^29, well below i128::MAX.
fn daily(n: i128, d: i128) -> Result<i128> {
    if d <= 0 || n < -d || n > d {
        return Err("gain violates the disagreement bound".into());
    }
    let u = (n * SCALE).div_euclid(d);
    Ok(u + (-2 * PRICE * u * u).div_euclid(SCALE * SCALE))
}

fn start_value(k: u32) -> i128 {
    -(46_060 + 6_932 * i128::from(k)) * (SCALE / 1000)
}

/// Verify a complete prefix of a registered campaign. No result is
/// returned on invalid clocks, missing rows or unconsumed future rows.
/// The score for a missing observation uses all real temperatures.
pub fn monitor(
    as_of: i64,
    plan: impl BufRead,
    reference: impl BufRead,
    challenger: impl BufRead,
    readings: impl BufRead,
) -> Result<Report> {
    let p = Contract::load(plan, as_of)?;
    let mut a = p.bind(reference, "reference", FORECAST)?;
    let mut b = p.bind(challenger, "challenger", FORECAST)?;
    let mut y = p.bind(readings, "observations", TARGET)?;
    let mut schedule = Vec::with_capacity(p.count as usize);
    let mut level = start_value(p.k);
    let mut days_above = 0;
    for day in 0..p.count {
        let valid_start = p.start + i64::from(day) * DAY;
        let close = valid_start + 2 * DAY;
        let scheduled = 72 * p.series.len() as u64;
        let (mut absent, mut err_a, mut err_b, mut dis, mut n) = (0u64, 0i128, 0i128, 0i128, 0i128);
        for hour in 0..24 {
            let valid = valid_start + hour * 3600;
            for &series in &p.series {
                let mut rows = [Row {
                    lead: 0,
                    reference: [0; 5],
                    challenger: [0; 5],
                }; 3];
                for (slot, r) in rows.iter_mut().enumerate() {
                    let lead = (slot as i64 + 1) * DAY;
                    let issued = valid - lead;
                    let old = point(&mut a, &p.reference, p.registered, series, issued, valid)?;
                    let new = point(&mut b, &p.challenger, p.registered, series, issued, valid)?;
                    dis += i128::from((old - new).abs());
                    *r = Row {
                        lead,
                        reference: [old; 5],
                        challenger: [new; 5],
                    };
                }
                let reading = y.reading((series, valid), valid + DAY)?;
                let (value, radius) = if let Some(value) = reading {
                    for r in &rows {
                        err_a += i128::from((r.reference[2] - value).abs());
                        err_b += i128::from((r.challenger[2] - value).abs());
                    }
                    (value, p.radius)
                } else {
                    absent += 1;
                    // All knots lie in this interval by the decimal contract.
                    // Outside the outermost knots the paired difference is constant.
                    (0, 1_000_000 * UNIT)
                };
                n += bounds(&rows, value, radius, true).min;
            }
        }
        let floor = i128::from(p.floor) * i128::from(scheduled);
        days_above += u16::from(dis > floor);
        let denominator = dis.max(floor);
        let contribution = daily(n, denominator)?;
        level += contribution;
        schedule.push(ClosedDay {
            valid_start,
            close,
            scheduled,
            absent_readings: absent,
            sum_absolute_reference: err_a,
            sum_absolute_challenger: err_b,
            sum_disagreement: dis,
            worst_gain: n,
            denominator,
            days_above,
            contribution,
            running_lower: level,
        });
    }
    a.end()?;
    b.end()?;
    y.end()?;
    Ok(Report {
        plan: p.plan,
        reference: p.reference,
        challenger: p.challenger,
        alpha_denominator: 20u64 << p.k,
        as_of,
        radius: p.radius,
        floor: p.floor,
        planned_days: p.days,
        schedule,
    })
}
