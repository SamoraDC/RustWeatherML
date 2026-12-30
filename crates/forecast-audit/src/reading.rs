//! One pass through four independently supplied tables. Before moving to
//! issue h, all forecasts for a validity at or before h are already known.
use crate::{decimal, Audit, Policy, Result, Row};
use std::{
    collections::BTreeMap,
    fmt::Display,
    io::{BufRead, Read},
    str::FromStr,
};

const PLAN: &str = "series\tissued\tvalid";
pub(super) const TARGET: &str = "series\tvalid\tobserved\tobserved_received";
const SHORT: &str = "series\tissued\tvalid\treceived\tq025\tq10\tmedian\tq90\tq975";
const FULL: &str =
    "series\tissued\tvalid\treceived\tcenter\tsd\tmean\tq025\tq10\tmedian\tq90\tq975\tenergy\tmin_gain\tmax_gain";
const MAX_LINE: u64 = 65_536;

type Key = (u32, i64, i64);
pub(super) struct Table<B> {
    r: B,
    buf: String,
    name: &'static str,
    n: u64,
}

impl<B: BufRead> Table<B> {
    pub(super) fn open(name: &'static str, r: B, headers: &[&str]) -> Result<Self> {
        let mut t = Self {
            r,
            buf: String::new(),
            name,
            n: 0,
        };
        if !t.advance()? || !headers.contains(&t.buf.as_str()) {
            return Err(format!("{name}: unexpected or missing header"));
        }
        Ok(t)
    }
    pub(super) fn err(&self, msg: impl Display) -> String {
        format!("{} line {}: {msg}", self.name, self.n)
    }
    fn advance(&mut self) -> Result<bool> {
        self.buf.clear();
        self.n = self.n.checked_add(1).ok_or("counter overflow")?;
        let size = Read::by_ref(&mut self.r)
            .take(MAX_LINE + 1)
            .read_line(&mut self.buf)
            .map_err(|e| self.err(e))?;
        if size == 0 {
            return Ok(false);
        }
        if size as u64 > MAX_LINE {
            return Err(self.err("oversized line"));
        }
        if self.buf.ends_with('\n') {
            self.buf.pop();
            if self.buf.ends_with('\r') {
                self.buf.pop();
            }
        }
        if self.buf.is_empty() {
            return Err(self.err("empty line"));
        }
        Ok(true)
    }
    pub(super) fn required(&mut self) -> Result<()> {
        if !self.advance()? {
            return Err(self.err("missing scheduled row"));
        }
        Ok(())
    }
    pub(super) fn end(&mut self) -> Result<()> {
        if self.advance()? {
            return Err(self.err("unscheduled row"));
        }
        Ok(())
    }
    pub(super) fn fields(&self, n: usize) -> Result<Vec<&str>> {
        let f: Vec<_> = self.buf.split('\t').collect();
        if f.len() != n {
            return Err(self.err("wrong field count"));
        }
        Ok(f)
    }
    pub(super) fn reading(&mut self, expected: (u32, i64), as_of: i64) -> Result<Option<i64>> {
        self.required()?;
        let f = self.fields(4)?;
        let key = (number(f[0])?, number(f[1])?);
        if key != expected {
            return Err(self.err(format!("expected reading for {expected:?}")));
        }
        if f[2] == "NA" && f[3] == "NA" {
            return Ok(None);
        }
        let arrived: i64 = number(f[3]).map_err(|e| self.err(e))?;
        if arrived < key.1 || arrived > as_of {
            return Err(self.err("invalid observation clock"));
        }
        Ok(Some(decimal::actual(f[2]).map_err(|e| self.err(e))?))
    }
}

pub(super) fn number<T: FromStr>(s: &str) -> Result<T> {
    s.parse().map_err(|_| "malformed integer/number".into())
}

fn key(fields: &[&str]) -> Result<Key> {
    Ok((number(fields[0])?, number(fields[1])?, number(fields[2])?))
}

struct FileOfPredictions<B> {
    table: Table<B>,
    full: bool,
}
impl<B: BufRead> FileOfPredictions<B> {
    fn new(name: &'static str, r: B) -> Result<Self> {
        let table = Table::open(name, r, &[SHORT, FULL])?;
        let full = table.buf == FULL;
        Ok(Self { table, full })
    }
    fn read(&mut self, expected: Key) -> Result<[i64; 5]> {
        let t = &mut self.table;
        t.required()?;
        let f = t.fields(if self.full { 15 } else { 9 })?;
        if key(&f).map_err(|e| t.err(e))? != expected {
            return Err(t.err(format!("forecast not aligned with {expected:?}")));
        }
        let received: i64 = number(f[3]).map_err(|e| t.err(e))?;
        if received > expected.1 {
            return Err(t.err("inputs arrived after issue"));
        }
        let index = if self.full {
            let mut a = [0.; 6];
            for (v, i) in a.iter_mut().zip([4, 5, 6, 12, 13, 14]) {
                *v = number::<f64>(f[i]).map_err(|e| t.err(e))?;
                if !v.is_finite() {
                    return Err(t.err("invalid metadata"));
                }
            }
            if a[1] <= 0. || a[3] < 0. || a[4] > a[5] {
                return Err(t.err("invalid forecast metadata"));
            }
            7
        } else {
            4
        };
        decimal::five(&f[index..index + 5]).map_err(|e| t.err(e))
    }
}

/// Validate the complete externally chosen schedule. The caller is
/// responsible for binding forecast exports to an issuance and for
/// choosing the same eligibility and measurement policy for both arms.
/// Returns no partial result on any inconsistency.
pub fn verify(
    policy: Policy,
    plan: impl BufRead,
    reference: impl BufRead,
    challenger: impl BufRead,
    readings: impl BufRead,
) -> Result<Audit> {
    let mut p = Table::open("plan", plan, &[PLAN])?;
    let mut a = FileOfPredictions::new("reference", reference)?;
    let mut b = FileOfPredictions::new("challenger", challenger)?;
    let mut y = Table::open("readings", readings, &[TARGET])?;
    let mut out = Audit::default();
    let mut last = None;
    let mut open: BTreeMap<(u32, i64), Vec<Row>> = BTreeMap::new();
    let mut pending = 0usize;
    while p.advance()? {
        let k = key(&p.fields(3)?).map_err(|e| p.err(e))?;
        if last.is_some_and(|prev| prev >= k) {
            return Err(p.err("duplicate or unordered schedule"));
        }
        last = Some(k);
        let (series, issued, valid) = k;
        if valid <= issued || valid > policy.as_of {
            return Err(p.err("invalid or future validity"));
        }
        let lead = valid.checked_sub(issued).ok_or_else(|| p.err("lead overflow"))?;
        while open
            .first_key_value()
            .is_some_and(|(pair, _)| *pair <= (series, issued))
        {
            let (pair, rows) = open.pop_first().expect("nonempty schedule");
            pending -= rows.len();
            out.add_group(pair.0, &rows, y.reading(pair, policy.as_of)?, policy)?;
        }
        if pending >= 1_048_576 {
            return Err(p.err("too many rows awaiting verification"));
        }
        let group = open.entry((series, valid)).or_default();
        if group.len() >= 65_536 {
            return Err(p.err("too many leads on one reading"));
        }
        group.push(Row {
            lead,
            reference: a.read(k)?,
            challenger: b.read(k)?,
        });
        pending += 1;
    }
    a.table.end()?;
    b.table.end()?;
    for (pair, rows) in open {
        out.add_group(pair.0, &rows, y.reading(pair, policy.as_of)?, policy)?;
    }
    y.end()?;
    if out.all.observed == 0 {
        return Err("no observed scheduled targets".into());
    }
    Ok(out)
}
