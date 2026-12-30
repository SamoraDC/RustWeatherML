//! Calendar only. Use no weather documents, labels, forecast arrays or model.
use chrono::NaiveDate;
use rust_weather_ml::{
    clock::date_start,
    data::{
        vintage::{age_at, band_issue},
        CitySeries, LEADS,
    },
    features::daily::local_days,
    stations::STATIONS,
};
use std::io::{self, Write};
fn main() -> io::Result<()> {
    let start = date_start(NaiveDate::from_ymd_opt(2025, 9, 28).unwrap());
    let stop = date_start(NaiveDate::from_ymd_opt(2026, 2, 1).unwrap());
    let s = CitySeries::new(start, (stop - start) as usize);
    let mut out = io::BufWriter::new(io::stdout().lock());
    writeln!(
        out,
        "city,date,first,length,lead,mode,delay,issue,ages,same_offset_eligible,after"
    )?;
    for st in &STATIONS {
        for day in local_days(&s, st.tz).iter().filter(|d| d.complete(&s, st.tz)) {
            let first = s.hour(day.hours.start);
            let length = day.hours.len();
            for lead in 0..LEADS {
                let age = lead + 1;
                for (mode, issue) in [
                    ("band", band_issue(first, lead).unwrap()),
                    ("strict", first - 24 * age as i64),
                ] {
                    for margin in [0_u8, 5] {
                        let column = |t: usize| age_at(issue, s.hour(t), margin).map_or('-', |a| ['1', '2', '3'][a]);
                        let ages: String = day.hours.clone().map(column).collect();
                        let fixed = day
                            .hours
                            .clone()
                            .filter(|&t| s.hour(t) - 24 * age as i64 + i64::from(margin) <= issue)
                            .count();
                        let after: String = (day.hours.end..day.hours.end + 6).map(column).collect();
                        writeln!(
                            out,
                            "{},{},{first},{length},{age},{mode},{margin},{issue},{ages},{fixed},{after}",
                            st.slug, day.date
                        )?;
                    }
                }
            }
        }
    }
    out.flush()
}
