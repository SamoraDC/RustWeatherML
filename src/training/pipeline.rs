//! Fits the whole bundle using only data from before a cut-off.

use super::{
    extremes::fit_extreme,
    forward::{calendar, rehearse_forward, Forward},
    hourly::{fit_hourly, prospective, Key, Table},
    nowcast::{self, Record},
    parallel,
    rain::fit_chances,
    Forecasts,
};
use crate::{
    clock::{to_utc, Hour},
    data::{CitySeries, LEADS},
    evaluation::score,
    features::{
        daily::{self, Extreme},
        hourly::{self, Hourly},
        rain,
    },
    models::{
        bundle::{Bundle, HourlyModel},
        master::Master,
        workshop::{Apprentice, School, Workshop},
    },
    stations::STATIONS,
};

use anyhow::{ensure, Result};
/// The networks of the rehearsal have not seen these last hours before the cut-off.
// The first open trial ends its fitting on Sep 21. Start Feb 1, after the pool scaler's reference year.
pub const HONEST: Hour = 232 * 24;

/// Networks trained up to `HONEST` hours before the cut-off, and others that went on until the cut-off.
pub struct Networks {
    pub early: Vec<Master>,
    pub last: Vec<Master>,
}

pub struct Fitted {
    pub bundle: Bundle,
    /// Forecasts for the chronological rehearsal, with NaN on all earlier rows.
    pub trees: Forecasts,
}

/// Fits every model with data from before `until`.
pub fn fit_all(cities: &[CitySeries], networks: Networks, until: Hour, threads: usize) -> Result<Fitted> {
    // Rebuild from this exact grid. Accepting an externally built Table
    // cannot establish that its labels or rolling features match the prefix.
    let split = until
        .checked_sub(HONEST)
        .ok_or_else(|| anyhow::anyhow!("invalid training boundary"))?;
    let honest = split..until;
    ensure!(
        threads > 0
            && until.rem_euclid(24) == 0
            && cities.len() == STATIONS.len()
            && cities.iter().zip(&STATIONS).all(|(c, s)| {
                c.start == cities[0].start
                    && c.start.rem_euclid(24) == 0
                    && c.start.checked_add(c.len() as Hour) == Some(until)
                    && c.len() == c.temp.len()
                    && c.len() == c.precip.len()
                    && c.len() == c.phys.len()
                    && c.report_delay() >= s.report_lag()
            }),
        "fitting requires aligned, physically truncated prefixes and station delays"
    );
    let names = crate::features::raw::names();
    ensure!(
        !networks.early.is_empty()
            && networks.last.len() == networks.early.len()
            && networks
                .early
                .iter()
                .chain(&networks.last)
                .all(|m| m.valid(&names) && m.scales == networks.early[0].scales),
        "missing or incompatible network weights"
    );
    let table = Table::build(cities);
    let labels = table.labelled(|_| true);
    ensure!(
        !labels.is_empty() && labels.iter().all(|&r| table.y[r as usize].is_finite()),
        "missing or invalid temperatures"
    );
    let (trees, active) = crossfit(cities, &table, honest.clone())?;
    let hourly = fit_hourly(&table, &labels, &active);
    drop(table);
    let Forward {
        school,
        published,
        history,
        books,
    } = rehearse_forward(networks.early, cities, &trees, honest.clone(), threads)?;
    let record = |(city, series): (usize, &CitySeries)| {
        let features = Hourly::new(city, &STATIONS[city], series);
        let error = |i: usize| match honest.contains(&series.hour(i)) {
            true => series.obs[i].temp - published[city][i][0].value,
            false => f32::NAN,
        };
        let all = 0..series.len();
        Record {
            errors: all.clone().map(error).collect(),
            solar: all.map(|i| features.sun(i).0 as usize).collect(),
        }
    };
    let records: Vec<Record> = cities.iter().enumerate().map(record).collect();

    let [max, min] = Extreme::BOTH.map(|side| fit_extreme(cities, &published, &history, honest.clone(), side, threads));

    let school = School {
        masters: networks.last,
        ..school
    };
    let numbers: Vec<usize> = (0..cities.len()).collect();
    let open = |&city: &usize| {
        Apprentice::from_rehearsal(
            &school,
            &STATIONS[city],
            &cities[city],
            until,
            &published[city],
            books[city].clone(),
        )
    };
    let stations = parallel(&numbers, threads, open);
    let lag: Vec<_> = cities
        .iter()
        .zip(&STATIONS)
        .map(|(s, t)| s.report_delay().max(t.report_lag()))
        .collect();
    let first = cities[0]
        .index(honest.start)
        .ok_or_else(|| anyhow::anyhow!("missing start"))?;
    let bundle = Bundle {
        trained_through: to_utc(until - 1).format("%F").to_string(),
        hourly_features: hourly::names(),
        daily_features: daily::names(),
        hourly,
        workshop: Workshop { school, stations },
        nowcast: nowcast::fit_forward(&records, &lag, first)?,
        max: max?,
        min: min?,
        rain_features: rain::names(),
        chances: fit_chances(cities, until)?,
    };
    bundle.validate()?;
    Ok(Fitted { bundle, trees })
}

/// Rebuild scalers and split candidates on a physical prefix. A row outside
/// the simulation is never a surrogate label for the extreme or nowcast heads.
pub fn crossfit(cities: &[CitySeries], table: &Table, days: std::ops::Range<Hour>) -> Result<(Forecasts, Vec<bool>)> {
    let blocks = calendar(days)?;
    let mut forecasts: Forecasts = cities.iter().map(|s| vec![[f32::NAN; LEADS]; s.len()]).collect();
    let mut active = vec![false; cities.len()];
    for (k, block) in blocks.iter().enumerate() {
        let last = k + 1 == blocks.len();
        let model = prospective(cities, block.start, last)?;
        let held = table.select(|key| block.contains(&key.hour));
        let teacher: Vec<_> = held
            .iter()
            .map(|&r| model.teacher.predict(&table.x.row(r as usize)))
            .collect();
        if last {
            active = (0..cities.len())
                .map(|c| student_helps(table, &held, &teacher, &model, c))
                .collect();
        }
        for (&r, t) in held.iter().zip(teacher) {
            let Key { city, lead, hour } = table.keys[r as usize];
            let i = cities[city].index(hour).expect("row belongs to this city");
            forecasts[city][i][lead] = table.mean(r as usize) + t;
        }
    }
    Ok((forecasts, active))
}

fn student_helps(table: &Table, rows: &[u32], teacher: &[f32], model: &HourlyModel, city: usize) -> bool {
    let Some(student) = &model.students[city] else {
        return false;
    };
    let own = || {
        rows.iter()
            .zip(teacher)
            .filter(|(&r, _)| table.keys[r as usize].city == city)
    };
    let alone = score(own().map(|(&r, t)| t - table.y[r as usize] as f32));
    let helped = score(own().map(|(&r, t)| t + student.predict(&table.x.row(r as usize)) - table.y[r as usize] as f32));
    matches!((alone, helped), (Some(a), Some(h)) if h.rmse < a.rmse)
}
