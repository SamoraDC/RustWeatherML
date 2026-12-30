//! Carry frozen corrections across anchors. No optimizer is reachable in this module.
//! Historical timestamps are nominal. Never assemble a day from later issued replacements.
use super::{date_start, open, outputs, to_utc, Bundle, CitySeries, Hourly, Result, LEADS, STATIONS};
use anyhow::{ensure, Context};
use rust_weather_ml::{
    data::N_MODELS,
    models::nowcast::Nowcast,
    thermal_bridge::{self as bridge, Guide, Input, Observation, Slot, Variant, HISTORY},
    thermal_contrast::{History, Mode, Model, Panel, Report, Stamp, Weather},
};
use std::{
    array::from_fn,
    fs::{self, File},
    io::{BufRead, BufReader, Write},
    path::Path,
};
const CABINET: &str = "data/cache/r35";
const YEAR: usize = 365 * 24;
const WARM: usize = 366 * 24;
const FIRST: usize = 239 * 24;
const OCT: usize = 242 * 24;
const WEEKS: usize = 17 * 7 * 24;

#[derive(Clone, Copy)]
struct Entry {
    value: f32,
    spread: f32,
}
const EMPTY: Entry = Entry {
    value: f32::NAN,
    spread: f32::NAN,
};
type Table = Vec<Vec<[Entry; LEADS]>>;

fn native(p: &Path, grid: &[CitySeries]) -> Result<Table> {
    let mut input = BufReader::new(File::open(p)?).lines();
    ensure!(
        input.next().context("no anchors")??
            == "city,hour,lead,truth,models,trees,own,own_spread,published,published_spread"
    );
    let mut data = vec![vec![[EMPTY; LEADS]; YEAR]; STATIONS.len()];
    for (i, city) in grid.iter().enumerate() {
        ensure!(city.len() == WARM + YEAR && city.hour(WARM) == date_start("2025-02-01".parse()?));
        for t in FIRST..YEAR {
            let time = to_utc(city.hour(WARM + t)).format("%FT%H").to_string();
            for l in 0..LEADS {
                let row = input.next().context("truncated anchor stream")??;
                let cols = row.split(',').collect::<Vec<_>>();
                ensure!(
                    cols.len() == 10
                        && cols[0] == STATIONS[i].slug
                        && cols[1] == time
                        && cols[2].parse::<usize>()? == l + 1
                );
                let y = city.obs[WARM + t].temp;
                let read = cols[3].parse::<f32>()?;
                ensure!(y == read || (y.is_nan() && read.is_nan()), "unmatched report");
                let value = cols[8].parse::<f32>()?;
                let spread = cols[9].parse::<f32>()?;
                // Missing anchors cannot be filled from J1 or a later file.
                ensure!(
                    value.is_finite() && spread.is_finite() && spread > 0.,
                    "incomplete anchors, keep comparison unqualified"
                );
                data[i][t][l] = Entry { value, spread };
            }
        }
    }
    ensure!(input.next().is_none(), "extra anchors");
    Ok(data)
}

fn transport37(grid: &[CitySeries], rh: &[f32], table: &Table) -> Result<Vec<u8>> {
    let mut result = vec![];
    writeln!(result, "city,hour,lead,truth,anchor,corrected,abstained")?;
    for lead in 0..LEADS {
        let n = lead as u8 + 1;
        let path = Path::new(CABINET).join(format!("h37/lead{n}-primary.bin"));
        let m = Model::from_bytes(&fs::read(path)?)?;
        ensure!(m.mode() == Mode::Nominal && m.lead() == n && m.through() == grid[0].hour(WARM + 205 * 24));
        for (i, c) in grid.iter().enumerate() {
            let mut hist = History::new(i as u32, n, Mode::Nominal)?;
            let make = |t: usize, value: f64| {
                let valid = c.hour(WARM + t);
                let offset = ((i * c.len() + WARM + t) * LEADS + lead) * N_MODELS;
                let w = from_fn(|j| Weather::new(c.temp[WARM + t][lead][j].into(), rh[offset + j].into()).ok());
                Panel::nominal(
                    Stamp {
                        station: i as u32,
                        valid,
                        issued: valid - 24 * i64::from(n),
                    },
                    value,
                    w,
                )
            };
            let mut next = 0;
            for t in FIRST..YEAR {
                let anchor = f64::from(table[i][t][lead].value);
                let p = make(t, anchor)?;
                let now = p.stamp().issued;
                while c.hour(WARM + next) < now {
                    let v = c.obs[WARM + next];
                    if v.temp.is_finite() {
                        let valid = c.hour(WARM + next);
                        let dew_point =
                            (v.dew.is_finite() && v.dew >= -110. && v.dew <= v.temp + 0.5).then_some(f64::from(v.dew));
                        let report = Report {
                            station: i as u32,
                            valid,
                            available: valid + 1,
                            temperature: v.temp.into(),
                            dew_point,
                        };
                        // observe reads individual model errors only. Use a dummy anchor to avoid
                        // pulling retrospective native values into the pre-evaluation warm-up.
                        hist.observe(&make(next, 0.)?, report, now)?;
                    }
                    next += 1;
                }
                let estimated = m.predict(&hist.case(&p)?)?;
                writeln!(
                    result,
                    "{i},{},{n},{},{anchor},{},{}",
                    c.hour(WARM + t),
                    f64::from(c.obs[WARM + t].temp),
                    estimated.temperature(),
                    u8::from(estimated.abstained())
                )?;
            }
        }
    }
    Ok(result)
}

fn transport41(grid: &[CitySeries], table: &Table, five: &Nowcast, local: &Nowcast) -> Result<Vec<u8>> {
    let mut result = vec![];
    writeln!(
        result,
        "city,issue,h,truth,anchor,sd,five,five_sd,bridge,bridge_sd,native,native_sd,solar"
    )?;
    for h in 1..=6 {
        let gap = h + 1;
        let file = Path::new(CABINET).join(format!("bridge/gap{gap}-Full.bin"));
        let model = bridge::Model::from_bytes(&fs::read(file)?)?;
        ensure!(
            model.gap() as usize == gap
                && model.variant() == Variant::Full
                && model.trained_before() == grid[0].hour(WARM + OCT - 7 * 24) + 1,
            "mismatched fit"
        );
        for (i, c) in grid.iter().enumerate() {
            let f = Hourly::new(i, &STATIONS[i], c);
            let s = i as u32;
            let obs = |t: usize| c.obs[WARM + t].temp;
            let guide = |t: usize| {
                let valid = c.hour(WARM + t);
                let e = table[i][t][0];
                Guide {
                    station: s,
                    valid,
                    made: valid - 24,
                    received: valid - 24,
                    celsius: e.value.into(),
                    scale: e.spread.into(),
                }
            };
            let known = |t: usize| {
                let valid = c.hour(WARM + t);
                obs(t).is_finite().then_some(Observation {
                    station: s,
                    valid,
                    received: valid + 1,
                    celsius: obs(t).into(),
                })
            };
            for issue in OCT..OCT + WEEKS {
                let j = issue - 1;
                let t = issue + h;
                if !obs(j).is_finite() {
                    continue;
                }
                ensure!(j + 1 >= FIRST + HISTORY && t < YEAR);
                let solar = f.sun(WARM + j).0 as usize;
                let cases = Input {
                    issued: c.hour(WARM + issue),
                    history: from_fn(|k| Slot {
                        guide: guide(j - k),
                        report: known(j - k),
                    }),
                    target: guide(t),
                    two_hours_before: guide(t - 2),
                    solar_hour_at_report: solar as u8,
                };
                let a = cases.target.celsius;
                let b = cases.target.scale;
                let revised = model.predict(&cases.nominal(Variant::Full, None)?)?;
                let errors: [f32; HISTORY] = from_fn(|k| {
                    let q = issue - HISTORY + k;
                    obs(q) - table[i][q][0].value
                });
                let judge = |learner: &Nowcast| {
                    let (offset, ratio) = learner.after(&errors, HISTORY - 1, solar, gap);
                    (a + f64::from(offset), b * f64::from(ratio))
                };
                let (m, r) = judge(five);
                // Keep f32 rounding identical to the scheduled Outlook::hour route.
                let (shift, left) = local.after(&errors, HISTORY - 1, solar, gap);
                let w = f64::from(a as f32 + shift);
                let z = f64::from(b as f32 * left);
                writeln!(
                    result,
                    "{i},{},{h},{},{a},{b},{m},{r},{},{},{w},{z},{solar}",
                    c.hour(WARM + issue),
                    f64::from(obs(t)),
                    revised.celsius,
                    revised.scale
                )?;
            }
        }
    }
    Ok(result)
}
pub(super) fn run(grid: &[CitySeries], here: &Path) -> Result<()> {
    ensure!(grid.len() == STATIONS.len());
    let dir = Path::new(CABINET);
    let d: serde_json::Value = serde_json::from_slice(&fs::read(dir.join("short-fit.json"))?)?;
    let five: Nowcast = serde_json::from_value(d["five"].clone())?;
    let pack = Bundle::load(&here.join("trial/bundle.json.gz"))?;
    let humidity = open::humidity(Path::new(super::GRID))?;
    let table = native(&here.join("rust.csv"), grid)?;
    let contrast = transport37(grid, &humidity, &table)?;
    let phase = transport41(grid, &table, &five, &pack.nowcast)?;
    for (filename, buf) in [("carry37.csv", contrast), ("carry41.csv", phase)] {
        let p = outputs::artifact(Path::new("data/cache"), &here.join(filename))?;
        outputs::write_once(&p, &buf)?;
    }
    Ok(())
}
