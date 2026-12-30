//! Amendment 45. One shared study entry point for the independent fit,
//! geographic stress, city replay and the future native trial diagnostic.
#[allow(dead_code)]
mod support;
use anyhow::{bail, ensure, Context, Result};
use chrono::Datelike;
use rust_weather_ml::{
    clock::{date_start, to_utc, Hour},
    data::{CitySeries, GUST, WIND},
    revision_regression::{
        weather::{Archive, Cycle, Fields, Map, Report, Station},
        Case, Clock, Dataset, Diagnostics, Estimate, Fit, Label, Model,
    },
    stations::STATIONS,
    thermal_bridge::gaussian_crps,
    training::{open, outputs},
};
use serde::Deserialize;
use serde_json::{json, Value};
use std::{
    array::from_fn,
    fs::{self, File},
    io::{BufWriter, Write},
    path::Path,
    time::Instant,
};

const OUT: &str = "data/cache/r35/h45";
const SOURCE: &str = "data/cache/r35/sources";
const BASE: &str = "data/cache/pesquisa/dados/explora_ms";
const WIDTH: usize = 43;
const NOMINAL: Clock = Clock::Nominal;
const TEST: usize = 126 * 24;
const WARM: usize = 32 * 24;
const ARMS: [&str; 7] = [
    "full",
    "rotate",
    "null",
    "without_tffr",
    "new_cells",
    "without_first",
    "no_penalty",
];
const FITS: [&str; 7] = [
    "full",
    "null",
    "without_tffr",
    "new_cells",
    "without_first",
    "no_penalty",
    "spatial",
];
type Row = [f32; WIDTH];

#[derive(Debug, Clone, Deserialize)]
struct Info {
    name: String,
    lat: f64,
    lon: f64,
    cell: u32,
    new_cell: bool,
}
#[derive(Deserialize)]
struct Manifest {
    start: String,
    exclusive: String,
    sites: Vec<Info>,
}
struct Record {
    site: Station,
    info: Info,
    start: Hour,
    rows: Vec<Row>,
}
impl Record {
    fn index(&self, h: Hour) -> Option<usize> {
        let i = usize::try_from(h.checked_sub(self.start)?).ok()?;
        (i < self.rows.len()).then_some(i)
    }
    fn request(&self, i: usize, d: u8, map: Map) -> Result<Option<Case>> {
        let t = self.start + i as i64;
        self.site
            .case(self, t, d, map)
            .with_context(|| format!("{} {t} d{d}", self.info.name))
    }
    fn city(index: usize, c: &CitySeries) -> Self {
        let s = STATIONS[index];
        let rows = (0..c.len())
            .map(|i| {
                let mut row = [f32::NAN; WIDTH];
                row[0] = c.obs[i].temp;
                for d in 0..3 {
                    let j = 1 + d * 14;
                    row[j..j + 7].copy_from_slice(&c.temp[i][d]);
                    row[j + 7..j + 14].copy_from_slice(&c.phys[i][d][..7]);
                    row[j + 7 + WIND] /= 3.6;
                    row[j + 7 + GUST] /= 3.6;
                }
                row
            })
            .collect();
        let group = 10000 + index as u32;
        let lon = s.lon;
        Self {
            site: Station {
                station: group,
                group,
                clock: NOMINAL,
                longitude: lon,
            },
            info: Info {
                name: s.slug.to_string(),
                lat: s.lat,
                lon,
                cell: group,
                new_cell: false,
            },
            start: c.start,
            rows,
        }
    }
    fn label(&self, i: usize, y: f64) -> Label {
        let target = self.start + i as i64;
        Label {
            station: self.site.station,
            target,
            received: target + 24,
            value: y,
            clock: NOMINAL,
        }
    }
}

impl Archive for Record {
    fn cycle(&self, target: Hour, days: u8) -> Option<Cycle> {
        if !(1..=3).contains(&days) {
            return None;
        }
        let k = 1 + 14 * (days as usize - 1);
        let a = &self.rows[self.index(target)?][k..k + 14];
        if a[..6].iter().chain(&a[7..]).any(|x| x.is_nan()) {
            return None;
        }
        let fields = Fields {
            degrees: from_fn(|i| a[i] as f64),
            dew: a[7] as f64,
            cloud_percent: a[8] as f64,
            speed: a[9] as f64,
            from_degrees: a[10] as f64,
            gust: a[11] as f64,
            pressure: a[12] as f64,
            shortwave: a[13] as f64,
        };
        let initialized = target - 24 * i64::from(days);
        Some(Cycle {
            station: self.site.station,
            target,
            age_days: days,
            initialized,
            received: initialized,
            clock: NOMINAL,
            fields,
        })
    }
    fn thermometer(&self, valid: Hour, as_of: Hour) -> Option<Report> {
        let degrees = self.rows[self.index(valid)?][0] as f64;
        if degrees.is_nan() || valid + 24 > as_of {
            return None;
        }
        Some(Report {
            station: self.site.station,
            valid,
            received: valid + 24,
            clock: NOMINAL,
            degrees,
        })
    }
}

fn pool() -> Result<Vec<Record>> {
    let p = Path::new(SOURCE);
    let info: Manifest = serde_json::from_slice(&fs::read(p.join("manifest.json"))?)?;
    ensure!(info.sites.len() == 73 && info.start == "2024-08-01" && info.exclusive == "2025-08-01");
    let start = date_start(info.start.parse()?);
    let data = fs::read(p.join("pool.f32"))?;
    ensure!(data.len() == 73 * 365 * 24 * WIDTH * 4);
    let mut words = data.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap()));
    let records = info
        .sites
        .into_iter()
        .enumerate()
        .map(|(i, info)| {
            let site = Station {
                station: i as u32,
                group: info.cell,
                clock: NOMINAL,
                longitude: info.lon,
            };
            let rows = (0..365 * 24).map(|_| from_fn(|_| words.next().unwrap())).collect();
            Record {
                site,
                info,
                start,
                rows,
            }
        })
        .collect::<Vec<_>>();
    ensure!(records
        .iter()
        .all(|r| r.rows.iter().flatten().all(|x| !x.is_infinite())));
    Ok(records)
}

fn km(a: &Info, b: &Info) -> f64 {
    let u = ((a.lat - b.lat).to_radians() / 2.).sin().powi(2);
    let v = a.lat.to_radians().cos() * b.lat.to_radians().cos() * ((a.lon - b.lon).to_radians() / 2.).sin().powi(2);
    12742. * (u + v).sqrt().min(1.).asin()
}
fn held(r: &Record) -> bool {
    r.info.cell.is_multiple_of(5)
}
fn included(grid: &[Record], s: &Record, arm: &str) -> bool {
    match arm {
        "spatial" => !held(s) && grid.iter().filter(|r| held(r)).all(|r| km(&r.info, &s.info) >= 150.),
        "without_tffr" => s.info.name != "TFFR",
        "new_cells" => s.info.new_cell,
        _ => true,
    }
}
fn transform(arm: &str) -> Map {
    if arm == "without_first" {
        Map::WithoutFirstRevision
    } else {
        Map::Full
    }
}
fn rotation(start: Hour, n: usize, keep: impl Fn(usize) -> bool) -> Vec<usize> {
    let mut dst: Vec<_> = (0..n).collect();
    let mut begin = 0;
    while begin < n {
        let first = to_utc(start + begin as i64).month();
        let mut end = begin + 24;
        while end < n && to_utc(start + end as i64).month() == first {
            end += 24;
        }
        for h in 0..24 {
            let indices: Vec<_> = (begin + h..end).step_by(24).filter(|&i| keep(i)).collect();
            let l = indices.len();
            for (j, &i) in indices.iter().enumerate() {
                dst[i] = indices[(j + l - 13 % l) % l];
            }
        }
        begin = end;
    }
    dst
}
fn summary(diag: Diagnostics) -> Value {
    let describe = |x: rust_weather_ml::revision_regression::Solution| {
        json!({
            "unbounded_gain":x.unbounded_gain,"group_cost":x.geographic_variance,"ridge_cost":x.ridge_cost,
            "identity_error":x.identity_error,"smallest_pivot":x.smallest_pivot,"largest_pivot":x.largest_pivot,
        })
    };
    json!({"rows":diag.rows,"stations":diag.stations,"groups":diag.groups,"worst_residual":diag.worst_scaled_residual,
        "location":describe(diag.location),"scale":describe(diag.scale)})
}
fn save(path: &Path, model: &Model, details: Value) -> Result<()> {
    let bytes = model.to_bytes();
    ensure!(Model::from_bytes(&bytes)? == *model);
    outputs::write_once(&path.with_extension("bin"), &bytes)?;
    outputs::write_once(&path.with_extension("json"), &serde_json::to_vec_pretty(&details)?)?;
    Ok(())
}

fn train(grid: &[Record], folder: &Path, d: u8, arm: &str) -> Result<()> {
    let stamp = Instant::now();
    let last = date_start(if arm == "spatial" { "2025-01-21" } else { "2025-08-01" }.parse()?);
    let layout = transform(arm).layout(NOMINAL, d)?;
    let mut dataset = Dataset::new(layout, last + 24)?;
    let mut sites = Vec::new();
    let mut missing = 0;
    let mut unchanged = 0;
    let n = (last - grid[0].start) as usize;
    dataset.reserve((n - WARM) * grid.iter().filter(|s| included(grid, s, arm)).count())?;
    for site in grid.iter().filter(|r| included(grid, r, arm)) {
        let before = dataset.len();
        let mut records = Vec::with_capacity(n - WARM);
        for i in WARM..n {
            let y = site.rows[i][0] as f64;
            let obs = if y.is_finite() {
                let e = site.request(i, d, transform(arm))?;
                if e.is_none() {
                    missing += 1;
                }
                e.map(|x| (x, y))
            } else {
                None
            };
            records.push(obs);
        }
        let shifts = if arm == "null" {
            Some(rotation(site.start + WARM as i64, n - WARM, |i| records[i].is_some()))
        } else {
            None
        };
        for (j, value) in records.iter().enumerate() {
            let Some((case, y)) = value else { continue };
            let label = if let Some(perm) = &shifts {
                let (another, measured) = records[perm[j]].as_ref().unwrap();
                unchanged += usize::from(perm[j] == j);
                case.reference().mean + (measured - another.reference().mean).clamp(-6., 6.)
            } else {
                *y
            };
            dataset.push(case, site.label(WARM + j, label))?;
        }
        sites.push(json!([site.info.name, dataset.len() - before]));
    }
    let options = if arm == "no_penalty" {
        Fit { group_penalty: 0. }
    } else {
        Fit::default()
    };
    let (model, report) = dataset.fit(options)?;
    let elapsed = stamp.elapsed().as_secs_f64();
    let info = json!({"days":d,"arm":arm,"target_end":last,"status":"nominal","missing_weather":missing,
                    "unmoved_on_permutation":unchanged,"sites":sites,"fit":summary(report)});
    save(&folder.join(format!("{arm}-{d}")), &model, info)?;
    println!("{arm} D{d} fitted {} rows in {:.1}s", report.rows, elapsed);
    Ok(())
}

fn read_model(path: &Path, d: u8, arm: &str) -> Result<Model> {
    let file = path.join(format!("{arm}-{d}.bin"));
    let model = Model::from_bytes(&fs::read(&file).with_context(|| file.display().to_string())?)?;
    let boundary = date_start(if arm == "spatial" { "2025-01-22" } else { "2025-08-02" }.parse()?);
    ensure!(model.layout() == transform(arm).layout(NOMINAL, d)? && model.trained_before() == boundary);
    Ok(model)
}

fn write_estimate(out: &mut impl Write, e: Option<Estimate>, truth: f64) -> Result<()> {
    if let Some(f) = e {
        let crps = if truth.is_finite() {
            gaussian_crps(f.mean, f.scale, truth)?
        } else {
            f64::NAN
        };
        write!(out, ",{},{},{}", f.mean, f.scale, crps)?;
    } else {
        write!(out, ",NaN,NaN,NaN")?
    }
    Ok(())
}
fn header(w: &mut impl Write, names: &[&str]) -> Result<()> {
    write!(w, "station,cell,hour,lead,truth,active")?;
    for s in names {
        write!(w, ",{s},{s}_sd,{s}_crps")?;
    }
    Ok(writeln!(w)?)
}
fn spatial(grid: &[Record], folder: &Path, root: &Path) -> Result<()> {
    let start = date_start("2025-02-01".parse()?);
    let offset = grid[0].index(start).context("first held-out hour")?;
    let mut w = BufWriter::new(File::create_new(root.join("spatial.csv"))?);
    header(&mut w, &["base", "current", "full"])?;
    for d in 1..=3 {
        let model = read_model(folder, d, "spatial")?;
        ensure!(start - i64::from(d) * 24 - model.trained_before() >= 168);
        for s in grid.iter().filter(|s| held(s)) {
            for i in offset..offset + 25 * 168 {
                let hour = s.start + i as i64;
                let truth = s.rows[i][0] as f64;
                let case = s.request(i, d, Map::Full)?;
                write!(
                    w,
                    "{},{},{hour},{d},{truth},{}",
                    s.info.name,
                    s.info.cell,
                    u8::from(case.is_some())
                )?;
                let answers = if let Some(r) = case {
                    [Some(r.reference()), Some(model.current(&r)?), Some(model.predict(&r)?)]
                } else {
                    [None; 3]
                };
                for ans in answers {
                    write_estimate(&mut w, ans, truth)?
                }
                writeln!(w)?;
            }
        }
    }
    Ok(w.flush()?)
}
fn apply_shift(m: &Model, c: Option<&Case>, anchor: Estimate) -> Result<Estimate> {
    Ok(match c {
        Some(row) => m.correction(row)?.apply(anchor)?,
        None => anchor,
    })
}

fn replay(folder: &Path, root: &Path) -> Result<()> {
    let start = date_start("2025-09-28".parse()?);
    let grid = open::load(
        Path::new(BASE),
        open::START.parse()?,
        open::END.parse()?,
        date_start("2025-02-01".parse()?),
    )?;
    let anchor = support::reference(&grid)?;
    let stored = fs::read("data/cache/r35/three.bin")?;
    ensure!(stored.len() == STATIONS.len() * support::HOURS * 3 * 8);
    let rotations = rotation(start, TEST, |_| true);
    let mut w = BufWriter::new(File::create_new(root.join("cities.csv"))?);
    let mut names = vec!["anchor", "raw", "current", "standalone"];
    names.extend(ARMS);
    header(&mut w, &names)?;
    for d in 1u8..=3 {
        let models = ARMS
            .map(|arm| read_model(folder, d, if arm == "rotate" { "full" } else { arm }))
            .into_iter()
            .collect::<Result<Vec<_>>>()?;
        ensure!(models
            .iter()
            .all(|m| start - i64::from(d) * 24 - m.trained_before() >= 168));
        for (index, c) in grid.iter().enumerate() {
            let s = Record::city(index, c);
            let offset = s.index(start).context("missing test start")?;
            ensure!(offset + TEST == c.len());
            let cases = (offset..c.len())
                .map(|i| s.request(i, d, Map::Full))
                .collect::<Result<Vec<_>>>()?;
            for j in 0..TEST {
                let i = offset + j;
                let hour = c.hour(i);
                let y = s.rows[i][0] as f64;
                let p = i - support::OFFSET;
                let k = d as usize - 1;
                let at = ((index * support::HOURS + p) * 3 + k) * 8 + 4;
                let baseline = Estimate {
                    mean: anchor[index][p][k] as f64,
                    scale: f32::from_le_bytes(stored[at..at + 4].try_into().unwrap()) as f64,
                };
                ensure!(baseline.scale > 0. && baseline.scale.is_finite());
                let case = cases[j].as_ref();
                write!(
                    w,
                    "{},{},{hour},{d},{y},{}",
                    s.info.name,
                    s.info.cell,
                    u8::from(case.is_some())
                )?;
                write_estimate(&mut w, Some(baseline), y)?;
                let stand = if let Some(r) = case {
                    [
                        Some(r.reference()),
                        Some(models[0].current(r)?),
                        Some(models[0].predict(r)?),
                    ]
                } else {
                    [None; 3]
                };
                for value in stand {
                    write_estimate(&mut w, value, y)?
                }
                let reduced = s.request(i, d, Map::WithoutFirstRevision)?;
                for (model, name) in models.iter().zip(ARMS) {
                    let request = match name {
                        "rotate" => cases[rotations[j]].as_ref(),
                        "without_first" => reduced.as_ref(),
                        _ => case,
                    };
                    let answer = if case.is_none() {
                        baseline
                    } else {
                        apply_shift(model, request, baseline)?
                    };
                    write_estimate(&mut w, Some(answer), y)?;
                }
                writeln!(w)?;
            }
        }
    }
    Ok(w.flush()?)
}
fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let mode = args.next().context("fit, spatial or cities")?;
    let root = outputs::artifact(Path::new("data/cache"), Path::new(OUT))?;
    let folder = root.join("fits");
    fs::create_dir_all(&folder)?;
    match mode.as_str() {
        "fit" => {
            let d: u8 = args.next().context("nominal lead in days")?.parse()?;
            ensure!((1..=3).contains(&d));
            let forms = args.collect::<Vec<_>>();
            ensure!(forms.iter().all(|n| FITS.contains(&n.as_str())));
            let grid = pool()?;
            for name in FITS {
                if forms.is_empty() || forms.iter().any(|n| n == name) {
                    train(&grid, &folder, d, name)?;
                }
            }
        }
        "spatial" => spatial(&pool()?, &folder, &root)?,
        "cities" => replay(&folder, &root)?,
        _ => bail!("fit, spatial or cities"),
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn no_month_or_hour_crossing_in_the_negative_control() {
        let first = date_start("2025-09-28".parse().unwrap());
        let perm = rotation(first, TEST, |j| j % 11 != 0);
        let mut ordered = perm.clone();
        ordered.sort_unstable();
        assert_eq!(ordered, (0..TEST).collect::<Vec<_>>());
        for (i, j) in perm.into_iter().enumerate() {
            assert_eq!(i % 24, j % 24);
            assert_eq!(i % 11 == 0, j % 11 == 0);
            assert_eq!(to_utc(first + i as i64).month(), to_utc(first + j as i64).month());
        }
    }
}
