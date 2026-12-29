//! Local, time-bounded representation learning from stations away from the 14 targets.
//! The exploratory 0–6 h guidance is a teaching signal, never a verified issued forecast.
//! The old binary remains a separate replication input. This code never reads its scales.

use super::{
    network::SLOTS,
    open::{self, Array},
    outputs,
};
use crate::{
    clock::{date_start, Hour},
    data::{
        open_meteo::MODELS, CitySeries, CAPE, CLOUD, DEW, GFS_CLOUD, GUST, N_MODELS, PRESSURE, RADIATION, WIND,
        WIND_DIR,
    },
    features::raw::{self, Raw},
    stations::{Station, STATIONS},
};
use anyhow::{ensure, Context, Result};
use serde::{Deserialize, Serialize};
use std::{collections::HashSet, fs, path::Path};

pub const OUTPUT: &str = "data/cache/r35/separated-pool.bin";
const SOURCE: &str = "data/cache/pesquisa/dados/explora_pool";
// The pool contains the global streams. The 14-city archive contains the respective
// "seamless" products. Same family and column role does not imply identical guidance.
const PRODUCTS: [(&str, &str); N_MODELS] = [
    ("ecmwf_ifs025", "ecmwf_ifs025"),
    ("ncep_gfs013", "gfs_seamless"),
    ("dwd_icon", "icon_seamless"),
    ("cmc_gem_gdps", "gem_seamless"),
    ("jma_gsm", "jma_seamless"),
    ("meteofrance_arpege_world025", "meteofrance_seamless"),
    ("ecmwf_aifs025_single", "ecmwf_aifs025_single"),
];
const INVENTORY: usize = 618;
const HOURS: usize = 17544;
/// Exclusive limit of all labels used to fit the transforms, 2025-01-23 00 UTC.
const PREFIX: usize = 357 * 24;
/// Exclusive limit of the late network's training labels, 2025-09-19 00 UTC.
pub(super) const DAYS: usize = 596;
pub(super) const GUARD: Hour = 48;
const WIDTH: usize = raw::N - 1;
const WARM: usize = 14 * 24;
const RADIUS: f64 = 150.;
const CELLS: usize = DAYS * SLOTS;
const INACTIVE: &str = "d_ecmwf_aifs025_single";

#[derive(Deserialize)]
struct Guidance {
    pontos: Vec<String>,
    lat: Vec<f64>,
    lon: Vec<f64>,
    elev: Vec<f64>,
    modelos: Vec<String>,
}
/// Intentionally no 'usa' or 'qc'. The old flags see both years.
#[derive(Deserialize)]
struct Inventory {
    nomes: Vec<String>,
    lat: Vec<f64>,
    lon: Vec<f64>,
    elev: Vec<f64>,
}
impl Inventory {
    fn read(dir: &Path) -> Result<Self> {
        let get = |name: &str| -> Result<Vec<u8>> {
            let full = format!("{SOURCE}/{name}");
            Ok(fs::read(outputs::input(&dir.join(name), &full)?)?)
        };
        let guidance: Guidance = serde_json::from_slice(&get("pontos.json")?)?;
        let inv: Self = serde_json::from_slice(&get("pool.json")?)?;
        ensure!(
            guidance.modelos == PRODUCTS.map(|m| m.0) && PRODUCTS.map(|m| m.1) == MODELS.map(|m| m.api),
            "unexpected order of pool forecasts"
        );
        ensure!(
            inv.nomes.len() == INVENTORY
                && inv.nomes.iter().all(|id| !id.is_empty())
                && inv.nomes.iter().collect::<HashSet<_>>().len() == INVENTORY
                && inv.nomes == guidance.pontos
                && inv.lat == guidance.lat
                && inv.lon == guidance.lon
                && inv.elev == guidance.elev,
            "inconsistent pool sites"
        );
        ensure!(
            inv.lat.len() == INVENTORY
                && inv.lon.len() == INVENTORY
                && inv.elev.len() == INVENTORY
                && inv.lat.iter().all(|x| x.abs() <= 90.)
                && inv.lon.iter().all(|x| x.abs() <= 180.)
                && inv.elev.iter().all(|x| x.is_finite()),
            "invalid pool coordinates"
        );
        Ok(inv)
    }

    fn site(&self, i: usize) -> Station {
        // Raw only needs coordinates for the solar clock. The site key is kept in Selected.
        Station {
            lat: self.lat[i],
            lon: self.lon[i],
            elevation_m: self.elev[i],
            ..STATIONS[0]
        }
    }
}

fn distance(a: &Station, b: &Station) -> f64 {
    let h = |d: f64| (0.5 * d.to_radians()).sin().powi(2);
    let r = h(a.lat - b.lat) + a.lat.to_radians().cos() * b.lat.to_radians().cos() * h(a.lon - b.lon);
    12742. * r.clamp(0., 1.).sqrt().asin()
}
fn closest(a: &Station) -> f64 {
    STATIONS.iter().map(|b| distance(a, b)).fold(f64::INFINITY, f64::min)
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Selected {
    index: usize,
    id: String,
    lat: f64,
    lon: f64,
    km: f64,
    reports: usize,
    phase: usize,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Separation {
    version: u32,
    sources: Vec<String>,
    fit_hours: usize,
    guard_hours: Hour,
    sites: Vec<Selected>,
    training_rows: usize,
    labels: usize,
}

impl Separation {
    pub(super) fn validate(&self, first: &str, days: usize, stations: usize) -> Result<()> {
        ensure!(
            self.version == 1
                && first == open::START
                && days == DAYS
                && stations == self.sites.len()
                && (1..=INVENTORY).contains(&stations)
                && self.sources == PRODUCTS.map(|m| m.0)
                && self.fit_hours == PREFIX
                && self.guard_hours == GUARD,
            "invalid separation calendar"
        );
        ensure!(
            self.training_rows > 0
                && self.training_rows <= stations * (PREFIX - WARM) / 3
                && self.labels >= self.training_rows
                && self.labels <= stations * (DAYS * 24 - WARM) / 3,
            "invalid number of pool labels"
        );
        let mut names = HashSet::new();
        let mut last = None;
        for s in &self.sites {
            let site = Station {
                lat: s.lat,
                lon: s.lon,
                ..STATIONS[0]
            };
            ensure!(
                s.index < INVENTORY
                    && last.is_none_or(|i| s.index > i)
                    && s.phase == s.index % 3
                    && !s.id.is_empty()
                    && names.insert(&s.id)
                    && s.lat.abs() <= 90.
                    && s.lon.abs() <= 180.
                    && s.km > RADIUS
                    && (s.km - closest(&site)).abs() < 1e-6
                    && (PREFIX / 2..=PREFIX).contains(&s.reports),
                "invalid distance or site selection"
            );
            last = Some(s.index);
        }
        Ok(())
    }
}

struct Field {
    stream: Array,
    width: usize,
}
impl Field {
    fn open(dir: &Path, name: &str, width: usize) -> Result<Self> {
        let f = format!("{name}.npy");
        let path = outputs::input(&dir.join(&f), &format!("{SOURCE}/{f}"))?;
        Ok(Self {
            stream: Array::open(&path, &[INVENTORY, HOURS, width])?,
            width,
        })
    }
    fn read(&mut self, site: usize, hours: usize) -> Result<Vec<f32>> {
        ensure!(site < INVENTORY && hours <= DAYS * 24, "outside open teaching set");
        self.stream.slice(self.width * HOURS * site, self.width * hours)
    }
}

fn select(inv: &Inventory, mut observations: impl FnMut(usize) -> Result<Vec<f32>>) -> Result<Vec<Selected>> {
    let mut sites = Vec::new();
    for i in 0..inv.nomes.len() {
        let station = inv.site(i);
        let km = closest(&station);
        if km <= RADIUS {
            continue;
        }
        let values = observations(i)?;
        ensure!(values.len() >= 10 * PREFIX, "incomplete eligibility window");
        let reports = values[..10 * PREFIX]
            .chunks_exact(10)
            .filter(|r| r[0].is_finite())
            .count();
        if reports >= PREFIX / 2 {
            sites.push(Selected {
                index: i,
                id: inv.nomes[i].clone(),
                lat: station.lat,
                lon: station.lon,
                km,
                reports,
                phase: i % 3,
            });
        }
    }
    Ok(sites)
}

#[derive(Clone, Copy, Default)]
struct Moments {
    n: usize,
    mean: f64,
    ss: f64,
}
impl Moments {
    fn add(&mut self, x: f32) {
        if x.is_finite() {
            self.n += 1;
            let x = f64::from(x);
            let d = x - self.mean;
            self.mean += d / self.n as f64;
            self.ss += d * (x - self.mean);
        }
    }
    fn sd(self) -> f64 {
        (self.ss / self.n as f64).sqrt()
    }
}

type Encoded = [f32; raw::N]; // Last slot is the (unscaled) residual, not the constant lead.
struct MomentsTable {
    cols: [Moments; raw::N],
}
impl MomentsTable {
    fn new() -> Self {
        Self {
            cols: [Moments::default(); raw::N],
        }
    }
    fn add(&mut self, h: usize, row: &Encoded) {
        if h < PREFIX && row[WIDTH].is_finite() {
            for (m, &x) in self.cols.iter_mut().zip(row) {
                m.add(x);
            }
        }
    }
}

struct Inputs {
    t: Field,
    rain: Field,
    rh: Field,
    u: Field,
    v: Field,
    g: Field,
    cloud: Field,
    p: Field,
    sw: Field,
    cape: Field,
}
impl Inputs {
    fn open(dir: &Path) -> Result<Self> {
        let models = |k| Field::open(dir, k, N_MODELS);
        Ok(Self {
            t: models("Z_T")?,
            rain: models("Z_P")?,
            rh: models("Z_RH")?,
            u: models("Z_U")?,
            v: models("Z_V")?,
            g: models("Z_G")?,
            cloud: models("Z_C")?,
            p: models("Z_PR")?,
            sw: Field::open(dir, "Z_SR", 1)?,
            cape: Field::open(dir, "Z_CAPE", 1)?,
        })
    }
    fn series(&mut self, k: usize, obs: &mut Field) -> Result<CitySeries> {
        let n = DAYS * 24;
        let mut city = CitySeries::new(date_start(open::START.parse()?), n).with_report_delay(24);
        let labels = obs.read(k, n)?;
        let t = self.t.read(k, n)?;
        let rain = self.rain.read(k, n)?;
        let rh = self.rh.read(k, n)?;
        let u = self.u.read(k, n)?;
        let v = self.v.read(k, n)?;
        let g = self.g.read(k, n)?;
        let c = self.cloud.read(k, n)?;
        let p = self.p.read(k, n)?;
        let sw = self.sw.read(k, n)?;
        let cape = self.cape.read(k, n)?;
        for h in 0..n {
            let j = h * N_MODELS;
            let icon = j + 2;
            city.obs[h].temp = labels[h * 10];
            city.temp[h][0].copy_from_slice(&t[j..j + N_MODELS]);
            city.precip[h][0].copy_from_slice(&rain[j..j + N_MODELS]);
            let row = &mut city.phys[h][0];
            // This separate export stores Cartesian m/s, relative humidity and m/s gusts.
            // CitySeries has the public API's km/h, degrees and dew-point temperature.
            let gamma = (rh[icon].clamp(1., 100.) / 100.).ln() + 17.625 * t[icon] / (243.04 + t[icon]);
            row[DEW] = 243.04 * gamma / (17.625 - gamma);
            row[CLOUD] = c[icon];
            row[GFS_CLOUD] = c[j + 1];
            row[WIND] = 3.6 * u[icon].hypot(v[icon]);
            row[WIND_DIR] = (-u[icon]).atan2(-v[icon]).to_degrees();
            row[GUST] = 3.6 * g[icon];
            row[PRESSURE] = p[icon];
            row[RADIATION] = sw[h];
            row[CAPE] = cape[h];
        }
        Ok(city)
    }
}

fn thousandths(x: f32) -> i16 {
    (1000. * x).round_ties_even().clamp(-32767., 32767.) as i16
}

/// Assemble a new binary artifact without ever mutating the historical teaching set.
pub fn prepare() -> Result<()> {
    let dir = outputs::input(Path::new(SOURCE), SOURCE)?;
    let out = outputs::artifact(Path::new("data/cache"), Path::new(OUTPUT))?;
    ensure!(!out.try_exists()?, "preserve the previous teaching set");
    let inv = Inventory::read(&dir)?;
    let mut obs = Field::open(&dir, "obs", 10)?;
    let sites = select(&inv, |i| obs.read(i, PREFIX))?;
    let stations = sites.len();
    ensure!(stations > 0, "no eligible remote sites");
    eprintln!("{stations} sites selected before scaling");
    let mut inputs = Inputs::open(&dir)?;
    let mut moments = MomentsTable::new();
    let mut cells = Vec::with_capacity(CELLS * stations);
    let mut labels = 0;
    for (s, site) in sites.iter().enumerate() {
        let station = inv.site(site.index);
        let series = inputs.series(site.index, &mut obs)?;
        let raw = Raw::new(&station, &series, None);
        for slot in 0..CELLS {
            let h = 3 * slot + site.phase;
            let mut row = [f32::NAN; raw::N];
            let y = raw.error(h, 0);
            if h >= WARM && y.is_finite() {
                row = raw.row(h, 0).context("label without any temperature guidance")?;
                row[WIDTH] = y;
                ensure!(!row.iter().any(|x| x.is_infinite()), "bad row {} hour {h}", site.id);
                moments.add(h, &row);
                labels += 1;
            }
            cells.push(row);
        }
        if s % 100 == 0 {
            eprintln!("prepared {} / {stations}", s + 1);
        }
    }
    let mut names = raw::names();
    ensure!(
        names.pop().as_deref() == Some("lead") && names.len() == WIDTH,
        "unexpected lead column"
    );
    let mut mean = Vec::with_capacity(WIDTH);
    let mut scale = Vec::with_capacity(WIDTH);
    for (j, c) in moments.cols[..WIDTH].iter().enumerate() {
        if c.n == 0 {
            ensure!(names[j] == INACTIVE, "no training values for {}", names[j]);
            mean.push(None);
            scale.push(None);
        } else {
            let s = (c.sd() + 1e-6) as f32;
            ensure!(s.is_finite() && s > 0., "invalid input scale");
            mean.push(Some(c.mean as f32));
            scale.push(Some(s));
        }
    }
    let unit = moments.cols[WIDTH].sd();
    ensure!(unit.is_finite() && unit > 0., "degenerate teaching labels");
    let separation = Separation {
        version: 1,
        sources: PRODUCTS.iter().map(|m| m.0.to_string()).collect(),
        fit_hours: PREFIX,
        guard_hours: GUARD,
        sites,
        labels,
        training_rows: moments.cols[WIDTH].n,
    };
    separation.validate(open::START, DAYS, stations)?;
    let meta = serde_json::json!({"first":open::START,"days":DAYS,"stations":stations,
        "inputs":names,"mean":mean,"scale":scale,"unit":unit,"separation":separation});
    let mut bytes = serde_json::to_vec(&meta)?;
    bytes.push(b'\n');
    bytes.reserve(cells.len() * raw::N * 2);
    for row in &cells {
        for j in 0..WIDTH {
            let val = if let (Some(m), Some(s)) = (mean[j], scale[j]) {
                if row[j].is_finite() {
                    thousandths(((row[j] - m) / s).clamp(-5., 5.))
                } else {
                    0
                }
            } else {
                0
            };
            bytes.extend(val.to_le_bytes());
        }
    }
    for row in &cells {
        let y = row[WIDTH];
        let val = if y.is_finite() {
            thousandths(y / unit as f32)
        } else {
            i16::MIN
        };
        bytes.extend(val.to_le_bytes());
    }
    drop(cells);
    outputs::write_once(&out, &bytes)?;
    eprintln!(
        "{labels} labels, {} rows for scaling, unit={unit:.8}, {} bytes",
        separation.training_rows,
        bytes.len()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn neither_nearby_sites_nor_future_silence_select_teachers() {
        let a = STATIONS[0];
        let inv = Inventory {
            nomes: vec!["near".into(), "far".into(), "sparse".into()],
            lat: vec![a.lat, -60., -60.],
            lon: vec![a.lon, -100., -101.],
            elev: vec![0.; 3],
        };
        for value in [f32::NAN, 99.] {
            let keep = select(&inv, |i| {
                assert_ne!(i, 0, "observations were read for a nearby station");
                let mut obs = vec![f32::NAN; (PREFIX + 400) * 10];
                obs[..(PREFIX / 2 - usize::from(i == 2)) * 10].fill(20.);
                obs[PREFIX * 10..].fill(value);
                Ok(obs)
            })
            .unwrap();
            assert_eq!(keep.len(), 1);
            assert_eq!(keep[0].index, 1);
            assert_eq!(keep[0].phase, 1);
            assert_eq!(keep[0].reports, PREFIX / 2);
        }
    }

    #[test]
    fn prefix_ends_before_any_future_observation() {
        let mut table = MomentsTable::new();
        let mut one = [1.; raw::N];
        table.add(WARM, &one);
        one[0] = 3.;
        one[WIDTH] = 5.;
        table.add(PREFIX - 1, &one);
        table.add(PREFIX, &[400.; raw::N]);
        one[0] = 200.;
        one[WIDTH] = f32::NAN;
        table.add(WARM + 1, &one);
        assert_eq!(table.cols[0].n, 2);
        assert_eq!(table.cols[0].mean, 2.);
        assert_eq!(table.cols[WIDTH].sd(), 2.);
        assert_eq!(thousandths(-200.), -32767);
        assert_eq!(thousandths(0.0025), 2);
    }

    #[test]
    fn history_has_enough_time_for_qc_and_report_latency() {
        let h = 400;
        let mut series = CitySeries::new(0, h + 1).with_report_delay(24);
        for i in 0..=h {
            series.temp[i][0].fill(10.);
            series.obs[i].temp = 11.;
        }
        let extract = |s: &CitySeries| Raw::new(&STATIONS[0], s, None).row(h, 0).unwrap().map(f32::to_bits);
        let expected = extract(&series);
        for o in &mut series.obs[h - 47..] {
            o.temp = 20.;
        }
        assert_eq!(expected, extract(&series));
        series.obs[h - 48].temp = 20.;
        assert_ne!(expected, extract(&series));
    }

    #[test]
    fn separation_header_does_not_accept_an_out_of_order_or_near_site() {
        let base = Station {
            lat: -60.,
            lon: -100.,
            ..STATIONS[0]
        };
        let entry = || Selected {
            index: 3,
            id: "one".into(),
            lat: base.lat,
            lon: base.lon,
            km: closest(&base),
            reports: PREFIX,
            phase: 0,
        };
        let mut audit = Separation {
            version: 1,
            sources: PRODUCTS.iter().map(|m| m.0.to_string()).collect(),
            fit_hours: PREFIX,
            guard_hours: GUARD,
            sites: vec![entry()],
            training_rows: 1,
            labels: 1,
        };
        audit.validate(open::START, DAYS, 1).unwrap();
        audit.sites.push(entry());
        assert!(audit.validate(open::START, DAYS, 2).is_err());
        audit.sites.pop();
        audit.sites[0].lat = STATIONS[0].lat;
        audit.sites[0].lon = STATIONS[0].lon;
        assert!(audit.validate(open::START, DAYS, 1).is_err());
    }
}
