//! Fixed study protocol for the directed transport learner.
//! Nominal replay only. A held-out label cannot enter an upstream trace.
//! Separate commands permit hashing the design and coefficients before the test.
use super::{Archive, Model as Local, Variant as LocalArm, FIT, HISTORY, OCT};
use anyhow::{ensure, Context, Result};
use front_transport::{Clock, Evidence, Field, Forecast, Model, Reading, Source, Trace, Variant, X, Z};
use rust_weather_ml::{models::nowcast::Nowcast, stations::STATIONS, training::outputs};
use serde::Deserialize;
use std::{
    fs,
    io::Write,
    path::{Path, PathBuf},
};

const KINDS: [Variant; 4] = [Variant::Directed, Variant::Radial, Variant::Permuted, Variant::Old];
const YEAR: usize = 365 * 24;
const SITES: usize = 51;
const CITIES: usize = 4;
const FIRST: [usize; 3] = [84 * 24, 140 * 24, 196 * 24];
const TEST: usize = 13 * 168;
const PREFIX: usize = 31 * 24; // Jan 1 to Feb 1, 2025

#[derive(Deserialize)]
struct Inventory {
    sites: Vec<Peer>,
    counts: Vec<usize>,
}
#[derive(Deserialize)]
struct Peer {
    id: String,
    lat: f64,
    lon: f64,
    targets: Vec<usize>,
}

struct Data {
    folder: PathBuf,
    inventory: Inventory,
    sensors: [Vec<Trace>; 2],
    target: Vec<Trace>,
}

fn position(lat: f64, lon: f64, a: f64, b: f64) -> (f64, f64) {
    // Great-circle length and bearing in the tangent plane at the target.
    let (x, y, d) = (lat.to_radians(), a.to_radians(), (b - lon).to_radians());
    let r = 6371. * (x.sin() * y.sin() + x.cos() * y.cos() * d.cos()).clamp(-1., 1.).acos();
    let bearing = (y.cos() * d.sin()).atan2(x.cos() * y.sin() - x.sin() * y.cos() * d.cos());
    (r * bearing.sin(), r * bearing.cos())
}

impl Data {
    fn load(root: &Path, cities: &[Archive]) -> Result<Self> {
        let folder = root.join("h49");
        let inventory: Inventory = serde_json::from_slice(&fs::read(folder.join("inventory.json"))?)?;
        ensure!(inventory.sites.len() == SITES && inventory.counts == [16, 27, 22, 23]);
        ensure!(inventory.sites.windows(2).all(|w| w[0].id < w[1].id));
        let buf = fs::read(folder.join("peers.f32"))?;
        ensure!(buf.len() == 4 * YEAR * SITES);
        let mut sensors = [Vec::new(), Vec::new()];
        let first = cities[0].first;
        let rows = |x: f32| x.is_finite().then(|| f64::from(x));
        for (i, bytes) in buf.chunks_exact(YEAR * 4).enumerate() {
            let series: Vec<_> = bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&b| rows(f32::from_le_bytes(b)))
                .collect();
            for (j, collection) in sensors.iter_mut().enumerate() {
                collection.push(Trace::nominal(
                    1000 + i as u32,
                    first - PREFIX as i64,
                    (j + 2) as u8,
                    &series,
                )?);
            }
        }
        let mut target = Vec::new();
        for c in &cities[..CITIES] {
            ensure!(c.first == first && c.id as usize == target.len());
            let y = c.y[..YEAR - PREFIX].iter().copied().map(rows).collect::<Vec<_>>();
            target.push(Trace::nominal(c.id, first, 1, &y)?);
        }
        Ok(Self {
            folder,
            inventory,
            sensors,
            target,
        })
    }
    fn peers(&self, i: usize, lag: u8) -> Vec<Source<'_>> {
        let city = STATIONS[i];
        self.inventory
            .sites
            .iter()
            .enumerate()
            .filter(|(_, s)| s.targets.contains(&i))
            .map(|(j, s)| {
                let (east, north) = position(city.lat, city.lon, s.lat, s.lon);
                Source {
                    trace: &self.sensors[usize::from(lag - 2)][j],
                    east,
                    north,
                }
            })
            .collect()
    }
    fn field(&self, i: usize, v: Variant, lag: u8) -> Result<Field<'_>> {
        let peers = self.peers(i, lag);
        ensure!(peers.len() == self.inventory.counts[i]);
        Ok(Field::research(&self.target[i], &peers, v)?)
    }
    fn write(&self, name: &str, bytes: &[u8]) -> Result<()> {
        outputs::write_once(&self.folder.join(name), bytes)
    }
}

fn oof_name(begin: usize, h: usize) -> String {
    format!("base-{}-{h}.bin", begin / 24)
}
fn prior(cities: &[Archive], data: &Data, start: usize) -> Result<()> {
    ensure!(FIRST.contains(&start), "unregistered expanding fold");
    let until = start - 168;
    for h in 1..=6 {
        let name = oof_name(start, h);
        ensure!(!data.folder.join(&name).try_exists()?, "preserve completed fit");
        let mut rows = vec![];
        for a in cities {
            for j in HISTORY - 1..until - h - 1 {
                let t = j + h + 1;
                ensure!(t < until);
                if !a.y[j].is_finite() {
                    continue;
                }
                let Some(y) = a.report(t) else {
                    continue;
                };
                rows.push(a.frame(j + 1, j, t).nominal(LocalArm::Full, None)?.label(y)?);
            }
        }
        let (m, stats) = Local::fit(&rows, cities[0].first + until as i64 + 1)?;
        let buf = m.to_bytes();
        ensure!(Local::from_bytes(&buf)?.to_bytes() == buf);
        data.write(&name, &buf)?;
        eprintln!(
            "prefix day {}, +{h}h, {} pairs, {} steps, {:.8} to {:.8}",
            start / 24,
            rows.len(),
            stats.iterations,
            stats.initial_objective,
            stats.final_objective
        );
    }
    Ok(())
}

fn models(root: &Path, first: i64, begin: usize) -> Result<Vec<Local>> {
    let mut models = vec![];
    for h in 1..=6 {
        let path = if begin == OCT {
            root.join(format!("bridge/gap{}-Full.bin", h + 1))
        } else {
            root.join("h49").join(oof_name(begin, h))
        };
        let m = Local::from_bytes(&fs::read(&path).with_context(|| path.display().to_string())?)?;
        ensure!(
            m.gap() as usize == h + 1
                && m.variant() == LocalArm::Full
                && m.trained_before() == first + (begin - 168) as i64 + 1
        );
        models.push(m);
    }
    Ok(models)
}

fn eligible(a: &Archive, issue: usize, h: usize) -> bool {
    a.y[issue - 1].is_finite() && a.y[issue + h].is_finite()
}
fn save_design(buf: &mut Vec<u8>, e: &Evidence, m: f64, s: f64, y: f64) {
    let mut write = |x: f64| buf.extend(x.to_le_bytes());
    for x in [
        f64::from(e.station()),
        e.issued() as f64,
        e.valid() as f64,
        m,
        s,
        y,
        e.active_paths() as f64,
    ] {
        write(x);
    }
    for &v in e.location_features().iter().chain(e.spread_features()) {
        write(v);
    }
}

fn fit(root: &Path, cities: &[Archive], data: &Data, arm: Variant) -> Result<()> {
    let name = format!("model-{arm:?}.bin");
    ensure!(!data.folder.join(&name).try_exists()?, "would refit {name}");
    let mut samples = Vec::new();
    let mut design = Vec::new();
    let first = cities[0].first;
    for (fold, &begin) in FIRST.iter().enumerate() {
        let until = FIRST.get(fold + 1).copied().unwrap_or(FIT);
        let anchors = models(root, first, begin)?;
        for a in &cities[..CITIES] {
            let field = data.field(a.id as usize, arm, 2)?;
            for issue in begin..until {
                for h in 1..=6 {
                    let t = issue + h;
                    if t >= FIT || !eligible(a, issue, h) {
                        continue;
                    }
                    let input = a.frame(issue, issue - 1, t);
                    let local = anchors[h - 1].predict(&input.nominal(LocalArm::Full, None)?)?;
                    let evidence = field.evidence(first + issue as i64, h as u8)?;
                    let case = evidence.nominal(local.celsius, local.scale)?;
                    let y = a.report(t).context("missing target")?;
                    save_design(&mut design, &evidence, local.celsius, local.scale, y.celsius);
                    samples.push(case.label(
                        a.id,
                        Reading {
                            valid: y.valid,
                            received: y.received,
                            celsius: y.celsius,
                        },
                    )?);
                }
            }
        }
    }
    ensure!(design.len() == samples.len() * (7 + X + Z) * 8);
    data.write(&format!("fit-{arm:?}.f64"), &design)?;
    let (m, diag) = Model::fit(&samples, first + FIT as i64)?;
    ensure!(diag.groups == 24 && m.variant() == arm && m.clock() == Clock::Nominal);
    ensure!(diag.final_loss <= diag.initial_loss && diag.gap.is_finite());
    let encoded = m.to_bytes();
    ensure!(Model::from_bytes(&encoded)?.to_bytes() == encoded);
    let report = serde_json::json!({"variant":format!("{arm:?}"),"groups":diag.groups,"n":diag.examples,
        "steps":diag.steps,"loss0":diag.initial_loss,"loss":diag.final_loss,"gap":diag.gap,
        "location":m.location_weights(),"spread":m.scale_weights()});
    data.write(&format!("model-{arm:?}.json"), &serde_json::to_vec_pretty(&report)?)?;
    data.write(&name, &encoded)?;
    eprintln!(
        "fitted {arm:?} {} examples, gap {:.8}, {} steps",
        samples.len(),
        diag.gap,
        diag.steps
    );
    Ok(())
}

fn predict(root: &Path, cities: &[Archive], data: &Data, reference: &Nowcast) -> Result<()> {
    let first = cities[0].first;
    let anchors = models(root, first, OCT)?;
    let mut tuners = vec![];
    for arm in KINDS {
        let m = Model::from_bytes(&fs::read(data.folder.join(format!("model-{arm:?}.bin")))?)?;
        ensure!(m.clock() == Clock::Nominal && m.variant() == arm && m.trained_before() == first + FIT as i64);
        tuners.push(m);
    }
    ensure!(
        !data.folder.join("decisions.csv").try_exists()?,
        "preserve prior evaluation"
    );
    let mut frames: [Vec<u8>; 5] = std::array::from_fn(|_| Vec::new());
    let mut removal = Vec::new();
    let mut out = Vec::new();
    writeln!(out,"city,issue,hour,truth,last,j1,five,five_sd,local,local_sd,directed,directed_sd,radial,radial_sd,permuted,permuted_sd,old,old_sd,lag3,lag3_sd,paths")?;
    let mut count = 0;
    for a in &cities[..CITIES] {
        let i = a.id as usize;
        let sources = data.peers(i, 2);
        let fields = KINDS.iter().map(|&v| data.field(i, v, 2)).collect::<Result<Vec<_>>>()?;
        let slow = data.field(i, Variant::Directed, 3)?;
        for issue in OCT..OCT + TEST {
            let j = issue - 1;
            let now = first + issue as i64;
            for h in 1..=6 {
                let t = issue + h;
                ensure!(t < YEAR - PREFIX);
                if !eligible(a, issue, h) {
                    continue;
                }
                let input = a.frame(issue, j, t);
                let local = anchors[h - 1].predict(&input.nominal(LocalArm::Full, None)?)?;
                let (m, s) = (local.celsius, local.scale);
                let (adjust, ratio) = reference.after(&a.clock.errors, j, a.clock.solar[j], h + 1);
                let base = f64::from(a.mean[t]) + f64::from(adjust);
                let uncertainty = a.sd[t] * f64::from(ratio);
                let y = f64::from(a.y[t]);
                write!(
                    out,
                    "{i},{issue},{h},{y},{},{},{base},{uncertainty},{m},{s}",
                    f64::from(a.y[j]),
                    f64::from(a.mean[t])
                )?;
                let infer = |k: usize, ev: Evidence| -> Result<Forecast> {
                    let p = tuners[k].predict(&ev.nominal(m, s)?)?;
                    ensure!(p.valid == now + h as i64 && p.issue == now && p.station == a.id);
                    ensure!(
                        (p.celsius - m).abs() <= 2.5 + 1e-10 && (0.65 - 1e-10..=1.35 + 1e-10).contains(&(p.scale / s))
                    );
                    if p.active_paths == 0 {
                        ensure!(p.celsius == m && p.scale == s);
                    }
                    Ok(p)
                };
                let mut active = 0;
                for (k, f) in fields.iter().chain([&slow]).enumerate() {
                    let ev = f.evidence(now, h as u8)?;
                    let p = infer(k % 4, ev)?;
                    save_design(&mut frames[k], &ev, m, s, y);
                    write!(out, ",{},{}", p.celsius, p.scale)?;
                    if k == 0 {
                        active = p.active_paths;
                    }
                }
                writeln!(out, ",{active}")?;
                for peer in &sources {
                    let p = infer(0, fields[0].without(now, h as u8, peer.trace.id())?)?;
                    for val in [count as f64, f64::from(peer.trace.id() - 1000), p.celsius, p.scale] {
                        removal.extend(val.to_le_bytes());
                    }
                }
                count += 1;
            }
        }
        eprintln!("computed {} issues by target, through site {i}", count);
    }
    for (k, name) in ["Directed", "Radial", "Permuted", "Old", "Lag3"].iter().enumerate() {
        ensure!(frames[k].len() == count * (X + Z + 7) * 8);
        data.write(&format!("test-{name}.f64"), &frames[k])?;
    }
    data.write("delete.f64", &removal)?;
    data.write("decisions.csv", &out)?;
    Ok(())
}

pub(super) fn run(mode: &str, cities: &[Archive], reference: &Nowcast, root: &Path) -> Result<()> {
    let data = Data::load(root, cities)?;
    match mode {
        "field-base" => {
            let day = std::env::args()
                .nth(2)
                .context("need a starting day")?
                .parse::<usize>()?;
            ensure!([84, 140, 196].contains(&day));
            prior(cities, &data, day * 24)
        }
        "field-learn" => {
            let k = std::env::args()
                .nth(2)
                .context("need a variant index")?
                .parse::<usize>()?;
            fit(root, cities, &data, *KINDS.get(k).context("invalid arm")?)
        }
        "field-evaluate" => predict(root, cities, &data, reference),
        _ => anyhow::bail!("unknown field action"),
    }
}
