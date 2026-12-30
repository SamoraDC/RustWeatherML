//! Independent reconstruction of the 40 existing tests, amendment 51v.
//! Standalone Rust. No project code, model fitting, file discovery or RNG.
use std::{
    env,
    f64::consts::PI,
    fs,
    io::{self, BufReader, Read},
};

const C: usize = 14;
const W: usize = 18;
const HOURS: usize = 168;
const L: usize = 3;
const DRAWS: usize = 4096;
const N: usize = 10;
const REF: usize = 0;
const PILOT: usize = 1;
const LOGISTIC: usize = 2;
const FULL: usize = 3;
const STATIC: usize = 4;
const MAG: usize = 5;
const OLD: usize = 6;
const RESIDUAL: usize = 7;
const V3: usize = 8;
const J1: usize = 9;
const VARIANTS: [&str; N] = [
    "lagged",
    "pilot",
    "logistic",
    "full",
    "static",
    "magnitude",
    "old",
    "residual",
    "v3",
    "J1",
];
const LOSS: [&str; 2] = ["mae", "crps"];
const Q: [f64; 2] = [1.2815515655446004, 1.959963984540054];
const LEVEL: [f64; 2] = [0.8, 0.95];
const IN_LAG: usize = 20;
const FIELDS: usize = 3 + 2 * IN_LAG;

// Integrate the Gaussian density by a positive series around the origin.
// Its value is erf(z/sqrt(2)). Beyond 9 the omitted tail is < 1e-18.
fn normal_loss(error: f64, sigma: f64) -> f64 {
    assert!(sigma > 0. && sigma.is_finite());
    let z = error.abs() / sigma;
    let g = (2. / PI).sqrt() * (-0.5 * z * z).exp();
    let mass = if z >= 9. {
        1.
    } else {
        let mut f = z;
        let mut sum = f;
        for j in 1..180 {
            f *= z * z / (2 * j + 1) as f64;
            sum += f;
            if f <= sum * 1e-17 {
                break;
            }
        }
        g * sum
    };
    error.abs() * mass + sigma * (g - 1. / PI.sqrt())
}

// For 18 full weeks the t density becomes cos(theta)^16 after setting
// t = sqrt(17) tan(theta). Integrate from theta to pi/2 by parts.
fn t_tail(t: f64) -> f64 {
    if t == 0. {
        return 0.5;
    } // Exactly equal mass on each side by symmetry.
    let theta = (t.abs() / 17f64.sqrt()).atan();
    let (s, c) = theta.sin_cos();
    let mut tail = PI / 2. - theta;
    let mut mass = PI;
    for n in (2..=16).step_by(2) {
        tail = ((n - 1) as f64 * tail - s * c.powi(n - 1)) / n as f64;
        mass *= (n - 1) as f64 / n as f64;
    }
    let p = (tail / mass).clamp(0., 0.5);
    if t < 0. {
        1. - p
    } else {
        p
    }
}
fn critical() -> f64 {
    let (mut lo, mut hi) = (0., 5.);
    for _ in 0..64 {
        let x = (lo + hi) / 2.;
        if t_tail(x) > 0.025 {
            lo = x
        } else {
            hi = x
        }
    }
    hi
}
fn quantile(sorted: &[f64], p: f64) -> f64 {
    let idx = (sorted.len() - 1) as f64 * p;
    let i = idx.floor() as usize;
    sorted[i] + idx.fract() * (sorted[idx.ceil() as usize] - sorted[i])
}
fn record(key: &str, v: f64) {
    assert!(v.is_finite(), "nonfinite {key}");
    println!("{key}\t{v:.17e}");
}

#[derive(Default, Clone, Copy)]
struct Sum {
    n: u32,
    loss: [[f64; N]; 2],
    squares: [f64; 2],
    hits: [u32; 2],
    signed: [f64; 2],
    covered: [[u32; 2]; 2],
    scores: [[f64; 2]; 2],
}
impl Sum {
    fn push(&mut self, a: &[f64; FIELDS], lag: usize) {
        let x = &a[3 + IN_LAG * lag..][..IN_LAG];
        let y = a[0];
        // A row with no observation still requires a usable forecast.
        assert!(a[1..3].iter().chain(&x[..4]).chain(&x[16..]).all(|v| v.is_finite()));
        assert!(x[1] > 0. && x[3] > 0. && x[2] == x[4]);
        for k in 0..6 {
            let score = x[5 + 2 * k];
            assert!(x[4 + 2 * k].is_finite());
            assert!(if y.is_nan() {
                score.is_nan()
            } else {
                score.is_finite() && score >= 0.
            });
        }
        assert!(x[18] <= x[16] && x[16] <= x[6] && x[6] <= x[17] && x[17] <= x[19]);
        if y.is_nan() {
            return;
        }
        assert!(y.is_finite());
        self.n += 1;
        for j in 0..N {
            let m = match j {
                REF => x[0],
                PILOT => x[2],
                V3 => a[1],
                J1 => a[2],
                _ => x[4 + (j - LOGISTIC) * 2],
            };
            let e = m - y;
            self.loss[0][j] += e.abs();
            if j < V3 {
                self.loss[1][j] += if j <= PILOT {
                    normal_loss(e, x[j * 2 + 1])
                } else {
                    x[5 + (j - LOGISTIC) * 2]
                };
            }
            if j == REF || j == FULL {
                let b = usize::from(j == FULL);
                self.squares[b] += e * e;
                self.hits[b] += u32::from(e.abs() <= 1.);
                self.signed[b] += e;
                for k in 0..2 {
                    let (lo, hi) = if j == REF {
                        (m - Q[k] * x[1], m + Q[k] * x[1])
                    } else {
                        (x[16 + 2 * k], x[17 + 2 * k])
                    };
                    self.covered[b][k] += u32::from((lo..=hi).contains(&y));
                    let miss = (lo - y).max(y - hi).max(0.);
                    self.scores[b][k] += hi - lo + 2. * miss / (1. - LEVEL[k]);
                }
            }
        }
    }
    fn add(&mut self, t: &Self) {
        self.n += t.n;
        for k in 0..2 {
            for j in 0..N {
                self.loss[k][j] += t.loss[k][j];
            }
            self.squares[k] += t.squares[k];
            self.hits[k] += t.hits[k];
            self.signed[k] += t.signed[k];
            for l in 0..2 {
                self.covered[k][l] += t.covered[k][l];
                self.scores[k][l] += t.scores[k][l];
            }
        }
    }
}
type Grid = Vec<[Sum; W]>;
fn empty() -> Grid {
    vec![[Sum::default(); W]; C]
}
fn sum_weeks(weeks: &[Sum]) -> Sum {
    let mut sum = Sum::default();
    for t in weeks {
        sum.add(t)
    }
    assert!(sum.n > 0);
    sum
}
fn reduction(before: f64, after: f64) -> f64 {
    assert!(before > 0. && after >= 0.);
    100. * (before - after) / before
}
fn gain(total: &[Sum], loss: usize, baseline: usize, challenger: usize) -> f64 {
    assert!(!total.is_empty());
    total
        .iter()
        .map(|t| reduction(t.loss[loss][baseline], t.loss[loss][challenger]))
        .sum::<f64>()
        / total.len() as f64
}

#[derive(Default)]
struct Paired {
    effect: f64,
    lower: f64,
    boot: f64,
    p: f64,
    city: [f64; C],
    week: [f64; W],
    br: f64,
    lead: [f64; 3],
    pilot: f64,
    logistic: f64,
    simple: f64,
    ablation: f64,
    old: f64,
    residual: f64,
    delay: f64,
}
fn bootstrap(grid: &Grid, k: usize, draws: &[u8]) -> [f64; 2] {
    assert_eq!(draws.len(), DRAWS * W);
    let mut v = Vec::with_capacity(DRAWS);
    for weights in draws.chunks_exact(W) {
        assert_eq!(weights.iter().map(|&w| usize::from(w)).sum::<usize>(), W);
        let mut sum = 0.;
        for weeks in grid {
            let (mut u, mut z) = (0., 0.);
            for (w, row) in weights.iter().zip(weeks) {
                u += f64::from(*w) * row.loss[k][REF];
                z += f64::from(*w) * row.loss[k][FULL];
            }
            sum += reduction(u, z);
        }
        v.push(sum / C as f64);
    }
    v.sort_unstable_by(f64::total_cmp);
    [quantile(&v, 0.025), quantile(&v, 0.975)]
}
fn inference(grid: &Grid, by_lead: &[Grid; L], delay: &[Sum], total: &[Sum], k: usize, draws: &[u8]) -> Paired {
    let loss = LOSS[k];
    let boot = bootstrap(grid, k, draws);
    let mut u = Paired {
        effect: gain(total, k, REF, FULL),
        br: gain(&total[..4], k, REF, FULL),
        delay: gain(delay, k, REF, FULL),
        pilot: gain(total, k, PILOT, FULL),
        logistic: gain(total, k, LOGISTIC, FULL),
        simple: gain(total, k, STATIC, FULL),
        ablation: gain(total, k, MAG, FULL),
        old: gain(total, k, STATIC, OLD),
        residual: gain(total, k, LOGISTIC, RESIDUAL),
        boot: boot[0],
        ..Default::default()
    };
    let mut influence = [0.; W];
    for (i, weeks) in grid.iter().enumerate() {
        let x = total[i].loss[k][REF];
        let y = total[i].loss[k][FULL];
        u.city[i] = reduction(x, y);
        record(&format!("primary.{loss}.all.by_city.{i}"), u.city[i]);
        for (j, t) in weeks.iter().enumerate() {
            let a = t.loss[k][REF];
            let b = t.loss[k][FULL];
            let weight = 100. * W as f64 / (C as f64 * x);
            u.week[j] += weight * (a - b);
            influence[j] += weight * (a * y / x - b);
        }
    }
    for (i, &v) in u.week.iter().enumerate() {
        record(&format!("primary.{loss}.all.by_week.{i}"), v);
    }
    let sq = influence.iter().map(|z| z * z).sum::<f64>();
    let se = (sq / (W * (W - 1)) as f64).sqrt();
    let crit = critical();
    u.lower = u.effect - crit * se;
    u.p = if se > 0. {
        t_tail(u.effect / se)
    } else {
        f64::from(u8::from(u.effect <= 0.))
    };
    for (key, value) in [
        ("gain", u.effect),
        ("ci.0", u.lower),
        ("ci.1", u.effect + crit * se),
        ("se", se),
        ("p", u.p),
        ("bootstrap.0", boot[0]),
        ("bootstrap.1", boot[1]),
        ("valid_draws", DRAWS as f64),
    ] {
        record(&format!("primary.{loss}.all.{key}"), value);
    }
    for (l, cells) in by_lead.iter().enumerate() {
        let sums: Vec<_> = cells.iter().map(|w| sum_weeks(w)).collect();
        u.lead[l] = gain(&sums, k, REF, FULL);
        record(&format!("primary.{loss}.lead.{l}.all.gain"), u.lead[l]);
    }
    record(&format!("primary.{loss}.br.gain"), u.br);
    record(&format!("primary.{loss}.other.gain"), gain(&total[4..], k, REF, FULL));
    record(&format!("delayed.{loss}.all.gain"), u.delay);
    for j in PILOT..if k == 0 { N } else { V3 } {
        if j != FULL {
            record(
                &format!("comparisons.{}.{loss}.all.gain", VARIANTS[j]),
                gain(total, k, j, FULL),
            );
        }
    }
    record(&format!("placebo_old.{loss}.all.gain"), u.old);
    record(&format!("placebo_residual.{loss}.all.gain"), u.residual);
    u
}

#[derive(Default)]
struct Joint {
    v3: f64,
    j1: f64,
    complete: bool,
    rmse: [f64; 2],
    hits: [f64; 2],
    coverage: [[f64; 2]; 2],
    scores: [[f64; 2]; 2],
}
fn summarize(total: &[Sum]) -> Joint {
    let mut v = Joint {
        v3: gain(total, 0, V3, FULL),
        j1: gain(total, 0, J1, FULL),
        complete: true,
        ..Default::default()
    };
    for (b, j) in [REF, FULL].into_iter().enumerate() {
        let name = VARIANTS[j];
        let mut avg = [0.; 3];
        let mut bias = 0.;
        for t in total {
            let n = f64::from(t.n);
            let d = n * C as f64;
            v.rmse[b] += (t.squares[b] / n).sqrt() / C as f64;
            v.hits[b] += f64::from(t.hits[b]) / d;
            bias += t.signed[b] / d;
            for k in 0..2 {
                avg[k] += t.loss[k][j] / d;
                v.coverage[b][k] += f64::from(t.covered[b][k]) / d;
                v.scores[b][k] += t.scores[b][k] / d;
            }
        }
        for (key, value) in [
            ("mae", avg[0]),
            ("crps", avg[1]),
            ("bias", bias),
            ("rmse", v.rmse[b]),
            ("within_one", v.hits[b]),
        ] {
            record(&format!("metrics.{name}.{key}"), value);
        }
        for (k, level) in [80, 95].into_iter().enumerate() {
            record(&format!("metrics.{name}.p{level}.coverage"), v.coverage[b][k]);
            record(&format!("metrics.{name}.p{level}.score"), v.scores[b][k]);
        }
    }
    v
}
fn agreement(a: &[f64], b: &[f64]) -> usize {
    a.iter().zip(b).filter(|(u, v)| **u > 0. && **v > 0.).count()
}
fn decide(u: &[Paired; 2], v: &Joint) -> Vec<(String, bool)> {
    let mut checks = Vec::new();
    for (name, z) in LOSS.iter().zip(u) {
        for (key, ok) in [
            ("minimum", z.effect >= 0.5),
            ("student", z.lower > 0.),
            ("bootstrap", z.boot > 0.),
            ("cities", z.city.iter().filter(|&&x| x > 0.).count() >= 10),
            ("weeks", z.week.iter().filter(|&&x| x > 0.).count() >= 12),
            ("br", z.br > 0.),
            ("each_lead", z.lead.iter().all(|&x| x > 0.)),
            ("pilot", z.pilot > 0.),
            ("logistic", z.logistic > 0.),
            ("static", z.simple > 0.),
            ("magnitude", z.ablation > 0.),
            ("no_old_gain", z.old <= 0.),
            ("no_residual_gain", z.residual <= 0.),
            ("delayed", z.delay >= 0.),
        ] {
            checks.push((format!("{name}.{key}"), ok))
        }
    }
    for (key, ok) in [
        ("p_threshold", u.iter().all(|z| z.p < 0.01)),
        ("both_in_ten_cities", agreement(&u[0].city, &u[1].city) >= 10),
        ("both_in_twelve_weeks", agreement(&u[0].week, &u[1].week) >= 12),
        ("v3", v.v3 >= 0.5),
        ("J1", v.j1 >= 0.),
        ("complete", v.complete),
        ("rmse", v.rmse[1] <= v.rmse[0]),
        ("within_one", v.hits[1] >= v.hits[0]),
    ] {
        checks.push((format!("joint.{key}"), ok))
    }
    for (k, level) in LEVEL.iter().enumerate() {
        let p = [80, 95][k];
        checks.push((format!("joint.p{p}_score"), v.scores[1][k] <= v.scores[0][k]));
        checks.push((
            format!("joint.p{p}_coverage"),
            (v.coverage[1][k] - level).abs() <= (v.coverage[0][k] - level).abs(),
        ));
    }
    assert_eq!(checks.len(), 40);
    checks
}
fn cells(by_lead: &[Grid; L]) {
    for (l, grid) in by_lead.iter().enumerate() {
        for (i, weeks) in grid.iter().enumerate() {
            let t = sum_weeks(weeks);
            let n = f64::from(t.n);
            let label = format!("cell.{i}.{l}");
            record(&format!("{label}.pairs"), n);
            for j in [REF, FULL, J1, V3] {
                record(&format!("{label}.{}.mae", VARIANTS[j]), t.loss[0][j] / n);
            }
            for (b, j) in [REF, FULL].into_iter().enumerate() {
                let root = format!("{label}.{}", VARIANTS[j]);
                record(&format!("{root}.crps"), t.loss[1][j] / n);
                record(&format!("{root}.bias"), t.signed[b] / n);
                record(&format!("{root}.rmse"), (t.squares[b] / n).sqrt());
                record(&format!("{root}.within_one"), f64::from(t.hits[b]) / n);
                record(&format!("{root}.p80"), f64::from(t.covered[b][0]) / n);
                record(&format!("{root}.p95"), f64::from(t.covered[b][1]) / n);
            }
        }
    }
}
fn run(stream: &mut impl Read, draws: &[u8]) -> io::Result<()> {
    let mut grid = empty();
    let mut delayed = empty();
    let mut by_lead = [empty(), empty(), empty()];
    let mut bytes = [0u8; FIELDS * 8];
    for i in 0..C {
        for h in 0..W * HOURS {
            let mut first = 0.;
            let week = h / HOURS;
            for (l, t) in by_lead.iter_mut().enumerate() {
                stream.read_exact(&mut bytes)?;
                let row = std::array::from_fn(|p| f64::from_le_bytes(bytes[8 * p..8 * p + 8].try_into().unwrap()));
                if l == 0 {
                    first = row[0]
                } else {
                    assert!(
                        first == row[0] || first.is_nan() && row[0].is_nan(),
                        "different thermometers"
                    );
                }
                grid[i][week].push(&row, 0);
                delayed[i][week].push(&row, 1);
                t[i][week].push(&row, 0);
            }
        }
    }
    assert_eq!(stream.read(&mut bytes[..1])?, 0, "trailing inputs");
    let totals: Vec<_> = grid.iter().map(|w| sum_weeks(w)).collect();
    let later: Vec<_> = delayed.iter().map(|w| sum_weeks(w)).collect();
    let count = totals.iter().map(|t| t.n).sum::<u32>();
    for name in ["lagged", "full"] {
        record(&format!("metrics.{name}.pairs"), f64::from(count));
    }
    let u = std::array::from_fn(|k| inference(&grid, &by_lead, &later, &totals, k, draws));
    let v = summarize(&totals);
    let checks = decide(&u, &v);
    record("decision_gate.both_cities", agreement(&u[0].city, &u[1].city) as f64);
    record("decision_gate.both_weeks", agreement(&u[0].week, &u[1].week) as f64);
    record("decision_gate.p_joint", u[0].p.max(u[1].p));
    for (key, ok) in &checks {
        record(&format!("decision_gate.checks.{key}"), f64::from(u8::from(*ok)));
    }
    record("screen_only", f64::from(u8::from(checks.iter().all(|(_, ok)| *ok))));
    cells(&by_lead);
    Ok(())
}
fn main() -> io::Result<()> {
    let mut args = env::args().skip(1);
    let arg = args.next().unwrap();
    assert!(args.next().is_none());
    if arg == "reference" {
        for j in -1000..=1000 {
            let z = f64::from(j) / 50.;
            println!("{z}\t{:.17e}\t{:.17e}", normal_loss(z, 1.), t_tail(z));
        }
        return Ok(());
    }
    let data = fs::read(arg)?;
    run(&mut BufReader::new(io::stdin().lock()), &data)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn passing() -> ([Paired; 2], Joint) {
        let u = std::array::from_fn(|_| Paired {
            effect: 0.5,
            lower: 0.01,
            boot: 0.01,
            city: [1.; C],
            week: [1.; W],
            br: 1.,
            lead: [1.; 3],
            pilot: 1.,
            logistic: 1.,
            simple: 1.,
            ablation: 1.,
            ..Default::default()
        });
        let v = Joint {
            complete: true,
            v3: 0.5,
            ..Default::default()
        };
        (u, v)
    }
    fn fail(u: &[Paired; 2], v: &Joint) -> Vec<String> {
        decide(u, v)
            .into_iter()
            .filter(|(_, ok)| !*ok)
            .map(|(s, _)| s)
            .collect()
    }
    #[test]
    fn separate_success_is_not_joint() {
        let (mut u, v) = passing();
        u[0].city[..4].fill(-1.);
        u[1].city[10..].fill(-1.);
        u[0].week[..6].fill(-1.);
        u[1].week[12..].fill(-1.);
        assert_eq!(fail(&u, &v), ["joint.both_in_ten_cities", "joint.both_in_twelve_weeks"]);
        u[1].city = u[0].city;
        u[1].week = u[0].week;
        assert!(fail(&u, &v).is_empty());
    }
    #[test]
    fn boundaries() {
        let (mut u, mut v) = passing();
        assert!(fail(&u, &v).is_empty());
        u[0].lower = 0.;
        u[1].boot = 0.;
        u[1].p = 0.01;
        u[0].lead[2] = 0.;
        u[1].br = 0.;
        assert_eq!(
            fail(&u, &v),
            [
                "mae.student",
                "mae.each_lead",
                "crps.bootstrap",
                "crps.br",
                "joint.p_threshold"
            ]
        );
        u[1].p = 0.009;
        u[0].lead[2] = 1.;
        u[1].br = 1.;
        u[0].lower = 1.;
        u[1].boot = 1.;
        v.complete = false;
        v.scores[1][0] = 1.;
        v.coverage[1][1] = 2.;
        v.j1 = -1e-14;
        assert_eq!(
            fail(&u, &v),
            ["joint.J1", "joint.complete", "joint.p80_score", "joint.p95_coverage"]
        );
    }
    #[test]
    fn numbers() {
        assert!((critical() - 2.10981557783318).abs() < 1e-10);
        assert!(t_tail(0.) == 0.5);
        assert!((t_tail(1.) + t_tail(-1.) - 1.).abs() < 1e-15);
        assert!((normal_loss(0., 1.) - (2f64.sqrt() - 1.) / PI.sqrt()).abs() < 1e-14);
        let a: Vec<_> = (0..DRAWS).map(|i| i as f64).collect();
        assert_eq!(quantile(&a, 0.025), 102.375);
        assert_eq!(quantile(&a, 0.975), 3992.625);
    }
    #[test]
    fn missing_temperature_never_masks_absent_prediction() {
        let mut a = [1.; FIELDS];
        a[0] = f64::NAN;
        for j in 0..6 {
            a[3 + 5 + 2 * j] = f64::NAN;
        }
        let mut z = Sum::default();
        z.push(&a, 0);
        assert_eq!(z.n, 0);
        a[3 + 6] = f64::NAN;
        assert!(std::panic::catch_unwind(|| Sum::default().push(&a, 0)).is_err());
    }
    #[test]
    fn clocks_and_size() {
        let r = vec![0; FIELDS * 8];
        assert!(std::panic::catch_unwind(|| run(&mut r.as_slice(), &[])).is_err());
        assert!(run(&mut [0u8; 7].as_slice(), &[]).is_err());
    }
}
