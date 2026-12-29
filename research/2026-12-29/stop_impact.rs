//! 51x. Upper/lower impact of the training stopping rule on equal-station CRPS.
//! No fitting, predictions, output weights or evaluation-time updates. Standalone
//! rustc binary using std and the existing closed forms for tent integrals.
#![forbid(unsafe_code)]
use std::{
    env,
    f64::consts::PI,
    fs::File,
    io::{self, BufReader, Read, Seek, SeekFrom},
    path::Path,
};

const CELLS: usize = 20;
const EDGES: usize = CELLS - 1;
const K: usize = 26;
const DIM: usize = K * EDGES;
const RIDGE: f64 = 0.001;
const START: usize = 1_738_368_000 / 3600;
const FIT: usize = 232 * 24;
const TEST: usize = 239 * 24;
const END: usize = 365 * 24;
const ARITY: usize = 49;
const NAMES:&str="constant lead lead2 uncertainty dispersion incomplete stretch cloud shortwave calm dry missing_physics abs_teacher abs_members abs_analog teacher members analog skew aifs teacher_lead teacher_dispersion teacher_cloud teacher_shortwave members_dry analog_calm";

type Flux = [f64; EDGES];
type Profile = [f64; CELLS];
#[path = "../../crates/probability-flux/src/risk.rs"]
mod risk;

// Frozen normal CRPS calculation of the independent verifier, verdict.rs.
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

fn reader(path: &Path, n: usize) -> io::Result<BufReader<File>> {
    let f = File::open(path)?;
    assert!(
        f.metadata()?.is_file() && f.metadata()?.len() == n as u64,
        "unexpected size for {}",
        path.display()
    );
    Ok(BufReader::new(f))
}

fn doubles<const N: usize>(f: &mut impl Read) -> io::Result<[f64; N]> {
    let mut a = [0.; N];
    for v in &mut a {
        let mut b = [0; 8];
        f.read_exact(&mut b)?;
        *v = f64::from_le_bytes(b);
        assert!(!v.is_infinite());
    }
    Ok(a)
}

fn eof(r: &mut impl Read) -> io::Result<()> {
    let mut b = [0u8; 1];
    assert_eq!(r.read(&mut b)?, 0, "trailing bytes");
    Ok(())
}

fn load_z(dir: &Path, rows: usize) -> io::Result<Vec<f64>> {
    let mut f = BufReader::new(File::open(dir.join("full.flux"))?);
    let mut hdr = [0; 27];
    f.read_exact(&mut hdr)?;
    assert_eq!(&hdr[..8], b"PRBFLX01");
    assert_eq!(hdr[8..11], [1, CELLS as u8, K as u8]);
    assert_eq!(u64::from_le_bytes(hdr[11..19].try_into().unwrap()), rows as u64);
    assert_eq!(
        i64::from_le_bytes(hdr[19..].try_into().unwrap()),
        (START + FIT + 24) as i64
    );
    let mut x = vec![0.; DIM];
    let mut mass = 0.;
    assert_eq!(NAMES.split_whitespace().count(), K);
    for (k, name) in NAMES.split_whitespace().enumerate() {
        let mut b = [0];
        f.read_exact(&mut b)?;
        assert_eq!(usize::from(b[0]), name.len());
        let mut bytes = vec![0; name.len()];
        f.read_exact(&mut bytes)?;
        assert_eq!(bytes, name.as_bytes());
        let a = doubles::<CELLS>(&mut f)?;
        assert!(risk::dot(&a, &[1.; CELLS]).abs() < 1e-10);
        mass += a.iter().fold(0_f64, |m, y| m.max(y.abs()));
        let v = risk::flux(&a);
        for j in 0..EDGES {
            x[j * K + k] = v[j];
        }
    }
    assert!(mass <= 0.9 + 1e-10);
    eof(&mut f)?;
    Ok(x)
}

#[derive(Default)]
struct Sample {
    n: usize,
    base: f64,
    reference: f64,
    linear: [[f64; EDGES]; K],
    gram: [[f64; K]; K],
}

impl Sample {
    fn add(&mut self, row: &[f64; ARITY], y: f64, ref_loss: f64) {
        let scale = row[22] * (3_f64.sqrt() / PI);
        let z = (y - row[21]) / scale;
        let rank = 1. / (1. + (-z).exp());
        // Logistic tails. log(1+exp(z))+log(1+exp(-z)) without overflow.
        let baseline = scale * (z.abs() + 2. * (-z.abs()).exp().ln_1p() - 1.);
        assert!(baseline.is_finite() && baseline > 0. && ref_loss.is_finite() && ref_loss > 0.);
        let ell = risk::linear(rank);
        let x = &row[23..];
        for (k, &v) in x.iter().enumerate() {
            let a = scale * v;
            for (q, h) in self.linear[k].iter_mut().zip(ell) {
                *q += a * h;
            }
            for (q, &w) in self.gram[k].iter_mut().zip(x) {
                *q += a * w;
            }
        }
        self.base += baseline;
        self.reference += ref_loss;
        self.n += 1;
    }
    fn merge(&mut self, other: &Self, weight: f64) {
        self.n += other.n;
        self.base += weight * other.base;
        self.reference += weight * other.reference;
        for k in 0..K {
            for i in 0..K {
                self.gram[k][i] += weight * other.gram[k][i];
            }
            for j in 0..EDGES {
                self.linear[k][j] += weight * other.linear[k][j];
            }
        }
    }
}

fn stream(dir: &Path, cities: usize, reference: Option<&Path>) -> io::Result<Vec<Sample>> {
    let (hours, start) = if reference.is_some() { (END, TEST) } else { (FIT, 0) };
    let mut x = reader(
        &dir.join(format!("input-{hours}-0.bin")),
        cities * hours * 3 * ARITY * 8,
    )?;
    let mut y = reader(&dir.join(format!("thermometer-{hours}.bin")), cities * hours * 3 * 8)?;
    let mut baseline = reference
        .map(|p| reader(p, cities * (END - TEST) * 3 * 6 * 8))
        .transpose()?;
    let mut groups: Vec<_> = (0..cities * 3).map(|_| Sample::default()).collect();
    for c in 0..cities {
        x.seek(SeekFrom::Start(((c * hours + start) * 3 * ARITY * 8) as u64))?;
        y.seek(SeekFrom::Start(((c * hours + start) * 3 * 8) as u64))?;
        let delay = if (cities == 2 && c == 1) || (cities == 14 && c == 8) {
            24.
        } else {
            1.
        };
        for t in start..hours {
            let [city, h, target] = doubles::<3>(&mut y)?;
            assert_eq!([city, h], [c as f64, (START + t) as f64]);
            for l in 0..3 {
                let row = doubles::<ARITY>(&mut x)?;
                assert_eq!(row[..4], [city, h, (l + 1) as f64, delay]);
                assert!(row[21].is_finite() && row[22] > 0. && row[23..].iter().all(|z| z.abs() <= 1.));
                let reference_loss = match &mut baseline {
                    None => 1.,
                    Some(b) => {
                        let r = doubles::<6>(b)?;
                        assert_eq!(r[..3], row[..3]);
                        assert!(r[3] == target || (r[3].is_nan() && target.is_nan()));
                        assert!(r[4].is_finite() && r[5] > 0.);
                        if target.is_nan() {
                            continue;
                        }
                        normal_loss(target - r[4], r[5])
                    }
                };
                if target.is_finite() {
                    groups[3 * c + l].add(&row, target, reference_loss);
                }
            }
        }
        let a = &groups[3 * c..3 * c + 3];
        assert!(a[0].n > 0 && a.iter().all(|g| g.n == a[0].n));
    }
    if let Some(mut r) = baseline {
        eof(&mut r)?;
    }
    eof(&mut x)?;
    eof(&mut y)?;
    Ok(groups)
}

fn aggregate(rows: &[Sample], cities: usize, lead: usize) -> Sample {
    assert!(cities > 0 && rows.len() >= 3 * cities && lead <= 3);
    let mut s = Sample::default();
    for city in rows.chunks_exact(3).take(cities) {
        let chosen = if lead == 0 { city } else { &city[lead - 1..lead] };
        let denominator = chosen.iter().map(|q| q.reference).sum::<f64>() * cities as f64;
        assert!(denominator.is_finite() && denominator > 0.);
        for p in chosen {
            s.merge(p, 1. / denominator);
        }
    }
    assert!((s.reference - 1.).abs() < 1e-10);
    s
}

fn dot(x: &[f64], y: &[f64]) -> f64 {
    assert_eq!(x.len(), y.len());
    x.iter().zip(y).map(|(u, v)| u * v).sum()
}

struct Quadratic {
    value: f64,
    gradient: Vec<f64>,
    q: Vec<f64>,
}

impl Quadratic {
    // Stacking first by boundary makes all matrices block tridiagonal.
    fn new(s: &Sample, x: &[f64], ridge: f64) -> Self {
        let mut q = vec![0.; DIM * DIM];
        let mut gradient = vec![0.; DIM];
        let mut value = s.base;
        for j in 0..EDGES {
            let mut unit = [0.; EDGES];
            unit[j] = 1.;
            let row = risk::hessian_half(&unit);
            for k in 0..K {
                let i = j * K + k;
                let r = &mut q[i * DIM..(i + 1) * DIM];
                for t in j.saturating_sub(1)..(j + 2).min(EDGES) {
                    for a in 0..K {
                        r[t * K + a] = row[t] * (s.gram[k][a] + s.gram[a][k]) / 2.;
                    }
                    r[t * K + k] += ridge * CELLS as f64 * if j == t { 2. } else { -1. };
                }
                let m = dot(r, x);
                gradient[i] = 2. * (s.linear[k][j] + m);
                value += x[i] * (2. * s.linear[k][j] + m);
            }
        }
        assert!(value.is_finite() && value > 0. && gradient.iter().all(|v| v.is_finite()));
        Self { value, gradient, q }
    }

    fn gap(&self, x: &[f64]) -> f64 {
        let mut support = 0_f64;
        for k in 0..K {
            let v = std::array::from_fn(|j| self.gradient[j * K + k]);
            let mut g = risk::pullback(&v);
            g.sort_by(f64::total_cmp);
            let l1 = g.iter().map(|z| (z - g[CELLS / 2]).abs()).sum::<f64>();
            support = support.max(l1);
        }
        let gap = dot(x, &self.gradient) + 0.9 * support;
        assert!(gap.is_finite() && gap >= -1e-11);
        gap.max(0.)
    }
}

// Solve the two lower-triangular systems only. No evaluation-optimal profile
// is formed. A rejected pivot invalidates the entire candidate certificate.
fn bound(train: &Quadratic, test: &Quadratic, gap: f64, sign: f64, lambda: f64, band: usize) -> Option<(f64, f64)> {
    assert!(gap.is_finite() && gap >= 0. && lambda.is_finite() && lambda > 0. && sign.abs() == 1.);
    let n = train.gradient.len();
    assert!(n > 0 && train.q.len() == n * n && test.q.len() == n * n && test.gradient.len() == n);
    let mut matrix: Vec<_> = train
        .q
        .iter()
        .zip(&test.q)
        .map(|(t, e)| 2. * lambda * t + sign * e)
        .collect();
    assert!(matrix.iter().all(|x| x.is_finite()));
    let scale = (0..n).map(|i| matrix[i * n + i].abs()).fold(0_f64, f64::max);
    for i in 0..n {
        for j in 0..n {
            assert_eq!(matrix[i * n + j], matrix[j * n + i]);
            if i.abs_diff(j) > band {
                assert_eq!(matrix[i * n + j], 0.);
            }
        }
    }
    let mut u = vec![0.; n];
    let mut v = vec![0.; n];
    for i in 0..n {
        let begin = i.saturating_sub(band);
        let row = i * n;
        for j in begin..=i {
            let value = matrix[row + j] - dot(&matrix[row + begin..row + j], &matrix[n * j + begin..n * j + j]);
            assert!(value.is_finite());
            matrix[row + j] = if i == j {
                if value <= scale * 1e-12 {
                    return None;
                }
                value.sqrt()
            } else {
                value / matrix[n * j + j]
            };
        }
        let tri = &matrix[row + begin..row + i];
        let g = train.gradient[i];
        u[i] = (sign * test.gradient[i] + lambda * g - dot(tri, &u[begin..i])) / matrix[row + i];
        v[i] = (g - dot(tri, &v[begin..i])) / matrix[row + i];
    }
    let norm = dot(&v, &v);
    let cross = dot(&u, &v);
    assert!(norm.is_finite() && cross.is_finite() && (norm > 0. || v.iter().all(|z| *z == 0.)));
    let mu = if norm == 0. {
        0.
    } else {
        ((cross - 2. * gap) / norm).max(0.)
    };
    let value = mu * gap + u.iter().zip(&v).map(|(x, y)| ((x - mu * y) / 2.).powi(2)).sum::<f64>();
    assert!(value.is_finite() && value >= 0. && mu.is_finite());
    Some((value, mu))
}

fn main() -> io::Result<()> {
    let args = env::args().skip(1).collect::<Vec<_>>();
    assert_eq!(args.len(), 2);
    let (dir, cities, sub) = match args[0].as_str() {
        "simulated" => (Path::new("data/cache/r35/h51-demo"), 2, 1),
        "separated" => {
            let f = Path::new("data/cache/r48/h51");
            for key in ["verdict.json", "verdict-second.json", "gap-check.json"] {
                assert!(f.join(key).is_file());
            }
            (f, 14, 4)
        }
        _ => panic!("unknown mode"),
    };
    let tr = aggregate(&stream(dir, cities, None)?, cities, 0);
    let z = load_z(dir, tr.n)?;
    let obj = Quadratic::new(&tr, &z, RIDGE);
    let gap = obj.gap(&z);
    println!("train {} {:.17e} {:.17e}", tr.n, obj.value, gap);
    for j in 0..EDGES {
        for k in 0..K {
            println!("training_gradient {k} {j} {:.17e}", obj.gradient[j * K + k]);
        }
    }
    let eval = stream(dir, cities, Some(Path::new(&args[1])))?;
    for (idx, (m, l)) in [(cities, 0), (sub, 0), (cities, 1), (cities, 2), (cities, 3)]
        .into_iter()
        .enumerate()
    {
        let agg = aggregate(&eval, m, l);
        let e = Quadratic::new(&agg, &z, 0.);
        println!("group {idx} {} {:.17e}", agg.n, 100. * (1. - e.value));
        for s in [-1., 1.] {
            let mut accepted = 0;
            for k in -6..=8 {
                if let Some((value, mu)) = bound(&obj, &e, gap, s, 2f64.powi(k), 2 * K - 1) {
                    println!("certificate {idx} {s} {k} {:.17e} {:.17e}", value, mu);
                    accepted += 1;
                }
            }
            assert!(accepted > 0);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    fn form(q: f64, g: f64) -> Quadratic {
        Quadratic {
            value: 0.,
            gradient: vec![g],
            q: vec![q],
        }
    }

    #[test]
    fn scalar_interior_and_boundary_optima() {
        // Training loss (x-b)^2 on [-1,1]. Test loss r (x-y)^2.
        let mut checked = 0;
        for b in [-3.0_f64, -0.37, 0., 0.91, 1.8] {
            let best = b.clamp(-1., 1.);
            for a in [-1., -0.8, 0., 0.48, 1., best] {
                let g = 2. * (a - b);
                let delta = g * a + g.abs();
                let train = form(1., g);
                for y in [-5., -0.1, 0., 1.2] {
                    for r in [0., 0.01, 0.5, 1., 6.] {
                        let eval = form(r, 2. * r * (a - y));
                        let actual = r * ((a - y).powi(2) - (best - y).powi(2));
                        for s in [-1., 1.] {
                            let mut n = 0;
                            for k in -6..=8 {
                                let lambda = 2f64.powi(k);
                                let entry = bound(&train, &eval, delta, s, lambda, 0);
                                assert_eq!(entry.is_some(), 2. * lambda + s * r > 0.);
                                if let Some((ceil, mu)) = entry {
                                    assert!(s * actual <= ceil + 1e-10);
                                    let at = |x: f64| {
                                        delta * x
                                            + (s * eval.gradient[0] + (lambda - x) * g).powi(2)
                                                / (4. * (2. * lambda + s * r))
                                    };
                                    assert!((at(mu) - ceil).abs() < 1e-10 * (1. + ceil));
                                    for j in [0., (mu - 0.1).max(0.), mu + 0.3] {
                                        assert!(at(j) + 1e-10 >= ceil);
                                    }
                                    checked += 1;
                                    n += 1;
                                }
                            }
                            assert!(n > 0);
                        }
                    }
                }
            }
        }
        assert!(checked > 12000);
        println!("checked {checked} valid scalar certificates");
    }

    #[test]
    fn indefinite_rejected_and_stationary_exact_case() {
        let zero = form(1., 0.);
        assert_eq!(bound(&zero, &form(2., 0.), 0., -1., 1., 0), None);
        assert_eq!(bound(&zero, &form(3., 0.), 0., -1., 1., 0), None);
        assert_eq!(bound(&zero, &form(0., 0.), 0., 1., 1., 0), Some((0., 0.)));
        // At λ=1/2, s=+, g=2, δ=2, h=1, r=0 and d=1 both slacks vanish.
        assert_eq!(bound(&form(1., 2.), &form(0., 1.), 2., 1., 0.5, 0), Some((1., 0.)));
    }

    #[test]
    fn equality_with_nonzero_multiplier_in_two_dimensions() {
        // Train at A=(0,0), constrained true minimum B=(-1,1).
        let t = Quadratic {
            value: 0.,
            gradient: vec![3., -3.],
            q: vec![2., 0.5, 0.5, 2.],
        };
        let e = Quadratic {
            value: 0.,
            gradient: vec![5., -7.],
            q: vec![1., 0., 0., 2.],
        };
        let (a, mu) = bound(&t, &e, 6., 1., 0.25, 1).unwrap();
        assert!((a - 9.).abs() < 1e-12);
        assert!((mu - 0.75).abs() < 1e-12);
    }

    #[test]
    #[should_panic]
    fn nonfinite_gradient_is_rejected() {
        bound(&form(1., 0.), &form(0., f64::NAN), 0., 1., 1., 0);
    }
    #[test]
    #[should_panic]
    fn missing_cross_covariance_is_not_allowed() {
        let t = Quadratic {
            value: 0.,
            gradient: vec![3., -3.],
            q: vec![2., 0.5, 0.5, 2.],
        };
        bound(&t, &t, 6., 1., 1., 0);
    }
}
