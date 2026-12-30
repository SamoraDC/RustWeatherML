//! 51y, post-verdict only. Decompose one frozen distribution and bound
//! CRPS along its direction. No alternative predictions or fitted factors.
#![forbid(unsafe_code)]
use std::{
    env,
    f64::consts::PI,
    io::{self, BufReader, Read},
};

const CELLS: usize = 20;
const EDGES: usize = CELLS - 1;
const K: usize = 26;
const AIFS: usize = 19;
const START: usize = 1_738_368_000 / 3600;
type Flux = [f64; EDGES];
type Profile = [f64; CELLS];
#[path = "../../crates/probability-flux/src/risk.rs"]
mod risk;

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

fn data<const D: usize>(f: &mut impl Read) -> io::Result<[f64; D]> {
    let mut record = [0.; D];
    for x in &mut record {
        let mut b = [0; 8];
        f.read_exact(&mut b)?;
        *x = f64::from_le_bytes(b);
        assert!(!x.is_infinite());
    }
    Ok(record)
}

#[derive(Default)]
struct Corr {
    n: f64,
    x: f64,
    y: f64,
    xx: f64,
    yy: f64,
    xy: f64,
}
impl Corr {
    fn push(&mut self, x: f64, y: f64) {
        self.n += 1.;
        self.x += x;
        self.y += y;
        self.xx += x * x;
        self.yy += y * y;
        self.xy += x * y;
    }
    fn merge(&mut self, m: &Self) {
        if m.n == 0. {
            return;
        }
        self.n += 1.;
        self.x += m.x / m.n;
        self.y += m.y / m.n;
        self.xx += m.xx / m.n;
        self.yy += m.yy / m.n;
        self.xy += m.xy / m.n;
    }
    fn coefficient(&self) -> Option<f64> {
        let u = self.n * self.xx - self.x * self.x;
        let v = self.n * self.yy - self.y * self.y;
        if self.n == 0. || u <= 1e-14 || v <= 1e-14 {
            return None;
        }
        let r = (self.n * self.xy - self.x * self.y) / (u * v).sqrt();
        assert!(r.is_finite() && r.abs() <= 1. + 1e-9);
        Some(r)
    }
}
#[derive(Default)]
struct Record {
    rows: usize,
    known: usize,
    absolute: f64,
    b: f64,
    ref_sum: f64,
    terms: [[f64; 2]; K],
    corr: Corr,
    present: Corr,
}
fn ceiling(b: f64, l: f64, q: f64) -> f64 {
    assert!(b.is_finite() && l.is_finite() && q.is_finite() && q > 0.);
    100. * (1. - b + (-l).max(0.).powi(2) / (4. * q))
}
impl Record {
    fn read(f: &mut impl Read, n: usize, c: usize, profiles: &[Flux; K], testing: bool) -> io::Result<Self> {
        let mut r = Self::default();
        let (lo, hi) = if testing { (239 * 24, 365 * 24) } else { (0, 232 * 24) };
        let slow = if n == 2 { 1 } else { 8 };
        let delay = if c == slow { 24. } else { 1. };
        for t in lo..hi {
            let mut truth = None;
            for d in 1..=3 {
                // city, valid hour, lead, report delay, observation, baseline mean and sd,
                // logistic pilot center and sd, original AIFS, standardized features.
                let a = data::<36>(f)?;
                assert_eq!(&a[..4], &[c as f64, (START + t) as f64, d as f64, delay]);
                let (y, m, s) = (a[4], a[7], a[8]);
                if let Some(z) = truth {
                    assert!(y == z || y.is_nan() && f64::is_nan(z));
                }
                truth = Some(y);
                let x = &a[10..];
                assert!(m.is_finite() && s > 0. && x.iter().all(|q| q.abs() <= 1.));
                if testing {
                    assert!(a[5].is_finite() && a[6] > 0.);
                } else {
                    assert!(a[5].is_nan() && a[6].is_nan());
                }
                if a[9].is_nan() {
                    assert_eq!(x[AIFS], 0.);
                }
                if y.is_nan() {
                    continue;
                }
                r.rows += 1;
                r.corr.push(x[AIFS], y - m);
                if a[9].is_finite() {
                    r.known += 1;
                    r.present.push(x[AIFS], y - m);
                }
                r.absolute += x[AIFS].abs();
                let scale = s * 3_f64.sqrt() / PI;
                let v = (y - m) / scale;
                r.b += scale * (v.abs() + 2. * (-v.abs()).exp().ln_1p() - 1.);
                r.ref_sum += if testing { normal_loss(y - a[5], a[6]) } else { 1. };
                let linear = risk::linear(1. / (1. + (-v).exp()));
                let mut z = [0.; EDGES];
                for k in 0..K {
                    for (value, weight) in z.iter_mut().zip(profiles[k]) {
                        *value += x[k] * weight;
                    }
                }
                let hz = risk::hessian_half(&z);
                assert!(risk::dot(&z, &hz) >= -1e-12);
                for k in 0..K {
                    let multiplier = scale * x[k];
                    r.terms[k][0] += 2. * multiplier * risk::dot(&profiles[k], &linear);
                    r.terms[k][1] += multiplier * risk::dot(&profiles[k], &hz);
                }
            }
        }
        assert!(r.rows > 0 && r.rows % 3 == 0 && r.ref_sum > 0.);
        Ok(r)
    }
}

fn run(reader: &mut impl Read, n: usize) -> io::Result<()> {
    let mut p = [[0.; EDGES]; K];
    let mut budget = 0.;
    for row in &mut p {
        let values = data::<CELLS>(reader)?;
        assert!(values.iter().sum::<f64>().abs() < 1e-10);
        budget += values.iter().map(|v| v.abs()).fold(0_f64, f64::max);
        *row = risk::flux(&values);
        // Check the displacement both in edge and in probability coordinates.
        let g = risk::hessian_half(row);
        let primal = risk::dot(row, &g);
        let dual = risk::dot(&values, &risk::pullback(&g));
        assert!(primal >= -1e-12 && (primal - dual).abs() <= 1e-12);
    }
    assert!(budget <= 0.9 + 1e-10);
    for test in [false, true] {
        let mut abs = 0.;
        let mut coverage = 0.;
        let mut all = Corr::default();
        let mut available = Corr::default();
        let mut rows = 0;
        let mut known = 0;
        let mut avg = [[0.; 2]; K];
        let (mut b, mut ratio, mut l, mut q) = (0., 0., 0., 0.);
        for i in 0..n {
            let r = Record::read(reader, n, i, &p, test)?;
            let a = 1. / (n * r.rows) as f64;
            let w = 1. / (n as f64 * r.ref_sum);
            rows += r.rows;
            known += r.known;
            all.merge(&r.corr);
            available.merge(&r.present);
            abs += a * r.absolute;
            coverage += a * r.known as f64;
            b += a * r.b;
            ratio += w * r.b;
            for k in 0..K {
                avg[k][0] += a * r.terms[k][0];
                avg[k][1] += a * r.terms[k][1];
                l += w * r.terms[k][0];
                q += w * r.terms[k][1];
            }
        }
        let stage = if test { "open" } else { "train" };
        let number = |v: Option<f64>| v.map_or("NA".to_string(), |z| format!("{z:.17e}"));
        println!(
            "stage {stage} {rows} {known} {coverage:.17e} {abs:.17e} {} {} {} {b:.17e}",
            number(all.coefficient()),
            number(available.coefficient()),
            available.n as usize
        );
        for (k, [x, y]) in avg.iter().enumerate() {
            println!("part {k} {x:.17e} {y:.17e}");
        }
        if test {
            println!("ratio {ratio:.17e} {l:.17e} {q:.17e} {:.17e}", ceiling(ratio, l, q));
        }
    }
    let mut buf = [0u8; 1];
    assert_eq!(reader.read(&mut buf)?, 0);
    Ok(())
}

fn main() -> io::Result<()> {
    let n = match env::args().nth(1).as_deref() {
        Some("simulated") => 2,
        Some("separated") => 14,
        _ => panic!("choose a registered mode"),
    };
    run(&mut BufReader::new(io::stdin().lock()), n)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn ray_bound_for_every_sign() {
        for l in [-0.5_f64, -0.01, 0., 0.01, 0.5] {
            for q in [0.01, 0.04, 0.7, 2.] {
                let top = ceiling(1.002, l, q);
                for i in 0..=2000 {
                    let t = i as f64 / 100.;
                    assert!(100. * (1. - (1.002 + l * t + q * t * t)) <= top + 1e-11);
                }
                if l >= 0. {
                    assert!((top + 0.2).abs() < 1e-10);
                }
            }
        }
    }
    #[test]
    fn a_missing_city_is_never_silently_zero_correlation() {
        let mut a = Corr::default();
        a.merge(&Corr::default());
        assert!(a.coefficient().is_none());
        let mut b = Corr::default();
        b.push(0., 11.);
        b.push(0., 12.);
        a.merge(&b);
        assert!(a.coefficient().is_none());
        b.push(0.5, 14.);
        a.merge(&b);
        assert!(a.coefficient().unwrap() > 0.);
    }
    #[test]
    #[should_panic]
    fn cannot_claim_a_bound_by_dividing_by_zero() {
        ceiling(1., 0., 0.);
    }
}
