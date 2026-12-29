//! A finite thought experiment only. No network, files, weather data or fitting.
//! Integer probability units, squared loss summed before decimal formatting.
//! The 20 / 22 degree two-point law has CRPS = 2 times its Brier score.
#![forbid(unsafe_code)]
use std::fmt::Write as _;

type Z = i128;
const N: Z = 2_000;
const HOT: Z = 940;
const K: Z = 994;
const U: Z = 100_000;
const F: Z = 47_000;
const G: Z = 87_000;
const DOSE: Z = 10_000;
const HITS: Z = 517;

fn pool(w: Z) -> Z {
    assert!((0..=U).contains(&w));
    let p = F * (U - w) + G * w;
    assert_eq!(p % U, 0);
    p / U
}

// All interventions are functions of the flag only. The outcome is supplied solely to score().
#[derive(Clone, Copy)]
struct Policy {
    without: Z,
    with: Z,
}
impl Policy {
    fn constant(w: Z) -> Self {
        Self { without: w, with: w }
    }
    fn issued(self, flag: bool) -> Z {
        pool(if flag { self.with } else { self.without })
    }
}
const GATED: Policy = Policy { without: 0, with: DOSE };

#[derive(Default, Clone, Copy, Debug, Eq, PartialEq)]
struct Sums {
    n: Z,
    crps: Z, // scale U²
    mae: Z,  // exact degrees
    within: Z,
    worst: Z,
    harmed: Z, // larger point error than the unchanged pilot
    rescued: Z,
    exposure: Z, // scale U
}
impl Sums {
    fn add(&mut self, p: Z, y: Z, count: Z) {
        assert!((0..=U).contains(&p) && (y == 0 || y == U) && count >= 0);
        if count == 0 {
            return;
        }
        // Use the lower median, even in a tie.
        let error = 2 * Z::from((2 * p > U) != (y == U));
        let old = 2 * Z::from((2 * F > U) != (y == U));
        self.crps += count * 2 * (p - y).pow(2);
        self.mae += count * error;
        self.within += count * Z::from(error <= 1);
        self.worst = self.worst.max(error);
        self.harmed += count * Z::from(error > old);
        self.rescued += count * Z::from(error < old);
        self.exposure += count * (p - F);
        self.n += count;
        // Equivalent identity from scores of both forecasts and their disagreement.
        let w = (p - F) * U / (G - F);
        assert_eq!(pool(w), p);
        assert_eq!(
            ((F - y).pow(2) - (p - y).pow(2)) * U * U,
            w * U * ((F - y).pow(2) - (G - y).pow(2)) + w * (U - w) * (G - F).pow(2)
        );
    }
    fn row(&self, name: &str, s: &mut String) {
        let r = |x: Z| x as f64 / self.n as f64;
        writeln!(
            s,
            "{name},{:.10},{:.10},{:.10},{},{:.10},{:.10},{:.10}",
            r(self.mae),
            r(self.crps) / (U * U) as f64,
            r(self.within),
            self.worst,
            r(self.harmed),
            r(self.rescued),
            r(self.exposure) / (G - F) as f64
        )
        .unwrap();
    }
}

// n*k independent pairs give the exact marginal expectation of uniform sampling
// of k of the n cases without replacement. No random seed is involved.
fn score(policy: Policy, positives: Z, scale: Z) -> Sums {
    assert!(scale > 0);
    let yes = policy.issued(true);
    let no = policy.issued(false);
    let mut a = Sums::default();
    for (p, y, m) in [
        (yes, U, positives),
        (yes, 0, K * scale - positives),
        (no, U, HOT * scale - positives),
        (no, 0, (N - K - HOT) * scale + positives),
    ] {
        a.add(p, y, m);
    }
    assert_eq!(a.n, N * scale);
    a
}

// The same Q for each case implies c is also the simple mean of the doses.
// This serves only as a diagnostic using fixed counts, not an online threshold.
fn same_budget() -> Policy {
    assert_eq!(K * DOSE % N, 0);
    Policy::constant(K * DOSE / N)
}

fn sweep(out: &mut String) {
    let base = score(Policy::constant(0), 0, 1);
    let constant = score(same_budget(), 0, 1);
    let cmp = score(GATED, K * HOT, N);
    let mut first = [None; 6];
    let mut rows = 0;
    let mut information = 0;
    let mut penalty = 0;
    for h in (K + HOT - N).max(0)..=K.min(HOT) {
        let a = score(GATED, h, 1);
        assert_eq!(constant.exposure, a.exposure);
        assert_eq!(cmp.exposure, a.exposure * N);
        let mut linear = 0;
        let mut quadratic = 0;
        for (flag, y, count) in [
            (true, U, h),
            (true, 0, K - h),
            (false, U, HOT - h),
            (false, 0, N - K - HOT + h),
        ] {
            let delta = GATED.issued(flag) - same_budget().issued(flag);
            linear += count * 4 * (y - F) * delta;
            quadratic += count * 2 * delta * delta;
        }
        assert_eq!(linear - quadratic, constant.crps - a.crps);
        assert!(quadratic >= 0);
        if h == HITS {
            information = linear;
            penalty = quadratic;
        }
        let pass = [
            a.crps < constant.crps,
            a.crps < base.crps,
            a.mae < base.mae,
            200 * a.crps <= 199 * base.crps,
            200 * a.mae <= 199 * base.mae,
            200 * a.crps <= 199 * base.crps && 200 * a.mae <= 199 * base.mae,
        ];
        for (threshold, ok) in first.iter_mut().zip(pass) {
            if ok && threshold.is_none() {
                *threshold = Some(h);
            }
            assert!(ok || threshold.is_none(), "unannounced reversal");
        }
        rows += 1;
    }
    writeln!(out, "# tables={rows},first_hits={first:?}").unwrap();
    writeln!(
        out,
        "# units={},information={information},variation={penalty}",
        N * U * U
    )
    .unwrap();
    assert_eq!(
        score(Policy::constant(U), 0, 1).crps,
        score(Policy::constant(U), HITS, 1).crps
    );
    assert_eq!(constant.crps * N + penalty * N, cmp.crps);
}

fn main() {
    let mut out = String::from("policy,mae,crps,within_one,worst,harmed,rescued,mean_weight\n");
    for (name, a) in [
        ("unchanged", score(Policy::constant(0), HITS, 1)),
        ("always_full", score(Policy::constant(U), HITS, 1)),
        ("always_small", score(Policy::constant(DOSE), HITS, 1)),
        ("same_mean", score(same_budget(), HITS, 1)),
        ("uniform_exact", score(GATED, K * HOT, N)),
        ("weak_signal", score(GATED, HITS, 1)),
        ("reversal", score(GATED, 417, 1)),
    ] {
        a.row(name, &mut out);
    }
    sweep(&mut out);
    print!("{out}");
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn both_errors_increase_standalone_and_drop_conditionally() {
        let f = score(Policy::constant(0), HITS, 1);
        let g = score(Policy::constant(U), HITS, 1);
        let s = score(GATED, HITS, 1);
        assert!(g.mae > f.mae && g.crps > f.crps);
        assert!(s.mae < f.mae && s.crps < f.crps);
        assert_eq!(s.worst, f.worst);
        assert_eq!((s.harmed, s.rescued), (477, 517));
    }
    #[test]
    fn reversal_breaks_the_rule_without_changing_the_budget() {
        let f = score(Policy::constant(0), HITS, 1);
        let a = score(GATED, HITS, 1);
        let b = score(GATED, 417, 1);
        assert_eq!(a.exposure, b.exposure);
        assert!(b.crps > f.crps && b.mae > f.mae);
    }
    #[test]
    fn exact_for_every_contingency_table() {
        sweep(&mut String::new());
    }
    #[test]
    #[should_panic]
    fn impossible_table() {
        score(GATED, HOT + 1, 1);
    }
    #[test]
    #[should_panic]
    fn invalid_weight() {
        pool(U + 1);
    }
    #[test]
    fn score_is_separate_from_issuance() {
        let p = GATED.issued(true);
        let mut k = Sums::default();
        k.add(p, 0, 1);
        k.add(p, U, 1);
        assert_eq!(p, GATED.issued(true));
        assert_eq!(GATED.issued(false), F);
        assert_eq!(k.mae, 2);
    }
}
