//! Confidence without directional forecasting. Integer enumeration of a
//! deliberately constructed finite population. The notice cannot predict
//! temperature on its own, even when its conditional value is positive.
#![forbid(unsafe_code)]

const SCALE: i64 = 1000;
const BASE: i64 = 700;
const CELLS: i64 = 100; // number in each (direction, notice) cell
const N: i64 = 4 * CELLS;

#[derive(Clone, Copy)]
struct Policy {
    tag: &'static str,
    // Amount of confidence removed, in thousandths. The index is the notice.
    reduction: [i64; 2],
    random: bool,
}
const fn rule(tag: &'static str, off: i64, on: i64) -> Policy {
    Policy {
        tag,
        reduction: [off, on],
        random: false,
    }
}
const RULES: [Policy; 7] = [
    rule("unchanged", 0, 0),
    rule("neutral", 200, 200),
    rule("always_small", 50, 50),
    rule("same_mean", 25, 25),
    Policy {
        tag: "uniform_exact",
        reduction: [0, 50],
        random: true,
    },
    rule("notice", 0, 50),
    rule("opposite", 50, 0),
];
impl Policy {
    fn issue(self, up: bool, notice: bool, coin: bool) -> i64 {
        let local = BASE - self.reduction[if self.random { coin } else { notice } as usize];
        assert!((500..=BASE).contains(&local));
        if up {
            local
        } else {
            SCALE - local
        }
    }
}

#[derive(Default, Debug, PartialEq)]
struct Totals {
    rows: i64,
    crps: i64,
    mae: i64,
    worst: i64,
    crps_when_wrong: i64,
    wrong: i64,
    exposure: i64,
    changed: i64,
    hot: [i64; 2],
    events: [i64; 2],
    by_side: [[i64; 2]; 2],
}

fn outcome(prob: i64) -> i64 {
    assert!((0..=SCALE).contains(&prob));
    if prob > SCALE / 2 {
        22
    } else {
        20
    } // lower median
}

impl Totals {
    fn record(&mut self, p: i64, up: bool, warn: bool, y: i64, n: i64) {
        assert!(n >= 0 && matches!(y, 20 | 22));
        if n == 0 {
            return;
        }
        let ref_p = RULES[0].issue(up, warn, false);
        let crps = 2 * (p - if y == 22 { SCALE } else { 0 }).pow(2);
        let error = (outcome(p) - y).abs();
        self.crps += crps * n;
        self.rows += n;
        self.mae += error * n;
        self.worst = self.worst.max(error);
        self.exposure += n * (ref_p - p).abs();
        self.changed += n * i64::from(outcome(p) != outcome(ref_p));
        let j = usize::from(warn);
        self.events[j] += n;
        self.hot[j] += n * i64::from(y == 22);
        self.by_side[usize::from(up)][usize::from(outcome(ref_p) == y)] += n;
        if outcome(ref_p) != y {
            self.wrong += n;
            self.crps_when_wrong += n * crps;
        }
    }
    fn emit(&self, d: i64, name: &str) {
        let score = |v: i64, count: i64| v as f64 / (count * SCALE * SCALE) as f64;
        let mean = |v: i64| v as f64 / self.rows as f64;
        println!(
            "{d},{name},{:.9},{:.9},{:.9},{},{:.9},{:.9},{:.9}",
            mean(self.mae),
            score(self.crps, self.rows),
            1. - mean(self.mae) / 2.,
            self.worst,
            score(self.crps_when_wrong, self.wrong),
            mean(self.exposure) / (BASE - SCALE / 2) as f64,
            mean(self.changed)
        );
    }
}

fn evaluate(rule: Policy, d: i64) -> Totals {
    assert!((-30..=30).contains(&d));
    let mut t = Totals::default();
    for warn in [false, true] {
        for up in [false, true] {
            // Enumerate both marginal states of a uniform choice of exactly
            // half the rows. No random number generator or labels at issuance.
            for coin in [false, true] {
                let p = rule.issue(up, warn, coin);
                let matches = 70 + if warn { -d } else { d };
                let hot = if up { matches } else { CELLS - matches };
                t.record(p, up, warn, 22, hot);
                t.record(p, up, warn, 20, CELLS - hot);
            }
        }
    }
    assert_eq!(t.rows, 2 * N);
    assert_eq!(t.events, [400, 400]);
    assert_eq!(t.hot, [200, 200]);
    assert_eq!(t.by_side, [[120, 280], [120, 280]]);
    assert_eq!(t.wrong, 240);
    t
}

fn main() {
    println!("difference,policy,mae,crps,within_one,worst,crps_on_base_failures,mean_neutral_weight,changed_point");
    for d in -30..=30 {
        let a = RULES.map(|q| evaluate(q, d));
        for (n, v) in a.iter().enumerate() {
            v.emit(d, RULES[n].tag);
            if n != 1 {
                assert_eq!(v.mae, a[0].mae);
                assert_eq!(v.changed, 0);
            }
            if n >= 3 {
                assert_eq!(v.exposure, a[3].exposure);
            }
        }
        assert_eq!(a[0].crps - a[5].crps, (1000 * d - 2500) * a[0].rows);
        assert_eq!(a[0].crps - a[6].crps, (-1000 * d - 2500) * a[0].rows);
        assert_eq!(a[4].crps, (a[5].crps + a[6].crps) / 2);
        assert_eq!(a[5].crps < a[0].crps, d >= 3);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn the_notice_has_no_direction_yet_changes_conditional_risk() {
        let a = evaluate(RULES[0], 5);
        let b = evaluate(RULES[5], 5);
        assert_eq!(a.hot, b.hot);
        assert_eq!(a.mae, b.mae);
        assert!(a.crps > b.crps && a.crps_when_wrong > b.crps_when_wrong);
    }
    #[test]
    fn removes_the_gain_at_no_signal() {
        let a = evaluate(RULES[0], 0);
        for z in RULES.iter().skip(1) {
            assert!(evaluate(*z, 0).crps > a.crps);
        }
    }
    #[test]
    fn blocks_confidence_reversals_in_point_forecasts() {
        for q in [RULES[3], RULES[4], RULES[5], RULES[6]] {
            for d in -30..=30 {
                assert_eq!(evaluate(q, d).changed, 0);
            }
        }
    }
    #[test]
    #[should_panic]
    fn impossible_frequency() {
        evaluate(RULES[5], 31);
    }
    #[test]
    #[should_panic]
    fn invalid_notice_dose() {
        rule("bad", 0, 201).issue(true, true, false);
    }
}
