//! Prospectively specified UTC grids. No real forecasts or measurements.
use forecast_audit::{
    sequential::{monitor, Report, SCALE},
    UNIT,
};
use std::fmt::Write;
use std::io::Cursor;
const D: i64 = 86400;
const S: i64 = 10 * D;
const PLAN: &str = "plan\treference\tchallenger\tregistered\tfirst_valid\tdays\tradius\tfloor\tk\tseries";
const HEADER: &str = "model\tseries\tissued\tvalid\treceived\tsealed\tmedian";
fn sample(k: u32, n: i64, r: &str, row: impl Fn(i64, i64) -> (i64, i64, Option<i64>)) -> [String; 4] {
    let policy = format!("demo\tA\tB\t1\t{S}\t128\t{r}\t1\t{k}\t4");
    let mut a = format!("{policy}\n{HEADER}\n");
    let mut b = a.clone();
    let mut y = format!("{policy}\nseries\tvalid\tobserved\tobserved_received\n");
    for i in 0..24 * n {
        let valid = S + i * 3600;
        for d in 1..=3 {
            let (u, v, obs) = row(i, d);
            let issue = valid - d * D;
            for (w, name, x) in [(&mut a, "A", u), (&mut b, "B", v)] {
                writeln!(w, "{name}\t4\t{issue}\t{valid}\t{}\t{}\t{x}", issue - 2, issue - 1).unwrap();
            }
            if d == 1 {
                if let Some(value) = obs {
                    writeln!(y, "4\t{valid}\t{value}\t{}", valid + D).unwrap();
                } else {
                    writeln!(y, "4\t{valid}\tNA\tNA").unwrap();
                }
            }
        }
    }
    [format!("{PLAN}\n{policy}\n"), a, b, y]
}
fn run(data: &[String; 4], through: i64) -> Result<Report, String> {
    let [p, a, b, y] = data.each_ref().map(|s| Cursor::new(s.as_bytes()));
    monitor(through, p, a, b, y)
}
fn end(n: i64) -> i64 {
    S + D * (n + 1)
}

#[test]
fn perfect_days_do_not_reset_the_starting_charge() {
    let f = sample(0, 76, "0", |_, _| (1, 0, Some(0)));
    let r = run(&f, end(76)).unwrap();
    assert_eq!(r.alpha_denominator, 20);
    assert_eq!(r.schedule.len(), 76);
    for (i, d) in r.schedule.iter().enumerate() {
        assert_eq!(d.close, end(i as i64 + 1));
        assert_eq!(d.scheduled, 72);
        assert_eq!(d.days_above, 0);
        assert_eq!(d.sum_absolute_reference, 72 * i128::from(UNIT));
        assert_eq!(d.sum_absolute_challenger, 0);
        assert_eq!(d.contribution, 6_137_056_384);
        assert_eq!(d.running_lower, (i as i128 + 1) * d.contribution - 460_600_000_000);
        assert_eq!(d.running_lower > 0, i == 75);
    }
    let more = run(&sample(1, 76, "0", |_, _| (1, 0, Some(0))), end(76)).unwrap();
    assert_eq!(more.alpha_denominator, 40);
    assert!(more.schedule.last().unwrap().running_lower < 0);
    assert_eq!(
        run(&sample(0, 20, "0", |_, _| (1, 0, Some(0))), end(20))
            .unwrap()
            .schedule,
        r.schedule[..20]
    );
    // With a premature three-day charge the analyst would cross after 58 days.
    assert!(58 * r.schedule[0].contribution > 350_600_000_000);
    assert!(r.schedule[57].running_lower < 0);
}

#[test]
fn missing_or_delayed_measurements_do_not_create_a_win() {
    let x = sample(0, 1, "0", |_, d| if d == 3 { (1, 0, None) } else { (0, 1, None) });
    let q = &run(&x, end(1)).unwrap().schedule[0];
    assert_eq!(q.absent_readings, 24);
    assert_eq!(q.scheduled, 72);
    // A different temperature per lead would incorrectly give -72.
    assert_eq!(q.worst_gain, -24 * i128::from(UNIT));
    assert_eq!(q.contribution, -3_762_549_292);
    let mut late = sample(0, 1, "0", |_, _| (1, 0, Some(0)));
    late[3] = late[3].replacen("950400", "950401", 1);
    assert!(run(&late, end(50)).unwrap_err().contains("observation clock"));
}

#[test]
fn sensor_disagreement_and_normalization_are_visible() {
    let data = sample(
        0,
        2,
        "0",
        |i, _| if i < 24 { (100, 0, Some(45)) } else { (0, 1, Some(0)) },
    );
    let r = run(&data, end(2)).unwrap();
    let a = &r.schedule[0];
    let b = &r.schedule[1];
    assert_eq!(a.days_above, 1);
    assert_eq!(b.days_above, 1);
    assert!(a.worst_gain + b.worst_gain > 0);
    // The sum of normalized daily advantages is negative even before
    // paying the cost of the sequential confidence bound.
    assert_eq!(a.worst_gain * 10, a.denominator);
    assert_eq!(b.worst_gain, -b.denominator);
    let zero = run(&sample(0, 1, "0.5", |_, _| (1, 0, Some(0))), end(1)).unwrap();
    assert_eq!(zero.schedule[0].worst_gain, 0);
    assert_eq!(zero.schedule[0].running_lower, -460_600_000_000);
    let none = run(&sample(0, 1, "0", |_, _| (1, 1, Some(0))), end(1)).unwrap();
    assert_eq!(none.schedule[0].contribution, 0);
    let adverse = run(&sample(0, 1, "0", |_, _| (0, 1, Some(0))), end(1)).unwrap();
    assert_eq!(adverse.schedule[0].contribution, -SCALE - 3_862_943_616);
}

#[test]
fn changed_policy_late_release_and_omitted_days_are_rejected() {
    let f = sample(0, 2, "0", |_, _| (1, 0, Some(0)));
    run(&f, end(2)).unwrap();
    for end in [S, end(1) - 1, end(1), end(2) - 1, end(3)] {
        assert!(run(&f, end).is_err());
    }
    for (file, from, to) in [
        (0, "demo", "other"),
        (1, "demo", "other"),
        (2, "demo", "other"),
        (3, "demo", "other"),
        (1, "A\t4\t", "B\t4\t"),
        (2, "\t777599\t", "\t777600\t"),
        (2, "\t777598\t", "\t777600\t"),
        (1, "\t864000\t777598", "\t864001\t777598"),
        (2, "B\t4\t", "B\t5\t"),
        (3, "0\t950400", "NA\t950400"),
        (3, "0\t950400", "0\t863999"),
    ] {
        let mut bad = f.clone();
        bad[file] = bad[file].replacen(from, to, 1);
        assert_ne!(f, bad);
        assert!(run(&bad, end(2)).is_err(), "{from} -> {to}");
    }
    for (file, skip) in [(1, 72), (2, 72), (3, 24)] {
        let mut bad = f.clone();
        bad[file] = f[file]
            .lines()
            .enumerate()
            .filter(|(idx, _)| *idx < 2 || *idx >= 2 + skip)
            .map(|(_, s)| s)
            .collect::<Vec<_>>()
            .join("\n");
        assert!(run(&bad, end(2)).is_err());
    }
    for (from, to) in [
        ("\t1\t864000", "\t604800\t864000"),
        ("\t128\t0\t1\t0\t4", "\t128\t0\t1\t33\t4"),
        ("\t128\t0\t1\t0\t4", "\t128\t0\t1\t0\t4,4"),
        ("\t128\t0\t1\t0\t4", "\t128\t0\t0\t0\t4"),
    ] {
        let bad = f.each_ref().map(|s| s.replacen(from, to, 1));
        assert_ne!(f, bad);
        assert!(run(&bad, end(2)).is_err());
    }
}
