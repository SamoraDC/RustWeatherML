use forecast_audit::{verify, Policy, Range, UNIT};
use std::process::Command;
const PLAN: &str = include_str!("../examples/plan.tsv");
const REF: &str = include_str!("../examples/reference.tsv");
const MOD: &str = include_str!("../examples/challenger.tsv");
const Y: &str = include_str!("../examples/readings.tsv");
fn policy() -> Policy {
    Policy::new(528, "0.5", "1").unwrap()
}
fn rejected(p: &str, a: &str, b: &str, y: &str) {
    assert!(verify(policy(), p.as_bytes(), a.as_bytes(), b.as_bytes(), y.as_bytes()).is_err());
}

#[test]
fn omitted_extra_and_permuted_keys_are_not_a_new_validation_set() {
    for (i, s) in [PLAN, REF, MOD, Y].iter().enumerate() {
        let v: Vec<_> = s.lines().collect();
        for replacement in [
            format!("{}\n{}\n{}\n", v[0], v[1], v[3]),
            format!("{s}{}\n", v[3]),
            s.replacen(v[2], v[3], 1),
            format!("{}\n{}\n{}\n{}\n", v[0], v[2], v[1], v[3]),
            s.replacen("series", "station", 1),
            s.replacen("1\t", "7\t", 1),
            format!("{s}\n"),
        ] {
            let mut a = [PLAN, REF, MOD, Y];
            a[i] = &replacement;
            rejected(a[0], a[1], a[2], a[3]);
        }
    }
    // Even if forecasts and observations agree on a repetition.
    rejected(
        &PLAN.replace("501\t525", "500\t524"),
        &REF.replace("501\t525", "500\t524"),
        &MOD.replace("501\t525", "500\t524"),
        Y,
    );
}

#[test]
fn chronology_is_part_of_the_contract() {
    rejected(PLAN, &REF.replace("\t499\t", "\t501\t"), MOD, Y);
    rejected(PLAN, REF, &MOD.replace("\t499\t", "\t501\t"), Y);
    rejected(PLAN, REF, MOD, &Y.replace("19.5\t525", "19.5\t523"));
    rejected(PLAN, REF, MOD, &Y.replace("20.6\t527", "20.6\t529"));
    rejected(&PLAN.replace("502\t526", "502\t502"), REF, MOD, Y);
    rejected(&PLAN.replace("502\t526", "502\t529"), REF, MOD, Y);
    rejected(PLAN, REF, MOD, &Y.replace("19.5", "NaN"));
    rejected(PLAN, REF, MOD, &Y.replace("19.5", "19.500000001"));
    rejected(PLAN, REF, &MOD.replace("19.4", "18.599999999999999999"), Y);
    rejected(PLAN, &REF.replace("\t18.8\t", "\tinf\t"), MOD, Y);
    rejected(PLAN, &REF.replace("\t18.8\t", &"0".repeat(65537)), MOD, Y);
    assert!(Policy::new(528, "-0.1", "1").is_err());
    assert!(Policy::new(528, "0.1", "-1").is_err());
}

#[test]
fn missing_readings_stay_in_the_calendar() {
    let shell = Y.replace("19.5\t525", "NA\tNA");
    let z = verify(
        policy(),
        PLAN.as_bytes(),
        REF.as_bytes(),
        MOD.as_bytes(),
        shell.as_bytes(),
    )
    .unwrap();
    assert_eq!(
        (z.readings, z.absent_readings, z.all.scheduled, z.all.observed),
        (3, 1, 3, 2)
    );
    assert_eq!(z.all.reference.hits, 2);
    assert_eq!(z.all.challenger.hits, 1);
    assert_eq!(z.all.reference.inside80, 2);
    assert_eq!(z.all.challenger.inside95, 1);
    assert_eq!(z.all.reference.sum_absolute, 1_600_000);
    assert_eq!(z.all.reference.sum_error, 400_000);
    rejected(
        PLAN,
        REF,
        &MOD.lines()
            .filter(|s| !s.starts_with("1\t500"))
            .collect::<Vec<_>>()
            .join("\n"),
        &shell,
    );
    rejected(PLAN, REF, MOD, &shell.replace("NA\tNA", "NA\t525"));
    rejected(
        PLAN,
        REF,
        MOD,
        &shell.replace("19\t526", "NA\tNA").replace("20.6\t527", "NA\tNA"),
    );
}

#[test]
fn one_sensor_shared_by_all_leads_can_reverse_a_robustness_verdict() {
    let p = "series\tissued\tvalid\n1\t0\t72\n1\t24\t72\n1\t48\t72\n";
    let y = "series\tvalid\tobserved\tobserved_received\n1\t72\t20\t73\n";
    fn side(pred: [&str; 3]) -> String {
        let mut b = String::from("series\tissued\tvalid\treceived\tq025\tq10\tmedian\tq90\tq975\n");
        for (i, q) in pred.into_iter().enumerate() {
            b.push_str(&format!("1\t{}\t72\t0\t{q}\t{q}\t{q}\t{q}\t{q}\n", i * 24));
        }
        b
    }
    let a = side(["19", "21", "22"]);
    let b = side(["21", "19", "21.9"]);
    let z = verify(policy(), p.as_bytes(), a.as_bytes(), b.as_bytes(), y.as_bytes()).unwrap();
    assert_eq!((z.readings, z.all.observed, z.by_series_lead.len()), (1, 3, 3));
    assert_eq!(
        z.absolute_advantage,
        Range {
            min: 100_000,
            reported: 100_000,
            max: 100_000
        }
    );
    assert_eq!(
        z.wis_advantage,
        Range {
            min: 10_000_000,
            reported: 10_000_000,
            max: 10_000_000
        }
    );
    // If distinct temperatures could be used for the same reading, the
    // first two leads would each incur a worst differential of -1.
    let mut separate = 0;
    for (x, v) in a.lines().skip(1).zip(b.lines().skip(1)) {
        let plans = format!(
            "series\tissued\tvalid\n{}\n",
            x.split('\t').take(3).collect::<Vec<_>>().join("\t")
        );
        let left = format!("{}\n{x}", a.lines().next().unwrap());
        let right = format!("{}\n{v}", b.lines().next().unwrap());
        let u = verify(
            policy(),
            plans.as_bytes(),
            left.as_bytes(),
            right.as_bytes(),
            y.as_bytes(),
        )
        .unwrap();
        separate += u.absolute_advantage.min;
    }
    assert_eq!(separate, -1_900_000);
}

#[test]
fn issued_chronology_is_not_target_chronology() {
    let p = "series\tissued\tvalid\n1\t0\t72\n1\t1\t5\n1\t5\t72\n1\t6\t7\n2\t0\t1\n";
    let y = "series\tvalid\tobserved\tobserved_received\n1\t5\t0\t5\n1\t7\t1\t9\n1\t72\t1\t73\n2\t1\tNA\tNA";
    let mut a = String::from("series\tissued\tvalid\treceived\tq025\tq10\tmedian\tq90\tq975\n");
    for s in p.lines().skip(1) {
        a.push_str(&format!("{s}\t0\t-2\t-1\t0\t1\t2\n"));
    }
    let r = verify(policy(), p.as_bytes(), a.as_bytes(), a.as_bytes(), y.as_bytes()).unwrap();
    assert_eq!((r.all.observed, r.readings, r.absent_readings), (4, 4, 1));
    assert_eq!(r.all.challenger.sum_error, -3 * i128::from(UNIT));
    assert_eq!(r.by_series_lead[&(2, 1)].observed, 0);
    assert_eq!(r.wis_advantage, Range::default());
    assert_eq!(r.absolute_advantage, Range::default());
}

#[test]
fn cli_never_prints_partial_scores() {
    let run = |file: &str| {
        Command::new(env!("CARGO_BIN_EXE_forecast-audit"))
            .args([
                "528",
                "0.5",
                "1",
                "examples/plan.tsv",
                "examples/reference.tsv",
                "examples/challenger.tsv",
                file,
            ])
            .output()
            .unwrap()
    };
    let good = run("examples/readings.tsv");
    assert!(good.status.success());
    let out = String::from_utf8(good.stdout).unwrap();
    assert!(out.contains("advantage\twis\t"));
    assert!(out.contains("\t300000000\n"));
    let bad = run("examples/plan.tsv");
    assert!(!bad.status.success());
    assert!(bad.stdout.is_empty());
}
