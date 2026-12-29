//! Never use the production pinball score or its sweep in this check.
//! Recalculate weighted interval scores at every knot by direct comparison.
use forecast_audit::{verify, Policy, Range, UNIT};

type Q = [i64; 5];
fn losses(q: Q, y: i64) -> [i128; 2] {
    let point = (q[2] - y).abs();
    let penalty = |a: usize, b: usize| 40 * ((q[a] - y).max(0) + (y - q[b]).max(0));
    let intervals = 4 * (q[3] - q[1]) + (q[4] - q[0]) + penalty(1, 3) + penalty(0, 4);
    [point.into(), (20 * point + intervals).into()]
}

fn brute(cases: &[(Q, Q)], y: i64, radius: i64) -> [Range; 2] {
    let total = |v| {
        let mut out = [0i128; 2];
        for &(a, b) in cases {
            let (l, r) = (losses(a, v), losses(b, v));
            out[0] += l[0] - r[0];
            out[1] += l[1] - r[1];
        }
        out
    };
    let mut r = total(y).map(|reported| Range {
        min: reported,
        reported,
        max: reported,
    });
    for t in [y - radius, y + radius].into_iter().chain(
        cases
            .iter()
            .flat_map(|(a, b)| a.iter().chain(b))
            .copied()
            .filter(|&v| v >= y - radius && v <= y + radius),
    ) {
        for (m, z) in r.iter_mut().zip(total(t)) {
            m.min = m.min.min(z);
            m.max = m.max.max(z);
        }
    }
    r
}

fn number(v: i64) -> String {
    format!(
        "{}{}.{:06}",
        if v < 0 { "-" } else { "" },
        v.abs() / UNIT,
        v.abs() % UNIT
    )
}

#[test]
fn reference_implementation_all_breakpoints_ties_swap_and_zero_radius() {
    let mut state = 2779u64;
    let mut draw = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state % 2_000_001) as i64 - 1_000_000
    };
    let mut m = 0;
    for case in 0..1024 {
        let mut plan = "series\tissued\tvalid\n".to_string();
        let mut left = "series\tissued\tvalid\treceived\tq025\tq10\tmedian\tq90\tq975\n".to_string();
        let mut right = left.clone();
        let y = draw();
        let radius = if case % 11 == 0 { 0 } else { draw().abs() * 2 };
        let obs = format!("series\tvalid\tobserved\tobserved_received\n1\t100\t{}\t101", number(y));
        let mut data = vec![];
        for t in 0..1 + case % 17 {
            let mut gen = || {
                let mut arr = std::array::from_fn(|_| draw());
                if t % 3 == 0 {
                    arr[1] = arr[0];
                }
                if t % 5 == 0 {
                    arr[3] = y;
                }
                if t % 7 == 0 {
                    arr[4] = y - radius;
                }
                arr.sort_unstable();
                arr
            };
            let a = gen();
            let b = if case % 19 == 0 { a } else { gen() };
            data.push((a, b));
            plan.push_str(&format!("1\t{t}\t100\n"));
            for (file, vals) in [(&mut left, a), (&mut right, b)] {
                file.push_str(&format!("1\t{t}\t100\t0\t{}\n", vals.map(number).join("\t")));
            }
            m += 1;
        }
        let p = Policy::new(101, &number(radius), "0.5").unwrap();
        let check = |a: &str, b: &str| verify(p, plan.as_bytes(), a.as_bytes(), b.as_bytes(), obs.as_bytes()).unwrap();
        let x = check(&left, &right);
        let z = check(&right, &left);
        let expected = brute(&data, y, radius);
        for ((actual, swapped), want) in [x.absolute_advantage, x.wis_advantage]
            .into_iter()
            .zip([z.absolute_advantage, z.wis_advantage])
            .zip(expected)
        {
            assert_eq!(actual, want, "case {case}");
            assert_eq!(actual.min, -swapped.max);
            assert_eq!(actual.max, -swapped.min);
            assert_eq!(actual.reported, -swapped.reported);
        }
        assert_eq!(x.all.reference, z.all.challenger);
        assert_eq!(x.all.challenger, z.all.reference);
        let sums = data.iter().map(|(q, _)| losses(*q, y)[1]).sum::<i128>();
        assert_eq!(x.all.reference.sum_wis, sums);
    }
    eprintln!("1024 generated groups, {m} paired rows, both directions checked");
}
