//! Compare deserialization, evaluation and numerical inversion with the
//! proved rational reference. Run after lake build in formal.
use probability_flux::{Clock, Input, Model, Pilot, Schema, Stamp};
use std::process::Command;

fn fixture(r: usize) -> (Model, Vec<f64>) {
    let mut b = b"PRBFLX01".to_vec();
    b.extend_from_slice(&[0, 20, 3]);
    b.extend_from_slice(&80_u64.to_le_bytes());
    b.extend_from_slice(&125_i64.to_le_bytes());
    let mut features = vec![];
    for k in 0..3 {
        b.extend_from_slice(&[1, b'a' + k as u8]);
        for j in 0..20usize {
            let h = j % 10;
            let a = ((61 * r + 47 * k + 17 * h + 13 * h * h) % 256) as f64 / 1024.;
            let delta = if j < 10 { a } else { -a };
            b.extend_from_slice(&delta.to_le_bytes());
        }
        features.push(((7 * r + 23 * k + 3 * r * k) % 129) as f64 / 64. - 1.);
    }
    let model = Model::from_bytes(&b).unwrap();
    assert_eq!(model.to_bytes(), b);
    (model, features)
}

#[test]
#[ignore = "requires Lake and the compiled Formal.FluxExact module"]
fn rational_distribution_reference() {
    let out = Command::new("lake")
        .args(["env", "lean", "--run", "FluxReplay.lean"])
        .current_dir("formal")
        .output()
        .expect("run Lean reference");
    assert!(
        out.status.success(),
        "{}\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let text = String::from_utf8(out.stdout).unwrap();
    let mut lines = text.lines();
    let schema = Schema::new(&["a", "b", "c"]).unwrap();
    let stamp = Stamp {
        series: 7,
        valid: 150,
        issued: 126,
        received: 125,
        clock: Clock::Receipts,
    };
    let mut largest: f64 = 0.;
    for r in 0..16 {
        let (model, x) = fixture(r);
        let pilot = Pilot::new(-19. + r as f64, 0.25 + r as f64 / 4.).unwrap();
        let input = Input::new(&schema, stamp, pilot, &x).unwrap();
        let f = model.forecast(input).unwrap();
        for q in 0..=80 {
            let nums: Vec<i64> = lines
                .next()
                .unwrap()
                .split_whitespace()
                .map(|w| w.parse().unwrap())
                .collect();
            assert_eq!(nums.len(), 4);
            assert_eq!(nums[0], r as i64);
            assert_eq!(nums[1], q);
            let exact = nums[2] as f64 / nums[3] as f64;
            if q % 4 == 0 {
                largest = largest.max((f.boundaries()[q as usize / 4] - exact).abs());
            }
            if q > 0 && q < 80 {
                let target = pilot.baseline().quantile(q as f64 / 80.).unwrap();
                largest = largest.max((f.cdf(target).unwrap() - exact).abs());
                largest = largest.max((f.quantile(exact).unwrap() - target).abs());
            }
        }
    }
    assert!(lines.next().is_none());
    println!("1296 rational ranks, largest absolute difference {largest:e}");
    assert!(largest < 1e-11);
}
