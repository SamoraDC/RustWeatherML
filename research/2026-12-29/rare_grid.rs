//! Test-only public API probe. Build against either saved distribution.
use probability_flux::{Clock, Forecast, Input, Model, Pilot, Stamp, CELLS};
use std::f64::consts::PI;
fn make(k: usize, pilot: Pilot) -> Forecast {
    let mut b = b"PRBFLX01".to_vec();
    b.extend([0, CELLS as u8, 1]);
    b.extend(40_u64.to_le_bytes());
    b.extend(1_i64.to_le_bytes());
    b.extend([1, b'x']);
    for i in 0..CELLS {
        let positive = if k <= 2 { i < CELLS / 2 } else { i % 2 == 0 };
        let shift: f64 = if k == 0 {
            0.0
        } else if positive == (k % 2 == 0) {
            0.9
        } else {
            -0.9
        };
        b.extend(shift.to_le_bytes());
    }
    let m = Model::from_bytes(&b).unwrap();
    assert_eq!(b, m.to_bytes());
    let stamp = Stamp {
        series: 1,
        issued: 2,
        valid: 26,
        received: 1,
        clock: Clock::Receipts,
    };
    m.forecast(Input::new(m.schema(), stamp, pilot, &[1.0]).unwrap())
        .unwrap()
}
fn main() {
    let pilot = Pilot::new(0., PI / 3_f64.sqrt()).unwrap();
    let s = pilot.scale();
    for k in 0..5 {
        let law = make(k, pilot);
        println!(
            "P,{k},{s:.17e},{}",
            law.boundaries()
                .iter()
                .map(|v| format!("{v:.17e}"))
                .collect::<Vec<_>>()
                .join(",")
        );
        let emit = |kind: &str, l: f64, h: f64| {
            let p = law.probability(l, h).unwrap();
            #[cfg(old)]
            let q = 1.0 - law.cdf(l).unwrap();
            #[cfg(not(old))]
            let q = law.survival(l).unwrap();
            println!("{kind},{k},{l:.17e},{h:.17e},{p:.17e},{q:.17e}");
        };
        for &sign in &[-1., 1.] {
            for z in [
                0., 0.5, 1., 2., 3., 4., 5., 8., 10., 15., 20., 25., 30., 33., 35., 36., 37., 38., 40., 45., 60., 90.,
                120., 200., 300., 500., 650., 680., 690., 700., 710., 730., 740., 744., 745., 746., 750.,
            ] {
                let a = sign * z * s;
                for width in [1e-8, 1e-5, 0.01, 0.5, 1., 2., 5., 10.] {
                    emit(if z <= 700. { "G" } else { "T" }, a, a + width * s);
                }
                emit("A", a, a.next_up());
            }
        }
        for j in 1..CELLS {
            let u = j as f64 / CELLS as f64;
            let z = s * (u / (1. - u)).ln();
            for (l, h) in [
                (z.next_down(), z),
                (z, z.next_up()),
                (z.next_down(), z.next_up()),
                (z - 1e-12, z + 1e-12),
                (z - 1e-9, z + 1e-9),
            ] {
                emit("K", l, h);
            }
        }
        #[cfg(not(old))]
        for j in 1..=300 {
            let p = 10_f64.powi(-j);
            let y = law.inverse_survival(p).unwrap();
            let back = law.survival(y).unwrap();
            println!("Q,{k},{p:.17e},{y:.17e},{back:.17e}");
        }
    }
}
