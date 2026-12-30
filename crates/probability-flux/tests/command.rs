//! End-to-end check. No external packages or weather archive.
use probability_flux::{Clock, Input, Model, Pilot, Stamp};
use std::{
    fs,
    path::PathBuf,
    process::Command,
    sync::atomic::{AtomicU32, Ordering},
};

struct Folder(PathBuf);
impl Folder {
    fn new() -> Self {
        static NEXT: AtomicU32 = AtomicU32::new(1);
        let dir = std::env::temp_dir().join(format!(
            "flux-command-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&dir).unwrap();
        Self(dir)
    }
    fn write(&self, name: &str, body: &str) {
        fs::write(self.0.join(name), body).unwrap();
    }
    fn read(&self, name: &str) -> Vec<u8> {
        fs::read(self.0.join(name)).unwrap()
    }
    fn cli(&self, args: &[&str], pass: bool) -> String {
        let out = Command::new(env!("CARGO_BIN_EXE_probability-flux"))
            .current_dir(&self.0)
            .args(args)
            .output()
            .unwrap();
        let msg = String::from_utf8_lossy(&out.stderr);
        assert_eq!(out.status.success(), pass, "{msg}");
        if !pass {
            assert!(!msg.contains("panicked"), "{msg}");
            assert!(msg.starts_with("probability-flux: "));
        }
        assert!(!fs::read_dir(&self.0)
            .unwrap()
            .any(|p| p.unwrap().path().extension().is_some_and(|e| e == "partial")));
        String::from_utf8(out.stdout).unwrap()
    }
    fn train(&self) {
        let mut file = TRAIN.to_owned();
        for i in 1..=50 {
            let z = if i % 2 == 1 { 1 } else { -1 };
            file.push_str(&format!(
                "1\t{}\t{}\t{}\t0\t1\t{}\t{}\t1\t1\t{}\n",
                3 * i,
                3 * i + 1,
                3 * i - 1,
                z,
                3 * i + 2,
                z
            ));
        }
        self.write("train", &file);
        self.cli(&["fit", "160", "train", "model"], true);
    }
}
impl Drop for Folder {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.0).unwrap();
    }
}
const TRAIN: &str =
    "series\tissued\tvalid\treceived\tcenter\tsd\tobserved\tobserved_received\tweight\tx.const\tx.sign\n";
const PREDICT: &str = "series\tissued\tvalid\treceived\tcenter\tsd\tx.const\tx.sign\n";
const ROW: &str = "1\t160\t184\t160\t10\t0.8\t1\t-1";
const APPLY: &[&str] = &["predict", "model", "new", "out"];

#[test]
fn cli_matches_rust_and_cannot_overwrite() {
    let f = Folder::new();
    f.train();
    let model = f.read("model");
    let text = f.cli(&["inspect", "model"], true);
    assert!(text.contains("cutoff=160 rows=50") && text.contains("features=const,sign"));
    f.write("new", &format!("{PREDICT}{ROW}").replace('\n', "\r\n"));
    f.cli(APPLY, true);
    let bytes = f.read("out");
    let table = std::str::from_utf8(&bytes).unwrap();
    let out = table
        .lines()
        .nth(1)
        .unwrap()
        .split('\t')
        .map(|a| a.parse::<f64>().unwrap())
        .collect::<Vec<_>>();
    assert_eq!(out.len(), 15);
    assert_eq!(&out[..4], &[1., 160., 184., 160.]);
    let m = Model::from_bytes(&model).unwrap();
    let s = Stamp {
        series: 1,
        issued: 160,
        valid: 184,
        received: 160,
        clock: Clock::Receipts,
    };
    let law = m
        .forecast(Input::new(m.schema(), s, Pilot::new(10., 0.8).unwrap(), &[1., -1.]).unwrap())
        .unwrap();
    assert_eq!(out[9], law.median());
    assert_eq!(out[12], law.sensitivity().unwrap().energy());
    assert!(out[7..12].windows(2).all(|w| w[0] < w[1]));
    f.cli(APPLY, false);
    f.cli(&["fit", "160", "train", "model"], false);
    assert_eq!(bytes, f.read("out"));
    assert_eq!(model, f.read("model"));
}

#[test]
fn invalid_input_after_one_forecast_leaves_no_partial_output() {
    let f = Folder::new();
    f.train();
    for malformed in [
        ROW.to_owned(),
        String::from("1\t161\t190\t162\t10\t1\t1\t1"),
        String::from("2\t159\t190\t140\t10\t1\t1\t1"),
        String::from("2\t160\t190\t140\t10\t1\t1\tNaN"),
        String::from("2\t160\t190\t140\t10\t1\t1\t1\t1"),
        "\t".repeat(65537),
    ] {
        f.write("new", &format!("{PREDICT}{ROW}\n{malformed}\n"));
        f.cli(APPLY, false);
        assert!(!f.0.join("out").exists());
    }
    for header in [
        TRAIN.to_owned(),
        PREDICT.to_owned(),
        PREDICT.replace("x.const\tx.sign", "x.sign\tx.const"),
        PREDICT.replace("x.sign", "observed"),
    ] {
        f.write(
            "new",
            &if header == PREDICT {
                header
            } else {
                format!("{header}{ROW}")
            },
        );
        f.cli(APPLY, false);
        assert!(!f.0.join("out").exists());
    }
    f.write("model", &"z".repeat(65537));
    f.cli(&["inspect", "model"], false);
}

#[test]
fn training_needs_an_exclusive_cutoff() {
    let f = Folder::new();
    for r in [
        "1\t5\t9\t5\t0\t1\t2\t10\t1\t1\t0",
        "1\t5\t9\t6\t0\t1\t2\t9\t1\t1\t0",
        "1\t5\t9\t5\t0\t1\t2\t8\t1\t1\t0",
        "1\t5\t9\t5\t0\t1\t2\t9\t0\t1\t0",
    ] {
        f.write("train", &format!("{TRAIN}{r}"));
        f.cli(&["fit", "10", "train", "model"], false);
        assert!(!f.0.join("model").exists());
    }
}

#[test]
fn paired_inputs_witness_both_bounds_and_reject_partial_or_mismatched_files() {
    let f = Folder::new();
    f.train();
    let changed = "1\t160\t184\t158\t10.3\t0.9\t1\t1";
    let later = "1\t162\t186\t161\t10.3\t0.8\t1\t-1";
    let pairs = format!("{PREDICT}{ROW}\n{later}\n");
    f.write("a", &pairs);
    let args = |q: &'static str, p: &'static str, out: &'static str| ["bounds", "model", "a", "b", q, p, out];
    for s in [
        format!("{PREDICT}{changed}"),
        format!("{PREDICT}{changed}\n{ROW}"),
        format!("{PREDICT}{changed}\n{}", later.replace("186", "187")),
        format!("{PREDICT}{changed}\n{}", later.replace("161", "163")),
        pairs.replace("x.sign", "x.other"),
    ] {
        f.write("b", &s);
        f.cli(&args("quantile", "0.5", "bad"), false);
        assert!(!f.0.join("bad").exists());
    }
    f.write("b", &format!("{PREDICT}{changed}\n{later}\n"));
    f.cli(&args("quantile", "0", "bad"), false);
    f.cli(&args("cdf", "NaN", "bad"), false);
    f.cli(&args("unknown", "0.2", "bad"), false);
    let model = Model::from_bytes(&f.read("model")).unwrap();
    for (q, p, out) in [("quantile", "0.5", "median"), ("cdf", "10", "below")] {
        let call = args(q, p, out);
        f.cli(&call, true);
        f.cli(&call, false);
        let t = String::from_utf8(f.read(out)).unwrap();
        assert_eq!(t.lines().count(), 5);
        let mut values = vec![];
        for (i, line) in t.lines().skip(1).enumerate() {
            let fields = line.split('\t').collect::<Vec<_>>();
            assert_eq!(fields.len(), 12);
            assert_eq!(fields[6], ["low", "high"][i % 2]);
            let num = |i: usize| fields[i].parse::<f64>().unwrap();
            let stamp = Stamp {
                series: 1,
                issued: num(1) as i64,
                valid: num(2) as i64,
                received: num(3) as i64,
                clock: Clock::Receipts,
            };
            let x = [num(10), num(11)];
            let witness = Input::new(model.schema(), stamp, Pilot::new(num(8), num(9)).unwrap(), &x).unwrap();
            let forecast = model.forecast(witness).unwrap();
            let v = if q == "quantile" {
                forecast.quantile(num(5))
            } else {
                forecast.cdf(num(5))
            }
            .unwrap();
            assert_eq!(v, num(7));
            values.push(v);
        }
        assert!(values[0] < values[1]);
        assert_eq!(values[2], values[3]);
    }
}

#[test]
fn events_preserve_tiny_probabilities_and_fail_closed() {
    let f = Folder::new();
    f.train();
    f.write("new", &format!("{PREDICT}{ROW}"));
    let args = ["events", "model", "new", "32", "33", "1e-120", "tail"];
    f.cli(&args, true);
    let data = f.read("tail");
    let values = std::str::from_utf8(&data)
        .unwrap()
        .lines()
        .nth(1)
        .unwrap()
        .split('\t')
        .map(|x| x.parse::<f64>().unwrap())
        .collect::<Vec<_>>();
    assert_eq!(values.len(), 11);
    assert_eq!(&values[..6], &[1., 160., 184., 160., 32., 33.]);
    assert_eq!(values[6], 1.);
    for v in &values[7..9] {
        assert!(*v > 0. && *v < 1e-18)
    }
    assert_eq!(values[9], 1e-120);
    assert!(values[10] > 33.);
    f.cli(&args, false);
    assert_eq!(data, f.read("tail"));
    for (l, h, p) in [
        ("2", "1", "0.5"),
        ("NaN", "1", "0.9"),
        ("0", "Inf", "0.5"),
        ("0", "1", "1"),
        ("0", "1", "0"),
        ("0", "1", "NaN"),
    ] {
        f.cli(&["events", "model", "new", l, h, p, "bad"], false);
        assert!(!f.0.join("bad").exists())
    }
    f.write("new", &format!("{PREDICT}{ROW}\n{ROW}\n"));
    f.cli(&["events", "model", "new", "1", "2", "0.025", "partial"], false);
    assert!(!f.0.join("partial").exists())
}

#[test]
fn explanation_outputs_each_feature_once_and_never_commits_a_partial_file() {
    let demo = Folder::new();
    demo.train();
    demo.write(
        "x",
        &format!("{PREDICT}1\t161\t162\t160\t17\t1.5\t1\t1\n1\t161\t163\t159\t18\t2\t1\t-1\n"),
    );
    demo.cli(&["explain", "model", "x", "0.5", "parts"], true);
    let table = String::from_utf8(demo.read("parts")).unwrap();
    let mut rows = table.lines();
    assert_eq!(
        rows.next().unwrap(),
        "series\tissued\tvalid\treceived\tprobability\tpilot\tadjusted\tresidual\tpart.const\tpart.sign"
    );
    for k in 0..2 {
        let values: Vec<f64> = rows.next().unwrap().split('\t').map(|a| a.parse().unwrap()).collect();
        assert_eq!(values.len(), 10);
        assert_eq!(values[4], 0.5);
        assert_eq!(values[5], 17. + k as f64);
        assert!(values[7].abs() < 1e-10);
        assert!((values[5] + values[8] + values[9] - values[6]).abs() < 1e-10);
    }
    assert!(rows.next().is_none());
    demo.cli(&["explain", "model", "x", "0.5", "parts"], false);
    assert_eq!(demo.read("parts"), table.as_bytes());
    demo.cli(&["explain", "model", "x", "0", "new"], false);
    assert!(!demo.0.join("new").exists());
    demo.write(
        "x",
        &format!("{PREDICT}1\t161\t162\t160\t17\t1.5\t1\t1\n1\t161\t163\t162\t18\t2\t1\t-1\n"),
    );
    demo.cli(&["explain", "model", "x", "0.5", "new"], false);
    assert!(!demo.0.join("new").exists());
}
