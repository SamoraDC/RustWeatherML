//! Strict TSV interface to the same public API as downstream Rust consumers.
//! The receipt timestamps remain caller assertions, never inferred from row order.
#![forbid(unsafe_code)]
use probability_flux::{Clock, Input, Model, Outcome, Pilot, Schema, Stamp, Trainer};
use std::{
    env,
    error::Error,
    fs::{self, File, OpenOptions},
    io::{BufRead, BufReader, BufWriter, Read, Write},
    path::Path,
    process::{self, ExitCode},
};

type Result<T> = std::result::Result<T, Box<dyn Error>>;
const MAX_LINE: u64 = 64 * 1024;
const MAX_MODEL: u64 = 64 * 1024;
const COMMON: &[&str] = &["series", "issued", "valid", "received", "center", "sd"];
const TRAIN: &[&str] = &["observed", "observed_received", "weight"];
const USAGE:&str="probability-flux fit CUTOFF TRAIN.tsv MODEL.flux\nprobability-flux predict MODEL.flux INPUT.tsv OUTPUT.tsv\nprobability-flux explain MODEL.flux INPUT.tsv PROBABILITY OUTPUT.tsv\nprobability-flux events MODEL.flux INPUT.tsv LOW HIGH EXCEEDANCE OUTPUT.tsv\nprobability-flux bounds MODEL.flux FIRST.tsv SECOND.tsv quantile|cdf LEVEL OUTPUT.tsv\nprobability-flux inspect MODEL.flux\nRead README.md for column order. Outputs must be new files.";

fn row(source: &mut BufReader<File>, buf: &mut String) -> Result<bool> {
    buf.clear();
    let n = Read::by_ref(source).take(MAX_LINE + 1).read_line(buf)?;
    if n == 0 {
        return Ok(false);
    }
    if n as u64 > MAX_LINE {
        return Err("line exceeds 64 KiB".into());
    }
    if buf.ends_with('\n') {
        buf.pop();
        if buf.ends_with('\r') {
            buf.pop();
        }
    }
    if buf.is_empty() {
        return Err("empty record".into());
    }
    Ok(true)
}

struct Record<'a> {
    input: Input<'a>,
    labels: Vec<&'a str>,
}

struct Table {
    last: Option<(u32, i64, i64)>,
    count: u64,
    file: BufReader<File>,
    schema: Schema,
    start: usize,
}
impl Table {
    fn open(path: &Path, training: bool) -> Result<Self> {
        let mut file = BufReader::new(File::open(path)?);
        let mut header = String::new();
        if !row(&mut file, &mut header)? {
            return Err("no header".into());
        }
        let cols = header.split('\t').collect::<Vec<_>>();
        let names = cols.strip_prefix(COMMON).ok_or("wrong input columns")?;
        let names = if training {
            names.strip_prefix(TRAIN).ok_or("wrong outcome columns")?
        } else {
            names
        };
        let features = names
            .iter()
            .map(|n| n.strip_prefix("x.").ok_or("expected x.name after fixed columns"))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let schema = Schema::new(&features)?;
        Ok(Self {
            last: None,
            count: 0,
            file,
            schema,
            start: cols.len() - features.len(),
        })
    }

    fn next<'a>(&'a mut self, line: &'a mut String, x: &'a mut [f64]) -> Result<Option<Record<'a>>> {
        if !row(&mut self.file, line)? {
            if self.count == 0 {
                return Err("no examples".into());
            }
            return Ok(None);
        }
        let fields = line.split('\t').collect::<Vec<_>>();
        if fields.len() != self.start + x.len() {
            return Err("wrong field count".into());
        }
        let stamp = Stamp {
            series: fields[0].parse()?,
            issued: fields[1].parse()?,
            valid: fields[2].parse()?,
            received: fields[3].parse()?,
            clock: Clock::Receipts,
        };
        let pilot = Pilot::new(fields[4].parse()?, fields[5].parse()?)?;
        for (a, b) in x.iter_mut().zip(&fields[self.start..]) {
            *a = b.parse()?;
        }
        let input = Input::new(&self.schema, stamp, pilot, x)?;
        let key = (stamp.series, stamp.valid, stamp.valid - stamp.issued);
        if self.last.is_some_and(|last| last >= key) {
            return Err("duplicate or unordered key".into());
        }
        self.last = Some(key);
        self.count += 1;
        Ok(Some(Record {
            input,
            labels: fields[COMMON.len()..self.start].to_vec(),
        }))
    }
    fn run(mut self, mut apply: impl FnMut(Input<'_>, &[&str]) -> Result<()>) -> Result<()> {
        let mut line = String::new();
        let mut x = vec![0.; self.schema.width()];
        loop {
            let n = self.count + 2;
            let Some(r) = self.next(&mut line, &mut x).map_err(|e| format!("row {n}: {e}"))? else {
                return Ok(());
            };
            apply(r.input, &r.labels).map_err(|e| format!("row {n}: {e}"))?;
        }
    }
}

fn load(path: &Path) -> Result<Model> {
    let mut buf = Vec::new();
    File::open(path)?.take(MAX_MODEL + 1).read_to_end(&mut buf)?;
    if buf.len() as u64 > MAX_MODEL {
        return Err("oversized model".into());
    }
    let m = Model::from_bytes(&buf)?;
    if m.clock() != Clock::Receipts {
        return Err("CLI requires recorded acquisition times".into());
    }
    Ok(m)
}

/// Same-directory link gives a single visibility point without replacing
/// prior output. Fail closed on filesystems without hard links.
fn new_file(dest: &Path, write: impl FnOnce(&mut BufWriter<File>) -> Result<()>) -> Result<()> {
    if dest.symlink_metadata().is_ok() {
        return Err("destination exists".into());
    }
    let tmp = dest.with_file_name(format!(".probability-flux-{}.partial", process::id()));
    if tmp == dest {
        return Err("reserved name".into());
    }
    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let mut writer = BufWriter::new(options.open(&tmp)?);
    let done = (|| -> Result<()> {
        write(&mut writer)?;
        writer.flush()?;
        writer.get_ref().sync_all()?;
        drop(writer);
        fs::hard_link(&tmp, dest)?;
        Ok(())
    })();
    let removed = fs::remove_file(&tmp);
    done?;
    removed?;
    Ok(())
}

fn fit(cut: i64, source: &Path, dest: &Path) -> Result<()> {
    let table = Table::open(source, true)?;
    let mut training = Trainer::new(table.schema.clone(), cut, Clock::Receipts);
    table.run(|input, labels| {
        let s = input.stamp();
        let truth = Outcome {
            series: s.series,
            valid: s.valid,
            received: labels[1].parse()?,
            value: labels[0].parse()?,
        };
        training.observe(input, truth, labels[2].parse()?)?;
        Ok(())
    })?;
    let (m, r) = training.fit()?;
    let bytes = m.to_bytes();
    if Model::from_bytes(&bytes)?.to_bytes() != bytes {
        return Err("model round trip failed".into());
    }
    new_file(dest, |out| Ok(out.write_all(&bytes)?))?;
    eprintln!(
        "training_rows={} initial_train_crps={} final_train_crps={} gap={} steps={} budget={}",
        r.observations, r.initial_crps, r.final_crps, r.gap, r.steps, r.budget
    );
    Ok(())
}

fn predict(model: &Path, source: &Path, dest: &Path) -> Result<()> {
    let m = load(model)?;
    let t = Table::open(source, false)?;
    if t.schema != *m.schema() {
        return Err("wrong ordered feature names".into());
    }
    new_file(dest, |out| {
        writeln!(out,"series\tissued\tvalid\treceived\tcenter\tsd\tmean\tq025\tq10\tmedian\tq90\tq975\tenergy\tmin_gain\tmax_gain")?;
        t.run(|input, _| {
            let stamp = input.stamp();
            let p = input.pilot();
            let f = m.forecast(input)?;
            let sensitivity = f.sensitivity()?;
            let bounds = sensitivity.possible_gain();
            write!(
                out,
                "{}\t{}\t{}\t{}",
                stamp.series, stamp.issued, stamp.valid, stamp.received
            )?;
            for x in [
                p.center(),
                p.sd(),
                f.mean(),
                f.quantile(0.025)?,
                f.quantile(0.1)?,
                f.median(),
                f.quantile(0.9)?,
                f.quantile(0.975)?,
                sensitivity.energy(),
                bounds.lower,
                bounds.upper,
            ] {
                if !x.is_finite() {
                    return Err("nonfinite output".into());
                }
                write!(out, "\t{x}")?;
            }
            writeln!(out)?;
            Ok(())
        })?;
        Ok(())
    })
}

fn bounds(model: &Path, a: &Path, b: &Path, op: &str, level: f64, dest: &Path) -> Result<()> {
    let m = load(model)?;
    let mut first = Table::open(a, false)?;
    let mut second = Table::open(b, false)?;
    if first.schema != *m.schema() || second.schema != *m.schema() {
        return Err("wrong ordered feature names".into());
    }
    if !matches!(op, "quantile" | "cdf") {
        return Err(USAGE.into());
    }
    new_file(dest, |out| {
        write!(
            out,
            "series\tissued\tvalid\treceived\tquestion\tlevel\tside\tvalue\tcenter\tsd"
        )?;
        for name in m.schema().names() {
            write!(out, "\tx.{name}")?;
        }
        writeln!(out)?;
        let (mut left, mut right) = (String::new(), String::new());
        let mut x = vec![0.; m.schema().width()];
        let mut y = vec![0.; m.schema().width()];
        loop {
            let n = first.count + 2;
            let pair = (
                first
                    .next(&mut left, &mut x)
                    .map_err(|e| format!("first, row {n}: {e}"))?,
                second
                    .next(&mut right, &mut y)
                    .map_err(|e| format!("second, row {n}: {e}"))?,
            );
            let r = match pair {
                (None, None) => return Ok(()),
                (Some(u), Some(v)) => m.region(u.input, v.input).map_err(|e| format!("row {n}: {e}"))?,
                _ => return Err(format!("different lengths at row {n}").into()),
            };
            let s = r.stamp();
            let extremes = if op == "quantile" {
                r.quantile(level)?
            } else {
                r.cdf(level)?
            };
            for (side, w) in [("low", extremes.low), ("high", extremes.high)] {
                write!(
                    out,
                    "{}\t{}\t{}\t{}\t{op}\t{level}\t{side}\t{}\t{}\t{}",
                    s.series,
                    s.issued,
                    s.valid,
                    s.received,
                    w.value,
                    w.pilot.center(),
                    w.pilot.sd()
                )?;
                for v in w.features {
                    write!(out, "\t{v}")?;
                }
                writeln!(out)?;
            }
        }
    })
}

fn explain(model: &Path, source: &Path, chance: f64, dest: &Path) -> Result<()> {
    let m = load(model)?;
    let t = Table::open(source, false)?;
    if t.schema != *m.schema() {
        return Err("wrong ordered feature names".into());
    }
    new_file(dest, |out| {
        write!(
            out,
            "series\tissued\tvalid\treceived\tprobability\tpilot\tadjusted\tresidual"
        )?;
        for name in m.schema().names() {
            write!(out, "\tpart.{name}")?;
        }
        writeln!(out)?;
        t.run(|input, _| {
            let stamp = input.stamp();
            let a = m.quantile_parts(input, chance)?;
            write!(
                out,
                "{}\t{}\t{}\t{}\t{chance}\t{}\t{}\t{}",
                stamp.series, stamp.issued, stamp.valid, stamp.received, a.pilot, a.adjusted, a.residual
            )?;
            for item in a.terms {
                write!(out, "\t{item}")?;
            }
            writeln!(out)?;
            Ok(())
        })
    })
}

fn events(model: &Path, source: &Path, low: f64, high: f64, chance: f64, dest: &Path) -> Result<()> {
    if !(low.is_finite() && high.is_finite() && low <= high && chance > 0. && chance < 1.) {
        return Err("expected two finite ordered thresholds and a probability strictly between zero and one".into());
    }
    let m = load(model)?;
    let t = Table::open(source, false)?;
    if t.schema != *m.schema() {
        return Err("wrong ordered feature names".into());
    }
    new_file(dest, |out| {
        writeln!(
            out,
            "series\tissued\tvalid\treceived\tlow\thigh\tbelow\tinside\tabove\texceedance\tthreshold"
        )?;
        t.run(|input, _| {
            let s = input.stamp();
            let f = m.forecast(input)?;
            let below = f.cdf(low)?;
            let inside = f.probability(low, high)?;
            let above = f.survival(high)?;
            let threshold = f.inverse_survival(chance)?;
            if !threshold.is_finite()
                || ![below, inside, above].iter().all(|p| (0.0..=1.0).contains(p))
                || (below + inside + above - 1.).abs() > 1e-12
            {
                return Err("incoherent event probabilities".into());
            }
            writeln!(
                out,
                "{}\t{}\t{}\t{}\t{low}\t{high}\t{below:e}\t{inside:e}\t{above:e}\t{chance:e}\t{threshold}",
                s.series, s.issued, s.valid, s.received
            )?;
            Ok(())
        })
    })
}

fn run() -> Result<()> {
    let args = env::args_os().skip(1).collect::<Vec<_>>();
    match args.as_slice() {
        [op, cutoff, data, output] if op == "fit" => fit(
            cutoff.to_str().ok_or("cutoff not an integer")?.parse()?,
            Path::new(data),
            Path::new(output),
        ),
        [op, model, data, output] if op == "predict" => predict(Path::new(model), Path::new(data), Path::new(output)),
        [op, model, data, chance, output] if op == "explain" => explain(
            Path::new(model),
            Path::new(data),
            chance.to_str().ok_or(USAGE)?.parse()?,
            Path::new(output),
        ),
        [op, model, data, low, high, chance, output] if op == "events" => events(
            Path::new(model),
            Path::new(data),
            low.to_str().ok_or(USAGE)?.parse()?,
            high.to_str().ok_or(USAGE)?.parse()?,
            chance.to_str().ok_or(USAGE)?.parse()?,
            Path::new(output),
        ),
        [op, model, a, b, question, level, output] if op == "bounds" => bounds(
            Path::new(model),
            Path::new(a),
            Path::new(b),
            question.to_str().ok_or(USAGE)?,
            level.to_str().ok_or(USAGE)?.parse()?,
            Path::new(output),
        ),
        [op, model] if op == "inspect" => {
            let m = load(Path::new(model))?;
            println!(
                "format=PRBFLX01 clock=receipts cutoff={} rows={} budget={} features={}",
                m.trained_before(),
                m.observations(),
                m.budget(),
                m.schema().names().join(",")
            );
            Ok(())
        }
        [op] if op == "--help" || op == "-h" => {
            println!("{USAGE}");
            Ok(())
        }
        _ => Err(USAGE.into()),
    }
}
fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("probability-flux: {e}");
            ExitCode::FAILURE
        }
    }
}
