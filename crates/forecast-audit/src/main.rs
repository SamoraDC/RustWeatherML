#![forbid(unsafe_code)]
use forecast_audit::{verify, Audit, Cell, Policy, Range, Totals, UNIT, WIS_UNIT};
use std::{
    env,
    error::Error,
    fs::File,
    io::{self, BufReader, Write},
    process::ExitCode,
};

fn sides(out: &mut impl Write, rows: &Cell, series: &str, lead: &str) -> io::Result<()> {
    for (arm, s) in [("reference", &rows.reference), ("challenger", &rows.challenger)] {
        let n = rows.observed;
        write!(out, "score\t{series}\t{lead}\t{arm}\t{}\t{n}", rows.scheduled)?;
        let Totals {
            sum_error,
            sum_absolute,
            sum_wis,
            hits,
            inside80,
            inside95,
            sum_width80,
            sum_width95,
        } = *s;
        for (v, d) in [
            (sum_absolute, UNIT),
            (sum_wis, WIS_UNIT),
            (sum_error, UNIT),
            (hits.into(), 1),
            (inside80.into(), 1),
            (inside95.into(), 1),
            (sum_width80, UNIT),
            (sum_width95, UNIT),
        ] {
            if n == 0 {
                write!(out, "\tNA")?;
            } else {
                write!(out, "\t{:.12}", v as f64 / (d as f64 * n as f64))?;
            }
        }
        writeln!(out)?;
    }
    Ok(())
}

fn print(out: &mut impl Write, policy: Policy, audit: &Audit) -> io::Result<()> {
    writeln!(
        out,
        "# as_of={} radius_ticks={} tolerance_ticks={} readings={} absent_readings={}",
        policy.as_of(),
        policy.radius_ticks(),
        policy.tolerance_ticks(),
        audit.readings,
        audit.absent_readings
    )?;
    writeln!(
        out,
        "type\tseries\tlead\tarm\tscheduled\tobserved\tmae\twis\tbias\thit\tcoverage80\tcoverage95\twidth80\twidth95"
    )?;
    sides(out, &audit.all, "all", "all")?;
    for (&(id, h), s) in &audit.by_series_lead {
        sides(out, s, &id.to_string(), &h.to_string())?;
    }
    writeln!(out, "# advantage = reference loss - challenger loss")?;
    writeln!(
        out,
        "type\tloss\tmin\treported\tmax\tmin_num\treported_num\tmax_num\tdenominator"
    )?;
    for (name, r, scale) in [
        ("mae", audit.absolute_advantage, UNIT),
        ("wis", audit.wis_advantage, WIS_UNIT),
    ] {
        let Range { min, reported, max } = r;
        let den = i128::from(audit.all.observed) * i128::from(scale);
        let mean = |v: i128| v as f64 / den as f64;
        writeln!(
            out,
            "advantage\t{name}\t{:.12}\t{:.12}\t{:.12}\t{min}\t{reported}\t{max}\t{den}",
            mean(min),
            mean(reported),
            mean(max)
        )?;
    }
    out.flush()
}

fn progress(out: &mut impl Write, report: &forecast_audit::sequential::Report) -> io::Result<()> {
    writeln!(
        out,
        "# robust normalized daily absolute gain, oldest issue, lag=4, one-sided, no future claim"
    )?;
    writeln!(out,"# plan={} reference={} challenger={} as_of={} planned_days={} alpha=1/{} radius_ticks={} floor_ticks={} temperature_scale={} bound_scale={}",
        report.plan,report.reference,report.challenger,report.as_of,report.planned_days,report.alpha_denominator,report.radius,report.floor,UNIT,forecast_audit::sequential::SCALE)?;
    writeln!(out,"valid_start\tclose\tscheduled\tabsent_readings\tsum_absolute_reference\tsum_absolute_challenger\tsum_disagreement\tworst_gain\tdenominator\tdays_above\tcontribution\trunning_lower")?;
    for d in &report.schedule {
        writeln!(
            out,
            "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
            d.valid_start,
            d.close,
            d.scheduled,
            d.absent_readings,
            d.sum_absolute_reference,
            d.sum_absolute_challenger,
            d.sum_disagreement,
            d.worst_gain,
            d.denominator,
            d.days_above,
            d.contribution,
            d.running_lower
        )?;
    }
    out.flush()
}

fn run() -> std::result::Result<(), Box<dyn Error>> {
    let args = env::args_os().skip(1).collect::<Vec<_>>();
    if let [op, cutoff, plan, a, b, y] = args.as_slice() {
        if op == "sequential" {
            let report = forecast_audit::sequential::monitor(
                cutoff.to_str().ok_or("bad cutoff")?.parse()?,
                BufReader::new(File::open(plan)?),
                BufReader::new(File::open(a)?),
                BufReader::new(File::open(b)?),
                BufReader::new(File::open(y)?),
            )?;
            progress(&mut io::stdout().lock(), &report)?;
            return Ok(());
        }
    }
    let [as_of, radius, tolerance, plan, a, b, y] = args.as_slice() else {
        return Err(
            "usage: forecast-audit AS_OF RADIUS TOLERANCE PLAN.tsv REFERENCE.tsv CHALLENGER.tsv READINGS.tsv\n   or: forecast-audit sequential AS_OF CAMPAIGN.tsv REFERENCE.tsv CHALLENGER.tsv READINGS.tsv".into(),
        );
    };
    let policy = Policy::new(
        as_of.to_str().ok_or("bad cutoff")?.parse()?,
        radius.to_str().ok_or("bad radius")?,
        tolerance.to_str().ok_or("bad tolerance")?,
    )?;
    let audit = verify(
        policy,
        BufReader::new(File::open(plan)?),
        BufReader::new(File::open(a)?),
        BufReader::new(File::open(b)?),
        BufReader::new(File::open(y)?),
    )?;
    print(&mut io::stdout().lock(), policy, &audit)?;
    Ok(())
}
fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("forecast-audit: {e}");
            ExitCode::FAILURE
        }
    }
}
