//! Optional local collection, entirely separate from model training or publishing.
//! Replay is offline and requires both the UTC acquisition id and the recorded hash.
use anyhow::{bail, Result};
use rust_weather_ml::training::receipts;
fn main() -> Result<()> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    let (id, hash) = match &args[..] {
        [cmd] if cmd == "collect-live" => receipts::capture()?,
        [cmd, id, hash] if cmd == "replay" => (id.parse()?, hash.clone()),
        _ => bail!("usage: receipts collect-live | receipts replay <ns> <sha256>"),
    };
    let restored = receipts::load(id, &hash)?;
    println!("acquisition {id} digest {hash}");
    println!(
        "replayed {} sites, cutoff {}, {} input warnings",
        restored.series.len(),
        restored.issue,
        restored.problems.len()
    );
    Ok(())
}
