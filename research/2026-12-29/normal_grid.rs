//! Synthetic grid for the numerical audit. Build as an isolated executable.
#![forbid(unsafe_code)]
#[path = "../../src/models/numeric.rs"]
#[allow(dead_code)]
mod numeric;
use std::io::{self, Write};

fn main() -> io::Result<()> {
    let mut stream = io::BufWriter::new(io::stdout().lock());
    let mut emit = |z: f64| -> io::Result<()> {
        let (phi, p) = numeric::normal(z);
        for x in [z, phi, p] {
            stream.write_all(&x.to_le_bytes())?;
        }
        Ok(())
    };
    for i in -78000..=78000 {
        emit(f64::from(i) / 2000.)?;
    }
    for x in [
        -f64::MAX,
        -1e6,
        -40.,
        -39.,
        -8.,
        -3.,
        -2.,
        -0.,
        0.,
        2.,
        3.,
        8.,
        39.,
        40.,
        1e6,
        f64::MAX,
    ] {
        for z in [x.next_down(), x, x.next_up()] {
            emit(z)?;
        }
    }
    stream.flush()
}
