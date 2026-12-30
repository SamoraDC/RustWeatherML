//! Versioned binary model format. Structural checks cannot authenticate the artifact.
//! Bind its bytes to a separately reviewed digest in deployment.
use crate::{Clock, Error, Model, Schema, CELLS, MAX_WIDTH};
const MAGIC: &[u8; 8] = b"PRBFLX01";
fn take<const N: usize>(buf: &mut &[u8]) -> Result<[u8; N], Error> {
    let (a, tail) = buf.split_at_checked(N).ok_or(Error::BadModel)?;
    *buf = tail;
    a.try_into().map_err(|_| Error::BadModel)
}

impl Model {
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(MAGIC);
        out.push(match self.clock {
            Clock::Receipts => 0,
            #[cfg(feature = "research")]
            Clock::Nominal => 1,
        });
        out.push(CELLS as u8);
        out.push(self.schema.width() as u8);
        out.extend_from_slice(&self.rows.to_le_bytes());
        out.extend_from_slice(&self.before.to_le_bytes());
        for (name, profile) in self.schema.names().iter().zip(&self.profiles) {
            out.push(name.len() as u8);
            out.extend_from_slice(name.as_bytes());
            for p in profile {
                out.extend_from_slice(&p.to_le_bytes());
            }
        }
        out
    }
    pub fn from_bytes(mut b: &[u8]) -> Result<Self, Error> {
        if take::<8>(&mut b)? != *MAGIC {
            return Err(Error::BadModel);
        }
        let [mode, count, width] = take(&mut b)?;
        let clock = match mode {
            0 => Clock::Receipts,
            #[cfg(feature = "research")]
            1 => Clock::Nominal,
            _ => return Err(Error::ClockMismatch),
        };
        let n = usize::from(width);
        if count as usize != CELLS || n == 0 || n > MAX_WIDTH {
            return Err(Error::BadModel);
        }
        let rows = u64::from_le_bytes(take(&mut b)?);
        let before = i64::from_le_bytes(take(&mut b)?);
        let mut names = Vec::with_capacity(n);
        let mut profiles = Vec::with_capacity(n);
        for _ in 0..n {
            let [k] = take(&mut b)?;
            let (key, tail) = b.split_at_checked(usize::from(k)).ok_or(Error::BadModel)?;
            names.push(std::str::from_utf8(key).map_err(|_| Error::BadModel)?);
            b = tail;
            let mut p = [0.; CELLS];
            for d in &mut p {
                *d = f64::from_le_bytes(take(&mut b)?);
            }
            profiles.push(p);
        }
        if !b.is_empty() {
            return Err(Error::BadModel);
        }
        let schema = Schema::new(&names)?;
        let m = Self {
            schema,
            before,
            clock,
            rows,
            profiles,
        };
        m.validate()?;
        Ok(m)
    }
}
