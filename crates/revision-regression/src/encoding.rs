use crate::{fit::Head, Clock, Error, Layout, Model};
const MAGIC: &[u8; 8] = b"REVREG01";

// A small file-integrity check for accidental changes. For provenance rely on
// the separate immutable artifact digest. This format does not authenticate a sender.
fn checksum(data: &[u8]) -> u32 {
    let mut a = 1u32;
    let mut b = 0u32;
    for &x in data {
        a = (a + u32::from(x)) % 65521;
        b = (a + b) % 65521;
    }
    a | (b << 16)
}

impl Model {
    /// Portable little-endian format. The two clock types have distinct tags.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut b = MAGIC.to_vec();
        let l = self.layout;
        b.extend_from_slice(&l.schema.to_le_bytes());
        b.extend_from_slice(&self.stop.to_le_bytes());
        b.extend_from_slice(&l.horizon.to_le_bytes());
        b.push(l.current as u8);
        b.push(l.revision as u8);
        b.push(match l.clock {
            Clock::Recorded => 0,
            #[cfg(feature = "research")]
            Clock::Nominal => 1,
        });
        for block in [
            &self.gamma,
            &self.point.level,
            &self.point.step,
            &self.size.level,
            &self.size.step,
        ] {
            for x in block {
                b.extend_from_slice(&x.to_le_bytes());
            }
        }
        b.extend_from_slice(&checksum(&b).to_le_bytes());
        b
    }

    pub fn from_bytes(b: &[u8]) -> Result<Self, Error> {
        if b.len() < 33 || &b[..8] != MAGIC {
            return Err(Error::InvalidModel);
        }
        let schema = u64::from_le_bytes(b[8..16].try_into().unwrap());
        let stop = i64::from_le_bytes(b[16..24].try_into().unwrap());
        let horizon = u16::from_le_bytes(b[24..26].try_into().unwrap());
        let (p, q) = (b[26] as usize, b[27] as usize);
        let clock = match b[28] {
            0 => Clock::Recorded,
            #[cfg(feature = "research")]
            1 => Clock::Nominal,
            _ => return Err(Error::InvalidModel),
        };
        let layout = Layout {
            schema,
            current: p,
            revision: q,
            horizon,
            clock,
        };
        layout.validate().map_err(|_| Error::InvalidModel)?;
        let bytes = 8 * (p * q + 2 * p + 2 * q);
        if b.len() != 33 + bytes || checksum(&b[..29 + bytes]).to_le_bytes() != b[29 + bytes..] {
            return Err(Error::InvalidModel);
        }
        let mut numbers = b[29..29 + bytes]
            .as_chunks::<8>()
            .0
            .iter()
            .copied()
            .map(f64::from_le_bytes);
        let mut read = |n: usize| -> Result<Vec<f64>, Error> {
            let r: Vec<_> = numbers.by_ref().take(n).collect();
            if !r.iter().all(|x| x.is_finite() && x.abs() <= 1e5) {
                return Err(Error::InvalidModel);
            }
            Ok(r)
        };
        let gamma = read(p * q)?;
        let point = Head {
            level: read(p)?,
            step: read(q)?,
        };
        let size = Head {
            level: read(p)?,
            step: read(q)?,
        };
        Ok(Self {
            layout,
            stop,
            gamma,
            point,
            size,
        })
    }
}
