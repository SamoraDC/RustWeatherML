//! The physically isolated exploration export, in NumPy's contiguous little-endian f32 layout.
//! No Python runtime, pickle deserialization, inference from filenames or fallback to the mixed cache.
use super::hourly::BEFORE;
use crate::{
    clock::{date_start, to_utc, Hour},
    data::{observations::Obs, open_meteo::MODELS, CitySeries, GUST, LEADS, N_MODELS, N_PHYS, WIND},
    stations::STATIONS,
};
use anyhow::{ensure, Context, Result};
use chrono::{Datelike, NaiveDate};
use serde::Deserialize;
use std::{
    fs::{self, File},
    io::{BufReader, Read, Seek, SeekFrom},
    path::Path,
};

pub const START: &str = "2024-02-01";
pub const END: &str = "2026-01-31";
const NAMES: [&str; N_PHYS] = [
    "I_dew", "I_cloud", "I_ws", "I_wd", "I_gust", "I_pres", "I_rad", "G_cape", "G_cloud", "G_dew",
];
const OBSERVED: [&str; 10] = [
    "temp", "dew", "ws", "wd", "gust", "pres", "rain", "thunder", "amount", "cloud",
];

#[derive(Deserialize)]
struct Metadata {
    i0: Hour,
    n: usize,
    inicio: String,
    fim: String,
    cidades: Vec<String>,
    modelos: Vec<String>,
    obs: Vec<String>,
}

/// A checked NPY stream. Read a single station's training prefix without loading the rest of the file.
pub(super) struct Array {
    reader: BufReader<File>,
    offset: u64,
    total: usize,
}

impl Array {
    pub(super) fn open(path: &Path, shape: &[usize]) -> Result<Self> {
        let mut f = BufReader::new(File::open(path).with_context(|| path.display().to_string())?);
        let mut prefix = [0u8; 10];
        f.read_exact(&mut prefix)?;
        ensure!(
            &prefix[..8] == b"\x93NUMPY\x01\x00",
            "{}: require NPY 1.0",
            path.display()
        );
        let head_len = u16::from_le_bytes([prefix[8], prefix[9]]) as usize;
        let mut head = vec![0; head_len];
        f.read_exact(&mut head)?;
        let header = std::str::from_utf8(&head)?.split_whitespace().collect::<String>();
        let sizes = shape.iter().map(usize::to_string).collect::<Vec<_>>().join(",");
        let want = format!("{{'descr':'<f4','fortran_order':False,'shape':({sizes}),}}");
        ensure!(header == want, "{}: expected {want}, got {header}", path.display());
        let n = shape.iter().product::<usize>();
        ensure!(
            f.get_ref().metadata()?.len() == (n * 4 + head_len + 10) as u64,
            "{}: missing or extra rows",
            path.display()
        );
        Ok(Self {
            reader: f,
            offset: 10 + head_len as u64,
            total: n,
        })
    }
    pub(super) fn slice(&mut self, first: usize, n: usize) -> Result<Vec<f32>> {
        ensure!(
            first <= self.total && n <= self.total - first,
            "NPY slice out of bounds"
        );
        self.reader.seek(SeekFrom::Start(self.offset + first as u64 * 4))?;
        let mut data = vec![0; n * 4];
        self.reader.read_exact(&mut data)?;
        let values: Vec<f32> = data
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(f32::from_le_bytes)
            .collect();
        ensure!(!values.iter().any(|x| x.is_infinite()), "infinite data in NPY slice");
        Ok(values)
    }
}
fn array(path: &Path, shape: &[usize]) -> Result<Vec<f32>> {
    let mut stream = Array::open(path, shape)?;
    stream
        .slice(0, stream.total)
        .with_context(|| path.display().to_string())
}

/// Hourly deviations at reporting stations, ordered as dew (°C), speed (m/s), pressure (hPa),
/// and cloud fraction. Kept separate from the standard observations used in training.
pub fn instruments(folder: &Path) -> Result<Vec<[f32; 4]>> {
    let data = array(&folder.join("obs.npy"), &[STATIONS.len(), 17544, OBSERVED.len()])?;
    Ok(data
        .chunks_exact(OBSERVED.len())
        .map(|o| [o[1], o[2], o[5], o[9]])
        .collect())
}

/// Additional paired predictor in the exploration export, flat [city][hour][lead][model].
/// The caller must first load the isolated city series with the matching station and model order.
pub fn humidity(folder: &Path) -> Result<Vec<f32>> {
    array(&folder.join("RH.npy"), &[STATIONS.len(), 17544, LEADS, N_MODELS])
}

/// Read the export only after checking all identifiers, units, calendar and shapes.
/// The precomputed temperature scale ends on 24 Jan 2025. Leave the same seven-day gap before rehearsal.
pub fn load(folder: &Path, start: NaiveDate, end: NaiveDate, rehearsal: Hour) -> Result<Vec<CitySeries>> {
    ensure!(
        start == START.parse::<NaiveDate>()? && end == END.parse::<NaiveDate>()?,
        "use the complete isolated {START}..{END} export"
    );
    ensure!(
        rehearsal - BEFORE >= date_start("2025-01-25".parse()?),
        "pool scaling crosses the training cutoff"
    );
    let meta: Metadata = serde_json::from_slice(&fs::read(folder.join("meta.json")).context("missing open metadata")?)?;
    let (n, first) = (meta.n, date_start(start));
    ensure!(
        meta.inicio == START && meta.fim == END && meta.i0 == first && n as Hour == date_start(end) + 24 - first,
        "inconsistent exploration clock"
    );
    ensure!(meta.cidades == STATIONS.map(|s| s.slug), "unexpected station order");
    ensure!(meta.obs == OBSERVED, "unexpected observation columns");
    ensure!(
        meta.modelos.get(..N_MODELS) == Some(&MODELS.map(|m| m.api.to_string())[..]),
        "unexpected model order"
    );
    let mut cities: Vec<_> = STATIONS.iter().map(|_| CitySeries::new(first, n)).collect();
    let table = |name: &str, width| array(&folder.join(format!("{name}.npy")), &[STATIONS.len(), n, LEADS, width]);
    for name in ["T", "P"] {
        let data = table(name, N_MODELS)?;
        for (c, city) in cities.iter_mut().enumerate() {
            let target = if name == "T" { &mut city.temp } else { &mut city.precip };
            let width = LEADS * N_MODELS;
            target
                .as_flattened_mut()
                .as_flattened_mut()
                .copy_from_slice(&data[c * n * width..(c + 1) * n * width]);
        }
    }
    for (k, name) in NAMES.iter().enumerate() {
        let data = table(name, 1)?;
        // The export stores m/s. CitySeries follows Open-Meteo's default km/h for both speed and gust.
        let scale = if k == WIND || k == GUST { 3.6 } else { 1.0 };
        for (c, city) in cities.iter_mut().enumerate() {
            for (i, row) in city.phys.iter_mut().enumerate() {
                for l in 0..LEADS {
                    row[l][k] = data[(c * n + i) * LEADS + l] * scale;
                }
            }
        }
    }
    let obs = array(&folder.join("obs.npy"), &[STATIONS.len(), n, OBSERVED.len()])?;
    for (o, x) in cities
        .iter_mut()
        .flat_map(|c| c.obs.iter_mut())
        .zip(obs.chunks_exact(OBSERVED.len()))
    {
        *o = Obs {
            temp: x[0],
            dew: x[1],
            rain: x[6],
            thunder: x[7],
        };
    }
    Ok(cities)
}

/// Return counts as a checkable artifact. Missing readings within a real file are allowed.
pub fn coverage(cities: &[CitySeries], from: Hour) -> Result<String> {
    let mut output =
        String::from("city,month,lead,hours,obs_temperature,nwp_temperature,nwp_precipitation,physical_complete\n");
    ensure!(cities.len() == STATIONS.len(), "missing station");
    for (station, city) in STATIONS.iter().zip(cities) {
        let first = city.index(from).context("audit window outside series")?;
        for lead in 0..LEADS {
            let mut count = [0usize; 5];
            let mut month = count;
            for i in first..city.len() {
                let observed = city.obs[i].temp.is_finite();
                let guidance = city.temp[i][lead].iter().any(|t| t.is_finite());
                let rain = city.precip[i][lead].iter().any(|t| t.is_finite());
                let drivers = city.phys[i][lead].iter().all(|t| t.is_finite());
                for (k, v) in [true, observed, guidance, rain, drivers].into_iter().enumerate() {
                    count[k] += v as usize;
                    month[k] += v as usize;
                }
                let hour = to_utc(city.hour(i));
                if i + 1 == city.len() || hour.month() != to_utc(city.hour(i + 1)).month() {
                    use std::fmt::Write;
                    writeln!(
                        output,
                        "{},{},{},{},{},{},{},{}",
                        station.slug,
                        hour.format("%Y-%m"),
                        lead + 1,
                        month[0],
                        month[1],
                        month[2],
                        month[3],
                        month[4]
                    )?;
                    ensure!(
                        month[2] > 0 && month[1] > 0,
                        "{} at {} has no observations or no guidance",
                        station.slug,
                        hour.format("%Y-%m")
                    );
                    month = [0; 5];
                }
            }
            ensure!(
                count[1] * 2 >= count[0] && count[2] * 10 >= count[0] * 9,
                "insufficient coverage at {} lead {}: {count:?}",
                station.slug,
                lead + 1
            );
        }
    }
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn truncated_and_relabelled_payloads_do_not_pass() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("a.npy");
        let header = b"{'descr': '<f4', 'fortran_order': False, 'shape': (1, 2), }\n";
        let mut bytes = b"\x93NUMPY\x01\x00".to_vec();
        bytes.extend((header.len() as u16).to_le_bytes());
        bytes.extend(header);
        bytes.extend(1.25f32.to_le_bytes());
        fs::write(&p, &bytes).unwrap();
        assert!(array(&p, &[1, 2]).is_err());
        bytes.extend(0.25f32.to_le_bytes());
        fs::write(&p, &bytes).unwrap();
        assert_eq!(array(&p, &[1, 2]).unwrap(), [1.25, 0.25]);
        assert!(array(&p, &[2, 1]).is_err());
        bytes.push(0);
        fs::write(&p, bytes).unwrap();
        assert!(array(&p, &[1, 2]).is_err());
    }
    #[test]
    fn an_unscorable_tail_is_rejected_even_with_an_otherwise_good_year() {
        let mut cities = vec![CitySeries::new(0, 34 * 24); STATIONS.len()];
        for c in &mut cities {
            c.temp.fill([[1.; N_MODELS]; LEADS]);
            c.obs.iter_mut().for_each(|o| o.temp = 0.);
        }
        assert!(coverage(&cities, 0).is_ok());
        cities[1].temp[31 * 24..].fill([[f32::NAN; N_MODELS]; LEADS]);
        assert!(coverage(&cities, 0).is_err());
    }
}
