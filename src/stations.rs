//! The 14 cities and the weather station that represents each one.
//!
//! Forecasts are requested at the station's own coordinates and elevation and
//! are verified against its thermometer, so "the forecast for São Paulo" and
//! "the temperature in São Paulo" finally mean the same place.

use chrono_tz::{
    America::{Los_Angeles, New_York, Sao_Paulo},
    Asia::{Dubai, Shanghai, Tokyo},
    Europe::{Berlin, London, Oslo},
    Tz,
};

/// Where the observed values come from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Source {
    /// Airport/city METAR reports. `iem` is the archive id, `icao` the aviation id.
    Metar { iem: &'static str, icao: &'static str },
    /// Meteostat hourly file, for stations that do not issue METAR (about one day late).
    Meteostat(&'static str),
}

#[derive(Debug, Clone, Copy)]
pub struct Station {
    /// Stable key used in every JSON file.
    pub city: &'static str,
    /// Name shown to people.
    pub label: &'static str,
    pub slug: &'static str,
    pub country_code: &'static str,
    pub flag: &'static str,
    pub tz: Tz,
    pub lat: f64,
    pub lon: f64,
    pub elevation_m: f64,
    /// Name of the observing site.
    pub site: &'static str,
    pub source: Source,
}

const fn metar(iem: &'static str, icao: &'static str) -> Source {
    Source::Metar { iem, icao }
}

/// Order matters: a city's position is its id inside the trained models.
#[rustfmt::skip]
pub static STATIONS: [Station; 14] = [
    Station { city: "Sao Paulo",           label: "São Paulo",           slug: "sao_paulo",           country_code: "BR", flag: "🇧🇷", tz: Sao_Paulo,   lat: -23.627, lon: -46.655,  elevation_m: 802.0, site: "Congonhas Airport",      source: metar("SBSP", "SBSP") },
    Station { city: "Rio de Janeiro",      label: "Rio de Janeiro",      slug: "rio_de_janeiro",      country_code: "BR", flag: "🇧🇷", tz: Sao_Paulo,   lat: -22.910, lon: -43.163,  elevation_m: 6.0,   site: "Santos Dumont Airport",  source: metar("SBRJ", "SBRJ") },
    Station { city: "Sao Jose dos Campos", label: "São José dos Campos", slug: "sao_jose_dos_campos", country_code: "BR", flag: "🇧🇷", tz: Sao_Paulo,   lat: -23.229, lon: -45.861,  elevation_m: 640.0, site: "Prof. Urbano E. Stumpf Airport", source: metar("SBSJ", "SBSJ") },
    Station { city: "Campinas",            label: "Campinas",            slug: "campinas",            country_code: "BR", flag: "🇧🇷", tz: Sao_Paulo,   lat: -23.007, lon: -47.135,  elevation_m: 659.0, site: "Viracopos Airport",      source: metar("SBKP", "SBKP") },
    Station { city: "New York",            label: "New York",            slug: "new_york",            country_code: "US", flag: "🇺🇸", tz: New_York,    lat: 40.779,  lon: -73.9692, elevation_m: 33.0,  site: "Central Park",           source: metar("NYC", "KNYC") },
    Station { city: "Los Angeles",         label: "Los Angeles",         slug: "los_angeles",         country_code: "US", flag: "🇺🇸", tz: Los_Angeles, lat: 33.938,  lon: -118.387, elevation_m: 30.0,  site: "LAX Airport",            source: metar("LAX", "KLAX") },
    Station { city: "London",              label: "London",              slug: "london",              country_code: "GB", flag: "🇬🇧", tz: London,      lat: 51.505,  lon: 0.055,    elevation_m: 10.0,  site: "London City Airport",    source: metar("EGLC", "EGLC") },
    Station { city: "Berlin",              label: "Berlin",              slug: "berlin",              country_code: "DE", flag: "🇩🇪", tz: Berlin,      lat: 52.381,  lon: 13.531,   elevation_m: 48.0,  site: "Brandenburg Airport",    source: metar("EDDB", "EDDB") },
    Station { city: "Oslo",                label: "Oslo",                slug: "oslo",                country_code: "NO", flag: "🇳🇴", tz: Oslo,        lat: 59.942,  lon: 10.720,   elevation_m: 94.0,  site: "Blindern",               source: Source::Meteostat("01492") },
    Station { city: "Tokyo",               label: "Tokyo",               slug: "tokyo",               country_code: "JP", flag: "🇯🇵", tz: Tokyo,       lat: 35.553,  lon: 139.781,  elevation_m: 5.0,   site: "Haneda Airport",         source: metar("RJTT", "RJTT") },
    Station { city: "Shanghai",            label: "Shanghai",            slug: "shanghai",            country_code: "CN", flag: "🇨🇳", tz: Shanghai,    lat: 31.209,  lon: 121.337,  elevation_m: 2.0,   site: "Hongqiao Airport",       source: metar("ZSSS", "ZSSS") },
    Station { city: "Chongqing",           label: "Chongqing",           slug: "chongqing",           country_code: "CN", flag: "🇨🇳", tz: Shanghai,    lat: 29.718,  lon: 106.639,  elevation_m: 416.0, site: "Jiangbei Airport",       source: metar("ZUCK", "ZUCK") },
    Station { city: "Nanjing",             label: "Nanjing",             slug: "nanjing",             country_code: "CN", flag: "🇨🇳", tz: Shanghai,    lat: 31.739,  lon: 118.863,  elevation_m: 27.0,  site: "Lukou Airport",          source: metar("ZSNJ", "ZSNJ") },
    Station { city: "Dubai",               label: "Dubai",               slug: "dubai",               country_code: "AE", flag: "🇦🇪", tz: Dubai,       lat: 25.254,  lon: 55.366,   elevation_m: 5.0,   site: "Dubai International Airport", source: metar("OMDB", "OMDB") },
];

impl Station {
    /// Conservative delivery assumption for open historical diagnostics in whole UTC hours.
    /// Receipt logs supersede this assumption in a time-qualified evaluation.
    pub fn report_lag(&self) -> usize {
        match self.source {
            Source::Metar { .. } => 1,
            Source::Meteostat(_) => 24,
        }
    }
}
