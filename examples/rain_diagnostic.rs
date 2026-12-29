//! The existing deterministic rain fixture. No historical weather.
use rust_weather_ml::{
    clock::parse_hour,
    data::{CitySeries, LEADS, N_MODELS},
    features::{hourly::Hourly, rain::Rain},
    stations::STATIONS,
    training::rain::fit_chances,
};
fn synthetic() -> Vec<CitySeries> {
    (0..2)
        .map(|city| {
            let mut s = CitySeries::new(parse_hour("2025-01-01T00:00").unwrap(), 200 * 24);
            for i in 0..s.len() {
                let base = 15.0 + ((i * 31) % 97) as f32 * 0.1;
                s.temp[i] = [[base; N_MODELS]; LEADS];
                let extra = if city == 1 && i % 24 == 3 && (i / 24) % 2 == 0 {
                    3.0
                } else {
                    0.0
                };
                s.obs[i].temp = base + if i % 24 == 15 { 2.0 } else { 0.0 } + extra;
            }
            s
        })
        .collect()
}
fn main() {
    // Every third day all models announce rain from 18 to 21 UTC. It comes three times out of four.
    let announced = |day: usize| day.is_multiple_of(3);
    let mut cities = synthetic();
    for (city, s) in cities.iter_mut().enumerate() {
        for i in 0..s.len() {
            let (day, hour) = (i / 24, i % 24);
            let wet = announced(day) && (18..21).contains(&hour);
            s.precip[i] = [[if wet { 2.0 } else { 0.0 }; N_MODELS]; LEADS];
            let comes = (day / 3 + city) % 4 != 0;
            s.obs[i].rain = f32::from(u8::from(wet && comes));
            s.obs[i].thunder = 0.0;
        }
    }
    let model = fit_chances(&cities, i64::MAX).unwrap();

    let json = serde_json::to_value(&model.rain).unwrap();
    let values = |k: &str| json[k].as_array().unwrap();
    let idx = |key: &str, i: usize| values(key)[i].as_u64().unwrap() as usize;
    let count = values("sizes").len();
    println!(
        "forest with {count} trees, {} stumps or constants",
        values("sizes").iter().filter(|v| v.as_u64().unwrap() <= 3).count()
    );
    for (city, series) in cities.iter().enumerate() {
        let hourly = Hourly::new(city, &STATIONS[city], series);
        let rain = Rain::new(&hourly);
        for lead in 0..3 {
            for (hours, wet) in [(3..27, true), (18..21, true), (3..27, false)] {
                let indices: Vec<_> = (40..190).filter(|&i| announced(i) == wet).collect();
                let mut n_event = 0.;
                let mut coherent = 0.;
                let mut mean = vec![0.; count + 1];
                let mut weeks = vec![];
                for &d in &indices {
                    let window = d * 24 + hours.start..d * 24 + hours.end;
                    coherent += f64::from(model.of(&rain, window.clone(), lead).unwrap().rain);
                    n_event += rain.truth(window.clone()).rain;
                    let row = rain.row(window.clone(), lead).unwrap();
                    let mut raw = json["base"].as_f64().unwrap();
                    let prob = |x: f64| 1. / (1. + (-x).exp());
                    let mut begin = 0;
                    mean[0] += prob(raw);
                    for (k, v) in values("sizes").iter().enumerate() {
                        let mut i = begin;
                        loop {
                            let f = values("feature")[i].as_i64().unwrap();
                            let t = values("value")[i].as_f64().unwrap();
                            if f < 0 {
                                raw += t;
                                break;
                            }
                            let x = row[f as usize];
                            let branch = if x.is_nan() {
                                "missing"
                            } else if x < (t as f32) {
                                "left"
                            } else {
                                "right"
                            };
                            i = begin + idx(branch, i);
                        }
                        begin += v.as_u64().unwrap() as usize;
                        mean[k + 1] += prob(raw);
                    }
                    weeks.push(prob(raw));
                    assert!(
                        (prob(raw)
                            - f64::from(
                                model
                                    .unconstrained(&rain, window.clone(), lead, window.start)
                                    .unwrap()
                                    .rain
                            ))
                        .abs()
                            < 1e-5
                    );
                }
                let n = indices.len() as f64;
                let print = [20, 50, 100, 150, 200].map(|i| mean[i] / n);
                println!(
                    "city {city} l{} {hours:?} wet {wet} truth {:.4} raw {print:.4?} union {:.4}",
                    lead + 1,
                    f64::from(n_event) / n,
                    coherent / n
                );
                if wet && lead == 0 && city == 0 {
                    println!("last 10 {:?}", &weeks[weeks.len() - 10..]);
                }
            }
        }
    }
}
