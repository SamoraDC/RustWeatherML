# 🌤️ RustWeatherML

Temperature, rain and storm forecasts for 14 cities. This local research checkout keeps the last saved public forecast below, with its original timestamp. The experimental models have no release approval.

[Technical report](docs/estudos/2026-12-29/RustWeatherML.pdf) · [Documentation handbook](docs/RustWeatherML-Handbook.pdf) · [Study and replication](research/README.md) · [Distribution learner](crates/probability-flux/README.md) · [Independent verifier](crates/forecast-audit/README.md) · [Formal checks](formal/README.md)

<!-- BEGIN:LIVE_PREDICTIONS -->
**Updated Wed 23 Dec 2026, 22:22 UTC (19:22 in São Paulo).** Forecast for each city's own calendar day.

| City | Now | Today<br><sub>max&nbsp;/&nbsp;min,&nbsp;rain</sub> | Tomorrow<br><sub>max&nbsp;/&nbsp;min,&nbsp;rain</sub> | In 2 days<br><sub>max&nbsp;/&nbsp;min,&nbsp;rain</sub> | Heads-up |
|:--|:--|:--|:--|:--|:--|
| 🇧🇷 **São Paulo** | **27°**<br><sub>19:00</sub> | **34°** / 22°<br>⛅ 4% | **36°** / 24°<br>⛈️ 41% | **35°** / 24°<br>⛈️ 66% | ⛈️ storms tomorrow, in&nbsp;2&nbsp;days |
| 🇧🇷 **Rio de Janeiro** | **32°**&nbsp;⛅<br><sub>19:00</sub> | **35°** / 27°<br>⛅ 6% | **35°** / 27°<br>☀️ 5% | **35°** / 27°<br>☀️ 1% | |
| 🇧🇷 **São José dos Campos** | **24°**&nbsp;☁️<br><sub>19:00</sub> | **36°** / 21°<br>⛅ 9% | **36°** / 23°<br>⛈️ 46% | **37°** / 23°<br>⛈️ 36% | ⛈️ storms tomorrow, in&nbsp;2&nbsp;days |
| 🇧🇷 **Campinas** | **31°**&nbsp;⛅<br><sub>19:00</sub> | **34°** / 22°<br>☀️ 3% | **36°** / 24°<br>⛅ 23% | **36°** / 24°<br>⛈️ 42% | ⛈️ storms in&nbsp;2&nbsp;days |
| 🇺🇸 **New York** | **16°**&nbsp;☁️<br><sub>16:51</sub> | **17°** / 7°<br>🌧️ 82% | **18°** / 14°<br>🌧️ 100% | **13°** / 1°<br>🌧️ 99% | 📉 −5° in&nbsp;2&nbsp;days |
| 🇺🇸 **Los Angeles** | **16°**&nbsp;☀️<br><sub>13:53</sub> | **16°** / 7°<br>☀️ 1% | **19°** / 6°<br>⛅ 1% | **18°** / 7°<br>⛅ 1% | |
| 🇬🇧 **London** | **12°**&nbsp;☀️<br><sub>21:50</sub> | **12°** / 7°<br>☁️ 2% | **14°** / 10°<br>☁️ 40% | **15°** / 13°<br>☁️ 35% | |
| 🇩🇪 **Berlin** | **5°**&nbsp;☁️<br><sub>22:50</sub> | **5°** / 0°<br>— | **10°** / 5°<br>🌧️ 100% | **8°** / 4°<br>🌧️ 80% | 📈 +5° tomorrow |
| 🇳🇴 **Oslo** | ≈ **4°**<br><sub>23:22</sub> | **5°** / 4°<br>— | **4°** / 3°<br>🌧️ 96% | **6°** / 3°<br>🌧️ 97% | |
| 🇯🇵 **Tokyo** | **8°**&nbsp;☁️<br><sub>07:00</sub> | **15°** / 7°<br>⛅ 47% | **10°** / 6°<br>🌧️ 100% | **8°** / 3°<br>🌧️ 83% | 📉 −5° tomorrow |
| 🇨🇳 **Shanghai** | **7°**&nbsp;☁️<br><sub>06:00</sub> | **9°** / 7°<br>🌧️ 99% | **9°** / 3°<br>🌧️ 85% | **3°** / −2°<br>☀️ 2% | 📉 −6° in&nbsp;2&nbsp;days |
| 🇨🇳 **Chongqing** | **7°**&nbsp;☀️<br><sub>06:00</sub> | **10°** / 6°<br>☁️ 20% | **10°** / 6°<br>☁️ 46% | **9°** / 5°<br>🌧️ 51% | |
| 🇨🇳 **Nanjing** | **5°**&nbsp;☁️<br><sub>06:00</sub> | **7°** / 5°<br>🌧️ 95% | **8°** / 0°<br>☀️ 21% | **3°** / −5°<br>☀️ 1% | 📉 −5° in&nbsp;2&nbsp;days |
| 🇦🇪 **Dubai** | **18°**<br><sub>02:00</sub> | **24°** / 15°<br>☀️ 0% | **24°** / 16°<br>☀️ 0% | **24°** / 15°<br>☀️ 0% | |

<sub>°C and chance of rain at the station (today: from now until midnight). Now is the last station reading, in local time; ≈ marks a model estimate where the station reports late.</sub>

### Next 72 hours in Brazil

<img src="assets/outlook-brazil.svg" width="100%" alt="Temperature and chance of rain in the Brazilian cities">

<details>
<summary><b>Next 72 hours in the other cities</b></summary>

<img src="assets/outlook-world.svg" width="100%" alt="Temperature and chance of rain in the other cities">

</details>

<details>
<summary><b>Hour by hour, next 24 h</b></summary>

| City | +3 h | +6 h | +9 h | +12 h | +15 h | +18 h | +21 h | +24 h |
|:--|:--|:--|:--|:--|:--|:--|:--|:--|
| 🇧🇷 São Paulo | <sub>22h</sub> **27°** · 3% | <sub>01h</sub> **26°** · 1% | <sub>04h</sub> **25°** · 1% | <sub>07h</sub> **26°** · 1% | <sub>10h</sub> **32°** · 1% | <sub>13h</sub> **35°** · 2% | <sub>16h</sub> **32°** · 14% | <sub>19h</sub> **29°** · 17% |
| 🇧🇷 Rio de Janeiro | <sub>22h</sub> **30°** · 4% | <sub>01h</sub> **28°** · 4% | <sub>04h</sub> **28°** · 3% | <sub>07h</sub> **29°** · 1% | <sub>10h</sub> **32°** · 0% | <sub>13h</sub> **34°** · 0% | <sub>16h</sub> **33°** · 0% | <sub>19h</sub> **31°** · 0% |
| 🇧🇷 São José dos Campos | <sub>22h</sub> **24°** · 7% | <sub>01h</sub> **23°** · 5% | <sub>04h</sub> **22°** · 2% | <sub>07h</sub> **24°** · 1% | <sub>10h</sub> **31°** · 1% | <sub>13h</sub> **35°** · 1% | <sub>16h</sub> **34°** · 10% | <sub>19h</sub> **28°** · 19% |
| 🇧🇷 Campinas | <sub>22h</sub> **28°** · 2% | <sub>01h</sub> **25°** · 1% | <sub>04h</sub> **24°** · 2% | <sub>07h</sub> **26°** · 1% | <sub>10h</sub> **32°** · 1% | <sub>13h</sub> **35°** · 1% | <sub>16h</sub> **36°** · 2% | <sub>19h</sub> **30°** · 14% |
| 🇺🇸 New York | <sub>20h</sub> **16°** · 42% | <sub>23h</sub> **16°** · 78% | <sub>02h</sub> **16°** · 98% | <sub>05h</sub> **16°** · 99% | <sub>08h</sub> **16°** · 99% | <sub>11h</sub> **17°** · 99% | <sub>14h</sub> **17°** · 98% | <sub>17h</sub> **17°** · 96% |
| 🇺🇸 Los Angeles | <sub>17h</sub> **15°** · 0% | <sub>20h</sub> **13°** · 0% | <sub>23h</sub> **10°** · 0% | <sub>02h</sub> **8°** · 0% | <sub>05h</sub> **7°** · 0% | <sub>08h</sub> **9°** · 0% | <sub>11h</sub> **16°** · 0% | <sub>14h</sub> **18°** · 1% |
| 🇬🇧 London | <sub>01h</sub> **12°** · 2% | <sub>04h</sub> **11°** · 2% | <sub>07h</sub> **11°** · 2% | <sub>10h</sub> **11°** · 3% | <sub>13h</sub> **13°** · 5% | <sub>16h</sub> **14°** · 13% | <sub>19h</sub> **14°** · 14% | <sub>22h</sub> **14°** · 7% |
| 🇩🇪 Berlin | <sub>02h</sub> **6°** · 94% | <sub>05h</sub> **7°** · 98% | <sub>08h</sub> **8°** · 96% | <sub>11h</sub> **9°** · 88% | <sub>14h</sub> **9°** · 69% | <sub>17h</sub> **8°** · 66% | <sub>20h</sub> **8°** · 65% | <sub>23h</sub> **7°** · 32% |
| 🇳🇴 Oslo | <sub>02h</sub> **4°** · 66% | <sub>05h</sub> **4°** · 80% | <sub>08h</sub> **3°** · 73% | <sub>11h</sub> **3°** · 60% | <sub>14h</sub> **4°** · 59% | <sub>17h</sub> **4°** · 23% | <sub>20h</sub> **3°** · 27% | <sub>23h</sub> **3°** · 35% |
| 🇯🇵 Tokyo | <sub>10h</sub> **11°** · 29% | <sub>13h</sub> **13°** · 2% | <sub>16h</sub> **14°** · 2% | <sub>19h</sub> **13°** · 3% | <sub>22h</sub> **11°** · 4% | <sub>01h</sub> **10°** · 8% | <sub>04h</sub> **9°** · 62% | <sub>07h</sub> **8°** · 86% |
| 🇨🇳 Shanghai | <sub>09h</sub> **9°** · 86% | <sub>12h</sub> **9°** · 98% | <sub>15h</sub> **9°** · 97% | <sub>18h</sub> **8°** · 93% | <sub>21h</sub> **8°** · 97% | <sub>00h</sub> **8°** · 96% | <sub>03h</sub> **7°** · 82% | <sub>06h</sub> **6°** · 26% |
| 🇨🇳 Chongqing | <sub>09h</sub> **7°** · 5% | <sub>12h</sub> **8°** · 6% | <sub>15h</sub> **9°** · 3% | <sub>18h</sub> **9°** · 2% | <sub>21h</sub> **8°** · 1% | <sub>00h</sub> **7°** · 4% | <sub>03h</sub> **7°** · 4% | <sub>06h</sub> **7°** · 12% |
| 🇨🇳 Nanjing | <sub>09h</sub> **6°** · 35% | <sub>12h</sub> **6°** · 61% | <sub>15h</sub> **6°** · 55% | <sub>18h</sub> **6°** · 87% | <sub>21h</sub> **6°** · 82% | <sub>00h</sub> **5°** · 60% | <sub>03h</sub> **4°** · 21% | <sub>06h</sub> **2°** · 2% |
| 🇦🇪 Dubai | <sub>05h</sub> **16°** · 0% | <sub>08h</sub> **16°** · 0% | <sub>11h</sub> **23°** · 0% | <sub>14h</sub> **24°** · 0% | <sub>17h</sub> **23°** · 0% | <sub>20h</sub> **22°** · 0% | <sub>23h</sub> **20°** · 0% | <sub>02h</sub> **18°** · 0% |

<sub>Local time · temperature · chance of rain in the three hours up to it</sub>

</details>

### How accurate is it?

Average error one day ahead, measured at the stations on days the models never saw (15 Apr to 22 Dec 2026):

| | Brazil | All 14 cities | 7 models averaged, uncorrected |
|:--|:--|:--|:--|
| Temperature, hour by hour | **0.9 °C** | **0.8 °C** | 1.2 °C |
| Maximum of the day | **0.9 °C** | **0.8 °C** | 1.2 °C |
| Minimum of the day | **0.6 °C** | **0.6 °C** | 1.0 °C |
| Rainy or dry day, called right | **86%** | **88%** | 84% |

Hour by hour, the average error is 0.9 °C two days ahead and 1.0 °C three days ahead.

<details>
<summary><b>How good are the heads-ups?</b></summary>

Same days, one day ahead, all cities:

| | Happened | Announced the day before | False alarms |
|:--|:--|:--|:--|
| ⛈️ Storm at the station | 249 | 133 (53%) | 88 of 221 (40%) |
| 📉 5 °C or more colder than the day before | 277 | 223 (81%) | 61 of 284 (21%) |
| 🌧️ Rain after a dry day | 472 | 312 (66%) | 28 of 340 (8%) |
| 📈 5 °C or more warmer than the day before | 200 | 164 (82%) | 81 of 245 (33%) |

</details>

<details>
<summary><b>Error by city</b></summary>

| City | Average error, one day ahead | Hours within 2 °C |
|:--|:--|:--|
| 🇧🇷 São Paulo | 0.9 °C | 91% |
| 🇧🇷 Rio de Janeiro | 0.7 °C | 96% |
| 🇧🇷 São José dos Campos | 1.0 °C | 87% |
| 🇧🇷 Campinas | 0.9 °C | 91% |
| 🇺🇸 New York | 0.8 °C | 94% |
| 🇺🇸 Los Angeles | 0.7 °C | 97% |
| 🇬🇧 London | 0.6 °C | 98% |
| 🇩🇪 Berlin | 0.9 °C | 93% |
| 🇳🇴 Oslo | 0.8 °C | 94% |
| 🇯🇵 Tokyo | 0.7 °C | 96% |
| 🇨🇳 Shanghai | 0.7 °C | 96% |
| 🇨🇳 Chongqing | 0.8 °C | 93% |
| 🇨🇳 Nanjing | 0.8 °C | 94% |
| 🇦🇪 Dubai | 0.7 °C | 95% |

</details>
<!-- END:LIVE_PREDICTIONS -->

---

## How the local models work

1. Weather services solve the atmospheric equations. Up to seven model forecasts at the station supply the initial guidance. A station report has a separate role and may influence a forecast only if it was available at issue time.
2. A shared network learns a correction and its uncertainty. Each station has separate memories for the three forecast horizons. A second memory recalls errors in similar weather. It excludes observations that would arrive too late for the query.
3. A native Rust tree ensemble learns a global correction. Local students must pass a chronological comparison. The published point in the local trial is a blend calibrated from earlier forecasts outside the networks' training period.
4. Recent observations update the first few hours. Other components estimate extremes, precipitation and storm events. The study measures accuracy, interval coverage and interval width separately.
5. The [probability-flux](crates/probability-flux/README.md) experiment learns a full distribution by moving probability among rank intervals. It is a separate candidate. Its measurements and controls are kept apart from the native mixture.

## Data

The table describes the provider roles. Archived nominal lead times do not establish the actual time of receipt. Network requests are outside the offline training path.

| Source | Used for |
|:--|:--|
| [Open-Meteo](https://open-meteo.com/) (CC BY 4.0) | Live runs of the seven models, and what they had said 1, 2 and 3 days before each hour since 2024 |
| [Iowa Environmental Mesonet](https://mesonet.agron.iastate.edu/request/download.phtml) | Airport and city station reports (METAR), history and live |
| [aviationweather.gov](https://aviationweather.gov/data/api/) | Backup for the station reports |
| [Meteostat](https://meteostat.net/) | Oslo-Blindern, which does not issue METAR |

## Run locally

Use this checkout with its lockfile. The library tests require no meteorological archive. Offline Cargo commands assume that the required Rust dependencies are already cached.

```bash
cargo test --locked --offline --release -p probability-flux -p forecast-audit
cargo test --locked --offline --release --workspace --features train
cargo run --locked --offline --release --features train --bin train -- --preflight --judge-only
```

The last command requires the private open study export and local lesson file. The training command works offline. Its study window ends on January 31, 2026 UTC. A model for research stays in the local cache. [Replication notes](research/README.md) describe the independent data preparation and how to audit the comparisons.

```bash
cargo run --locked --offline --release --bin daily_predictions -- --validate-only
```

Validation requires a separately reviewed package under `models/v4` with `bundle.json.gz`, `metrics.json` and `review.json`. An absent or inconsistent package stops the command before any forecast request. The historical `models/v3` is incompatible with this interface. With a valid review, `--dry-run` requests current inputs and prints the preview without changing forecast files.

## Documentation

The [December 29 study](docs/estudos/2026-12-29/Inicio.html) includes the decision, city comparisons and the synthetic signal lab. The [methodology notes](docs/metodologia/README.md) explain how the private reference guide applies to forecasting. Keep this edition local.

To rebuild the handbook from the Markdown files, run `rtk proxy python3 docs/handbook.py` with markdown-it-py, Beautiful Soup, WeasyPrint and the Noto fonts installed. The historical design and dashboard instructions describe an earlier version. See the [reproduction guide](research/2026-12-29/REPRODUCAO.md) for the report and interactive package.

## Repository

```
src/
├── data/         weather models and station readings on one hourly grid per city
├── features/     model inputs, shared by training and forecasting
├── models/       weather networks, memories, trees and bundle format
├── training/     fitting and hold-out evaluation (only with --features train)
├── evaluation/   error metrics and the check of published forecasts
├── production/   forecast, warnings, charts and this README
└── bin/          daily_predictions, train
crates/           standalone Rust learners, an independent verifier and tests
formal/           Lean specifications and proof checks
research/         study plans and independent audits
models/v3/        historical model artifacts
data/predictions/ saved forecasts and the latest local snapshot
notebooks/        the first version of the project (2024 data, Ridge and random forests)
```

Training stays local. The local workflow definitions cover forecast publication and inference checks. Changes in this checkout do not update the deployed workflow.

## Limits

- The forecast is for the station, usually the airport. Your street can be a couple of degrees different, more so on calm nights and near the sea.
- Airport stations report whole degrees in most countries, so part of the remaining error is rounding.
- A storm can hit one side of the city and miss the station.
- There are no wind warnings: in Brazil, the ones we tried were wrong eight times out of ten.
- Beyond three days nothing is published.
- This is a study project. For decisions that matter, use your national weather service.

## License

MIT
