# RustWeatherML

A production-grade machine learning system for weather prediction built entirely in Rust. This project demonstrates the complete ML lifecycle from data collection to model monitoring, using Evcxr Jupyter kernel for interactive exploration.

---

## 🌍 Live Weather Predictions

> Auto-updated every 3 h via GitHub Actions | Last run: 2026-11-29 02:07 UTC



<!-- BEGIN:LIVE_PREDICTIONS -->
### 24-Hour, 48-Hour & 72-Hour Forecast

| City | Country | As of (local) | Current | +24h | +48h | +72h | Rain 24h | NWP precip | ML only | Confidence |
|------|---------|---------------|---------|------|------|------|----------|------------|---------|------------|
| New York | 🇺🇸 | 23:00 | +6.5°C | +4.1°C | +5.0°C | +6.0°C |  11% | 0.0 mm (0h) |  62% | ±3.5°C |
| Los Angeles | 🇺🇸 | 23:00 | +14.8°C | +14.6°C | +14.9°C | +16.0°C |  11% | 0.0 mm (0h) |  62% | ±3.5°C |
| London | 🇬🇧 | 23:00 | +10.7°C | +10.3°C | +9.9°C | +10.4°C |  50% | 0.8 mm (2h) |  96% | ±3.5°C |
| Berlin | 🇩🇪 | 23:00 | -2.2°C | +1.1°C | +3.0°C | +4.3°C |  11% | 0.0 mm (0h) |  62% | ±3.5°C |
| Oslo | 🇳🇴 | 23:00 | +2.0°C | +2.8°C | +3.3°C | +3.6°C |  79% | 2.4 mm (5h) |  71% | ±3.5°C |
| Tokyo | 🇯🇵 | 23:00 | +13.9°C | +10.5°C | +10.6°C | +12.3°C |  14% | 0.0 mm (0h) |  96% | ±3.5°C |
| Shanghai | 🇨🇳 | 23:00 | +7.1°C | +10.0°C | +11.5°C | +11.3°C |   8% | 0.0 mm (0h) |  35% | ±3.5°C |
| Chongqing | 🇨🇳 | 23:00 | +13.0°C | +14.4°C | +14.6°C | +14.9°C |  12% | 0.0 mm (0h) |  71% | ±3.5°C |
| Nanjing | 🇨🇳 | 23:00 | +6.2°C | +9.1°C | +10.8°C | +11.0°C |   6% | 0.0 mm (0h) |  20% | ±3.5°C |
| Dubai | 🇦🇪 | 23:00 | +24.3°C | +25.4°C | +26.0°C | +26.5°C |  13% | 0.0 mm (0h) |  81% | ±3.5°C |

> **How to read the rain columns.** `Rain 24h` is the **blended** probability that there will be any rain at all in the next 24 h, computed as `α·p_NWP + (1−α)·p_ML` with `α = 0.9`. The physical NWP signal dominates because the ML classifier was trained on a target (`precip_sum_next_24h > 0 mm`) that was 73.6 % positive in the training set and therefore has a positive prior bias. `NWP precip` shows the *actual* predicted rainfall in millimetres from Open-Meteo's numerical weather model, plus how many hours will have any precipitation. `ML only` shows the bagging-ensemble probability in isolation so you can see the drift. `+24h`, `+48h`, `+72h` come from dedicated Ridge (α=10) regressors trained in Notebook 05 on `temp_next_{24,48,72}h` with RMSE 3.5 / 4.5 / 5.1 °C. `Confidence` is ±1σ = ±RMSE of the 24 h test. `As of (local)` is the city's local timestamp of the last observed hour that anchors the forecast (end of the Open-Meteo past window, typically 23:00 of the previous day).

### Hourly Predictions (next 24 h, per city)

Click a city to expand. Each row is one hour; `temp` is our Ridge 24 h model rolled across the past 24 hours, `rain %` is the calibrated bagging probability, `precip` and `clouds` and `wind` come from Open-Meteo's own NWP forecast.

<details><summary><strong>🇺🇸 New York</strong> — Dfa, America/New_York</summary>

| +h | local time | temp | rain % | (NWP) | (ML) | precip | clouds | wind | conditions |
|----|------------|------|--------|-------|------|--------|--------|------|------------|
| +1 | 2026-11-28 00:00 | +7.5°C |   4% |   2% |  20% | 0.0 mm | 100% | 21.3 km/h | Cloudy |
| +2 | 2026-11-28 01:00 | +7.3°C |   5% |   2% |  35% | 0.0 mm | 100% | 24.5 km/h | Cloudy |
| +3 | 2026-11-28 02:00 | +8.0°C |   4% |   2% |  20% | 0.0 mm |  16% | 21.9 km/h | Clear |
| +4 | 2026-11-28 03:00 | +8.2°C |   5% |   2% |  35% | 0.0 mm |   4% | 22.1 km/h | Clear |
| +5 | 2026-11-28 04:00 | +8.1°C |   5% |   2% |  35% | 0.0 mm | 100% | 18.8 km/h | Cloudy |
| +6 | 2026-11-28 05:00 | +8.5°C |   5% |   2% |  35% | 0.0 mm |   0% | 18.9 km/h | Clear |
| +7 | 2026-11-28 06:00 | +7.9°C |   4% |   2% |  20% | 0.0 mm |  55% | 20.6 km/h | Cloudy |
| +8 | 2026-11-28 07:00 | +6.7°C |   5% |   2% |  35% | 0.0 mm | 100% | 19.8 km/h | Cloudy |
| +9 | 2026-11-28 08:00 | +7.2°C |   4% |   2% |  20% | 0.0 mm |  61% | 18.0 km/h | Cloudy |
| +10 | 2026-11-28 09:00 | +8.3°C |   4% |   2% |  20% | 0.0 mm | 100% | 21.9 km/h | Cloudy |
| +11 | 2026-11-28 10:00 | +8.9°C |   3% |   2% |  11% | 0.0 mm |  99% | 20.4 km/h | Cloudy |
| +12 | 2026-11-28 11:00 | +9.6°C |   3% |   2% |  11% | 0.0 mm |  27% | 27.7 km/h | Clear |
| +13 | 2026-11-28 12:00 | +9.3°C |   3% |   2% |  12% | 0.0 mm |  55% | 23.0 km/h | Cloudy |
| +14 | 2026-11-28 13:00 | +9.1°C |   3% |   2% |  12% | 0.0 mm | 100% | 31.0 km/h | Cloudy |
| +15 | 2026-11-28 14:00 | +8.5°C |  11% |   2% |  96% | 0.0 mm | 100% | 22.6 km/h | Cloudy |
| +16 | 2026-11-28 15:00 | +7.1°C |  10% |   2% |  81% | 0.0 mm |   4% | 24.2 km/h | Clear |
| +17 | 2026-11-28 16:00 | +6.4°C |  11% |   2% |  96% | 0.0 mm |  13% | 17.3 km/h | Clear |
| +18 | 2026-11-28 17:00 | +5.6°C |  11% |   2% |  96% | 0.0 mm | 100% | 19.8 km/h | Cloudy |
| +19 | 2026-11-28 18:00 | +5.7°C |  10% |   2% |  81% | 0.0 mm |  98% | 20.6 km/h | Cloudy |
| +20 | 2026-11-28 19:00 | +5.6°C |  10% |   2% |  81% | 0.0 mm |   0% | 16.6 km/h | Clear |
| +21 | 2026-11-28 20:00 | +5.6°C |  10% |   2% |  81% | 0.0 mm |   0% | 15.6 km/h | Clear |
| +22 | 2026-11-28 21:00 | +5.5°C |   8% |   2% |  65% | 0.0 mm |   0% | 18.7 km/h | Clear |
| +23 | 2026-11-28 22:00 | +5.0°C |  10% |   2% |  81% | 0.0 mm |   0% | 20.6 km/h | Clear |
| +24 | 2026-11-28 23:00 | +4.1°C |   8% |   2% |  65% | 0.0 mm |   0% | 17.6 km/h | Clear |

</details>

<details><summary><strong>🇺🇸 Los Angeles</strong> — Csb, America/Los_Angeles</summary>

| +h | local time | temp | rain % | (NWP) | (ML) | precip | clouds | wind | conditions |
|----|------------|------|--------|-------|------|--------|--------|------|------------|
| +1 | 2026-11-28 00:00 | +14.7°C |   5% |   2% |  35% | 0.0 mm |  22% |  7.7 km/h | Clear |
| +2 | 2026-11-28 01:00 | +13.5°C |   5% |   2% |  35% | 0.0 mm |  22% |  7.3 km/h | Clear |
| +3 | 2026-11-28 02:00 | +15.4°C |   8% |   2% |  62% | 0.0 mm |  91% |  4.8 km/h | Cloudy |
| +4 | 2026-11-28 03:00 | +15.1°C |   5% |   2% |  35% | 0.0 mm |  99% |  8.2 km/h | Cloudy |
| +5 | 2026-11-28 04:00 | +12.8°C |   5% |   2% |  35% | 0.0 mm |  98% |  8.7 km/h | Cloudy |
| +6 | 2026-11-28 05:00 | +13.1°C |   5% |   2% |  35% | 0.0 mm |  99% |  7.1 km/h | Cloudy |
| +7 | 2026-11-28 06:00 | +12.5°C |   5% |   2% |  35% | 0.0 mm |  99% |  9.4 km/h | Cloudy |
| +8 | 2026-11-28 07:00 | +12.6°C |   5% |   2% |  35% | 0.0 mm |  99% |  6.3 km/h | Cloudy |
| +9 | 2026-11-28 08:00 | +16.4°C |   5% |   2% |  35% | 0.0 mm |  97% |  7.7 km/h | Cloudy |
| +10 | 2026-11-28 09:00 | +20.3°C |   5% |   2% |  35% | 0.0 mm |  99% |  8.7 km/h | Cloudy |
| +11 | 2026-11-28 10:00 | +23.2°C |   5% |   2% |  35% | 0.0 mm |  99% |  4.5 km/h | Cloudy |
| +12 | 2026-11-28 11:00 | +25.7°C |   9% |   2% |  71% | 0.0 mm |  99% |  2.6 km/h | Cloudy |
| +13 | 2026-11-28 12:00 | +27.0°C |   5% |   2% |  35% | 0.0 mm |  99% |  3.1 km/h | Cloudy |
| +14 | 2026-11-28 13:00 | +28.0°C |   5% |   2% |  35% | 0.0 mm |  99% |  5.8 km/h | Cloudy |
| +15 | 2026-11-28 14:00 | +27.9°C |   8% |   2% |  62% | 0.0 mm |  99% |  6.1 km/h | Cloudy |
| +16 | 2026-11-28 15:00 | +28.1°C |   8% |   2% |  62% | 0.0 mm |  99% |  5.1 km/h | Cloudy |
| +17 | 2026-11-28 16:00 | +25.8°C |  10% |   2% |  81% | 0.0 mm |  38% |  1.8 km/h | Clear |
| +18 | 2026-11-28 17:00 | +22.0°C |   8% |   2% |  62% | 0.0 mm |   4% |  4.1 km/h | Clear |
| +19 | 2026-11-28 18:00 | +20.2°C |   8% |   2% |  62% | 0.0 mm |   1% |  4.9 km/h | Clear |
| +20 | 2026-11-28 19:00 | +19.0°C |   8% |   2% |  62% | 0.0 mm |   0% |  3.8 km/h | Clear |
| +21 | 2026-11-28 20:00 | +17.6°C |  10% |   2% |  81% | 0.0 mm |   0% |  5.2 km/h | Clear |
| +22 | 2026-11-28 21:00 | +17.8°C |   9% |   2% |  71% | 0.0 mm |   0% |  7.1 km/h | Clear |
| +23 | 2026-11-28 22:00 | +15.9°C |  10% |   2% |  81% | 0.0 mm | 100% |  7.4 km/h | Cloudy |
| +24 | 2026-11-28 23:00 | +14.6°C |  10% |   2% |  81% | 0.0 mm | 100% |  8.7 km/h | Cloudy |

</details>

<details><summary><strong>🇬🇧 London</strong> — Cfb, Europe/London</summary>

| +h | local time | temp | rain % | (NWP) | (ML) | precip | clouds | wind | conditions |
|----|------------|------|--------|-------|------|--------|--------|------|------------|
| +1 | 2026-11-29 00:00 | +6.4°C |  11% |   2% |  96% | 0.0 mm | 100% |  5.0 km/h | Cloudy |
| +2 | 2026-11-29 01:00 | +6.5°C |  64% |  60% |  96% | 0.3 mm | 100% |  2.9 km/h | Rainy |
| +3 | 2026-11-29 02:00 | +6.5°C |  64% |  60% |  96% | 0.3 mm | 100% |  4.0 km/h | Rainy |
| +4 | 2026-11-29 03:00 | +6.1°C |  11% |   2% |  96% | 0.0 mm | 100% |  4.0 km/h | Cloudy |
| +5 | 2026-11-29 04:00 | +6.2°C |  11% |   2% |  96% | 0.0 mm | 100% |  4.7 km/h | Cloudy |
| +6 | 2026-11-29 05:00 | +6.1°C |  41% |  35% |  96% | 0.1 mm | 100% |  6.8 km/h | Rainy |
| +7 | 2026-11-29 06:00 | +5.8°C |  11% |   2% |  96% | 0.0 mm | 100% | 10.1 km/h | Cloudy |
| +8 | 2026-11-29 07:00 | +5.6°C |  41% |  35% |  96% | 0.1 mm |  98% |  6.5 km/h | Rainy |
| +9 | 2026-11-29 08:00 | +5.7°C |  11% |   2% |  96% | 0.0 mm | 100% |  7.6 km/h | Cloudy |
| +10 | 2026-11-29 09:00 | +5.8°C |  11% |   2% |  96% | 0.0 mm |   0% |  8.3 km/h | Clear |
| +11 | 2026-11-29 10:00 | +6.4°C |  11% |   2% |  96% | 0.0 mm |   0% |  7.9 km/h | Clear |
| +12 | 2026-11-29 11:00 | +6.7°C |  11% |   2% |  96% | 0.0 mm |   0% |  8.3 km/h | Clear |
| +13 | 2026-11-29 12:00 | +7.3°C |  11% |   2% |  96% | 0.0 mm |   0% |  9.4 km/h | Clear |
| +14 | 2026-11-29 13:00 | +8.1°C |  11% |   2% |  96% | 0.0 mm |   0% | 10.4 km/h | Clear |
| +15 | 2026-11-29 14:00 | +8.0°C |  11% |   2% |  96% | 0.0 mm |   9% | 10.4 km/h | Clear |
| +16 | 2026-11-29 15:00 | +8.2°C |  11% |   2% |  96% | 0.0 mm |  95% | 10.1 km/h | Cloudy |
| +17 | 2026-11-29 16:00 | +8.3°C |  11% |   2% |  96% | 0.0 mm |  88% |  8.6 km/h | Cloudy |
| +18 | 2026-11-29 17:00 | +8.5°C |  11% |   2% |  96% | 0.0 mm |  99% |  8.6 km/h | Cloudy |
| +19 | 2026-11-29 18:00 | +9.2°C |  11% |   2% |  96% | 0.0 mm |   5% | 10.8 km/h | Clear |
| +20 | 2026-11-29 19:00 | +9.5°C |  11% |   2% |  96% | 0.0 mm |  64% | 10.1 km/h | Cloudy |
| +21 | 2026-11-29 20:00 | +9.5°C |  11% |   2% |  96% | 0.0 mm |   0% |  7.9 km/h | Clear |
| +22 | 2026-11-29 21:00 | +9.6°C |  11% |   2% |  96% | 0.0 mm |   0% |  7.9 km/h | Clear |
| +23 | 2026-11-29 22:00 | +10.2°C |  11% |   2% |  96% | 0.0 mm |   0% |  5.8 km/h | Clear |
| +24 | 2026-11-29 23:00 | +10.3°C |  11% |   2% |  96% | 0.0 mm |   2% |  5.8 km/h | Clear |

</details>

<details><summary><strong>🇩🇪 Berlin</strong> — Cfb, Europe/Berlin</summary>

| +h | local time | temp | rain % | (NWP) | (ML) | precip | clouds | wind | conditions |
|----|------------|------|--------|-------|------|--------|--------|------|------------|
| +1 | 2026-11-29 00:00 | +2.9°C |   8% |   2% |  62% | 0.0 mm |  72% | 15.1 km/h | Cloudy |
| +2 | 2026-11-29 01:00 | +2.7°C |   8% |   2% |  62% | 0.0 mm |  73% | 16.0 km/h | Cloudy |
| +3 | 2026-11-29 02:00 | +2.5°C |   8% |   2% |  62% | 0.0 mm |  87% | 17.1 km/h | Cloudy |
| +4 | 2026-11-29 03:00 | +2.4°C |   8% |   2% |  62% | 0.0 mm |  95% | 16.0 km/h | Cloudy |
| +5 | 2026-11-29 04:00 | +2.2°C |   9% |   2% |  71% | 0.0 mm |  91% | 15.9 km/h | Cloudy |
| +6 | 2026-11-29 05:00 | +2.2°C |   9% |   2% |  71% | 0.0 mm |  82% | 15.6 km/h | Cloudy |
| +7 | 2026-11-29 06:00 | +2.0°C |   8% |   2% |  62% | 0.0 mm |  76% | 15.1 km/h | Cloudy |
| +8 | 2026-11-29 07:00 | +1.7°C |   8% |   2% |  62% | 0.0 mm |  69% | 15.0 km/h | Cloudy |
| +9 | 2026-11-29 08:00 | +1.6°C |   8% |   2% |  62% | 0.0 mm |  86% | 16.2 km/h | Cloudy |
| +10 | 2026-11-29 09:00 | +1.7°C |   9% |   2% |  71% | 0.0 mm | 100% | 14.3 km/h | Cloudy |
| +11 | 2026-11-29 10:00 | +1.9°C |   8% |   2% |  62% | 0.0 mm | 100% | 14.0 km/h | Cloudy |
| +12 | 2026-11-29 11:00 | +2.7°C |   9% |   2% |  71% | 0.0 mm | 100% | 13.2 km/h | Cloudy |
| +13 | 2026-11-29 12:00 | +2.9°C |   9% |   2% |  71% | 0.0 mm | 100% | 13.8 km/h | Cloudy |
| +14 | 2026-11-29 13:00 | +3.2°C |   9% |   2% |  71% | 0.0 mm |  95% | 14.3 km/h | Cloudy |
| +15 | 2026-11-29 14:00 | +3.4°C |   9% |   2% |  71% | 0.0 mm |  98% | 14.1 km/h | Cloudy |
| +16 | 2026-11-29 15:00 | +3.4°C |   9% |   2% |  71% | 0.0 mm | 100% | 13.8 km/h | Cloudy |
| +17 | 2026-11-29 16:00 | +3.1°C |   8% |   2% |  62% | 0.0 mm |  94% | 14.3 km/h | Cloudy |
| +18 | 2026-11-29 17:00 | +2.6°C |   9% |   2% |  71% | 0.0 mm |  96% | 14.6 km/h | Cloudy |
| +19 | 2026-11-29 18:00 | +2.1°C |   9% |   2% |  71% | 0.0 mm |  94% | 14.8 km/h | Cloudy |
| +20 | 2026-11-29 19:00 | +1.9°C |   9% |   2% |  71% | 0.0 mm | 100% | 14.5 km/h | Cloudy |
| +21 | 2026-11-29 20:00 | +2.0°C |   9% |   2% |  71% | 0.0 mm | 100% | 13.3 km/h | Cloudy |
| +22 | 2026-11-29 21:00 | +1.8°C |   9% |   2% |  71% | 0.0 mm | 100% | 13.2 km/h | Cloudy |
| +23 | 2026-11-29 22:00 | +1.6°C |   9% |   2% |  71% | 0.0 mm | 100% | 11.6 km/h | Cloudy |
| +24 | 2026-11-29 23:00 | +1.1°C |   9% |   2% |  71% | 0.0 mm | 100% | 12.0 km/h | Cloudy |

</details>

<details><summary><strong>🇳🇴 Oslo</strong> — Dfb, Europe/Oslo</summary>

| +h | local time | temp | rain % | (NWP) | (ML) | precip | clouds | wind | conditions |
|----|------------|------|--------|-------|------|--------|--------|------|------------|
| +1 | 2026-11-29 00:00 | +1.4°C |   9% |   2% |  71% | 0.0 mm | 100% | 15.1 km/h | Cloudy |
| +2 | 2026-11-29 01:00 | +1.2°C |   9% |   2% |  71% | 0.0 mm | 100% | 13.3 km/h | Cloudy |
| +3 | 2026-11-29 02:00 | +0.8°C |   9% |   2% |  71% | 0.0 mm | 100% | 14.4 km/h | Cloudy |
| +4 | 2026-11-29 03:00 | +0.6°C |   9% |   2% |  71% | 0.0 mm | 100% | 13.3 km/h | Cloudy |
| +5 | 2026-11-29 04:00 | +0.4°C |   9% |   2% |  71% | 0.0 mm | 100% | 12.2 km/h | Cloudy |
| +6 | 2026-11-29 05:00 | +0.2°C |   9% |   2% |  71% | 0.0 mm | 100% | 11.9 km/h | Cloudy |
| +7 | 2026-11-29 06:00 | +0.1°C |   9% |   2% |  71% | 0.0 mm | 100% | 15.1 km/h | Cloudy |
| +8 | 2026-11-29 07:00 | -0.1°C |   9% |   2% |  71% | 0.0 mm | 100% | 13.3 km/h | Cloudy |
| +9 | 2026-11-29 08:00 | -0.1°C |   9% |   2% |  71% | 0.0 mm | 100% | 12.2 km/h | Cloudy |
| +10 | 2026-11-29 09:00 | -0.2°C |   9% |   2% |  71% | 0.0 mm | 100% | 13.3 km/h | Cloudy |
| +11 | 2026-11-29 10:00 | -0.0°C |   9% |   2% |  71% | 0.0 mm | 100% | 13.3 km/h | Cloudy |
| +12 | 2026-11-29 11:00 | +0.5°C |   9% |   2% |  71% | 0.0 mm | 100% | 13.3 km/h | Cloudy |
| +13 | 2026-11-29 12:00 | +1.3°C |   9% |   2% |  71% | 0.0 mm | 100% | 14.4 km/h | Cloudy |
| +14 | 2026-11-29 13:00 | +1.2°C |  39% |  35% |  71% | 0.1 mm | 100% | 16.9 km/h | Rainy |
| +15 | 2026-11-29 14:00 | +1.9°C |   9% |   2% |  71% | 0.0 mm | 100% | 16.9 km/h | Cloudy |
| +16 | 2026-11-29 15:00 | +2.2°C |   9% |   2% |  71% | 0.0 mm | 100% | 16.2 km/h | Cloudy |
| +17 | 2026-11-29 16:00 | +2.2°C |  61% |  60% |  71% | 0.4 mm | 100% | 10.4 km/h | Rainy |
| +18 | 2026-11-29 17:00 | +2.5°C |  84% |  85% |  71% | 1.0 mm | 100% |  7.6 km/h | Rainy |
| +19 | 2026-11-29 18:00 | +2.7°C |  61% |  60% |  71% | 0.3 mm | 100% |  9.0 km/h | Rainy |
| +20 | 2026-11-29 19:00 | +2.8°C |  61% |  60% |  71% | 0.3 mm | 100% | 10.1 km/h | Rainy |
| +21 | 2026-11-29 20:00 | +2.9°C |  39% |  35% |  71% | 0.2 mm | 100% |  9.4 km/h | Rainy |
| +22 | 2026-11-29 21:00 | +3.0°C |  39% |  35% |  71% | 0.1 mm | 100% |  7.9 km/h | Rainy |
| +23 | 2026-11-29 22:00 | +2.9°C |   9% |   2% |  71% | 0.0 mm | 100% |  6.8 km/h | Cloudy |
| +24 | 2026-11-29 23:00 | +2.8°C |   9% |   2% |  71% | 0.0 mm | 100% |  5.8 km/h | Cloudy |

</details>

<details><summary><strong>🇯🇵 Tokyo</strong> — Cfa, Asia/Tokyo</summary>

| +h | local time | temp | rain % | (NWP) | (ML) | precip | clouds | wind | conditions |
|----|------------|------|--------|-------|------|--------|--------|------|------------|
| +1 | 2026-11-29 00:00 | +10.1°C |  11% |   2% |  96% | 0.0 mm |   2% |  4.0 km/h | Clear |
| +2 | 2026-11-29 01:00 | +10.0°C |  11% |   2% |  96% | 0.0 mm |   4% |  4.1 km/h | Clear |
| +3 | 2026-11-29 02:00 | +9.6°C |  11% |   2% |  96% | 0.0 mm |  60% |  5.9 km/h | Cloudy |
| +4 | 2026-11-29 03:00 | +9.5°C |  11% |   2% |  96% | 0.0 mm |  63% |  8.6 km/h | Cloudy |
| +5 | 2026-11-29 04:00 | +9.3°C |  11% |   2% |  96% | 0.0 mm |  59% |  9.7 km/h | Cloudy |
| +6 | 2026-11-29 05:00 | +9.0°C |  11% |   2% |  96% | 0.0 mm |  48% |  8.2 km/h | Clear |
| +7 | 2026-11-29 06:00 | +8.2°C |  11% |   2% |  96% | 0.0 mm |  42% |  7.9 km/h | Clear |
| +8 | 2026-11-29 07:00 | +7.5°C |  10% |   2% |  81% | 0.0 mm |  38% |  8.7 km/h | Clear |
| +9 | 2026-11-29 08:00 | +6.8°C |  11% |   2% |  96% | 0.0 mm |  43% |  9.4 km/h | Clear |
| +10 | 2026-11-29 09:00 | +6.9°C |  11% |   2% |  96% | 0.0 mm |  44% |  8.9 km/h | Clear |
| +11 | 2026-11-29 10:00 | +8.7°C |  11% |   2% |  96% | 0.0 mm |  33% |  9.9 km/h | Clear |
| +12 | 2026-11-29 11:00 | +10.0°C |  11% |   2% |  96% | 0.0 mm |   0% | 10.7 km/h | Clear |
| +13 | 2026-11-29 12:00 | +11.4°C |  10% |   2% |  81% | 0.0 mm |   0% | 10.7 km/h | Clear |
| +14 | 2026-11-29 13:00 | +13.3°C |  10% |   2% |  81% | 0.0 mm |   8% | 11.0 km/h | Clear |
| +15 | 2026-11-29 14:00 | +14.4°C |  10% |   2% |  81% | 0.0 mm |  15% | 11.2 km/h | Clear |
| +16 | 2026-11-29 15:00 | +15.1°C |  11% |   2% |  96% | 0.0 mm |  10% | 10.4 km/h | Clear |
| +17 | 2026-11-29 16:00 | +14.1°C |  11% |   2% |  96% | 0.0 mm |   4% |  8.9 km/h | Clear |
| +18 | 2026-11-29 17:00 | +12.9°C |  11% |   2% |  96% | 0.0 mm |   2% |  6.8 km/h | Clear |
| +19 | 2026-11-29 18:00 | +13.5°C |  11% |   2% |  96% | 0.0 mm |   0% |  6.8 km/h | Clear |
| +20 | 2026-11-29 19:00 | +12.9°C |  11% |   2% |  96% | 0.0 mm |   0% |  6.9 km/h | Clear |
| +21 | 2026-11-29 20:00 | +12.0°C |  10% |   2% |  81% | 0.0 mm |   0% |  4.3 km/h | Clear |
| +22 | 2026-11-29 21:00 | +12.9°C |   8% |   2% |  65% | 0.0 mm |   0% |  3.6 km/h | Clear |
| +23 | 2026-11-29 22:00 | +12.3°C |   8% |   2% |  65% | 0.0 mm |   0% |  4.2 km/h | Clear |
| +24 | 2026-11-29 23:00 | +10.5°C |   8% |   2% |  65% | 0.0 mm |   0% |  3.9 km/h | Clear |

</details>

<details><summary><strong>🇨🇳 Shanghai</strong> — Cfa, Asia/Shanghai</summary>

| +h | local time | temp | rain % | (NWP) | (ML) | precip | clouds | wind | conditions |
|----|------------|------|--------|-------|------|--------|--------|------|------------|
| +1 | 2026-11-29 00:00 | +10.7°C |   9% |   2% |  71% | 0.0 mm |   0% |  2.2 km/h | Clear |
| +2 | 2026-11-29 01:00 | +10.0°C |   9% |   2% |  71% | 0.0 mm |   0% |  1.2 km/h | Clear |
| +3 | 2026-11-29 02:00 | +10.2°C |   9% |   2% |  71% | 0.0 mm |   0% |  0.5 km/h | Clear |
| +4 | 2026-11-29 03:00 | +9.4°C |   8% |   2% |  62% | 0.0 mm |   0% |  0.6 km/h | Clear |
| +5 | 2026-11-29 04:00 | +8.9°C |   5% |   2% |  35% | 0.0 mm |   0% |  2.4 km/h | Clear |
| +6 | 2026-11-29 05:00 | +8.6°C |   5% |   2% |  35% | 0.0 mm |   0% |  3.4 km/h | Clear |
| +7 | 2026-11-29 06:00 | +8.4°C |   5% |   2% |  35% | 0.0 mm |   0% |  2.8 km/h | Clear |
| +8 | 2026-11-29 07:00 | +9.0°C |   8% |   2% |  62% | 0.0 mm |   0% |  0.9 km/h | Clear |
| +9 | 2026-11-29 08:00 | +11.0°C |   9% |   2% |  71% | 0.0 mm |   0% |  2.1 km/h | Clear |
| +10 | 2026-11-29 09:00 | +12.6°C |   9% |   2% |  71% | 0.0 mm |   0% |  3.1 km/h | Clear |
| +11 | 2026-11-29 10:00 | +13.9°C |  10% |   2% |  81% | 0.0 mm |   0% |  6.3 km/h | Clear |
| +12 | 2026-11-29 11:00 | +14.8°C |   9% |   2% |  71% | 0.0 mm |   0% |  6.7 km/h | Clear |
| +13 | 2026-11-29 12:00 | +14.9°C |   8% |   2% |  62% | 0.0 mm |   0% |  7.6 km/h | Clear |
| +14 | 2026-11-29 13:00 | +14.4°C |   4% |   2% |  20% | 0.0 mm |   0% |  9.0 km/h | Clear |
| +15 | 2026-11-29 14:00 | +15.7°C |   4% |   2% |  20% | 0.0 mm |   0% | 10.8 km/h | Clear |
| +16 | 2026-11-29 15:00 | +16.0°C |   4% |   2% |  20% | 0.0 mm |   0% | 11.9 km/h | Clear |
| +17 | 2026-11-29 16:00 | +15.3°C |   4% |   2% |  20% | 0.0 mm |   0% | 12.0 km/h | Clear |
| +18 | 2026-11-29 17:00 | +13.9°C |   5% |   2% |  35% | 0.0 mm |   0% | 10.3 km/h | Clear |
| +19 | 2026-11-29 18:00 | +12.7°C |   4% |   2% |  20% | 0.0 mm |   0% | 11.2 km/h | Clear |
| +20 | 2026-11-29 19:00 | +11.9°C |   4% |   2% |  20% | 0.0 mm |   0% | 11.8 km/h | Clear |
| +21 | 2026-11-29 20:00 | +12.0°C |   4% |   2% |  20% | 0.0 mm |   0% | 13.0 km/h | Clear |
| +22 | 2026-11-29 21:00 | +11.0°C |   4% |   2% |  20% | 0.0 mm |   0% | 13.5 km/h | Clear |
| +23 | 2026-11-29 22:00 | +10.6°C |   4% |   2% |  20% | 0.0 mm |   0% | 14.1 km/h | Clear |
| +24 | 2026-11-29 23:00 | +10.0°C |   5% |   2% |  35% | 0.0 mm |   0% | 14.0 km/h | Clear |

</details>

<details><summary><strong>🇨🇳 Chongqing</strong> — Cwa, Asia/Shanghai</summary>

| +h | local time | temp | rain % | (NWP) | (ML) | precip | clouds | wind | conditions |
|----|------------|------|--------|-------|------|--------|--------|------|------------|
| +1 | 2026-11-29 00:00 | +14.3°C |   9% |   2% |  71% | 0.0 mm |   0% |  0.4 km/h | Clear |
| +2 | 2026-11-29 01:00 | +13.2°C |  10% |   2% |  81% | 0.0 mm |   0% |  1.1 km/h | Clear |
| +3 | 2026-11-29 02:00 | +13.1°C |  10% |   2% |  81% | 0.0 mm |   0% |  2.7 km/h | Clear |
| +4 | 2026-11-29 03:00 | +12.2°C |  10% |   2% |  81% | 0.0 mm |   0% |  1.3 km/h | Clear |
| +5 | 2026-11-29 04:00 | +11.7°C |  10% |   2% |  81% | 0.0 mm |  99% |  0.5 km/h | Foggy |
| +6 | 2026-11-29 05:00 | +11.3°C |  10% |   2% |  81% | 0.0 mm |  98% |  0.4 km/h | Foggy |
| +7 | 2026-11-29 06:00 | +10.8°C |   8% |   2% |  65% | 0.0 mm | 100% |  0.0 km/h | Foggy |
| +8 | 2026-11-29 07:00 | +11.1°C |   8% |   2% |  65% | 0.0 mm | 100% |  0.2 km/h | Foggy |
| +9 | 2026-11-29 08:00 | +11.7°C |   8% |   2% |  65% | 0.0 mm | 100% |  0.8 km/h | Foggy |
| +10 | 2026-11-29 09:00 | +12.6°C |   8% |   2% |  65% | 0.0 mm | 100% |  0.4 km/h | Foggy |
| +11 | 2026-11-29 10:00 | +14.3°C |   8% |   2% |  65% | 0.0 mm | 100% |  2.0 km/h | Foggy |
| +12 | 2026-11-29 11:00 | +16.3°C |   9% |   2% |  71% | 0.0 mm | 100% |  3.1 km/h | Foggy |
| +13 | 2026-11-29 12:00 | +18.0°C |   9% |   2% |  71% | 0.0 mm |  58% |  4.4 km/h | Cloudy |
| +14 | 2026-11-29 13:00 | +19.3°C |   9% |   2% |  71% | 0.0 mm |  23% |  4.7 km/h | Clear |
| +15 | 2026-11-29 14:00 | +20.2°C |   9% |   2% |  71% | 0.0 mm |   8% |  4.4 km/h | Clear |
| +16 | 2026-11-29 15:00 | +20.0°C |   9% |   2% |  71% | 0.0 mm |   1% |  3.8 km/h | Clear |
| +17 | 2026-11-29 16:00 | +20.0°C |   9% |   2% |  71% | 0.0 mm |   0% |  3.8 km/h | Clear |
| +18 | 2026-11-29 17:00 | +19.2°C |   9% |   2% |  71% | 0.0 mm |   0% |  0.8 km/h | Clear |
| +19 | 2026-11-29 18:00 | +17.5°C |   9% |   2% |  71% | 0.0 mm |   1% |  2.7 km/h | Clear |
| +20 | 2026-11-29 19:00 | +16.5°C |   9% |   2% |  71% | 0.0 mm |   0% |  2.9 km/h | Clear |
| +21 | 2026-11-29 20:00 | +16.0°C |   9% |   2% |  71% | 0.0 mm |   0% |  1.6 km/h | Clear |
| +22 | 2026-11-29 21:00 | +15.0°C |   9% |   2% |  71% | 0.0 mm |   0% |  0.6 km/h | Clear |
| +23 | 2026-11-29 22:00 | +14.6°C |   9% |   2% |  71% | 0.0 mm |   0% |  0.6 km/h | Clear |
| +24 | 2026-11-29 23:00 | +14.4°C |   9% |   2% |  71% | 0.0 mm |   7% |  0.6 km/h | Clear |

</details>

<details><summary><strong>🇨🇳 Nanjing</strong> — Cfa, Asia/Shanghai</summary>

| +h | local time | temp | rain % | (NWP) | (ML) | precip | clouds | wind | conditions |
|----|------------|------|--------|-------|------|--------|--------|------|------------|
| +1 | 2026-11-29 00:00 | +9.9°C |   8% |   2% |  62% | 0.0 mm |   0% |  4.2 km/h | Clear |
| +2 | 2026-11-29 01:00 | +9.6°C |   5% |   2% |  35% | 0.0 mm |   0% |  2.3 km/h | Clear |
| +3 | 2026-11-29 02:00 | +9.4°C |   5% |   2% |  35% | 0.0 mm |   0% |  1.9 km/h | Clear |
| +4 | 2026-11-29 03:00 | +9.1°C |   4% |   2% |  20% | 0.0 mm |   0% |  3.8 km/h | Clear |
| +5 | 2026-11-29 04:00 | +8.3°C |   5% |   2% |  35% | 0.0 mm |   0% |  5.2 km/h | Clear |
| +6 | 2026-11-29 05:00 | +8.9°C |   4% |   2% |  20% | 0.0 mm |   0% |  5.3 km/h | Clear |
| +7 | 2026-11-29 06:00 | +8.6°C |   4% |   2% |  20% | 0.0 mm |   0% |  6.2 km/h | Clear |
| +8 | 2026-11-29 07:00 | +8.2°C |   3% |   2% |  11% | 0.0 mm |   0% |  7.9 km/h | Clear |
| +9 | 2026-11-29 08:00 | +9.7°C |   5% |   2% |  35% | 0.0 mm |   0% |  9.8 km/h | Clear |
| +10 | 2026-11-29 09:00 | +11.3°C |   5% |   2% |  35% | 0.0 mm |   0% |  8.3 km/h | Clear |
| +11 | 2026-11-29 10:00 | +12.8°C |   8% |   2% |  62% | 0.0 mm |   0% |  8.2 km/h | Clear |
| +12 | 2026-11-29 11:00 | +14.2°C |   5% |   2% |  35% | 0.0 mm |   0% | 10.5 km/h | Clear |
| +13 | 2026-11-29 12:00 | +15.6°C |   4% |   2% |  20% | 0.0 mm |   0% | 12.0 km/h | Clear |
| +14 | 2026-11-29 13:00 | +16.1°C |   4% |   2% |  20% | 0.0 mm |   0% | 12.7 km/h | Clear |
| +15 | 2026-11-29 14:00 | +16.8°C |   4% |   2% |  20% | 0.0 mm |   0% | 13.3 km/h | Clear |
| +16 | 2026-11-29 15:00 | +16.4°C |   4% |   2% |  20% | 0.0 mm |   0% | 12.1 km/h | Clear |
| +17 | 2026-11-29 16:00 | +15.3°C |   5% |   2% |  35% | 0.0 mm |   0% | 10.0 km/h | Clear |
| +18 | 2026-11-29 17:00 | +13.4°C |   5% |   2% |  35% | 0.0 mm |   0% | 10.3 km/h | Clear |
| +19 | 2026-11-29 18:00 | +12.4°C |   4% |   2% |  20% | 0.0 mm |   0% | 11.6 km/h | Clear |
| +20 | 2026-11-29 19:00 | +11.8°C |   4% |   2% |  20% | 0.0 mm |   0% | 12.5 km/h | Clear |
| +21 | 2026-11-29 20:00 | +11.4°C |   4% |   2% |  20% | 0.0 mm |   0% | 12.1 km/h | Clear |
| +22 | 2026-11-29 21:00 | +10.5°C |   3% |   2% |  11% | 0.0 mm |   0% | 10.0 km/h | Clear |
| +23 | 2026-11-29 22:00 | +9.8°C |   4% |   2% |  20% | 0.0 mm |   0% |  9.1 km/h | Clear |
| +24 | 2026-11-29 23:00 | +9.1°C |   4% |   2% |  20% | 0.0 mm |   0% |  9.6 km/h | Clear |

</details>

<details><summary><strong>🇦🇪 Dubai</strong> — BWh, Asia/Dubai</summary>

| +h | local time | temp | rain % | (NWP) | (ML) | precip | clouds | wind | conditions |
|----|------------|------|--------|-------|------|--------|--------|------|------------|
| +1 | 2026-11-29 00:00 | +24.8°C |  10% |   2% |  81% | 0.0 mm |  45% |  2.6 km/h | Clear |
| +2 | 2026-11-29 01:00 | +24.3°C |  10% |   2% |  81% | 0.0 mm |  47% |  2.6 km/h | Clear |
| +3 | 2026-11-29 02:00 | +23.6°C |  11% |   2% |  96% | 0.0 mm |  50% |  2.9 km/h | Clear |
| +4 | 2026-11-29 03:00 | +23.0°C |  11% |   2% |  96% | 0.0 mm |  44% |  3.1 km/h | Clear |
| +5 | 2026-11-29 04:00 | +22.6°C |  11% |   2% |  96% | 0.0 mm |  28% |  3.6 km/h | Clear |
| +6 | 2026-11-29 05:00 | +22.3°C |  11% |   2% |  96% | 0.0 mm |  32% |  3.9 km/h | Clear |
| +7 | 2026-11-29 06:00 | +21.9°C |  10% |   2% |  81% | 0.0 mm |  56% |  3.8 km/h | Clear |
| +8 | 2026-11-29 07:00 | +22.1°C |  10% |   2% |  81% | 0.0 mm |  54% |  3.3 km/h | Clear |
| +9 | 2026-11-29 08:00 | +23.2°C |  10% |   2% |  81% | 0.0 mm |  36% |  3.1 km/h | Clear |
| +10 | 2026-11-29 09:00 | +25.3°C |  10% |   2% |  81% | 0.0 mm |  18% |  3.3 km/h | Clear |
| +11 | 2026-11-29 10:00 | +27.6°C |  10% |   2% |  81% | 0.0 mm |   4% |  3.9 km/h | Clear |
| +12 | 2026-11-29 11:00 | +29.1°C |  10% |   2% |  81% | 0.0 mm |   0% |  3.0 km/h | Clear |
| +13 | 2026-11-29 12:00 | +30.0°C |  11% |   2% |  96% | 0.0 mm |  55% |  1.5 km/h | Clear |
| +14 | 2026-11-29 13:00 | +29.9°C |  11% |   2% |  96% | 0.0 mm |  50% |  3.8 km/h | Clear |
| +15 | 2026-11-29 14:00 | +29.5°C |  11% |   2% |  96% | 0.0 mm |  53% | 10.8 km/h | Clear |
| +16 | 2026-11-29 15:00 | +29.1°C |  11% |   2% |  96% | 0.0 mm |  10% | 13.3 km/h | Clear |
| +17 | 2026-11-29 16:00 | +28.7°C |  11% |   2% |  96% | 0.0 mm |  12% | 11.7 km/h | Clear |
| +18 | 2026-11-29 17:00 | +28.0°C |  10% |   2% |  81% | 0.0 mm |  31% | 11.5 km/h | Clear |
| +19 | 2026-11-29 18:00 | +27.3°C |  10% |   2% |  81% | 0.0 mm |  77% |  9.1 km/h | Clear |
| +20 | 2026-11-29 19:00 | +26.8°C |  10% |   2% |  81% | 0.0 mm |  63% |  8.4 km/h | Clear |
| +21 | 2026-11-29 20:00 | +26.5°C |  10% |   2% |  81% | 0.0 mm |  78% |  6.9 km/h | Clear |
| +22 | 2026-11-29 21:00 | +26.1°C |  10% |   2% |  81% | 0.0 mm |  56% |  6.2 km/h | Clear |
| +23 | 2026-11-29 22:00 | +25.8°C |  11% |   2% |  96% | 0.0 mm |  58% |  5.6 km/h | Clear |
| +24 | 2026-11-29 23:00 | +25.4°C |  11% |   2% |  96% | 0.0 mm | 100% |  6.6 km/h | Clear |

</details>


### Model Performance (held-out test set)

| Metric | Value |
|--------|-------|
| 24 h model | Ridge (alpha=10) |
| 48 h model | Ridge 48h (alpha=10) |
| 72 h model | Ridge 72h (alpha=10) |
| Rain model | Bagging ensemble (30 DT trees) + histogram calibration |
| Test RMSE (24 h) | 3.53 °C |
| Test RMSE (48 h) | 4.46 °C |
| Test RMSE (72 h) | 5.07 °C |
| Bias correction (24 h) | +0.69 °C |
| Contract version | 2.0.0 |
| Successful cities | 10 / 14 |

### Drift Monitor (last run)

⚠ Max PSI = 0.683  |  observations = 2352  |  cities = 14  |  status = drift detected

| Feature | PSI | KS | Mean shift (σ_ref) | Status |
|---------|-----|----|--------------------|--------|
| `clearness_index` | 0.043 | 0.066 | -0.17 | ok |
| `cloudcover` | 0.053 | 0.063 | -0.02 | ok |
| `dewpoint_2m` | 0.287 | 0.146 | -0.24 | severe |
| `precipitation` | 0.013 | 0.039 | +0.09 | ok |
| `pressure_msl` | 0.683 | 0.324 | +0.66 | severe |
| `relativehumidity_2m` | 0.047 | 0.054 | +0.07 | ok |
| `temp_lag24h` | 0.271 | 0.137 | -0.28 | severe |
| `temperature_2m` | 0.273 | 0.132 | -0.26 | severe |
| `vpd` | 0.131 | 0.096 | -0.26 | moderate |
| `windspeed_10m` | 0.131 | 0.134 | -0.30 | moderate |

<!-- END:LIVE_PREDICTIONS -->

---

## 📋 Project Overview

### Features

- **Complete ML Pipeline**: Data collection → Preprocessing → Feature Engineering → Model Training → Evaluation → Monitoring
- **Multiple ML Libraries**: Side-by-side comparison of linfa, smartcore, rustyml, and Burn
- **10 Years of Data**: Historical weather data from 2016-2025 for 14 cities worldwide
- **4 Prediction Tasks**:
  - Rain prediction (binary classification)
  - Weather condition classification (6 classes)
  - Temperature forecasting (24h, 48h, 72h)
  - Multi-target forecasting (temp + humidity + wind)
- **Drift Detection**: Automated monitoring for data and concept drift
- **Live Dashboard**: Daily auto-updated predictions via GitHub Actions

### Data Source

- **API**: [Open-Meteo](https://open-meteo.com/) (free, unlimited, no API key required)
- **Historical Data**: 2016-2025 (10 years)
- **Granularity**: Hourly observations
- **Total Records**: ~1.2 million

### Cities Covered


| Region              | Cities                                                   |
| ------------------- | -------------------------------------------------------- |
| Brazil 🇧🇷         | São Paulo, Rio de Janeiro, São José dos Campos, Campinas |
| USA 🇺🇸            | New York, Los Angeles                                    |
| Europe 🇬🇧🇩🇪🇳🇴 | London, Berlin, Oslo                                     |
| Asia 🇯🇵🇨🇳🇦🇪   | Tokyo, Shanghai, Chongqing, Nanjing, Dubai               |


---

## 🏗️ Project Structure

```
RustForMachineLearning/
├── notebooks/                    # Jupyter notebooks (Evcxr)
│   ├── 01_data_collection_and_exploration.ipynb
│   ├── 02_preprocessing_and_feature_engineering.ipynb
│   ├── 03_feature_selection_and_model_training.ipynb
│   ├── 04_hyperparameter_tuning.ipynb
│   ├── 05_evaluation_and_validation.ipynb
│   └── 06_drift_detection_and_monitoring.ipynb
├── src/                          # Production Rust code
│   ├── lib.rs
│   ├── data/                     # Data loading & API client
│   ├── preprocessing/            # Data cleaning & transformation
│   ├── features/                 # Feature engineering & selection
│   ├── models/                   # ML model implementations
│   ├── training/                 # Training utilities
│   ├── evaluation/               # Metrics & visualization
│   ├── monitoring/               # Drift detection
│   └── bin/                      # CLI tools
├── data/                         # Data storage
│   ├── raw/                      # Raw API data
│   ├── processed/                # Cleaned data
│   └── features/                 # Engineered features
├── models/                       # Trained model artifacts
├── docs/                         # Documentation
└── .github/workflows/            # GitHub Actions
```

---

## 🚀 Getting Started

### Prerequisites

- Rust (1.70+)
- Jupyter with Evcxr kernel
- Git

### Installation

```bash
# Clone the repository
git clone https://github.com/SamoraDC/RustForMachineLearning.git
cd RustForMachineLearning

# Build the project
cargo build --release

# Install Evcxr Jupyter kernel (if not already installed)
cargo install evcxr_jupyter
evcxr_jupyter --install
```

### Running the Notebooks

```bash
# Start Jupyter
jupyter lab

# Navigate to notebooks/ and open the notebooks in order
```

### Running Daily Predictions

```bash
cargo run --release --bin daily_predictions
```

---

## 📊 ML Pipeline

```
┌─────────────┐    ┌─────────────┐    ┌─────────────┐
│    DATA     │───▶│  PREPROC    │───▶│  FEATURES   │
│ COLLECTION  │    │ & WRANGLING │    │ ENGINEERING │
└─────────────┘    └─────────────┘    └─────────────┘
       │                 │                   │
       ▼                 ▼                   ▼
  Open-Meteo API   Missing values      Lag features
  14 cities        Outliers            Rolling stats
  10 years         Normalization       Cyclical encoding

┌─────────────┐    ┌─────────────┐    ┌─────────────┐
│  FEATURE    │───▶│   MODEL     │───▶│  TRAINING   │
│ SELECTION   │    │ COMPARISON  │    │             │
└─────────────┘    └─────────────┘    └─────────────┘
       │                 │                   │
       ▼                 ▼                   ▼
  Correlation       linfa            Train/Val/Test
  Importance        smartcore        Cross-validation
  Recursive elim    Burn             Early stopping

┌─────────────┐    ┌─────────────┐    ┌─────────────┐
│   TUNING    │───▶│ EVALUATION  │───▶│ MONITORING  │
│             │    │             │    │ & DRIFT     │
└─────────────┘    └─────────────┘    └─────────────┘
       │                 │                   │
       ▼                 ▼                   ▼
  Grid search       Accuracy/F1       Data drift
  Random search     RMSE/MAE          Concept drift
  Cross-val         ROC/AUC           Auto-retrain
```

---

## 📈 Model Performance

### Classification Tasks


| Model               | Rain (Acc) | Rain (F1) | Condition (Acc) | Condition (F1) |
| ------------------- | ---------- | --------- | --------------- | -------------- |
| Logistic Regression | --         | --        | --              | --             |
| Decision Tree       | --         | --        | --              | --             |
| Random Forest       | --         | --        | --              | --             |
| Gradient Boosting   | --         | --        | --              | --             |
| Neural Network      | --         | --        | --              | --             |
| **Ensemble**        | --         | --        | --              | --             |


### Regression Tasks


| Model             | Temp 24h (RMSE) | Temp 48h (RMSE) | Temp 72h (RMSE) |
| ----------------- | --------------- | --------------- | --------------- |
| Linear Regression | --              | --              | --              |
| Decision Tree     | --              | --              | --              |
| Random Forest     | --              | --              | --              |
| Gradient Boosting | --              | --              | --              |
| Neural Network    | --              | --              | --              |
| **Ensemble**      | --              | --              | --              |


---

## 🔧 Technologies

### ML Libraries


| Library                                                | Purpose       | Status |
| ------------------------------------------------------ | ------------- | ------ |
| [linfa](https://github.com/rust-ml/linfa)              | Classical ML  | ✅      |
| [smartcore](https://github.com/smartcorelib/smartcore) | Classical ML  | ✅      |
| [rustyml](https://github.com/rustyml/rustyml)          | Classical ML  | 🔄     |
| [Burn](https://github.com/tracel-ai/burn)              | Deep Learning | 🔄     |


### Data & Utilities

- **polars**: DataFrame operations
- **ndarray**: N-dimensional arrays
- **reqwest**: HTTP client
- **chrono**: Date/time handling
- **plotters**: Visualization
- **statrs**: Statistical functions

---

## 📚 Documentation

- [Design Document](docs/plans/2026-01-23-rust-weather-ml-design.md)
- [API Reference](docs/api.md) *(coming soon)*
- [Contributing Guide](CONTRIBUTING.md) *(coming soon)*

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 🙏 Acknowledgments

- [Open-Meteo](https://open-meteo.com/) for providing free weather data
- [Rust ML Community](https://github.com/rust-ml) for the excellent ML libraries
- [Evcxr](https://github.com/evcxr/evcxr) for the Rust Jupyter kernel