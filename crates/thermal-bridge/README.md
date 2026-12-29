# thermal-bridge

This experimental library learns to update temperature forecasts from recent measurements. Training, inference, coefficient serialization, and both error scores use only the Rust standard library. Package publication is disabled.

## Research question

A warming forecast can miss the day's average temperature or the time when the air warms up. Either can produce the same error at a particular instant. How well can we distinguish the two using recent measurements, and how does that distinction affect the next forecast?

## Inputs and timing

Each case includes 24 archived forecasts, ordered from newest to oldest, the reports available at those times, and two additional forecasts, one for the target time and one for two hours earlier. The most recent time slot requires a report. The others may have missing reports. All timestamps are whole UTC hours since the Unix epoch. The station's solar hour at the last reading ranges from 0 to 23. Temperature and scale are in °C.

An archived forecast must predate its valid time. `Guide` distinguishes the forecast's creation, arrival, and valid times. `Observation` distinguishes the time of the thermometer reading from its arrival in the system. The `issued` field of `Input` records when the update is requested. The interface rejects inconsistent delays, duplicate training cases, and incompatible combinations of stations, versions, or lead times. The caller must document the source of the timestamps and use a single forecast provider. The interface cannot detect fabricated timestamps that pass these checks.

Use `Input::recorded` for forecasts with documented timestamps. The `research` feature enables the `nominal` interface for studies explicitly labeled as simulations. A model fitted in simulation mode accepts only simulated cases. The default configuration also rejects simulation-mode weight files. The conservative timing filter requires every input forecast to have been available before its own valid time.

## How the model learns

1. For up to eight recent reports, we compute the archived forecast error and the predicted warming rate over the preceding two hours. Weights halve every two hours and vary inversely with the square of the predicted scale. We clip the input scale to 0.25–4 °C, the rate to ±3 °C/h, and the error to ±6 °C.
2. We fit a level offset and a time shift to the error. Let V be the weighted variance of the rates and C their covariance with the errors. The estimated shift is C/(V + 0.25), capped at ±2 hours. We multiply this shift by the difference between the predicted rate at the target time and the mean rate in the archive. We clip the result to ±3 °C. The ratio V/(V + 0.25) measures how well variation in the rates identifies the shift. Its interpretation depends on the units and the linearity assumption.
3. The library constructs 96 location features and 32 scale features. It combines four error summaries with the solar cycle, changes in spread and slope, the frequency of whole-degree reports, the fraction of observations available, and the magnitude of recent errors. The remaining features describe changes over different time scales. See [basis.rs](src/basis.rs) for the full list. Each feature has an absolute value of at most 1. The fit excludes station coordinates and identifiers.
4. For each horizon from two to seven hours after the last reading, we jointly fit the forecast correction and the scale factor. The sum of absolute coefficients may reach 6 for the temperature shift and 0.85 for the relative change in width. The model adds the correction to the baseline forecast and multiplies the clipped input scale by a factor between 0.15 and 1.85.
5. Training minimizes a convex objective. With error e and scale s in units of 1 °C, the loss is 0.60 times the Gaussian CRPS + 0.30 (√(e² + 0.01) − 0.10) + 0.05 e². We add a penalty to the mean loss equal to 0.001 times the squared distance from the fitted weights to a reference set of weights. The reference forecast clips the recent discrepancy to ±4 °C and retains a fraction of it equal to 0.7 raised to the number of hours elapsed. Accelerated gradient steps shrink as needed and project the result onto two L1 balls. We keep the best training objective attained in up to 80 iterations. `FitReport` reports the objective and the approximate optimality residual. We do not assume exact convergence.
6. The `correction_score` diagnostic adds the CRPS in units of 1 °C to the mean of two Brier scores. A cold event occurs when the measurement falls more than 1 °C below the original forecast. A warm event occurs when it rises more than 1 °C above it. All candidates must use **the same original forecast**. The evaluation also reports conventional metrics separately.

The 6 °C bound applies to the correction relative to the anchor. Changing the anchor changes both the forecast and the meaning of the events. The interval assumes a conditional Gaussian distribution. Its actual coverage must be measured. The formal results in [Bridge.lean](../../formal/Formal/Bridge.lean) and [DecisionScore.lean](../../formal/Formal/DecisionScore.lean) use real numbers. The code tests exercise the numerical implementation.

## Minimal reproduction

Run `cargo test --offline --locked -p thermal-bridge --all-features` from the project root. The [contract test](tests/contracts.rs) constructs synthetic cases, estimates coefficients, and checks forecasts after a write/read cycle. Binary deserialization checks size, version, finiteness, and norm. For external files, the consumer should also verify the file digest against a trusted source manifest.

[Amendment 41](../../research/2026-12-29/bridge-protocol.md) records the question, controls, threshold, and provenance of the evaluation. Running an example does not authorize production deployment.
