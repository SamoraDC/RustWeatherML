# thermal-contrast

This experimental Rust library corrects hourly temperature forecasts using temperature and relative humidity forecasts from up to seven providers. It accepts either a mean or an external forecast as the baseline. Training, inference, calibration, and coefficient loading use only the standard library. The package name is provisional and publication is disabled.

Does a temperature disagreement between models mean the same thing when the models also disagree about humidity? Temperature and dew point differences in the same direction suggest a different situation from warming accompanied by a larger dew point depression. Neither coordinate alone identifies the underlying physical process.

## What the model learns

Each provider has a permanent slot from 0 to 6. The code converts relative humidity to dew point using the Magnus approximation over liquid water. Each station and lead time maintains estimates of temperature and dew point errors from reports already available. The slow memory has a half-life of 30 days and the fast memory a half-life of 6 hours. We clip errors to ±8 °C. The slow estimate starts with the equivalent of 24 zero-error reports and the fast estimate with 3.

We subtract each provider's slow bias estimate. Let u and v be its temperature and dew point deviations from the means across available providers, each transformed by s(x) = x/(1 + |x|). We use the directions (u + v)/2 and (u − v)/2, their interaction, and their relationship to the mean dew point depression. Other components summarize the baseline, spread, and difference between the two memories. See [features.rs](src/features.rs) for the function that produces all 58 coordinates. The control removes humidity information and retains the source availability mask.

For example i, yᵢ is the observation minus the baseline. The full feature row is xᵢ. The row xᵢ,₋ⱼ excludes provider j and recomputes all features, including the mean. With mᵢ providers, the coefficients b approximately minimize the following objective.

```
R(b) = Σᵢ ρ(yᵢ − xᵢ⋅b) + 150‖b‖²
       + 2 Σᵢ Σⱼ ((xᵢ − xᵢ,₋ⱼ)⋅b)² / mᵢ
ρ(r) = r²                    if |r| ≤ 1
       2|r| − 1              otherwise
```

The second line penalizes corrections that are sensitive to the loss of a provider. The fit starts at zero. Each of four steps assigns the residual a weight of 1/max(1, |r|), solves the symmetric system by Cholesky factorization, and checks the residual of the original equation. Four iterations do not guarantee an exact minimum. Training fails if the risk increases beyond rounding tolerance, a pivot is suspect, or the relative residual exceeds 10⁻⁸.

## Decision rule and scope of the guarantee

Hold the baseline fixed and form the interval [l,h] spanning the proposed corrections with all providers and with each provider omitted in turn. Choose the point closest to zero and cap its magnitude at 1 °C. Apply zero correction when fewer than four sources are available. If the baseline is 20 °C and corrections range from +0.3 to +0.8 °C, the forecast becomes 20.3 °C. If they range from −0.1 to +0.8 °C, the forecast stays at 20 °C.

For correction c, if the baseline error e lies in the interval, then (e−c)² + c² ≤ e². If e is a distance δ from the interval, the right-hand side may increase by 2|c|δ. The [proofs and counterexample](../../formal/Formal/Contrast.lean) also explain how unanimous agreement among providers can make a forecast worse. The range of corrections measures sensitivity. The 80% and 95% temperature intervals require a fresh calibration sample and are computed separately.

## Using timestamps safely

- Use whole UTC hours. Round availability up to the next hour if the timestamp includes minutes. Keep a separate `History` instance for each station and lead time.
- At issuance, assemble the baseline and sources in `Panel::recorded`. Exclude late sources. A late baseline blocks issuance. The code checks the timestamps supplied by the integrator. It cannot detect a file that arrived with an incorrect timestamp.
- Generate a `Case` before observing the outcome. Save the panel used at issuance. When the observation arrives, call `History::observe` with that panel and the actual availability time. Process observations in increasing order of valid time. If revisions arrive, rebuild the history from an earlier point.
- Pass verified examples and the last permitted timestamp to `Model::fit`. The `predict` method rejects issuance at or before the training cutoff. Pass forecasts from a later period to `Bands::fit`. Interval forecasts must also be issued after the calibration cutoff.
- `Model::to_bytes` and `Model::from_bytes` preserve the parameters, input type, clock, cutoff, and lead time. Store provider order, station memory, calibration, and baseline version separately. Never reuse calibration from a different baseline.
- The optional `research` feature enables the nominal clock. A nominal model cannot accept recorded-mode data. The default reader rejects nominal artifacts.

## Reproduction

Run `cargo test --offline --locked -p thermal-contrast --all-features` from the project root. The [historical trial](../../examples/contrast.rs) shows a complete cycle with a nominal clock. We registered the [decision rule](../../research/2026-12-29/contrast-protocol.md) before seeing the results. This initial version is for local research.

## Open questions

The sign guarantee holds for a fixed baseline and history when both scenario sets have a response in common. If losing a source also changes the baseline or its history, the conclusion may fail. The fit assumes that trends observed during training remain informative. An in-house implementation alone cannot establish numerical stability, calibration in another month, or scientific novelty.
