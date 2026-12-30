# probability-flux

This experimental Rust library learns the distribution of a continuous quantity. It runs independently of the weather code. Supply an initial forecast center and standard deviation, a bounded feature vector, and issue, valid, and receipt times. The library returns a continuous distribution with event probabilities, quantiles, a mean, and a CRPS in the target's units. It uses only the standard library.

RustWeatherML uses the library to forecast temperature. Can the direction of disagreement among sources help correct the entire error distribution? The fit produces one distribution per hour and location. The application remains responsible for dependence across hours or locations and for the quality of incoming data.

## Local use

In a neighboring project, add the path to the library directory to Cargo.toml.

```toml
[dependencies]
probability-flux = { path = "../RustWeatherML/crates/probability-flux" }
```

This small example uses synthetic data to illustrate the contract. Each time step represents one hour. In an actual application, the source system must record the real timestamps.

```rust
use probability_flux::{Clock, Input, Model, Outcome, Pilot, Schema, Stamp, Trainer};

fn main() -> Result<(), probability_flux::Error> {
    let schema = Schema::new(&["intercept", "disagreement"])?;
    let mut training = Trainer::new(schema.clone(), 500, Clock::Receipts);

    for i in 0..150_i64 {
        let issued = 3*i;
        let stamp = Stamp {
            series: 1, issued, valid: issued+24,
            received: issued-1, clock: Clock::Receipts,
        };
        let contrast = (i%7) as f64/3.0 - 1.0;
        let x = [1.0, contrast];
        let pilot = Pilot::new(18.0, 1.2)?;
        let sample = Input::new(&schema, stamp, pilot, &x)?;
        let truth = Outcome {
            series: 1, valid: stamp.valid, received: stamp.valid+1,
            value: 18.0 + 0.5*contrast + (i as f64).sin(),
        };
        training.observe(sample, truth, 1.0)?;
    }

    // Use training.fit() for just the weights and report.
    let fit = training.fit_with_stability()?;
    let model = fit.model();
    let report = fit.report();
    let portable = model.to_bytes();
    let restored = Model::from_bytes(&portable)?;
    let stamp = Stamp {
        series: 1, issued: 501, valid: 525,
        received: 500, clock: Clock::Receipts,
    };
    let pilot = Pilot::new(20.0, 1.1)?;
    let next = Input::new(&schema, stamp, pilot, &[1., -0.5])?;
    let forecast = restored.forecast(next)?;
    // Margin due to optimizer stopping, with inputs fixed.
    let band = fit.band(next)?;
    let [lo, hi] = band.quantile(0.5)?;
    assert!(lo <= forecast.median() && forecast.median() <= hi);
    let [small, big] = band.cdf(19.)?;
    assert!(small <= forecast.cdf(19.)? && forecast.cdf(19.)? <= big);

    let p = forecast.probability(19.,21.)?;
    assert!((0.0..=1.0).contains(&p));
    assert!(forecast.quantile(0.1)? < forecast.median());
    assert!(forecast.median() < forecast.quantile(0.9)?);
    assert!((forecast.median()-20.).abs() <= pilot.median_radius()+1e-10);
    assert!(report.final_crps <= report.initial_crps+1e-10);

    let diagnostics = forecast.sensitivity()?;
    assert!(diagnostics.energy() >= 0.0);
    assert_eq!(diagnostics.reflected_gain(0.25)?, 0.0);
    // Hypothetical second reading available at the same issue time.
    let revised = Input::new(&schema, stamp, Pilot::new(20.1, 0.95)?, &[1., -0.2])?;
    let region = restored.region(next, revised)?;
    let limits = region.quantile(0.5)?;
    assert!(limits.low.value <= forecast.median()+1e-10);
    assert!(limits.high.value >= forecast.median()-1e-10);
    let stress = region.cdf(19.)?;
    let worst = &stress.high;
    let check = Input::new(&schema, region.stamp(), worst.pilot, &worst.features)?;
    assert_eq!(restored.forecast(check)?.cdf(19.)?, worst.value);

    // Only after receiving the observation.
    let observed = 20.3;
    let score = forecast.crps(observed)?;
    let floor = pilot.minimum_absolute_error(observed)?;
    let range = forecast.gain_range(20.25, 20.35)?;
    let gain = pilot.baseline().crps(observed)? - score;
    assert!(range.lower-1e-12 <= gain && gain <= range.upper+1e-12);
    println!("median {:.3}, CRPS {:.3}, error floor {:.3}",
             forecast.median(), score, floor);
    Ok(())
}
```

## Command-line example

The package includes 80 synthetic training examples and three forecast requests. Run the following commands in the library directory. Output file names must be available. Choose different names if the files already exist. The first build requires Rust and Cargo 1.88 or later. The executable uses only the standard library.

```bash
cargo run --offline --release --bin probability-flux -- fit 500 examples/train.tsv example.flux
cargo run --offline --release --bin probability-flux -- inspect example.flux
cargo run --offline --release --bin probability-flux -- predict example.flux examples/input.tsv output.tsv
cargo run --offline --release --bin probability-flux -- explain example.flux examples/input.tsv 0.5 parts.tsv
cargo run --offline --release --bin probability-flux -- events example.flux examples/input.tsv 16 24 0.025 events.tsv
cargo run --offline --release --bin probability-flux -- bounds example.flux examples/input.tsv examples/revised.tsv quantile 0.5 medians.tsv
cargo run --offline --release --bin probability-flux -- bounds example.flux examples/input.tsv examples/revised.tsv cdf 19.5 cold.tsv
cat output.tsv medians.tsv cold.tsv
```

The compressed archive includes the executable's source code. The example files never feed into a weather forecast.

### File contract

Use UTF-8 TSV with the exact header, decimal points, and a maximum of 64 KiB per line. Omit empty fields, comments, and quotation marks. Use one time unit and one target unit throughout each file. Sort rows by series, valid time, and increasing lead time. Each key must be unique.

| Columns in order | Contents |
|---|---|
| `series issued valid received` | Nonnegative integer series identifier, issue time, future valid time, and latest arrival time of any input data. Use integer timestamps. |
| `center sd` | Center and positive standard deviation of the initial forecast. For training, use out-of-sample forecasts based on the data available at each issue time. |
| `observed observed_received weight` | Training only. Verified value, observation arrival time, and positive weight. The observation must arrive before the exclusive fitting cutoff. |
| `x.const x.sign …` | From 1 to 128 columns with the prefix `x.` and values between −1 and 1. For an intercept, include a constant column equal to 1. Names and order must match between fitting and forecasting. |

The `fit` diagnostics report training CRPS, the budget used, and the numerical optimization bound. The `inspect` command lists the schema, clock, cutoff, and row count. The `predict` command rejects issue times before the cutoff, extra label columns, and duplicates. Output preserves the keys, initial center, and standard deviation, followed by the forecast mean, the 2.5%, 10%, 50%, 90%, and 97.5% quantiles, energy, and gain bounds. The output file takes its final name only after reading and writing finish. The file system must support hard links.

The caller declares receipt times. The program checks their order but cannot infer provenance or reconstruct what a feature contained in the past. Store receipts, column definitions, units, and transformations outside the model. Only describe timestamps in a historical file as actual receipt times if the provider recorded them. The command-line interface excludes nominal research mode.

## Training inputs

- Use out-of-sample initial forecasts. Build each input from data available by the issue time. Record the latest required arrival in `received`, including the initial forecast and any previous calibration.
- Sort strictly by series, valid time, and lead time. For a given series and valid time, every lead time must share the same observation and receipt time. Fitting rejects duplicate rows and labels that change across horizons.
- Supply an exclusive cutoff. Observations must have arrived before that time. New forecasts can be issued only at or after it. In a real application, allow additional time to prepare, train, and distribute the model before issuance.
- Input names, order, and transformations are part of the model version. Include a constant column for an intercept. The interface accepts 1 to 128 columns. It checks finiteness, the range from −1 to 1, unique names, and order. The caller is responsible for each column's meaning and units.
- Weights must be positive and finite. To give each station equal weight, use the reciprocal of its eligible observation count. Record the eligible population before comparing models.
- The default build accepts `Clock::Receipts`. The `research` feature also enables `Clock::Nominal` for simulations. A default build refuses to load artifacts marked as nominal.

## Mathematical rule and caveats

For initial center `m` and standard deviation `s`, the logistic scale is `a = s √3/π`. The initial rank of a temperature is `u = logistic((y−m)/a)`. In each of the 20 equal-probability bins, the ratio of forecast density to initial density is given by the following equation.

```text
d[j] = 1 + Σ_k x[k] A[k,j]
```

Each row of the coefficient matrix sums to zero. The sum of the largest absolute coefficients in each row is bounded by 0.9. For any admissible input, the slope in probability space lies between 0.1 and 1.9 in real arithmetic. The piecewise linear integral preserves mass and prevents quantile crossing. The model may still be poorly calibrated on new data.

| Diagnostic | Interpretation |
|---|---|
| `median_radius()` | The center can move at most `a ln(2.8)` from the initial mean, about 0.568 standard deviations. A larger location error calls for a different initial forecast. |
| `minimum_absolute_error(y)` | Once the observation is known, the unavoidable error in this family is at least `max(0, \|y−m\|−a ln(2.8))`. Using this value as an input would leak information. |
| `report.gap` | Numerical bound on the remaining possible decrease in the penalized training objective, subject to floating-point error. It provides no measure of future error. |
| `report.budget` | Sum of the largest absolute values by row. A value near 0.9 leaves little room for additional profiles. |
| `fit_with_gradient()` | Also returns the final penalized gradient for comparison with an independent implementation. |

Training accumulates first and second moments in one pass. The optimizer uses these moments in up to 512 Frank–Wolfe steps with a quadratic line search. The objective is the weighted mean CRPS plus `0.001/20` times the sum of squared coefficients. The penalty uses the target's units. Converting degrees Celsius to another scale changes the balance and requires an explicit protocol. With K variables and J bins, the fitting state uses O(K² + KJ) memory, excluding external input preparation.

## What can we learn before verification?

Consider the CRPS gain of the fitted forecast over the initial logistic distribution. A positive value favors the fit. The function `forecast.sensitivity()?` uses only the two distributions.

| Method | Interpretation |
|---|---|
| `energy()` | Integral of the squared difference between the two cumulative distribution functions, in target units. It measures the size of the change. |
| `max_cdf_change()` | Largest probability change across all thresholds. |
| `possible_gain()` | Lower and upper bounds on the gain for one verification, including tail limits. |
| `gain_lipschitz()` | How much the gain can vary per unit shift in the observation. |
| `reflected_gain(p)` | Synthetic scenario in which the true distribution mixes the forecast with its reflection about the initial distribution. For energy E, the expected gain is (1−4p)E. |
| `local_lower_bound(r)` | If the L² distance from the true distribution to the fitted forecast is at most r, the expected gain is at least E−2√E r. The unit of r is the square root of the target unit. The choice of r requires external justification. |
| `forecast.gain_range(l, h)?` | Gain extrema when the true reading lies in the finite closed interval [l,h]. The check searches for interior crossings as well as endpoints and knots. |

These calculations do not estimate p, r, or the chance of winning. They use `f64`. Differences near machine precision require a tolerance. The [FluxShift](../../formal/Formal/FluxShift.lean) module formalizes the sensitivity relationships in real arithmetic. The response to distribution shifts depends on the stated assumptions.

The example `cargo run --release --offline --example known_law` writes a deterministic experiment in CSV format. Append `-- --stress` to check the bounds. Under the synthetic distribution with a known signal, excess error is measured relative to the simulation's own optimum. Reversing the signal preserves **exactly the same forecasts** and changes the distribution generating the observation. This control distinguishes stability of the representation from predictive skill after a change in mechanism.

## How much can a revision change the forecast?

Version 0.2 provides `Model::region` and the `bounds` command. Supply two scenarios available at issuance for the same key. Both files use the `predict` input format. The program rejects mismatched, reordered, or duplicate keys and incomplete tables. Use `quantile 0.5` for the median or `cdf 19.5` for the probability of a target value at or below 19.5. The output gives two rows per key, `low` and `high`, with the extreme value and the hypothetical combination of inputs that produces it. The `received` column gives the later of the two scenario receipt times.

Each feature can vary independently between the two readings, as can the initial model's center and standard deviation. At a fixed rank, the cumulative distribution function is affine in the features. The sign of each coefficient determines which endpoint to choose. To find the minimum quantile, we invert the largest cumulative distribution function. We do the reverse for the maximum. We locate the rank's cell, then the interior points where a coefficient changes sign. The original model evaluates the chosen vertex. The cost of locating these vertices scales with the feature count and the cost of sorting the switch points. There is no need to enumerate all combinations.

One test uses two features with opposite effects. Both (−1,−1) and (1,1) yield a 50% probability for an event. If the features can vary independently, (−1,1) and (1,−1) yield 20% and 80%. Such combinations are overly pessimistic when the features are physically inseparable. Interpret the result as sensitivity to the set of changes **the user allows**. The same interpretation applies to weather data delay scenarios.

The proof in [FluxEnvelope](../../formal/Formal/FluxEnvelope.lean) uses real numbers. Values computed in `f64` are approximations without directed interval rounding. The region depends on external assumptions about the inputs. It excludes model error and changes in atmospheric mechanisms. Different questions may reach their extremes at different inputs. Subtracting two extreme probabilities need not give an attainable extreme for an event between two thresholds.

## What would change if the optimizer converged exactly?

The optional `fit_with_stability()` method uses the same weights, steps, and report as `fit()`. It retains information about the fit's curvature in memory to answer a specific question. With the training examples, penalty, initial model, and inputs held fixed, how much could the forecast still change because of the iteration limit?

- `fit.band(entry)?.quantile(0.5)?` bounds the median at the exact optimum. If the entire band lies above 20 °C, finishing the same optimization cannot bring the median below 20 °C under the mathematical assumptions. A band containing 20 °C is inconclusive.
- `fit.band(entry)?.cdf(19.)?` bounds the probability assigned to temperatures at or below 19 °C. The `radii()` method returns the 19 raw probability radii before slope constraints. The band can be uninformative, especially for input combinations poorly determined by the fit.
- The compact file produced by `model.to_bytes()` preserves the forecast. Curvature information belongs to training and stays outside the file. To reconstruct it, repeat the fit with the same inputs in the same order and verify the weights.

The derivation in [FluxFit](../../formal/Formal/FluxFit.lean) starts from the constrained optimum of a quadratic. The first-order condition bounds the quadratic cost of moving the current weights to the optimum by half the final gap. In cumulative mass coordinates, the matrix acting between neighboring boundaries is tridiagonal. The algorithm transforms the features to make their Gram matrix approximately diagonal, accounts for the off-diagonal terms conservatively, and eliminates neighbors from both sides. Unreliable pivots stop the diagnostic. The basis and additional computation use space of order K² + KJ for K features and J cells.

These are conditional mathematical bounds evaluated in floating-point arithmetic. The endpoints can be conservative, and the operations use no directed rounding. A decision very close to a boundary requires a margin for arithmetic error. This band excludes measurement error, data revisions, model family limitations, statistical estimation uncertainty, and climate shifts. The central 80% weather interval still comes from the 0.1 and 0.9 forecast quantiles.

## How much did each input contribute?

For `explain`, choose a probability strictly between zero and one. The command takes the forecast table without observations. For each row, it returns the four input time and series keys, the requested probability, the initial and corrected quantiles, the rounding residual, and one `part.name` column per feature. Contributions have the same units as the target. If a forecast moves from 20 °C to 20.3 °C, the contributions sum to approximately +0.3 °C. The program reports the residual separately without allocating it to features.

In the Rust API, `model.quantile_parts(input, 0.5)?` describes the median before the reading arrives. The separate call `model.crps_parts(input, reading, cutoff)?` uses an observation received by the cutoff for the same series and valid time. A positive contribution then means more error. Both calculations return `Breakdown` and retain the schema's feature order.

The quantile depends on probability masses below and above the corrected point. Version 0.6 separates the two effects on the log-odds scale and converts them to the original unit. CRPS loss is quadratic in knot displacements. To divide it among features, each feature receives its linear effect, its own quadratic term, and half of each interaction. With fixed weights, this equals the average of entering first and entering last. The median calculation follows a different rule.

Two similar inputs can exchange contributions without changing the forecast. A derived feature such as disagreement multiplied by radiation has its own contribution. These calculations describe the adjustment to the pilot forecast. They cannot disentangle physical processes in the atmosphere. [FluxParts](../../formal/Formal/FluxParts.lean) covers this identification limit.

## What if a provider corrects a training measurement?

Version 0.5 tracks sensitivity to label revisions without changing the fit or weight file. Specify the maximum number of readings and a bound on the change in target units. The routine also calculates the effect of allowing arbitrary values for those readings.

```rust
use probability_flux::{Clock, Input, LabelChange, LabelTrainer, Outcome, Pilot, Schema, Stamp};
fn main() -> Result<(), probability_flux::Error> {
    let s = Schema::new(&["intercept"])?;
    let mut t = LabelTrainer::new(s.clone(), 400, Clock::Receipts, 24, 0.5)?;
    let pilot = Pilot::new(22., 1.2)?;
    let stamp = |valid, lead| Stamp { series: 1, issued: valid - lead,
        valid, received: valid - lead, clock: Clock::Receipts };
    for h in 100..360 {
        let y = Outcome { series: 1, valid: h, received: h + 1, value: 22.4 };
        for lag in [24, 48, 72] {
            t.observe(Input::new(&s, stamp(h,lag), pilot, &[1.])?, y, 1.)?;
        }
    }
    let fit = t.fit()?;
    assert_eq!(fit.groups(), 260);
    let case = Input::new(&s, stamp(500,24), pilot, &[1.])?;
    let band = fit.band(case, 1, LabelChange::Limited, 0.)?;
    let [low, high] = band.quantile(0.5)?;
    println!("Initial median {}. After revision, from {} to {}",
        band.forecast().median(), low, high);
    Ok(())
}
```

The example uses synthetic data. A measurement shared by three lead times counts once. In this example, `Limited` permits up to 0.5 units of change per reading. The `Arbitrary` mode allows any finite replacement. Both scenarios preserve rows, timestamps, weights, initial forecasts, and features. Additional memory use grows with the maximum number of readings that may be corrected. Only the largest costs are stored.

The last argument to `band` is the optimization gap allowed for **the second fit**. Zero compares the current result with an exact minimizer after revision. To compare against a second fit that stopped early, include its gap, such as `report.gap`. The return value of `impact` exposes both bounds and the energy used in propagation. They are computed in floating-point arithmetic. The derivation in [FluxLabels](../../formal/Formal/FluxLabels.lean) starts from quadratic loss and monotone integrals with fixed training inputs.

This band measures uncertainty about the fit. The direction of the correction can hold even when the forecast is wrong. If the thermometer reading also enters a feature or changes pilot training, the application must examine those paths separately.

## Thresholds and rare events

Version 0.4 retains the weight format and adds direct distribution queries. For each forecast, the `events` command above calculates the probabilities of a value below 16, between 16 and 24, and above 24, plus the threshold with a 2.5% exceedance probability. The threshold uses the target's units. Probabilities range from zero to one. The distribution is continuous, so the interval endpoint has no probability mass.

| Question | Rust call |
|---|---|
| What is the probability of exceeding 24? | `f.survival(24.)?` |
| What is the probability of a value between 16 and 24? | `f.probability(16., 24.)?` |
| What value does the model predict will be exceeded in 2.5% of cases? | `f.inverse_survival(0.025)?` |

Subtracting two cumulative probabilities can erase all significant digits. For a logistic pilot with center zero and unit scale, both cumulative probabilities at 40 and 41 round to one. The interval still has a mass of approximately 2.69 × 10⁻¹⁸. The direct calculation preserves the difference on the logistic scale and accounts for the slope of each cell crossed. If the cutoff crosses a knot, the mass error depends on the jump in slope and the uncertainty in the cutoff location. A probability too small to represent in a 64-bit number can still round to zero.

[FluxTail](../../formal/Formal/FluxTail.lean) gives a sufficient condition for anticipating cancellation. If the spacing immediately below one is g, a standardized logistic distance z satisfying exp(−z) < 5g/19 forces the ideal cumulative probability to round to one at the nearest machine value. For g = 2⁻⁵³, z > 38.072 suffices, about 21 pilot standard deviations. Relative precision starts to deteriorate earlier. Events this rare would need their own calibration evidence. Even an accurate calculation of the fitted distribution cannot establish its adequacy.

## Reproduction and inspection

From the repository root, run `cargo test --offline --locked -p probability-flux` followed by `cargo test --offline --locked -p probability-flux --features research`. The directory contains the code, examples, and tests for standalone use, with no dependency on other packages. The PRBFLX01 binary format stores the clock, ordered names, count, cutoff, and 64-bit floating-point profiles. Keep the provenance manifest, transformations, data, and checksum separate from the weights. The reader validates structure and constraints but cannot authenticate the source.

[H51](../../research/2026-12-29/flux.md) and [H51a](../../research/2026-12-29/flux-freeze.md) describe the weather study. The proofs are in [Flux](../../formal/Formal/Flux.lean), [FluxOracle](../../formal/Formal/FluxOracle.lean), [FluxRisk](../../formal/Formal/FluxRisk.lean), [FluxStability](../../formal/Formal/FluxStability.lean), and [FluxExact](../../formal/Formal/FluxExact.lean). The local library remains under evaluation. The proposed combination draws on previous work in [conditional recalibration](https://arxiv.org/abs/2205.14568) and [convex optimization](https://proceedings.mlr.press/v28/jaggi13.html). Scientific priority remains an open question.
