# forecast-audit

Compare two sets of forecasts with five quantiles each. This Rust library uses only the standard library. It works independently of the code, training data, and parameters used to generate the forecasts. You can compare `probability-flux` against an independent baseline or evaluate any two models that follow the same contract.

**Would the challenger still beat the baseline at every temperature consistent with the sensor reading?** The sensitivity analysis answers this question. When several lead times target the same hour at the same station, they must all share one temperature, even in the worst case.

## First run with synthetic data

Run these commands from the package directory. The demonstration checks the program itself. It provides no evidence about weather forecast quality.

```bash
rtk cargo test --release --locked --offline
rtk cargo run --release --locked --offline -- 528 0.5 1 \
    examples/plan.tsv examples/reference.tsv examples/challenger.tsv examples/readings.tsv
```

Choose the verification cutoff (528), reading uncertainty radius (0.5), and hit tolerance (1) in advance. Use the same units as the files. A sensor resolution of 0.1 does not imply a radius of 0.5. If the sensor rounds to the nearest tick and we ignore other errors, half the resolution would be a plausible radius.

To test the output of `probability-flux predict`, supply its TSV as the third file. That package's example input uses the same three keys. The person conducting the test should select the baseline table, which can use either forecast format.

## Evaluation contract

Supply four UTF-8 TSV files with the required headers, no extra columns, and no blank lines. All times must be integers on a common scale, such as UTC hours since the Unix epoch. The series identifier is an unsigned 32-bit integer. The library function `verify` takes four `BufRead` readers and a measurement policy.

| File | Columns in input order | Requirements |
|---|---|---|
| Schedule | `series issued valid` | Sort triples in ascending numeric order. Include one row per required forecast with no duplicates. Issue time < valid time ≤ cutoff. |
| Baseline and challenger | `series issued valid received q025 q10 median q90 q975` | Match the schedule keys exactly and in the same order. The most recent input must arrive at or before issuance. The 2.5%, 10%, 50%, 90%, and 97.5% quantiles must be in nondecreasing order. |
| Extended forecast format | `series issued valid received center sd mean q025 q10 median q90 q975 energy min_gain max_gain` | Apply the same key requirements. Metadata must be finite, standard deviation positive, energy nonnegative, and bounds correctly ordered. Only the five quantiles determine the forecast scores. |
| Readings | `series valid observed observed_received` | Include one row per distinct pair in the schedule, sorted in ascending numeric order by pair. Valid time ≤ receipt time ≤ cutoff. For an unavailable reading, enter `NA` in both final fields. |

A missing forecast invalidates the evaluation even when the observation is missing. Keep an unavailable reading in its place in the list. All corresponding forecasts count toward the schedule but drop out of the loss denominators. The program fails if no readings remain. A contract violation prevents even a partial ranking.

Define the schedule **independently of the models**, before outcomes are known. Keep versioned copies of the schedule, criteria, and every issued file. These checks cannot authenticate timestamps, establish that training excluded the evaluated outcomes, or detect a station omitted entirely from the schedule. Fitting the baseline after inspecting the test set still contaminates the comparison.

## Reading the output

- The first line records the policy and counts by **reading**. The `readings` field counts expected readings, including missing ones.
- The first TSV block contains `score` rows for each system, with overall totals followed by series and lead time breakdowns. The `scheduled` and `observed` fields count **forecasts**, each with unit weight. A series with more available rows carries more weight in the overall mean. Strata with no observations show `NA`.
- `mae` measures the mean absolute error of the median. The `bias` field averages the predicted median minus the observation. The `hit` field gives the fraction of absolute errors at or below the tolerance. The `coverage80` and `coverage95` fields give the proportions of observations inside the closed central intervals. Compare their mean widths in `width80` and `width95` as well. Excessively wide intervals can improve coverage.
- `wis` is the weighted interval score. It penalizes both width and missed coverage. Lower is better. Because it uses only five quantiles, it misses some differences that the CRPS would detect.
- In the second block, `advantage` gives baseline loss minus challenger loss. A positive `min` means the challenger wins even in the worst case consistent with the specified radius. A negative `max` means the baseline always wins. If the interval contains zero, a strictly positive or negative sign is no longer guaranteed. The three numerator columns and common denominator let you reproduce the exact ratios. To avoid display rounding, compare the numerator with zero to determine the sign.
- MAE and WIS may reach their extremes under different perturbations. The bounds are deterministic for the specified set of perturbations. They provide no confidence intervals and leave sampling uncertainty, model selection, and temporal drift unresolved.

## Calculation and precision

For k in {1, 4, 20, 36, 39}, quantile q has probability k/40. Its contribution is k(y−q) when y ≥ q and (40−k)(q−y) otherwise. Dividing the sum of the five contributions by 100 gives the mean of the five doubled quantile losses. For ordered quantiles, this equals the WIS with the median and the central 80% and 95% intervals. See [Bracher et al.](https://doi.org/10.1371/journal.pcbi.1008618) and the [figure correction](https://doi.org/10.1371/journal.pcbi.1010592).

The loss difference between systems has zero slope before the first quantile. Crossing a baseline quantile changes the slope of the sum by +40 and crossing a challenger quantile changes it by −40. For MAE, the changes are +2 and −2 at the medians only. We group all lead times for a single reading and scan the slope changes in order. The advantage is affine on each segment. The extrema occur at the endpoints of the uncertainty interval or at an interior quantile. Only after this scan do we sum the extrema across groups. Allowing independent choices across groups is conservative when one instrument bias affects several hours.

The test in `tests/independent.rs` uses a separate formula that sums widths and penalties for observations outside the intervals. It enumerates every breakpoint. The test in `tests/contract.rs` includes three forecasts with a total advantage of 0.1 for a single reading. Allowing a different reading at each lead time could manufacture a total disadvantage of 1.9.

Write quantiles, readings, and distances in plain decimal notation with a decimal point, no exponent, and absolute values up to 1,000,000. The program checks ordering directly from the decimal strings before rounding. Readings, radius, and tolerance allow up to six digits after the decimal point, ignoring trailing zeros. Quantiles round to the nearest millionth, with ties away from zero. Sums and the scan use 128-bit integers. The grid applies to inputs. The thermometer can take **any real value** in the interval.

Per forecast, quantization changes absolute loss by at most half a millionth. Since the maximum slope of a doubled quantile loss is 1.95, the effect on WIS is at most 0.975 millionths. The bounds double for the difference between two models, including at the extrema. A hit or coverage indicator can flip at a boundary. Input limits are 64 KiB per line, 65,536 lead times per reading, 1,048,576 pending forecasts, and 1,048,576 strata. The program explicitly rejects inputs above these limits. Memory use scales with pending forecasts and the number of strata. For m lead times per reading, the scan costs O(m log m).

## Monitoring two models without cherry-picking the end date

Version 0.2 adds `sequential` mode for a question separate from descriptive quantile evaluation. It tracks two point forecasts specified before monitoring starts. It gives a lower bound on **the sum of expected robust daily gains**, each conditional on the information available at the first issuance for that day. Under the proof's assumptions, you can inspect this sequence at every close while retaining the error control specified in the plan. The sequence cannot establish future gains, gains in every city, improved intervals, or lower raw error.

```bash
rtk cargo run --offline --locked --release -- sequential 1036800 \
    examples/sequential/campaign.tsv examples/sequential/reference.tsv \
    examples/sequential/challenger.tsv examples/sequential/readings.tsv
```

The synthetic example shows the first day of a 180-day plan. Each system issues 72 forecasts. There are 23 hours with readings and one without. The raw advantage on observed cases is (92−89.7)/69 ≈ 0.0333 temperature units per forecast. Requiring the worst admissible value shared by all three lead times gives a total gain of 2.2 across 72 forecasts. Dividing by the total disagreement of 98.4 gives a normalized daily score of 0.02236. The cumulative lower bound on the first day is −46.0378353727. It is too early to draw a conclusion. See [result.tsv](examples/sequential/result.tsv) for the expected output.

### Preparing the monitoring tables

The argument after `sequential` is the closing time in **UTC seconds since the Unix epoch**. The evaluator enumerates every hour of each complete valid day for which the following UTC day has also ended. The schedule is fixed. For a Wednesday valid time, the earliest forecast is due at the same hour on Sunday and the last reading may arrive at the same hour on Thursday. The day first counts at 00:00 UTC on Friday. The closing day index is four days ahead of the first issuance day. The adjustment for delayed observations covers five groups, even when you check the results daily.

| File | Fields and requirements |
|---|---|
| [campaign.tsv](examples/sequential/campaign.tsv) | Include one header row and one policy row. The fields `plan`, `reference`, and `challenger` identify the plan and both systems. The `registered` timestamp must precede the first issuance. Set `first_valid` to midnight on the first valid day. The `days` field ranges from 1 to 65,535. The `radius` must be nonnegative, `floor` strictly positive, and `k` an integer from 0 to 32. The `series` field lists comma-separated numeric identifiers in strictly increasing order. |
| [reference.tsv](examples/sequential/reference.tsv) and [challenger.tsv](examples/sequential/challenger.tsv) | Repeat the full policy row before each file's own header. Sort by valid time, series, then lead time of 24, 48, and 72 hours, in that order. Use the fields `model`, `series`, `issued` (delivery deadline), `valid`, `received` (latest input receipt), `sealed` (forecast deposit), and `median`. Require received ≤ sealed < issued and registered ≤ sealed. |
| [readings.tsv](examples/sequential/readings.tsv) | Repeat the same policy before the header. Include one row per valid time and series, sorted in that order. Use the fields `series`, `valid`, `observed`, and `observed_received`. A reading must arrive between its valid time and 24 hours later, inclusive. If it fails to arrive, enter `NA` in the last two columns and preserve that absence. |

Plan and model identifiers may contain up to 128 ASCII letters, digits, periods, hyphens, or underscores. The series identifier is an unsigned 32-bit integer. In this mode, forecasts must also lie explicitly on the millionth grid. Timestamps are signed 64-bit integers. Set the shared issuance deadline far enough in advance for all systems to receive inputs and store their forecasts. Reconstructing submissions after the fact violates the contract.

At each close, use the exact prefix from the registered start, including missing readings and excluding future rows. Omitting a forecast or a day invalidates the run. Keep the plan, receipts, data versions, previous results, and integrity digests in independent storage. The program detects discrepancies across the four files within a run. It cannot authenticate those files or verify that the timestamps match real events. Statistical validity requires leaving earlier prefixes unchanged.

### What to measure and how to interpret it

For each hour in a series, minimize the sum of baseline absolute errors minus challenger absolute errors over all readings within `radius` of the known value. A missing hour admits any real temperature. Divide the daily result by D, the greater of the forecast count times `floor` and the sum of distances between the two forecasts. The ratio lies in [−1, 1]. All lead times for a given station and valid time share the same thermometer reading. Check these results against metrics in the original units. Changing disagreement changes the relative weights of days and can reverse the raw ranking. Do not train models on this ratio.

- `sum_absolute_reference` and `sum_absolute_challenger` sum absolute errors for available readings. For means, divide by 10⁶ and by `scheduled − 3 × absent_readings`. If the denominator is zero, observed MAE is undefined.
- `sum_disagreement`, `worst_gain`, and `denominator` are in millionths. The ratio of the last two gives the daily score. The `days_above` field counts days to date when disagreement exceeded the floor.
- `contribution` and `running_lower` use a scale of 10¹⁰ and have no physical units. The first gives the contribution after the daily penalty. The second includes a one-time initial penalty. A result ≤ 0 is inconclusive. The calculation uses integer arithmetic, including division of negative numbers. Relative to the formula with rational constants, rounding loss is less than 3 × 10⁻¹⁰ per day.
- `k` allocates α = 1/(20 × 2ᵏ) to this monitoring run. The sum of 2⁻ᵏ across all runs in the family, including restarts, must be at most one. For a single question, k=0 gives 5%. For four comparisons, whether independent or dependent, specifying k=2 for each in advance gives 1.25% per comparison. The bound cannot correct for choices made after seeing the results.
- With k=0 and the fixed rule, even the maximum possible gain every day requires 76 complete days. With k=2, it takes 98. These are mathematical best cases. Realistic gains may require much longer, and the bound may never become positive.

The derivation draws on RustWeatherML's proofs for delayed forecasts. [Choe and Ramdas](https://arxiv.org/abs/2110.00115) and [Henzi and Ziegel](https://arxiv.org/abs/2103.08402) discuss sequential forecast comparisons. The rule above controls error for one fixed question with a bet of 1/2 and a bounded paired gain. The full quantile report remains available separately.
