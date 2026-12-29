# How much is a forecast worth if it loses on its own?

**Recommendation for RustWeatherML as of December 29, 2026.** Investigate whether disagreement between H51 and H48 identifies overconfidence in H48. Keep H48's central temperature forecast unchanged in the first test. Change the uncertainty distribution only where the expected benefit of that specific intervention covers its cost. Improving the central temperature forecast would require a separate hypothesis.

We recommend starting with uncertainty because we can bound the damage to each forecast before observing the outcome. We remain skeptical because the relationship between the signals and the error changed from one period to the next. We have no demonstration that the warning will work in weather forecasting.

## 1. How the idea applies to forecasting

Information too weak to support a decision on its own can still improve a decision already made. The material we received drew on the [Concretum presentation](https://concretumgroup.com/quantip-improving-performance-with-fast-alphas-a-tactical-overlay-for-intraday-trend-trading/). Forecasting already distinguishes forecast quality from value for a particular decision, as [Richardson](https://www.ecmwf.int/sites/default/files/elibrary/2003/11922-predictability-and-economic-value.pdf) discusses. The [focused review](LITERATURA.md#16-pode-haver-valor-sem-precisão-própria-da-temperatura) identifies prior work and the limits of the analogy.

| Role in the source material | Weather forecasting equivalent | Test to isolate the contribution |
|---|---|---|
| Primary decision | Issue a distribution for every station, hour, and lead time | The benchmark must withstand delayed bulletins and missing models |
| Information for intervention | Predict the benefit or risk of changing the forecast that would otherwise go out | Compare with an intervention of the same fixed size and a random one at the same frequency |
| Protection | Block widening or median shifts beyond the registered budget | Check the bound before seeing the reading. Keep the original forecast if the input is in doubt |
| Combination | Vary relative confidence in forecasts with different errors | Compare with a strong constant mixture, a control using the benchmark's own features, and a model without the new information |
| Concentrated losses | Hours when several models fail together, runs of failures, and tail costs | Use the same days and lead times. Recompute runs in contiguous blocks, preserve boundary hours, and report uncertainty |

The temperature forecast must still go out at the promised time. Allowing one model to wait for a bulletin without accounting for lost lead time would create a false advantage. A forecast that works well for a heat warning may worsen the average across all hours. Specify the warning rule before evaluating its costs.

## 2. What we already know about H51

The direct benchmark for H51 is the version of H48 with a nominal delay of one hour for METAR and 24 hours for the slowest source. We had 124,971 forecast–observation pairs across 14 cities, three lead times, and 18 weeks. We have already explored the sample. We registered the [40 criteria](flux.md) before evaluation.

- MAE rose from 0.85258 to 0.85557 °C. CRPS, which scores the entire distribution, rose from 0.60867 to 0.61043 °C. Mean relative gains across cities were −0.359% and −0.314%. H51 met 8 of 40 criteria. Under the stated mathematical assumptions, the [51x stopping bound](stop-impact.md) rules out closing the CRPS gap by completing the minimization of the same training loss.
- The central 95% interval improved in coverage and score. It also widened. The 80% interval achieved 80.14% coverage but scored worse. Retain the native calibrated 80% interval as a benchmark as well. Capturing more observations simply by widening an interval cannot establish superiority.
- In the [post hoc 51y analysis](transfer-cost.md), the favorable contribution of the intervention relative to the logistic baseline fell from 0.007275 to 0.001686 °C. The quadratic cost held near 0.003 °C. When AIFS was available, the correlation between the AIFS contrast and the baseline error fell from 0.0882 to 0.0126. This association is fragile. Each individual contribution depends on the other correlated inputs.
- **How much of the cost did the signal cover?** Against the logistic pilot, dividing the magnitude of the favorable linear term by the quadratic cost gives **2.32 during fitting and 0.55 in the next period**. With the profiles held fixed, the ratio would have to exceed 1 to lower CRPS relative to the pilot. The favorable contribution retained 23.2% of its value and the cost retained 97.2%. These figures account for the loss from a correction we already evaluated. They provide no probabilities, significance levels, or estimates of what a new rule might gain. This calculation separates a favorable direction from a net benefit in the data themselves.
- Uniformly shrinking H51's adjustments relative to its own logistic baseline yields a gain of at most −0.0351% against H48. Hourly selection would have to add **at least 0.0351 percentage points** over the constant control to break even and **0.5351 percentage points** to reach +0.50%. These are rounded figures and necessary conditions. The bound does not cover mixing the H48 and H51 distributions directly or simply changing H48's scale.
- A second warning comes from the project itself. The first six hours of updates in H41 produced a local MAE gain. Applying the method to other stations in H43 failed to reproduce the required gain. A useful signal in one population carries no guarantee of transfer.

**Decision unchanged.** H48 and J1 remain in place, the reserve stays closed, and we make no new selections on previously examined hours. The three notes below came after the decision. The synthetic numbers cannot be added to weather forecasting gains.

## 3. Separating information from intervention size mathematically

Let F and G be the two cumulative distribution functions available at issuance and let w be a weight from 0 to 1. The intervention selects (1 − w) F + w G. Let I be the step function at the observed reading. Expanding the square in CRPS gives the following identity for each case.

    loss(new) − loss(F) = w L + w² Q
    L = 2 ∫ (F − I) (G − F) dx
    Q = ∫ (G − F)² dx.

We know the magnitude of disagreement Q at issuance. We learn L only at verification. The coefficients can incorporate fixed evaluation weights. Each city counts equally in the scientific reconstruction. Normalization by the benchmark's future error is useful only for retrospective accounting.

When the sum of Q is positive, set c = Σ(Qw) / ΣQ. The gain from selective use relative to the constant weight c is exactly

    Σ [−L (w − c)] − Σ [Q (w − c)²].

The first sum measures the benefit of intervening at the right hours. The second measures the cost of varying the weights. The first must exceed the second. If L is always the same multiple of Q, the benefit vanishes and variation only adds cost. If both forecasts are identical, the weight has no effect. This comparison avoids division by the disagreement at any one hour. The control c is descriptive and can depend on the entire schedule. For operational use, also include a constant rule set exclusively during development.

See [SignalValue.lean](../../formal/Formal/SignalValue.lean) and the distinction between mixing and calibration in [Gneiting and Ranjan](https://arxiv.org/abs/1106.1638). If the benchmark distribution is already correct conditional on all information available to the forecasters, the intervention has no expected CRPS gain. Matching average frequencies within a few benchmark groups is a weaker property.

## 4. Two demonstrations to challenge

In the [local simulator](../../docs/estudos/2026-12-29/Sinais.html), select **Reversed relationship** and watch what happens when the number of interventions stays the same but the benefit switches sides.

| Synthetic example | Baseline | Uniform use at the same mean weight | Same number at random | Selected by warning |
|---|---|---|---|---|
| I, MAE in °C | 0.9400 | 0.9400 | 0.99964 | 0.9000 |
| I, CRPS in °C | 0.49820 | 0.49899 | 0.49979 | 0.49580 |
| II, MAE in °C | 0.6000 | 0.6000 | 0.6000 | 0.6000 |
| II, CRPS in °C | 0.42000 | 0.42125 | 0.42250 | 0.41750 |

**[Note I](informacao.md).** We set the possible temperatures to 20 and 22 °C and the initial probability of the warmer outcome to 47%. A forecaster that always predicts 87% loses on its own. Giving it a 10% weight during the 994 hours flagged by a signal with 55% accuracy raises the probability to 51% in those hours. The median jumps two degrees. This corrects 517 cases and spoils 477. MAE improves by 4.255% and CRPS by 0.481%. The worst error stays the same. The indicator alone with a fixed shift of four probability points would produce exactly the same effect. This example establishes no marginal value for the second forecaster.

**[Note II](confianca.md).** The probability of the warmer outcome is 50% with or without a warning. The baseline reports 70% confidence in its chosen outcome. It is right exactly 70% of the time in each direction. Within each direction, it is right 65% of the time with a warning and 75% without one. Reducing confidence to 65% only when a warning appears improves CRPS by 0.595% while preserving every median. The warning by itself contains no information about warmth or cold. It contains information **about the accuracy of the baseline**. The opposite action increases CRPS to 0.42750 °C.

If d measures overconfidence in flagged hours and t is the reduction, both in probability units, the mean absolute gain in this construction is t(2d − t) °C. For a five-point reduction, the information must indicate overconfidence above 2.5 points. Try +2 and +5 in the simulator. This threshold depends on this specific population. See the [proof](../../formal/Formal/SignalRisk.lean).

We checked all 941 tables with fixed margins in the first construction and 61 intervention sizes across seven policies in the second. [Rust I](signal_value.rs) and [Rust II](confidence_value.rs) use integer counts and quadratic scores. [Python I](audit_signal.py) and [Python II](audit_confidence.py) use fractions and expected distances. Agreement on the arithmetic cannot establish that the mechanism exists in real data.

## 5. An error rule for this project

**[Note III](aviso-escala.md).** For the benchmark's working Gaussian distribution, hold the median m fixed and increase the standard deviation from s to t ≥ s. We know s and t at issuance. Once the reading y arrives, record the bounded label

    U(e,s) = 1/√π − 2 φ(e/s),     e = y − m,

where φ is the standard normal density. The two supporting planes bound the CRPS gain as follows.

    (t − s) U(e,t) ≤ gain ≤ (t − s) U(e,s).

The sign of U(e,s) changes at |e| = √(ln 2) s, approximately 0.83255 s. A positive indication at the initial scale may be insufficient for a large expansion. With s of 1 °C, an error of 0.85 °C, and t of 1.25 °C, the initial signal was positive but the actual gain was **−0.00846 °C**.

The worst possible cost is (√2 − 1)(t − s)/√π. It occurs when the central forecast is exactly right. A 0.10 °C expansion can increase CRPS by up to 0.02337 °C per forecast. The research code blocks the operation when the conservative bound 0.234(t − s) exceeds the budget, without needing the reading. To measure potential benefit, the label can enter training **only after the reading arrives**.

The [Lean proof](../../formal/Formal/ScaleWarning.lean) reuses [NormalRisk](../../formal/Formal/NormalRisk.lean). The [Rust example](scale_warning.rs) and [numerical audit](audit_scale.py) agreed on 1,050 synthetic conditions. The largest difference across 210 direct integrations was 2.27 × 10⁻¹¹ °C. There is no general guarantee for rounding in the implementation or for the weather distribution. The calculation concerns the Gaussian form being scored, even when the underlying process is non-Gaussian. For the native calibrated interval, compare interval scores directly.

<a id="6-um-único-próximo-teste-proposto-sem-execução"></a>

## 6. One proposed next test, still unrun

**Question.** Does the absolute difference between the H48 and H51 medians, normalized by the benchmark scale, predict a CRPS gain from lowering H48's confidence during flagged hours? This remains a working hypothesis. We have used no test observations to choose a threshold, intervention size, window, estimator, or future criterion.

1. Before each issuance, preserve model versions, first receipts, every input, and both forecasts. An indicator may use only those records. Create intervention labels once the temperature reading arrives. Never recreate an earlier forecast with a model trained on later dates. Account for the longest delay and the shared reading across all three lead times.
2. On separate future development data, define a single scale intervention with a cost cap. Compute labels on forecasts generated outside the baseline fit. The question concerns the value of the full action. Training only to detect large errors can confuse a difficult hour with an hour when widening the interval helps.
3. Compare with the same H48, the best constant calibration fixed before evaluation, a rule using only H48's own information, a random intervention of comparable size, and a signal permuted in blocks. Include the disagreement already visible among global models as a control. If the same gain is possible without additional information from H51, the claim about H51's value fails.
4. Reject gains that rely on longer waits, fewer cities, intervals with no width penalty, or omitted issuances. Require unchanged MAE and assess CRPS, interval coverage and scores, worst weeks, and simultaneous losses. A better score at an identical central temperature is a probabilistic improvement. H51 still fails its original rule.
5. Register the criteria, comparators, family of tests, sample size, and uncertainty procedure in advance, using date blocks that keep cities and lead times together. Measure transfer as versions and availability change. Preserve contrary findings. Only then decide whether an independent comparison merits using reserved data.

These notes involve no automated campaign, new training on real data, or publication. See the [reproduction commands](REPRODUCAO.md) and [analysis of the observed results](RESULTADOS.md).
