# RustWeatherML · What held up in the December 29, 2026 comparison

**Local decision.** Keep the benchmark and end the evaluation of H51 on this sample. The new model learned to redistribute probability mass during training. In evaluation, it met 8 of 40 requirements and increased both primary errors. The difference between the forecasters remains of interest as a possible warning of overconfidence. So far, we have studied that warning only mathematically and in synthetic examples.

[Open the local study](../../docs/estudos/2026-12-29/Inicio.html) · [PDF report](../../docs/estudos/2026-12-29/RustWeatherML.pdf) · [City and week comparisons](../../docs/estudos/2026-12-29/Comparacoes.html) · [Warning simulator](../../docs/estudos/2026-12-29/Sinais.html) · [Analysis of the proposed idea](VALOR_DO_SINAL.md)

## What we measured

The retrospective study ends on January 31, 2026, UTC. Within the open period, the common comparison spans September 28, 2025, through January 31, 2026, covering 126 days, 14 cities, 24 hours per day, and three nominal lead times. Forecasts exist for all 127,008 slots. We lack 679 station-hour readings, each shared across three lead times. That leaves 124,971 comparisons. An observation repeated across three lead times still counts as one reading. We resample the 18 weeks as whole blocks.

| Method and timing | Mean city MAE in °C | Interpretation |
|---|---:|---|
| Historical V3 | 0.88446 | Earlier benchmark |
| Historical J1 | 0.84874 | Demanding benchmark favored by previous choices on the same sample |
| H35, native replication | 0.84989 | Comparison using the earlier data preparation procedure |
| H48, separate preparation | 0.84939 | Gain of 3.949% over V3, with a weekly 95% CI of 3.083% to 4.815%. Gain in Brazil of 2.322% |
| H48, nominal delay | 0.85258 | Direct benchmark for H51. One hour for METAR and 24 hours for the Oslo source |
| H51, same delay | 0.85557 | Failed the joint adoption rule |

The gains above average the relative reductions for individual cities. Taking the ratio of two MAEs in the table gives a slightly different figure. Without the extra delay, H48 gained −0.091% over J1, with an interval of −0.354% to +0.171%, and +0.069% over H35, with an interval of −0.080% to +0.219%. There is insufficient evidence of an advantage over either benchmark. The gain over V3 alone does not justify deployment.

## Testing our distribution model

[H51](flux.md) learns to move mass across probability bands under constraints that keep the distribution valid. It uses a summary of training observations, 26 inputs, 20 bands, and an optimizer capped at 512 steps. We fit the model on 229,764 examples from 232 days, with a seven-day gap before evaluation. Mean training CRPS fell from 0.63199 to 0.62785 °C. The logistic pilot and the Gaussian H48 benchmark are distinct comparators.

| Evaluation across all hours with readings | H48 with delay | H51 | H51 gain and 95% CI by week |
|---|---:|---:|---|
| Mean absolute temperature error (MAE) | 0.85258 °C | 0.85557 °C | −0.359% [−0.702%, −0.015%] |
| Full-distribution error (CRPS) | 0.60867 °C | 0.61043 °C | −0.314% [−0.637%, +0.009%] |
| Within 1 °C of the observation | 68.44% | 68.23% | Fewer hits |
| Central 80% interval coverage | 78.44% | 80.14% | Coverage closer to target, worse score after accounting for width |
| Central 95% interval coverage | 93.18% | 95.27% | Better coverage and score, wider interval |

The rule required simultaneous gains of at least 0.50% on each error measure, supporting evidence from blocks, stability, and controls. Only 5 cities and 3 weeks improved on both measures, against requirements of 10 and 12. In Brazil, the gains were −0.249% and −0.131%. The t interval for CRPS includes zero, while the weekly resampling interval has a negative upper bound¹. Neither procedure supports the required gain. The native calibrated 80% interval provides an additional comparison separate from the Gaussian interval in the table. The intervals quantify uncertainty within the sample already explored. They do not adjust for all past research choices.

¹ We drew **4,096 replicates**, each consisting of 18 sampled weeks. We used the same indices on both sides and kept cities and lead times together. The resampling interval for CRPS was −0.596% to −0.018%.

## Possible explanations for the failure

- **Missing observations.** Even bounds favorable to the candidate during hours with missing temperature readings cannot rescue both primary losses at once. See the [method](missing.md), [count correction](missing-count.md), and section 6 of the report (PDF page 8).
- **Longer training.** Under the stated mathematical assumptions, the [optimization bound](stop-impact.md) places the CRPS gain at the optimum of the same problem between approximately −0.462% and −0.180%. This numerical bound applies to this comparison and has no statistical interval interpretation.
- **Applying too large a correction after an effect weakened.** The [post hoc decomposition](transfer-cost.md) separated a favorable linear contribution, which shrank in magnitude from 0.007275 to 0.001686 °C, from a quadratic cost near 0.003 °C in both samples. The linear benefit equaled 2.32 times the cost in training and 0.55 times the cost in evaluation. The direction remained favorable near the logistic baseline, but the benefit fell short of the cost of the full intervention. The association between the AIFS contrast with the baseline and the error fell from 0.088 to 0.013 on available rows. The inputs are correlated. The decomposition cannot identify a physical cause.
- **Scaling everything down by one factor.** Even the upper bound on the gain from scaling the learned direction relative to the logistic baseline is −0.0351% against H48. The bound applies only to this family. Direct mixing of two distributions and intervention on the scale parameter are separate hypotheses.
- **Transferring to another location.** H41 reduced MAE over the first six hours by 0.507% relative to the control with five summary statistics, with a CI of 0.307% to 0.707%. In H43, the gain at 75 other stations was 0.062%, with a CI of −0.146% to +0.271%. The signal still needs to demonstrate transfer.

## What is ready for reuse

- Separate preparation used 492 auxiliary stations, down from 506 in the earlier reconstruction, with selection and scaling specific to the training phase. All six H48 networks finished training. Before forecasting, we checked the [work completed early for H51](parallel-fit.md) byte for byte during final assembly. We fit each arm once and saved both delay simulations before the comparison.
- Rust and the Python verification agreed on 648 points and 14,025 calendar checks for H48. For H51, we compared 1,524,096 distributions. The [second decision implementation](verdict.md) in Rust reproduced all 40 items, with 730 checks of cells and inference and 174 checks of the decision. Both implementations use the same audited per-forecast CRPS values. Computational agreement creates no independent data.
- [probability-flux 0.6.0](../../crates/probability-flux/README.md) and [forecast-audit 0.2.0](../../crates/forecast-audit/README.md) are local Rust libraries with no external dependencies. The application has other dependencies. The experiment used the frozen executable from the first version. In simulation, the versions agreed on 5,878,656 fields from 217,728 forecasts. The new version has had no second weather test.
- The local version includes tree training in Rust, [mathematical safeguards](tree-engineering.md), [causal history](forward.md), and [checks on the 240 UTC issuances](issue-hours.md). Tests that perturbed future data preserved 2,127 earlier forecasts and changed 5,937 later ones across 8,064 synthetic rows. The test protects the cases it exercises. It cannot establish when historical data actually arrived.
- The [Lean audit](../../formal/README.md) verified 1,124 declarations, including helpers, across 55 modules. The assumptions, numeric types, and scope of each proof matter. The audit cannot certify the entire floating-point system, the historical availability of inputs, or the quality of a future forecast.

## Where to resume

The [next question](VALOR_DO_SINAL.md#6-um-único-próximo-teste-proposto-sem-execução) is whether disagreement between the medians, measured in units of H48 uncertainty, reveals where H48 is overconfident. Keep the temperature forecast unchanged in the first test. Require a gain over the best simple calibration fixed during development, over signals already available to H48, and over equivalent random actions. Measure the cost in bad weeks as well. The synthetic gain of +0.595% in the distribution score illustrates the mechanism and gives no estimate of weather performance.

H51 closed the search for architectures in this window. Preserve new first-arrival receipts, versions, and forecasts issued before readings arrive. Define the prospective protocol and obtain independent evidence. The historical nominal delay cannot establish real-time delivery. The confirmation set and the vault remain separate. The study led to no promotion, push to GitHub, or change to the remote version. [Reproduction and integrity](REPRODUCAO.md) · [Literature and limits on claims of originality](LITERATURA.md).
