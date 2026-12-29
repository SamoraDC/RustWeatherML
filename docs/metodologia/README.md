# Applying the machine learning guide to RustWeatherML

On December 29, 2026, Davi supplied the 63-page second edition of [The System Behind Winning Models](The%20System%20Behind%20Winning%20Models.pdf). The US English edition preserves the original pagination. Use the [editable guide](guide.md) for tables and links and the [searchable transcript](guide.txt) for text searches. Check figures and formulas in the PDF. The private Portuguese original in Downloads and its local verification copy remain separate from the translation.

Appendix B describes the original companion file `kit_blueprint.py`. It is absent from this repository. The printed example retains the original function names.

## Decision question

Can a correction estimated using only information available at issue time reduce future error across all 14 stations and in Brazil while preserving interval quality and operating cost? Each row needs a station, availability time, issue time, valid time and lead. Errors from the same thermometer at different hours or leads are dependent.

## Which lessons transfer?

| Guide pages | Lesson | Weather application and grounds for rejection |
|---|---|---|
| 4, 13–19 | Match rows and measure noise | Pair keys in UTC. Report included and excluded rows. Keep all cities together in each weekly block. Hours do not count as independent replications. |
| 17–20 | Audit how each row was created | Check units, station keys, missing blocks and version transitions. Reject a run missing the end of its test window. |
| 20–23 | Reproduce experiments and test representations | Separate the raw mean, V3 baseline, network, trees and blend. Save seeds and forecasts before scoring. Signed residuals by physical condition matter more here than a competition AUC. |
| 24–27 | Combine complementary forecasts | Measure residual correlation by lead and the marginal gain from trees. Estimate the weight on out-of-training predictions. A quadratic blending formula cannot guarantee an MAE gain. |
| 28–29, 56 | Try to disprove the result | Run the checks below. Register hypotheses and comparators before measuring. The guide’s threshold for repeated searches is a warning. The 805 dependent records cannot count as 805 independent tests. |
| 32–33, 41–43 | Vary time, location or regime | Distinguish future forecasts at a known station from transfer to a distant station. Test provider changes, approaching cold fronts and archive failures separately. |
| 45–46 | Update forecasts using physics | Compare a correction constrained by air mixing with persistence by solar hour. Wind at 10 m and forecast cloud cover are indirect indicators. Neither measures turbulent flux. |
| 51–52 | Verify operational reliability | Check sources and delays first, then forecast distributions, then verified errors. Require a rollback plan and an identifiable model version. This local trial excludes GitHub operations. |
| 59 | Recognize limits on transfer | The leaderboard analysis itself excludes competitions with future test periods. Winners’ accounts reflect selection. No numerical effect in the guide establishes a weather forecasting gain. |

## Six checks before promotion

1. **Permuted target.** Keep the weather data fixed and break the residual association by blocks. Also plant leakage. A null that retains monthly bias or a check that misses the planted defect cannot certify the pipeline.
2. **Single feature.** A physical forecast can perform well alone. Check the power of each column to explain residual error and confirm its availability time before dropping it.
3. **Groups.** Separate stations by grid cell. Require 150 km of separation for claims about spatial generalization. Measure the four Brazilian stations separately as well.
4. **Time.** Test rolling origins and embargoes. Refit transformations inside each training period. Corrupt the first excluded value and all later values. Check that saved states remain identical.
5. **Distribution shift.** During exploration only, compare earlier and later month blocks by missingness, dispersion and numerical weather prediction versions. Keep held-out data sealed when deciding how to reweight development data.
6. **Seeds.** Keep every run and estimate blend sensitivity. Inspect the worst city and twenty large errors from distinct days in the open data.

## Scope of the trial

These are proposed controls. The [research records](../../research/2026-12-29/) document execution and results separately. The local study protocol governs the trial. This guide grants no permission to probe the holdout, publish results, tune thresholds on the test set, use future labels or train on 100% of the months before the decision.

## Rebuild the English edition

From the repository root, run `rtk proxy python3 docs/metodologia/build.py` with Python-Markdown, WeasyPrint, Poppler and the Noto Sans, Noto Serif and Noto Sans Mono fonts installed. The renderer reads the local Markdown, vector charts and shared print styles. Check the delivered English files with `(cd docs/metodologia && rtk proxy sha256sum -c SHA256SUMS.en-US)`. The separate private `SHA256SUMS` file authenticates only the original Portuguese PDF.
