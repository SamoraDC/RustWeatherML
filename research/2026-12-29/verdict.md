# Amendment 51v · 2026-12-29 UTC · A second implementation of the decision rule

## Engineering question

Could an error in aggregation or in combining the conditions from 51, 51a, and 51b approve a model that fails one of the requirements? At this stage, four of the six H48 networks have been saved. No H48 results or H51 weather weights are available. This amendment checks only the arithmetic and interpretation of existing rules. It adds no forecast, variant, loss, gain hypothesis, or promotion condition.

## Sequence and independence

1. Until the verdict in 51, use only synthetic examples to develop the verifier. Generate and preserve the matrix of 4,096 weekly resamples with the same generator and seed 20261229 used earlier. All cells in a week stay together. Share only those indices and the input files. Import no code from the model or previous evaluator.
2. Once the original verdict is preserved, read the fixed schedule and compare exported references with the preserved versions. Require three leads per station and valid time, exactly 14 stations, and 18 seven-day weeks. A missing forecast in any row prevents certification of the result. A missing reading must be missing identically across all leads. Fields unused in the earlier program's decision must never cause a row to disappear.
3. Implement independent arithmetic in Rust without external libraries for aggregation, Gaussian error, intervals, and the decision. Start from the individual H51 CRPS values already audited by integration and aggregate them again. This step provides no third check of the integrals. The data extractor and comparison with prior indicators may use Python solely as study tools. Compare the full ordering of pairs, the main effects overall, by lead, and for Brazil, the intersection of gains by station and by week, the controls, delays, 40 criteria, and verdict. Produce a descriptive table of the 42 city-by-lead cells and a weekly table without searching for winning subgroups.
4. Use synthetic cases to test the two false intersections, omission when a reading is missing, strict and inclusive boundaries of the joint conditions, bootstrap quantiles, and the t tail with 17 degrees of freedom. Compare against an independent reference. Use an absolute tolerance of 10⁻⁸ for scores, statistics, and gains in percentage points. Require identical decisions and counts, including in boundary tests. If results disagree, preserve files, explain the error, and block use of the result until resolved. Never change a rule in response to the result.

Success allows only passage through an exploratory screen. This check leaves the confirmation and vault data closed. It neither authenticates earlier inputs nor authorizes production use.
