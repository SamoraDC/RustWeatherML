# Amendment 51p · 2026-12-29 UTC · Verifying exported forecasts

**Engineering question.** If two forecasting programs supply only five quantiles, can one program's advantage disappear at another temperature still consistent with sensor rounding? Each station and valid hour has just one true value. Any admissible change to that value must be the same across all leads.

This work uses synthetic examples, including adversarial tests. It adds no model, promotion metric, or veto to the weather trials, reopens no dates, and makes no assessment of version superiority. The advisory guide on competitions motivated independent rescoring and preservation of the schedule. Quantile loss and its relationship to central intervals come from [Bracher et al.](https://doi.org/10.1371/journal.pcbi.1008618). Amendment 50 already distinguished perturbing individual rows from perturbing a single thermometer reading.

## Independent contract

- Create a dependency-free Rust package that does not import the model. Use an external schedule of series, issuance, and valid-time triples, two separate forecast tables, and an observation table by series and valid time. Accept a minimal schema and the documented output of probability-flux. The keys, order, and presence of every row matter, including rows with missing observations.
- Reject missing forecasts, extra keys, duplicates, crossing quantiles, undeclared missing values, invalid values, and inconsistent clocks. Every reading used must have arrived by the analysis cutoff. A declared absence counts in the data coverage denominator. Without any readings, there is no evaluation. Timestamps are caller declarations with no proof of origin or capture.
- Report counts, MAE, median forecast bias, hits within the specified tolerance, 80% and 95% interval coverage, and the mean of twice the quantile loss at levels {0.025, 0.1, 0.5, 0.9, 0.975}. Show overall results and results by series and lead. Each observed row has unit weight. The weighted interval score (WIS) differs from the full CRPS. Never choose the weight, tolerance, or radius retrospectively based on which forecast won.
- For MAE and WIS, compute the advantage as reference loss minus candidate loss at the recorded values and find its extremes under any shift within the radius. Group by series and valid time before minimizing. Each group may have a different shift. Each metric has its own extremes and may require different shifts. Assume no probability distribution over the interval.

## Verification

Compute in integer millionths of a unit. Fix the reading, tolerance, and radius exactly on that grid. Round forecasts to the nearest grid unit, breaking ties away from zero. Use integer arithmetic until presentation. Document rounding effects on hits, coverage, and scores. Prove in Lean why the endpoints and the quantiles inside the interval suffice, how the slopes cancel, how WIS decomposes, and why one perturbation must apply to every lead.

Require exact agreement with a separate implementation that enumerates all breakpoints and computes each loss directly. Check integer results with generated cases and an example in which two leads favor opposite choices. Swap the programs' roles, set the radius to zero, and use identical files. Test omissions, permutations, duplicate readings, delays, and tiny changes that rounding could conceal. Check integration with the local probability-flux distribution using only its synthetic demonstration and leaving its forecasts unchanged. Preserve and describe any failures found.
