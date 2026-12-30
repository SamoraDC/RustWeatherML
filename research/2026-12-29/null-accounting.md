# Amendment 51h — 2026-12-29 UTC. What the day rotation preserved

The review of 109 columns is complete. The deliberately planted future residual recovered almost all the error. Rotating the days by 13 positions still reduced squared error by 18.2048567% relative to the mean of the global models. This control preserves city, lead time, month, and UTC hour. Since the reference loss uses the second moment about zero, even an intercept can help substantially. This diagnostic follows that result **post hoc** and precedes the H35, H48, and H51 results. Architecture, thresholds, and selection remain unchanged.

### Question and controls

How much of the reduction in squared error comes from the overall level, differences between groups, and associations across dates within groups? Decompose the results for the rotated control, the control with the planted answer, and each of the 109 columns. Retain the cutoffs, formula, rows with observed targets, and handling of missing values from input_review.py. Check all reductions against the saved file. Investigate any difference above 10⁻⁷ percentage points before interpreting the results.

For each hour with a valid observation, let y be the signed reference error and z the correction. Before division by the sum of y², the total reduction in squared error is the sum of 2yz − z². Define groups G by city, lead time, month, and UTC hour. Let n denote the number of cases and use bars for means.

1. The overall level is n times (2ȳ z̄ − z̄²).
2. For between-group differences, sum n_G times the same expression over groups, applying it to the deviations of the two group means from the overall means.
3. The within-group association is twice the sum of the products of the deviations of y and z from their respective group means.
4. The cost of within-group variation is the negative sum of the squared deviations of z from its group mean.

The sum must reproduce the direct result. When all z values remain fixed and every possible pair of y and z is formed within each group with uniform marginals, only the third term vanishes on average. Include the diagonals. Check both controls using an explicit Cartesian product. This calculation does not require temporal exchangeability. It measures descriptive sensitivity, with no p-value or claim to simulate deployment. Several mechanisms may account for the remaining association, including within-month seasonality and the rotation scheme itself. The placebo uses data from the evaluation period and is therefore never an available production input.

Later, apply the same identity to the five H51 median corrections relative to the initial logistic distribution. Separate the 1- and 2-hour delay scenarios, holding the slow station fixed, with no further fitting. Use all observed hours and preserve the registered primary comparison with equal city weights. The additional decomposition aggregates by case and leaves the MAE and CRPS decision unchanged.
