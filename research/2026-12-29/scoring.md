# Amendment 51l — 2026-12-29 UTC. Bulletins and paired cases in future summaries

This correction applies to future evaluations in the trainer. It leaves the frozen trials' files, thresholds, and results unchanged. Keep these alerts out of the H35, H48, and H51 skill comparisons. Evaluating a warning requires the original bulletin, including the measurements already received. An archive with nominal ages supports only a simulation.

### Problems

- The old summaries of highs, lows, and rainfall could skip a date when the candidate failed to produce a forecast. Some averages weighted rows equally, giving more weight to stations with more reports.
- The old warning simulation used the observed high and precipitation for the entire issue day to decide whether to announce a decrease, an increase, or a return of rain. At nominal issuance immediately before the next day, the final report may still be in transit. Daylight saving time can shift the nominal origin of the second day by one hour.

### Rule

1. Separate bulletin preparation from subsequent verification. Describe the day that is ending using the archived forecast available before that day began. For recent rainfall, consult only the 24 hours ending at the last eligible hour, allowing for the station's delay. Prevent today's target from reaching the issuance function. If recent rainfall information is missing, retain an unknown state.
2. Set the common issuance time to the hour before tomorrow's first hour. For the second day, use the nominal age whose range starts no later than that time. Crossing a 25-hour day requires the next column. Verify that local days are contiguous. Explain in the results that simulated warnings under this method differ from the actual warnings received in production.
3. For temperature and precipitation summaries, first fix the eligible schedule using the readings and reference forecast. If the candidate is missing from an eligible cell, block the comparison summary. Archive row-level outputs before evaluation to retain cases that invalidated a run. Give equal weight to stations with eligible cases, including when computing the mean of station-level RMSEs. Preserve the pair count. Other global models serve as diagnostics with their own missing values. The frequency-based reliability histograms remain descriptive.
4. Deliberately omit a candidate forecast for a difficult event, corrupt labels received after the cutoff, and test both sides of the boundary and days of 23, 24, and 25 hours. Check the mean with unequal measurement counts and verify the pair counts. Evaluate alerts using integer event counts. Leave the reserved test untouched and do not recompute the old trial under this rule.
