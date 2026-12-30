# Amendment 51m — 2026-12-29 UTC. The day that disappears from verification

## Question

Can a model improve its reported score simply by omitting a difficult forecast or changing the date it claims to cover? The next-day code selected the population based on the presence of a forecast for the expected date. A station with a failed forecast could thus disappear even from the denominator. This engineering test leaves the production weather history unopened and the experimental choice unchanged.

## Contract

- Take the issuance time and station from the valid file. Set the date to the next local day. Determine separately whether the day has ended and whether the required target measurements are available. Keep the rounded hour already observed at issuance excluded and count it separately. Retain the filter requiring a later report to confirm that the day has ended.
- Only then look for the forecast for the correct date. A missing forecast, an incorrect date, or an invalid value must never remove an observation from the city's denominator or the comparator's. Each of the three variables has its own mask. The mean over existing pairs may be computed, but flag the comparison as incomplete if candidate forecasts are missing on comparator rows. Prevent the health indicator from rating a service as healthy if it omitted verifiable hours.
- For the identified model in use, an issuance file with an incompatible structure, an inconsistent issuance date, or an invalid snapshot must raise an explicit error. Exclude legacy files without identifiers and other identified generations. Check output dates and times before publication. Without an external issuance schedule, this control cannot detect a missing file in its entirety.
- Test selective omission, a changed date, an unrelated forecast, truncation, and a rounded time already known. Measure the effect in a small counterexample. Verify in Lean the condition under which the paired mean represents the comparator's entire schedule. Missing observations are a separate problem beyond the scope of this test.
- Separately, strengthen the synthetic training trial in 51i. Perturb all temperatures after the cutoff and check every hour before the first possible receipt for each station and lead time. Require a subsequent response in all 42 groups. Fit no models to new real observations.

The local guide on comparisons using common rows and falsification (pages 13–19 and 28–29) motivates this check. The comparison key, timing rules, and criteria come from this project.
