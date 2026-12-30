# Amendment 51w · 2026-12-29 UTC · When an entire issuance is missing

## Engineering question

The gap in [51m](live-coverage.md) persists if the forecast file itself is missing. A service can omit an unfavorable run and still appear complete when checks cover only the folder of received forecasts. The guide on winning models motivates independent verification of groups and the evaluation population.

## Rule specified before testing

- Check the series for the same generation against a UTC schedule fixed before reading the files. Use the 720 complete hours before the current hour, including the start and excluding the hour in progress. This yields 240 nominal slots, one every three hours at the UTC phase specified by the local configuration. Assign forecasts by UTC generation hour, from minute 00 through 59. The schedule measures the presence of a forecast from the current generation during that hour. It makes no inference about whether the service was triggered, which process produced the forecast, or when the user received it.
- Count off-schedule files separately and exclude them from schedule scores. A file from a different generation, a minute in the wrong interval, or a manual run outside the scheduled phase cannot fill a gap. A duplicate hour or an alternate name for a valid run of the same generation must raise an explicit error. The window reader accepts the starting hour even if the current minute falls later than the minute of that issuance.
- Show totals, missing slots, and period boundaries in the monitoring output even when all files are missing. Preserve existing conditional measures for the available generation, with a partial coverage warning. Never rate a station as healthy when the generation missed an entire hour. A new generation also has partial coverage until a full window is covered. Avoid attributing a previous generation's failure to it.
- Test offline with synthetic data. Cover a complete schedule, an empty schedule, selective replacement with an equal number of files, ambiguous names, hour boundaries, a different generation, and date transitions. Compare with a second independent enumeration of days and hours. In Lean, prove the schedule's coverage and cardinality and show that files from other slots cannot make up for an omission. This control neither resolves internal omissions by measurement services nor authenticates the provider's clock.
- Leave H35, H48, and H51 parameters, binaries, and criteria unchanged. No real data collection, training, frequency change, publication, or opening of reserved blocks.
