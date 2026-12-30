# Amendment 51k — 2026-12-29 UTC. Memory timing during training

This engineering correction applies to future training runs. It leaves the frozen candidates, evaluations, and binaries unchanged. Do not apply it retroactively. Trials with the old networks remain nominal, even when a delay is enforced at issuance of the forecast under evaluation. This amendment leaves those trial results intact.

## Origin

Training reads three logs per station and lead time. Each log uses eight hours a day at three-hour intervals, with a fixed phase between 0 and 2. The instantaneous predictors already account for the reading delay. The internal recurrent memory used in training counted only days and ignored reporting delays at slow stations. When nominal issuance occurs at UTC hour h and the station takes L hours to report, the previous day's last hour is available if h+1 ≥ L. Thus, in Oslo (L=24), hours 0 through 22 require an older state. At 23 the final hour is eligible under the stipulated rule. The actual delivery time remains unknown.

## Adjustment

For hourly slot j and phase f, read memory from one extra day back if 3j+f+1 < L. Preserve the original samples and each phase's hour. Distant training examples retain a lag of three full days and the existing 48-hour safeguard. Records from stations with a single clock must preserve the gradients and original sequence order. The training network still sees a sample of hours each day. Inference uses every eligible hour.

For the only phase in which two memory dates can coexist at a station with a 24-hour delay, compute both full histories with the same random masks. Sum the loss contributions from the disjoint subsets. A row excluded from direct loss must still train the memory used by later queries. Its indirect derivative remains necessary. The memory update depends on the network's error before this correction and therefore on the same data and parameters in both passes. This correction would fail for a memory that fed back its own final estimate.

## Attempts at falsification

- Enumerate every integer delay from 0 to 24, all three phases, and all three lead days. Mark the equality boundary and the instant immediately before it. Test a mutation to a training day that would be premature for a query. Check the rule in Lean and its application in Rust.
- Compare with an independent hour-by-hour run of the inference routine on synthetic logs. Check derivatives with central differences in all ten parameter blocks, including missing data and runs both with and without reproducible random masks. Retain the existing per-block limit of 0.02 + 1% of the absolute numerical derivative. Keep the limits fixed after seeing results.
- Verify identical training results with one and three threads. Check the early- and late-hour masks against the uniform-delay case, including the final instant. Prevent reuse of weights from a different recipe, a different clock, or a file with altered bytes. Archive failures before correcting them. Keep confirmation and vault data out of scope.
