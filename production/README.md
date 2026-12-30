# Forecast operations and release review

**V2 is live.** [The selector](active.json) is versioned with the code. The [forecast job](../.github/workflows/daily_predictions.yml) runs on `main` at 00, 03, 06, 09, 12, 15, 18 and 21 UTC. A manual run of that workflow on `main` also publishes. Actual start times can vary with runner availability. Candidate validation never requests weather, trains a model or publishes a forecast.

| Task | Executor | Writes |
|---|---|---|
| Serve V2 | [Isolated Rust workspace](v2/Cargo.toml) with its own lockfile and 15 [pinned artifacts](v2.sha256) | V2 forecast and drift histories, README forecast block, dashboard |
| Check a proposed release | [Model readiness](../.github/workflows/model_validation.yml) on PRs, Mondays at 05:17 UTC and manual request | Job log and summary only |
| Activate V3 or V4 | Separate reviewed PR selecting an already submitted release | New forecasts start after the merge on the next scheduled or manual production run |

The [research snapshot](../research/2026-12-29/snapshot/) has its own location. V2 indexes every JSON file in each feed directory. Adding other schemas there can silently corrupt the index.

## Verify V2 without making a forecast

Run at the repository root with stable Rust and Python 3.11 or later. The commands below use the default Cargo target directories. Add `--offline` to Cargo commands when dependencies are cached.

```bash
export CARGO_BUILD_JOBS=2 CARGO_PROFILE_RELEASE_OPT_LEVEL=1
python3 -I -B production/gate.py validate
cargo test --locked --release --manifest-path production/v2/Cargo.toml
cargo build --locked --release --manifest-path production/v2/Cargo.toml --bin daily_predictions
python3 -I -B production/v2_check.py --replay production/v2/target/release/daily_predictions
```

The V2 calculation and inference sources come from [the operational baseline](https://github.com/SamoraDC/RustWeatherML/tree/4acc8b706dcb6e84ec24a2a19641f491a5f7c253). The smaller manifest includes the dependencies used during inference. The dashboard embeds the tracked English assets. The tests find the model files and README at the repository root.

Eight golden tests cover scaling, the three regressions, the random forest, bagging, calibration and the production contract. The cached replay checks the 14-city report structure, JSON round trip, index, README boundaries and dashboard assets in a temporary directory. Cached reports carry no new drift measurements. Replay does not check provider availability or measure future accuracy.

For a live local run, execute `production/v2/target/release/daily_predictions --project-root "$PWD"` in a clean disposable checkout. **V2's `--dry-run` still requests weather and writes JSON.** Use the cached replay for a read-only check of the working tree.

The publisher accepts only the forecast checkout of `main` and uses SamoraDC as sole author and committer. It defaults to the account's GitHub no-reply address. A verified address can be supplied via `SAMORADC_GIT_EMAIL`. A concurrent update to `main` rejects the stale push. Rerun from the current revision.

## Submit a candidate

1. Freeze the evaluation plan before observing independent results. Record the incumbent manifest, candidate weights, software, station mapping, forecast issue and valid times, observation revisions, exclusions, comparators and multiplicity family. Keep protected observations and private receipts outside Git. Preserve independent audit access to the evidence.
2. Replay forecasts as issued against the same targets. Check coordinates, local time zones, daylight saving and reference times. The V2 reference label alone cannot establish UTC alignment. Reject ambiguous, already expired or mismatched pairs. Keep all 14 cities together when resampling seven-day blocks.
3. Submit compatible `bundle.json.gz`, `metrics.json`, `review.json`, the frozen `protocol.md` and `transition.json` under `models/v3/` or `models/v4/` in a first PR. Leave the selector unchanged. Preserve the historical V3 package separately before replacing it. The archived V3 weights lack fields required by the successor runtime. Renaming them cannot qualify a release.
4. Run the offline checks below. The scheduled inventory reports an unsubmitted package as **BLOCKED**. A partial or invalid review fails the job. The manual workflow explicitly tests one channel and fails if its package is absent.

```bash
cargo build --release --locked --no-default-features --bin daily_predictions
python3 -I -B production/test_gate.py
python3 -I -B production/gate.py inventory
python3 -I -B production/gate.py v3
python3 -I -B production/gate.py v4
```

The last two commands are independent strict checks. Both are expected to reject the original research checkout. An inventory run can pass while no candidate qualifies.

### Evidence required

The [Rust validator](../src/production/release.rs) checks exact model and metric bytes, structure, as-issued coverage, matching keys, a completed holdout with a seven-day training embargo, MAE and CRPS evidence. [Forecast metrics](../src/production/metrics.rs) also check temperature RMSE and rain Brier score by lead for all cities and Brazil. V2 supplies point predictions and cannot by itself be the full-distribution CRPS reference. Use a prespecified probabilistic reference. Compare rain scores only for identical events and windows.

The [transition check](gate.py) adds direct V2 comparisons for 24, 48 and 72 hours. All digests use lowercase SHA-256 over exact file bytes. The protocol digest in the review must match the submitted protocol. A transition record contains the following fields.

| Field | Required value |
|---|---|
| `candidate`, `review_sha256`, `v2_manifest_sha256` | Channel name, digest of the independent review and digest of [v2.sha256](v2.sha256) |
| `same_targets_as_issued`, `cities`, `block_days` | True, 14 and 7 |
| `planned_keys_sha256`, `evaluated_keys_sha256` | Matching digests of the frozen and scored V2 comparison keys |
| `mae_vs_v2` | One record for each of the string keys `24`, `48` and `72` |
| Counts per lead | `paired` equals `eligible`. At least 10 `winning_cities` and at least two thirds `winning_weeks` out of all `weeks`, with at least two blocks. |
| Statistical evidence per lead | `study_gain_percent` at least 0.5, `negative_control_percent` at most zero, positive `paired_lower_95_percent` bounded by `confirmation_gain_percent`, and `holm_p` at most 0.05. |

A successful check establishes file consistency and thresholds. Human reviewers must independently reproduce the statistics, verify that the plan preceded the data and inspect receipt provenance, statistical power and operational failure cases. Reported summary values alone cannot prove those facts.

## Promote or roll back

After the evidence PR has merged, run the strict manual check on `main`. Prepare a second PR changing [active.json](active.json) to the chosen `active_model`, keeping `automatic_promotion` false and setting `transition_sha256` to the digest of the approved transition file. The PR check compares all five candidate files with its base revision. For a successor, the production job checks GitHub for two ordered merges into `main`, one for the package and one for the selector. A direct push, a single combined merge or an unavailable approval record blocks that successor. The existing V2 path performs no GitHub approval lookup. The forecast job validates the selected release again before fetching weather. A failed check stops publication. Neither training nor a weekly check can edit the selector.

In the promotion PR, update the README status and migration instructions for feed consumers. The successor publishes under `data/releases/<channel>/predictions/` and `data/releases/<channel>/monitoring_history/`. The old V2 dashboard and JSON paths retain historical V2 data. Confirm the new client, schema, monitoring, alerts, runtime cost and replay before approving the switch.

To roll back, restore the V2 selector, V2 README layout and consumer links in a reviewed PR. Run the golden tests and cached replay first. After merge, run the forecast workflow on `main` or wait for its next scheduled run. Check the new issue time, city coverage, drift report and both indexes. Preserve earlier issues for audit.
