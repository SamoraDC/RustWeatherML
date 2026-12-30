# Local research at RustWeatherML

We develop our own methods for correcting weather forecasts, measure how well they work, and try to disprove the results. We implement the learning algorithms in Rust. The [guide to the proofs](../formal/README.md) explains what Lean guarantees and gives counterexamples. An independent implementation uses Python for analysis only. The [literature review](2026-12-29/LITERATURA.md) identifies related findings and explains where the analogies break down. The author's machine learning guide informs the choice of controls and validation procedures in particular.

The [reproduction guide](2026-12-29/REPRODUCAO.md) distinguishes checking records, rerunning the frozen code, and continuing development.

**Local decision on December 29, 2026.** [Results and where to resume](2026-12-29/RESULTADOS.md) · [Interactive local study](../docs/estudos/2026-12-29/Inicio.html) · [When a weak signal can help](2026-12-29/VALOR_DO_SINAL.md). H51 met 8 of 40 requirements. Notes I through III explore confidence through synthetic examples and proofs. We ran no additional trials on the dates we had already examined.

## Which code to use

| Goal | Where to start | Scope |
|---|---|---|
| Explore the idea of a warning signal | [Information](2026-12-29/informacao.md), [confidence](2026-12-29/confianca.md), [scale](2026-12-29/aviso-escala.md), and [local simulator](../docs/estudos/2026-12-29/Sinais.html) | Separate the value of selecting the right hours from the effect of reducing intervention size. Retain every forecast issuance. |
| Investigate a failed test | [Effect of stopping](2026-12-29/stop-impact.md) and [transfer cost](2026-12-29/transfer-cost.md) | Distinguish further optimization of the same model, a change in population, and explanations proposed after the fact. |
| Verify the decision for 14 cities | [Rules](2026-12-29/verdict.md), [Rust computation](2026-12-29/verdict.rs), and [verification](2026-12-29/verdict_check.py) | Check all 40 criteria on identical keys, including matched weeks and negative controls. |
| Compare versions | [Sources and limitations](2026-12-29/REPRODUCAO.md), [comparison script](2026-12-29/versions.py), and [client](2026-12-29/versions.rs) | Use the simulator to test whether the package reproduces the fits and numerical results of the original estimator. |
| Use the library without station data | [probability-flux](../crates/probability-flux/README.md) | Train, predict, save, reload, and assess sensitivity to revisions. No external Rust dependencies. |
| Understand a prediction or its loss | [Attribution](2026-12-29/contributions.md), [library](../crates/probability-flux/src/parts.rs), [proof](../formal/Formal/FluxParts.lean), and [verification](2026-12-29/parts_check.py) | Attribute the correction in degrees to terms in the distribution. Attribute the CRPS difference only after the observation arrives. |
| Anticipate revisions to training data | [Question](2026-12-29/label-revisions.md), [implementation](../crates/probability-flux/src/labels.rs), [proof](../formal/Formal/FluxLabels.lean), and [verification](2026-12-29/label_check.py) | Calculate how much the final stage can change if one or more training readings are revised. Group by measurement before ranking the worst cases. |
| Bound the effect of missing readings | [Question](2026-12-29/missing.md), [counts](2026-12-29/missing-count.md), [MAE](../examples/sensor_gaps.rs), and [CRPS](../examples/distribution_gaps.rs) | Hold the forecasts fixed and check whether any assignment of the unknown temperatures could erase the advantage. Each station and hour has a single reading. |
| Monitor two models prospectively | [Sequential rule](2026-12-29/sequential.md), [computation](../crates/forecast-audit/src/sequential.rs), and [proof](../formal/Formal/Sequential.lean) | One prespecified campaign, three lead times per reading, and a one-day delay before closing each day. Verified on synthetic data. |
| Calculate the probability of extremes | [Arithmetic](2026-12-29/rare-probability.md) and [verification](2026-12-29/rare_check.py) | Assess the numerical stability of interval probabilities, exceedances, and heat thresholds. This check gives no measure of how well the estimated distribution fits the climate. |
| Compare exported forecasts | [forecast-audit](../crates/forecast-audit/README.md) and [protocol](2026-12-29/independent-wis.md) | Standalone Rust evaluation with five quantiles and one temperature reading per series and valid time. Requires no model access. |
| Understand the evaluation | [Research agenda](2026-12-29/registration.md), [calendar](2026-12-29/calendar.md), and [sensitivity](2026-12-29/robustness.md) | The rules for each hypothesis preceded its tests. Many hypotheses used the same period. |
| Reproduce the comparison of training datasets | [Preparation](2026-12-29/separation.md), [H48](2026-12-29/separation-trial.md), and [historical launcher](open-trial) | Use only executables matching the frozen fingerprints. Each arm has its own directory. |
| Understand the new estimator | [H51](2026-12-29/flux.md), [equations and controls](2026-12-29/flux-freeze.md), and [diagnostics](2026-12-29/flux-diagnostics.md) | Test the distribution, median, and uncertainty, including negative controls. No variant can replace the candidate once results are available. |
| Try to break the estimator | [Known distribution](2026-12-29/known-law.md), [reversal](2026-12-29/shift.md), [input revisions](2026-12-29/envelope.md), and [threshold decisions](2026-12-29/thresholds.md) | Distinguish recovery on synthetic data, the mathematical worst case, and performance at weather stations. |
| Train a future version | [Trees](2026-12-29/tree-engineering.md), [training prefixes](2026-12-29/forward.md), [memory](2026-12-29/diaries.md), and [evaluation](2026-12-29/scoring.md) | The current `train` command includes fixes made after the code freeze. The historical scores do not automatically carry over to this training run. |

## Verification without weather data

Run these commands from the repository root with Rust, Cargo, and the build dependencies available locally. The standalone library ships with its own lockfile. The proofs also require the versions of Lean and Mathlib specified in [formal](../formal/). On a machine with limited memory, use one build job, one test thread, and one command at a time.

```bash
export CARGO_BUILD_JOBS=1 RUST_TEST_THREADS=1 LEAN_NUM_THREADS=1
rtk cargo test --offline --locked --release -p probability-flux
rtk cargo test --offline --locked --release --workspace --features train
rtk cargo test --offline --locked --release -p rust_weather_ml --features train --test forward -- --ignored
(cd formal && rtk proxy lake build Formal && rtk proxy lake env lean Axioms.lean)
rtk cargo test --offline --locked --release -p rust_weather_ml --features train \
  --test lean_reference --test flux_reference -- --ignored --nocapture
```

The long `forward` test generates a time series, fits the auxiliary models, changes future observations, and forecasts again to see what changed before those observations arrived. The two reference tests run examples through Lean programs using rational arithmetic and through Rust. The US English builds write to `data/cache/packages/en-US/`, leaving the historical archives intact. The [packaging script](2026-12-29/package_flux.py) builds a reproducible archive that excludes weather model weights and private documents. The [standalone verification script](2026-12-29/verify_distribution.sh) takes a new directory outside the project, rebuilds with an empty Cargo home, and checks an external client.

```bash
rtk proxy python3 -I -B research/2026-12-29/package_flux.py
rtk proxy python3 -I -B research/2026-12-29/package_audit.py
tmp=$(rtk proxy mktemp -d)
rtk proxy bash research/2026-12-29/verify_distribution.sh "$tmp/modelo"
rtk proxy bash research/2026-12-29/verify_audit.sh "$tmp/avaliacao" "$tmp/modelo"
```

## Study data

The open period runs from February 1, 2024, through January 31, 2026, UTC, inclusive. Standard reads use the physically separate subset `data/cache/pesquisa/dados/explora_ms`. All stages exclude the confirmation set and the vault. Never reconstruct the subset by scanning directories that include reserved periods. Preparing the auxiliary data separately requires the local file `data/cache/r35/separated-pool.bin` and its expected SHA-256 digest. This step depends on private artifacts.

The [preflight check](../src/bin/train.rs) reads only the subset, checks coverage, applies the declared nominal lags, and verifies the training dataset. It exits before fitting the models.

```bash
rtk cargo run --release --offline --locked --features train --bin train -- \
  --offline --preflight --judge-only --threads 2
```

A valid time and forecast age let us reconstruct a **nominal issue time**. We lack historical records of when each source first delivered its data. A prospective study requires preserving the versions received, timestamps, failures, and integrity records for every input. See [timing](2026-12-29/window-clock.md) and the [receipt contract](../src/training/receipts.rs). Data that arrive later cannot retroactively fill in an earlier forecast bulletin.

## Preservation and reproduction

The amendment sequence, SHA-256 digests, and results log are stored locally in `data/cache/pesquisa/estudo/{PROTOCOL.md,PROTOCOL.sha256,ledger.jsonl}`. Append new findings as new lines. Files that predate the analysis are kept separately. Run `rtk proxy python3 -I -B research/verify.py --help` to check the chain and files in a backup. Local verification detects changes relative to the manifests. It provides no third-party timestamp.

The [cpu](cpu) launcher on this computer uses local memory controls, temperature monitoring, and a quota for the temporary process. It depends on the local environment and private working directory. The Cargo commands above can run in another environment with its own quotas. For the historical run, first check `data/cache/r35/binaries.sha256` and make sure the destination contains no prior results. For both `replication` and `separated`, use the `open-trial` commands `check`, `networks`, `cached`, and `trial` in that order. Keep the weights separate between arms and use the original binaries throughout.

All results are local. Library tests, proofs over the real numbers, and lower losses on dates already explored fall short of the independent confirmation required for production, individually and together.
