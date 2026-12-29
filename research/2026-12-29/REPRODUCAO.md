# How to verify the local forecasting trials

This guide separates three tasks. A document review checks the records. A historical replication uses the same binaries as the versions under study. New development uses the working version, which already includes later fixes. Identify the version used in every comparison.

## Verify the records before training or opening raw data

From the project root, the first command checks every protocol prefix, reads the log again line by line, and identifies the versions of the binaries and the private PDF. The second command also checks the archived copies. Neither command generates forecasts.

```bash
rtk proxy python3 -I -B research/verify.py
rtk proxy python3 -I -B research/verify.py --frozen "$HOME/Backups/RustWeatherML/20261229T0055Z/frozen"
```

The verifier also compares the initial bytes of the protocol, its list of SHA-256 digests, and the log with the intake copy, including the first 805 records. To check whether a complete local report remains valid after new entries, use an earlier file preserved separately. To save a new verification record, add the `--write` option and a path that does not yet exist.

```bash
rtk proxy python3 -I -B research/test_preservation.py
rtk proxy python3 -I -B research/verify.py --frozen "$HOME/Backups/RustWeatherML/20261229T0055Z/frozen" \
  --previous data/cache/r35/record2.json --previous data/cache/r35/record3.json
```

These tests simulate deletions, substitutions, reordering, and files with extra content. Verification detects discrepancies with known copies. Anyone who can edit the program, verification records, and archived material together can alter the evidence. There is no external trust anchor.

Some names recur in the historical log. The position and content of each line matter. One entry may describe a diagnostic, an error, or a repeat run. Counting lines cannot tell us how many independent experiments took place. A file that predates the audit had no contemporaneous manifest. Archiving it later preserves its current state without establishing its earlier integrity.

Within the data directory, only the open subset spans February 1, 2024, through January 31, 2026, UTC. Study mode retrieves no online data. Reproducing the weather measurements requires the private input files and version history. To check just the mathematics and the implementation, see the independent tests and code distributions described in the [research guide](../README.md).

## Keep the versions separate

Run the next command when the pre-experiment files are available locally. The `--pool` option checks the separate training pool and compares 23 input files with their intake copies. The prerequisite checker reads eight tar archives, four sets of chronological trees, and the programs actually in use. It computes digests of the bytes without transforming readings or scoring forecasts.

```bash
rtk proxy python3 -I -B research/verify_trial.py "$HOME/Backups/RustWeatherML/20261229T0055Z/frozen" --pool
```

The [verifier](../verify_trial.py) contains the manifest digests. It checks each archived file against the version in use at the time, including Rust code and earlier proofs. It separately requires the recorded bytes of the Python analysis scripts, the supervisor, and the binaries authorized by the protocol. The current launcher has its own identifier. Unlike the version preserved in the initial H51 record, it now requires frozen executables on every call. The earlier version required explicitly selecting that option. The scientific command retains the same arguments.

Development files, including distribution library 0.6.0, are expected to differ from the versions used to compile the historical executables. Use the archived sources as the reference for these comparisons. If verification fails, keep the program in place, preserve the evidence, and identify the cause. Verification cannot certify a compiler or replace an external timestamping service.

The [input inventory](../snapshot_inputs.json) contains identifiers for the open subset, metadata, and historical benchmark forecasts. The [snapshot_inputs.py](../snapshot_inputs.py) program first confirms the SHA-256 digest of the local intake copy of the entire open study. Only then does it recompute 23 identifiers within that copy. Issue times remain nominal. A byte-for-byte match between current files and backups cannot prove when the inputs arrived in the past.

```bash
rtk proxy python3 -I -B research/test_trial_sources.py
rtk proxy python3 -I -B research/snapshot_inputs.py "$HOME/Backups/RustWeatherML/20261229T0055Z/research-open.tar"
rtk proxy python3 -I -B research/2026-12-29/versions.py "$HOME/Backups/RustWeatherML/20261229T0055Z/frozen"
```

[versions.py](versions.py) separately rebuilds the preserved sources for library 0.1.0 and kit 0.6.0. The [test client](versions.rs) runs exclusively at the two synthetic sites, repeats five fits, and checks that predictions, including the pilot, and observable losses are identical. In simulation, both versions agreed on all 5,878,656 fields of 217,728 distributions and on 214,632 CDF and CRPS pairs. This result cannot establish identical arithmetic over the entire numerical range. We deliberately changed the handling of rare probabilities. It also cannot establish equivalence of the two complete weather systems.

Of the Rust paths in `src`, `examples`, and `crates` shared by the historical and test suite manifests, 81 were identical and 31 had changed. Another 31 appeared only in the second manifest. The exact list is in `data/cache/r35/versions.json`. The manifests differ in scope. Absence from the first record cannot establish when a file was created. The proportion of changed files gives no measure of the statistical effect.

## Which question each run answers

| Stage | Source and procedure | What to compare |
|---|---|---|
| Historical comparison | `r35/reference.csv`, 365 nominal days from February 1, 2025 | 52 full weeks, with identical stations and lead times for V3 and J1. The extra day is excluded from this inference. |
| [H35](registration.md) | `r35`, six local networks in two periods, custom trees, old auxiliary pool | Try to reproduce the advantage and measure each component's contribution. |
| [H48](separation-trial.md) | `r48`, same schedule and seeds, new auxiliary pool and scales | Assess the combined effect of the data preparation fixes. When selection and scaling change together, avoid attributing the result to either change alone. |
| [H51](flux.md) | `r48/h51`, distributions learned from H48 calculations with delays | Compare the full distribution and median with earlier benchmarks, including placebos and feature ablations. The full arm was specified before results were available. |

All abbreviated data paths in the table are relative to `data/cache/`. In the last three rows, evaluation spans September 28, 2025, through January 31, 2026, covering 126 days in 18 weeks, 14 cities, and three lead times. Keep all cities, hours, and lead times together within each week when resampling. The first row covers a different population.

## Replication in an isolated copy of the study

This section gives the build order for a new results directory. Some working files have fixed names. In the original copy, use the saved reports and verification steps above. Never delete results to free up filenames or use `git reset` or `git clean` in the research tree.

The local [open-trial](../open-trial) launcher verifies `r35/binaries.sha256`, restricts the window, and uses frozen versions. The `separated` run also requires the exact auxiliary pool file set aside in the [preparation step](separation.md). The example below uses per-process limits for this computer.

```bash
export FIOS=3 MEM=2200M RESEARCH_CPU=30 RESEARCH_FROZEN=1
rtk proxy research/open-trial check replication
rtk proxy research/open-trial networks replication
rtk proxy research/open-trial cached replication
MEM=2850M rtk proxy research/open-trial trial replication
```

Before proceeding, verify and save the six network files. The `cached` option should exit with an error if weights are missing or an identifier differs. Repeat the sequence with `separated` for H48. Run the most demanding steps one at a time. Elapsed time depends on CPU quotas and thermal pauses.

For each run, use `native_audit` from the same frozen directory in `blocked`, `seeds`, `lag`, and `carry` modes. For H48, add `lag2` and pass `separated` as the second argument. [native_tables.py](native_tables.py) builds the comparison table for H35 and [separation_compare.py](separation_compare.py) builds it for H48. The `paired`, `instrument`, and `guard_calendar` programs perform the evaluation in Rust. [schedule_review.py](schedule_review.py), [native_review.py](native_review.py), [carry_review.py](carry_review.py), [calendar_check.py](calendar_check.py), and [sensor_gaps.py](sensor_gaps.py) check the numbers or test their limits.

## H51 sequence

[51](flux.md), [51a](flux-freeze.md), and [51b](flux-diagnostics.md) specify the design and rejection conditions. Pass `separated` before the stage name to `r35/frozen-build/flux`. [flux_audit.py](flux_audit.py) is the second implementation. These research stages are deliberately separate.

1. In `prepare`, assemble the inputs for the 232 fitting days and check file contents.
2. In `fit`, fit the profiles for the prespecified arms and save the weights and gradients. Compare the fit with the independent calculation before proceeding to forecasts.
3. In `replay` and `predict`, reconstruct the sequence of available information and generate forecasts for both delays. Run the `forecast` check and preserve the outputs before joining the test readings.
4. [envelope_check.py](envelope_check.py) and [fit_stability.py](fit_stability.py) check the input revision and optimization bounds. After these two steps, verify `data/cache/r35/labels-method-freeze.sha256` with `rtk proxy sha256sum --quiet -c`. Pass `separated` to `data/cache/r35/extra-build/training_labels` and [label_check.py](label_check.py). Both use only training-period labels. This optional step measures what a later correction to a training temperature reading could change under [51t](label-revisions.md). The program requires identical weights and compares 27 numbers from each original forecast. To repeat the calculation with synthetic data, use `simulated` in both programs. To document each input's effect under [51u](contributions.md), verify `data/cache/r35/parts-method-freeze.sha256`. Run `data/cache/r35/extra-build/explain_weather separated forecast` and [parts_check.py](parts_check.py) with the arguments `separated forecast`. No observations are joined at this stage. These diagnostics examine the same weights. Do not use them to select hours.
5. Only then compute losses in `verify`. [flux_review.py](flux_review.py) prepares the comparisons and requires the second calculation of keys, losses, and sensitivities. [null_accounting.py](null_accounting.py) verifies the controls. Once the decision is available, repeat the explanation and its verification with `separated score`. Verify the integrity of the forecast files and the equality of the losses before interpreting each contribution. [decision_profile.py](decision_profile.py) measures the effect of the choice of decision thresholds.
6. [sensor_gaps.rs](../../examples/sensor_gaps.rs) and [distribution_gaps.rs](../../examples/distribution_gaps.rs) compute sensitivity to missing readings. Check them with [sensor_gaps.py](sensor_gaps.py) and [distribution_gaps.py](distribution_gaps.py), respectively. The latter receives distributions only for rows with missing observations. Known values enter aggregation separately. See the [identification rule](missing.md) and [count correction](missing-count.md).

The test remains exploratory even if a gain survives every control. Nominal age columns cannot establish actual arrival times. Validating issuance requires an input receipt history and forecasts preserved before verification.

## Reproduce the decision without model code

The [second calculation in 51v](verdict.md) aggregates losses by station, lead time, and week in [dependency-free Rust](verdict.rs). The [extractor](verdict_check.py) validates keys, timing, and files, creates the table of common indices for the 4,096 resamples, and checks the result against the earlier decision. Both programs share the previously audited individual CRPS values. The second recomputes CRPS for the Gaussian benchmarks. Its approximation to the t distribution requires all 18 full weeks. A city summary cannot replace scoring with equal station weights.

The first tests use only a synthetic scenario. The file test requires temporary space in a disposable private directory. On a new machine, use a clean destination and preserve the binaries from the original trial. Do not overwrite the version preserved by the `verdict-engine` record.

```bash
bin=data/cache/r35/verdict-51
src=research/2026-12-29
rtk proxy mkdir -p "$bin"
rtk proxy rustc --edition 2021 -Dwarnings --test "$src/verdict.rs" -o "$bin/tests"
rtk proxy "$bin/tests"
rtk proxy rustc --edition 2021 -Dwarnings -C opt-level=2 -C codegen-units=1 "$src/verdict.rs" -o "$bin/audit"
rtk proxy data/cache/pesquisa/venv/bin/python -I -B "$src/verdict_check.py" synthetic
rtk proxy data/cache/pesquisa/venv/bin/python -I -B "$src/test_verdict.py"
```

The binaries already exist in the research copy. Check integrity before rerunning anything. Once `verdict.json` and the stage fingerprints in `r35` are safe, run the check on real data. It requires the `review35`, `replay-r48`, `verdict-engine`, `h51-forecast`, `h51-verify`, and `h51-verdict` manifests.

```bash
rtk proxy sha256sum -c --quiet data/cache/r35/verdict-engine-freeze.sha256
rtk proxy data/cache/pesquisa/venv/bin/python -I -B research/2026-12-29/verdict_check.py separated
```

The result goes to `r48/h51/verdict-second.json`. The `station-lead.csv` table contains all 42 combinations. The `week-contributions.csv` table records each week's contribution on the relative scale defined in the protocol. The mean of the 18 contributions equals the total gain. They are neither 18 independent estimates nor gains computed with week-specific denominators. No subset can replace the joint criterion.

## Order of H51 fitting and confirmation

The [parallel-fit.md](parallel-fit.md) record explains why training began early. In the original run, after the initial weights were checked and before the H48 trial finished, `rtk proxy python3 -I -B research/2026-12-29/early_flux.py stage` prepared the matrix in an isolated area. We fit each arm exactly once. After completing and auditing H48 and before `replay` and `predict`, the same program in `confirm` mode regenerated only the preparation step and verified the copies of `early.json`, the matrix, and the training readings. See the `parallel-prep`, `h51-prepare`, `h51-fit`, and `h51-forecast` records. A sequential replication can wait for H48 and run normal preparation. Choose only one fitting mode.

## Tests after the decision

[51w](issue-hours.md) tests the schedule of 240 issuances in synthetic scenarios. The working version can also test prefix causality with `rtk cargo test --offline --locked --release -p rust_weather_ml --features train --test forward -- --ignored --test-threads=1`. Production tests require no credentials or external service. The research replication requires no daily forecast command.

We registered the question about [optimizer stopping](stop-impact.md) before evaluation. The [transfer decomposition](transfer-cost.md) came later. The commands below apply to a clean, separate copy of the outputs for these stages, with all prerequisites frozen. Check the files in the version directory and the results of earlier stages before regenerating outputs. Investigate any mismatch in the identifier of a rebuilt binary. Use archived binaries to reproduce the historical trial. The chain contains successive versions of files such as `formal/Formal.lean`. Use `verify.py --frozen` for the historical manifests. The current working file cannot match every version.

```bash
set -Ceu
d=data/cache/r35/stop51
r=research/2026-12-29
py=data/cache/pesquisa/venv/bin/python
rtk proxy mkdir "$d"
rtk proxy rustc --edition 2021 --test -Dwarnings -Copt-level=2 "$r/stop_impact.rs" -o "$d/check"
rtk proxy "$d/check" --test-threads=1
rtk proxy rustc --edition 2021 -Dwarnings -Copt-level=3 "$r/stop_impact.rs" -o "$d/measure"
rtk proxy "$py" -I -B "$r/stop_check.py" simulated
rtk proxy "$py" -I -B "$r/test_stop_impact.py"
rtk proxy rustc --edition 2021 --test -Dwarnings -Copt-level=2 "$r/transfer_cost.rs" -o "$d/cost-tests"
rtk proxy "$d/cost-tests" --test-threads=1
rtk proxy rustc --edition 2021 -Dwarnings -Copt-level=3 "$r/transfer_cost.rs" -o "$d/transfer"
rtk proxy "$py" -I -B "$r/transfer_check.py" simulated
```

For the open study, run `rtk proxy "$py" -I -B "$r/stop_check.py" separated` and `rtk proxy "$py" -I -B "$r/transfer_check.py" separated` in that order after both H51 decisions. Reference artifacts appear in `stopping-method`, `h51-stopping`, `transfer-cost-method`, and `h51-cost`. These methods select no alternative weather model weight.

## Reproduce the three notes

The signal studies [I](informacao.md), [II](confianca.md), and [III](aviso-escala.md) use constructions independent of weather observations. Run from the root of a code copy that lacks the results directory below. The programs use paths relative to their source files, so preserve the project layout, including `src/models/numeric.rs`. The existing results directory is protected against overwriting. To isolate the three analyses, copy no data files. The HTML test requires Node.js.

```bash
set -Ceu
r=research/2026-12-29
d=data/cache/r35/information-value
rtk proxy mkdir -p data/cache/r35
rtk proxy mkdir "$d"
for spec in signal_value:example confidence_value:confidence scale_warning:scale
do
    src="$r/${spec%:*}.rs"
    name="${spec#*:}"
    rtk proxy rustc --edition 2021 -Dwarnings -Coverflow-checks=yes -Copt-level=1 --test "$src" -o "$d/$name-tests"
    rtk proxy "$d/$name-tests" --test-threads=1
    rtk proxy rustc --edition 2021 -Dwarnings -Coverflow-checks=yes -Copt-level=1 "$src" -o "$d/$name"
    rtk proxy "$d/$name" > "$d/$name.csv"
done
rtk proxy python3 -I -B "$r/audit_signal.py"
rtk proxy python3 -I -B "$r/audit_confidence.py"
rtk proxy python3 -I -B "$r/audit_scale.py"
rtk proxy python3 -I -B "$r/sinais.py" "$d/site"
rtk proxy node "$r/teste_sinais.cjs" "$d/site/Sinais.html"
```

Expect 16 Rust tests, 941 tables in the first audit, 427 combinations in the second, 1,050 cases with 210 direct integrations in the third, and 227 visible positions in the simulator. Check against the `information-one`, `information-two`, and `information-scale` manifests. In the [formal guide](../../formal/README.md), look for `SignalValue`, `SignalRisk`, and `ScaleWarning`. To verify the full set, run `rtk proxy lake build Formal` and `rtk proxy lake env lean Axioms.lean` in `formal` with the local versions of Lean and Mathlib. Agreement on the calculations establishes no weather forecasting result.

## Verify the reader package

The build for the study in [Inicio.html](../../docs/estudos/2026-12-29/Inicio.html) verifies sources against digests from the three generators and checks rows by week and the 40 criteria against the second decision. The `verify` option compares every file byte for byte, including the packages and both ZIP archives, without writing anything. On another computer that received only the archive, extract it and run the second verification command against the extracted directory.

```bash
out=docs/estudos/2026-12-29
rtk proxy python3 -I -B research/2026-12-29/entrega.py verify "$out"
(cd "$out" && rtk proxy sha256sum -c SHA256SUMS)
```

To generate a **new** reader package from local aggregates, the original version used Python with WeasyPrint for the PDF and isolated Python for the remaining files. PDF metadata and installed fonts can vary between runs. Check the page count and headings in the log. The three manifests identify the bytes used in that edition.

```bash
set -eu
umask 077
out="$(rtk proxy mktemp -d)/estudo"
r=research/2026-12-29
rtk proxy python3 -I -B "$r/package_flux.py"
rtk proxy python3 -I -B "$r/package_audit.py"
rtk proxy python3 -B "$r/relatorio.py" final "$out"
rtk proxy python3 -I -B "$r/painel.py" final "$out"
rtk proxy python3 -I -B "$r/sinais.py" "$out"
rtk proxy node "$r/teste_sinais.cjs" "$out/Sinais.html"
rtk proxy python3 -I -B "$r/entrega.py" create "$out"
rtk proxy python3 -I -B "$r/entrega.py" verify "$out"
```

The English report has 42 numbered sections, a cover and a table of contents. The section numbers match the HTML anchors. Add two to a section number to find the corresponding PDF page.

The reader ZIP contains aggregate results, HTML, PDF, input identifiers, both libraries, and the signal lab. The extracted folder includes a `SHA256SUMS` file for verifying the other 14 files. The list excludes the outer ZIP and the digest list itself. The private backup separately preserves the scientific material, including weights and code versions. Only the first folder is needed to read the results. The signal lab can be extracted separately and comes with its own guide.
