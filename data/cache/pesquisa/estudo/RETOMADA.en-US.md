# Status as of 12/29/2026 UTC · Study closed without publication

[Local home page](../../../../docs/estudos/2026-12-29/Inicio.html) · [Results](../../../../research/2026-12-29/RESULTADOS.md) · [The value of a weak signal](../../../../research/2026-12-29/VALOR_DO_SINAL.md) · [Reproduction](../../../../research/2026-12-29/REPRODUCAO.md).

This section supersedes the earlier stopping points below. The earlier text remains available for historical reference. Do not repeat training, trials, or model selection on known days. The latest execution log is at the end of `data/cache/r35/session.md` relative to the project root. A Git comparison at 18:37 UTC found 18 automated results commits on the remote beyond 2202a6d. The local origin/main reference was two commits behind. No integration or publication took place.

- H35, H48, and H51 are complete. J1 is the demanding historical benchmark. H48 with a nominal delay is the direct baseline for evaluating H51 in 14 cities. H51 met 8 of 40 requirements. It lost 0.359% on MAE and 0.314% on CRPS. Both metrics improved in five cities and three weeks. No model was adopted. The analysis excluded the confirmation and vault data.
- The linear gain over the logistic pilot persisted, but it covered only 55.3% of the quadratic cost in subsequent weeks. A fixed reduction in intensity along the same direction would have been insufficient to beat H48. A synthetic demonstration illustrates the warning without directional information. It has yet to undergo a weather test.
- A possible next question, to specify **before** obtaining any new evaluation data. Does disagreement between the H48 and H51 medians, measured in units of H48 uncertainty, predict where increasing uncertainty helps? Keep the median fixed. Compare against the same intervention weight at random, constant calibration, H48's own information, and disagreement among global models. Account for bad weeks, provider changes, delays, failures, and every issuance.
- The first empirical requirement is to retain initial arrival times, versions, missing sources, and forecasts still awaiting a verification reading. Do not substitute a nominal lead time for an actual arrival. This record releases no new reserved period.
- The study uses Rust, the mathematical audit uses Lean, and Python serves as an independent check. The research libraries are probability-flux 0.6.0 and forecast-audit 0.2.0. The weather study used the original frozen version. Keep the [private guide](../../../../docs/metodologia/README.md) as an advisory reference for validation and controls. PROTOCOL.md, PROTOCOL.sha256, and ledger.jsonl record the checks. The 951 entries include failures and diagnostics.
- Local copies of inputs, frozen versions, and a private copy of the study are in `~/Backups/RustWeatherML/20261229T0055Z`. Verification compares the archived file against the version that existed at the relevant time.

---

## Previous stopping points · Historical record preserved

# Stop point, 2026-12-27 evening (usage limit reached)

**Done today**
- E2 (training through the second memory) scored by the registered rule: not adopted (pair against J1 -0.001 % [-0.106; +0.103]).
- L1 (149 against 64 alike hours): year 1 +0.003 % [-0.004; +0.009], year 2 +0.016 % [+0.010; +0.023]; the bar was 0.10 %, so 64 stays. Still to be written in the next amendment. Logs: `s19/l1_y1.log`, `s19/l1_y2.log`.
- Literature: 6 fronts and 2 sceptics finished (journal of workflow wf_acb0bb85-908; texts in the scratchpad `art_0..7.txt`). Corrections by the sceptics: a frozen likeness memory gives 0.0 %, not +0.08 %; the 12 % for wind by likeness could not be opened; the prior of a fading memory must be put back at every step (check that ours does).
- Rust: `src/training/pipeline.rs`, `src/training/evaluate.rs` and `src/bin/train.rs` written again around the from-scratch model (rehearsal, final networks, replay of the hold-out exactly like the forecast job, finished networks kept in `data/cache/networks/` under a fingerprint). `tests/daily.rs` and `tests/forecast.rs` adapted. The three rounded likeness constants are corrected.

**State of the tests**: everything passes with and without `--features train`, except `tomorrows_range_comes_from_the_errors_of_past_days` in `tests/forecast.rs` (see the next section of this file or run it).

**Not done yet, in this order**
1. That failing test: decide whether the expectation or the code is wrong.
2. First full run of the training program, on open data only: `cargo run --release --features train --bin train -- --offline --judge-only --end 2026-01-31 --holdout-days 126`. Nothing after 2026-01-31 may be scored before the recipe is frozen. The program has compiled but has never been run.
3. Compare with the Python reference (J3/J1 numbers), then checks L2, L4, L5, L6, pruned likeness, 150 against 200 days, optimism of the networks.
4. Delete `.github/workflows/retrain.yml` (training is local now), README and metrics text, `cargo fmt`, clippy.
5. Lean: `Slopes.lean`, theorems of the second memory, imports of `Formal.lean`, `Axioms.lean`, README.
6. Amendment with arms and statistics, freeze the recipe, confirmation once, vault once; promote only if better.

---

# Pause requested by the user on 2026-12-24 at 23:07 local time. Everything stopped, including 2 workflows, 8 tasks, and 9 stand-alone agent processes. GPU available.
Do not resume training, GPU use, or collection unless the user asks. Give notice before using the GPU again.

## Completed during exploration, with nothing confirmed on reserved data
Still in contention are H-A8 (hierarchical filter), H-A13 (shrinkage with lead time), H-B1 (average with v3, 1 seed), H-V1 (dew point, wind, gust, direction), H-W1, H-W3, H-A5 (days to parity), H-I1 (error scale), H-P3 (daily predictability), and H-N1 (network + trees, 3 seeds).
Rejected were strong H-A1, H-A9, H-A10, H-A11, pressure in the filter, H-R2 (only 1 seed summarized, r_s2 ready), and the previous run. Online aggregation gave ~0 (1 of 6 variants at +0.5%, suggesting selection).
Pool + other cities at a fixed lead time (UPC) fails to beat the shrunken pool alone (UP_enc), with 0.8343/0.9217/1.0102 versus 0.8292/0.9161/1.0049.

## Interrupted work and how to resume (from estudo/, ../venv/bin/python -I -u ...)
- s4/arvores_pool.py ZP 1 (negative control) and SPC 1, then s4/resumo_pool.py, seeds 2 and 3 of UP and PRE=1 UP, and s4/encolhe_teste.py UP
- s4/arvores_fold.py 1 regression | 1 regression_l1 (H-A12, H-L3, entire regions held out)
- s5/arvores_var.py dew 1 | temp 1 (ws, u, v ready)
- s6/chuva.py 3, s6/resumo.py, s6/chuva_fora.py 1..3 (H-R3, never started), s6/quantidade.py 1 (H-R1, exceeded the 115 s timeout I set)
- s7/rede_pool.py temp fold 1 (H-N2, CPU only, never started)
- Workflow wf_b5eaf1ad-0f3 (predictability p1, intervals i1, learning l1, neighbors o1). Partial results are in the ledger. Pending items include neighbors, the Lyapunov variance control (1 of 8 series), the teacher with access to the future (H-L1), intervals at a new station (H-I2), and the 4 reviewers tasked with refuting the findings.
- Workflow wf_73c10fcc-872 still needs the evaluation perspective and the adversarial review.
- Data collection (from codigo/). POOL=1 rodadas.py (1,932 of ~3,010 files, **do this first** because the archive deletes runs older than 3 months and this is the only time-sensitive collection), previas.py rajada_a (44 of 84),pool_t,pool_f,umidade_a,fisica_ec,fisica_gfs,longo_t,longo_p,longo_v,pressao,nuvem_m
- dados/explora_ms = exploration with all wind data in m/s. The old explora still has I_ws and I_gust in km/h.

# Where to resume (2026-12-25 13:00 UTC; English from here on)
**Runs without Claude** (local queues, one GPU job at a time, thermal brake on; every finished run leaves a marker in .feito/ and a line in its log):
lead_fora_1, pre_cid_base_1, cid_sem_1, abl_{meia,linear,grande}_1, ma_longo_1, cru_longo_1, var_{sum,rates,mae,phys}_1, ma_{ws,dew,gust,u,v}_1, raw_lead_seen_1. CPU: absolute-error trees (fila2.sh), forecast-run collector, API queue.
**Score when they finish**
* s11/compare_pool.py temp new:sum:1 / new:rates:1 / new:mae:1 / new:phys:1 against old:base:1 (H-M15, H-M16 against new:sum, H-M17, H-P2 against new:sum; rules in Amendments 13-14). Placebo of the physical columns only if the gain is >= 0.15 %.
* s8/resumo_cid.py cru_temp lead_visto 1 against s8/resumo_cid.py temp lead_visto 1 (H-M18, Amendment 15). First reading that matters for production: the raw version needs only fields the live system already downloads.
* s8/resumo_cid.py temp lead_fora 1 and temp base 1 with the lead factors (H-M6, H-M7, H-M8); s8/compara_ma.py for the ablations (H-M10..12), longer training (H-M13, H-M14) and the other variables against arvl1 (H-M5).
**Read so far today**: raw inputs, cities never seen, days 1-3, 1 seed: tie with v3 (+0.00 % [-0.62; 0.62]), +1.81 % over the trees, half-half blend with v3 +1.85 % [1.53; 2.17]. H-R3 (rain at a city never seen): loses 1.33 % Brier (Brazil 2.36 %) to the model that saw the city, limit was 4 %: survives.
**Agents**: the four skeptics + judge (run wf_a75c4f0d-fcb) were stopped on purpose at the start to save quota: launch again from their script. Second Lean audit (wf_9027abd1-a54) and research synthesis (wf_214bef64-2f9) were left running; if they died, resume them with the same run ids.
**Next**: fix the prose of formal/ with both audits, import Evidence and Exact in Formal.lean, `prova build`, run tests/lean_reference.rs; freeze the recipe; confirm once; vault once; port to Rust.
**Update 13:10 UTC (usage limit reached)**: research workflow wf_214bef64-2f9 finished; full result copied to s11/research_synthesis.json (key result -> sintese: checked claims, novelty claim, must cite, eight ranked experiments, inputs, not worth it). NOT READ YET: read it first. First Lean audit copied to s9/audit1.json. H-M6 seed 1 (cities never seen, lead known): .8108/.8997/.9895 = tie with v3 (+0.02 %), +1.83 % over the trees, half-half with v3 +2.18 %; still to compare with the lead-shrunk version (needs pre_cid_base_1). Second Lean audit still running at this time: if it has no result, resume run wf_9027abd1-a54 (its files are in s9/Auditor2).
**H-M18 survives (seed 1, scored 13:24 UTC with s11/compare_cities.py)**: raw inputs with the lead known, cities in training: .8006/.8839/.9731, +1.57 % [0.96; 2.19] over v3 alone; half-half with v3 .7973/.8746/.9607, +2.49 % [2.18; 2.81] (Brazil +1.88 % [1.33; 2.43]). Against the version on the filter: alone +0.19 % (tie); in the blend -0.27 % [-0.47; -0.07], inside the registered limit (0.5 %, interval end below 1 %). By the cost-benefit rule the raw version is the production candidate: no filter, no pool prior, no trees of its own, no new API field. Next: seeds 2-3, then the variants of Amendment 13 on the raw table.
**Second Lean audit finished (13:37 UTC)**, saved in s9/audit2.json (problems + honest_claims per theorem). All theorems proved, statements unchanged, standard axioms only, 129 exact comparisons with independent Python agree. To do, in order:
1. Formal.lean must import Evidence and Exact, then `prova build`, then tests/lean_reference.rs (they were never compiled in the project folder).
2. CORRECTION: the certified numbers printed by s8/garantia.py for the exploration year are NOT guarantees (the model was designed on that year, four comparisons, c chosen there). A guarantee starts only on live days after the models, c and the start date are frozen.
3. With leads of 1-3 days the proved statement is about the gain expected on the eve of each day, not at issue time (counterexample proved: Audit.at_issue_reading_is_false). Either word it that way or adopt the corrected constant (d+1) log((d+1)/alpha) (Audit.lowerBound_valid_issued): 12.3 for d = 2, 17.6 for d = 3 instead of 3.
4. Add Audit.promotion_rarely_wrong (covers a model that was better and then got worse), print the number of days with disagreement above c, reject zero denominators and negative weights in Reference.lean.
5. Live scoreboard: fixed start, one entry per observation day, no rolling window; "not certified" is not "not better".

## Update 2026-12-25 12:28 local
* Verdicts are in PROTOCOL.md, Amendments 16-19. New scripts are in English: s11/ (pool and cities), s15/ (wind from symmetry), s16/ (teacher that sees the future), confirm/ (the single confirmation: build_inputs.py, run_v3.py, score.py; the training step is s11/lead_cities.py with tier rehearsal or confirm).
* Candidate for the confirmation: raw inputs + nine plain history columns, lead known, cities in training, 1800 steps, exact variance, averaged half and half with v3. Queue 13a trains it (labels raw_plain and raw_plain_extra), queue 14 the wind model, queue 15 the teacher.
* 80 % intervals (s11/score_intervals.py, 1 seed): the new weather-dependent spread around the average lowers the interval score by 7.0 % [6.5; 7.6] against the fixed bands of v3 (Brazil 7.5 % [6.3; 8.7]), narrower and with 80-81 % coverage.
* Workflows running: skeptics (wf_00858c63-b44), Lean polish (wf_5c95a26d-b07), physics round two (wf_366f5e64-16d), wind axioms in Lean (wf_7af40893-444). If they are gone, resume them from their script files.
* The Rust network now uses the exact variance (src/models/master.rs, fixture rewritten by s11/make_fixture.py).
* Next: read the skeptics' ruling, decide H-M19, wind and teacher; 3 seeds of the candidate; rehearse confirm/ on open data; freeze recipe.json; one confirmation; then Rust integration.

# STOP POINT 2026-12-25 13:35 local (read this first)
**What happened.** At 13:25 `leanchecker`, started by an auditor agent outside pesquisa.slice, took 19 GB; the kernel closed the desktop app and with it every background job and four agent workflows. Nothing on disk was lost.
**Memory rule.** pesquisa.slice now has MemoryMax=14G and MemorySwapMax=512M for all jobs together (runtime setting: set it again after a reboot, `systemctl --user set-property --runtime pesquisa.slice MemoryMax=14G MemorySwapMax=512M`). Every Lean, cargo and Python program goes through `codigo/roda` or `codigo/prova`, also when an agent starts it. Never run `leanchecker` on the whole of Mathlib. At most two or three agents that run programs at the same time.
**Running.** User unit `pesquisa-fila` = `with_brake.sh gpu_queue17.sh` (thermal brake + queue), log `queue17.log`; it survives the app and ends alone. Pause/continue: `systemctl --user freeze pesquisa.slice` / `thaw`. Stop: `systemctl --user stop pesquisa-fila`. Order: raw_cities (H-M22), raw_refresh (H-M23), raw_live (H-M24), wind symmetric/free (H-W4, H-W5), teacher (H-L1), extra stations (H-M19).
**Not running, start again:** API downloads, only after 2026-12-26 00:04 UTC: `cd codigo; ./roda cpu ../venv/bin/python -u -I previas.py pool_t,pool_f,rajada_a,umidade_a,fisica_ec,fisica_gfs,longo_t,longo_p,longo_v,pressao,nuvem_m`. Retry of 3 run files: `POOL=1 ./roda cpu ../venv/bin/python -u -I rodadas.py ...`.
**Score when the queue ends** (rules in Amendments 18-23): `s11/compare_cities.py raw_plain:1+v3 raw_cities:1+v3 raw_plain:1+v3 raw_live:1+v3 raw_plain:1+v3 raw_refresh:1+v3 raw_plain:1+v3 raw_plain_extra:1+v3` (raw_refresh has no block 1: compare on blocks 2 and 3 only), `s15/score_wind.py symmetric 1 free 1`, `s11/compare_pool.py cru_temp new:plain:1 new:teacher:1`.
**Verdict already registered.** H-M20 rejected (Amendment 23): one memory per LEAD. So `src/features/raw.rs`, `tests/raw.rs`, `tests/fixtures/raw.json` must go back to one error series per lead (old copies: scratchpad raw.before.rs, raw_test.before.rs, raw.before.json); weather in the past follows the verdict of H-M24. `src/models/workshop.rs` then needs one memory per lead, and `src/production/live.rs` must download archived days 1, 2 and 3.
**Rust, half way through a test-first step.** `tests/forecast.rs` and `tests/workshop.rs` already ask for `workshop::{enrol, Workshop}` and `Bundle.workshop: Option<Workshop>` (blend: networks together count as much as the trees, spread = root mean square of the spreads); not written yet, so these two test files do not compile. The 6 earlier tests of tests/workshop.rs passed before that edit.
**Agents.** Finished parts are in the journals: wf_5c95a26d-b07 (evidence files of formal/ done; station files edited but unaudited; `Formal.lean` must import every module; run `prova build`, axioms, Rust test), wf_366f5e64-16d (symmetry ideas done), wf_7af40893-444 (literature and Lean author of the wind done; audit missing). To run again: skeptics before the confirmation (wf_00858c63-b44: leakage, statistics, simpler, production), auditors of formal/ and of the wind, ideas on surface layer, dynamics and filtering. Their transcripts hold partial notes.
**Rehearsal of the confirmation.** v3 by `confirm/run_v3.py` gives MAE .8149/.8821/.9622 against .8146/.8807/.9612 as studied (same score, other block length); 5 seeds are affordable on the processor.

# STOP POINT 2026-12-25 14:20 local (newer than the one above)
Queue 17 ended 14:12; every verdict is in Amendment 24. Recipe for the confirmation = label `raw_live`. Running: unit `pesquisa-fila` with gpu_queue18.sh (seeds 2 and 3, log queue18.log, about 15 minutes). Next: score 3 seeds (`compare_cities.py v3 raw_live:1,2,3+v3 ...`, `score_intervals.py raw_live 1,2,3`, `daily_extremes.py raw_live 1,2,3`), H-I1, confirm/build_inputs.py must learn the `live` view, rehearsal, the four reviews, recipe.json, confirmation.
Rust: raw.rs keeps the weather rule it has now (issue view) and gets back ONE ERROR SERIES PER LEAD; workshop.rs one memory per lead; live.rs downloads archived days 1, 2 and 3; then enrol/Workshop/Bundle.workshop.

# STOP POINT 2026-12-25 14:25 local (newer than the ones above)
Rust, written and tested (31 of 32 new tests passed, the last one was a wrong constant in the test, corrected; whole suite running): `src/features/raw.rs` (weather as known at issue, one error series per lead), `src/models/workshop.rs` (Workshop, enrol, Apprentice with memories [network][lead]), `Bundle.workshop` and `blend` in `src/models/bundle.rs`, blend and band in `src/production/forecast.rs`, archived days 1-3 in `src/production/live.rs`. `workshop: None` in the training pipeline until the confirmation passes.
Confirmation scripts: build_inputs.py writes the `_live` table; rehearsal identical to the studied tables. H-I1 script: `s11/calibrate_band.py raw_live 1,2,3`.
Then: score 3 seeds, H-I1, rehearsal of the new model (`lead_cities.py 1 raw_live "columns='live'" "tier='rehearsal'"` and `confirm/score.py rehearsal raw_live 1 1`), the four reviews (few agents, memory cap), recipe.json, confirmation.
Production design still to build: "eras" = list of (first day, networks) so that every past day is forecast by networks that had not seen it (networks of the study for Feb 2025 - Jan 2026, of the confirmation for Feb - Sep 2026, of the vault until Dec 2026, then the final ones); the daily trees, bands and published scores are fitted on those honest forecasts only (networks look 6-8 % too good on months they were trained on).

# STOP POINT 2026-12-25 14:45 local (newest)
* Queue 18 finished 14:38, card free. Three seeds scored, H-I1 not adopted: Amendments 25, 26 and 27 of PROTOCOL.md hold every number.
* The owner asked for RESEARCH ONLY in this round: mathematics near Lyapunov and Ljung-Box, and whatever helps to create a model from absolute zero; findings first, application in the next round. NO code until the owner says so. Workflow wf_a2728be6-3b5 (five research fronts, two skeptics); results in its journal.jsonl.
* Open, only after the owner's word: one Rust test fails (tests/workshop.rs:154, a_station_that_was_away_forgets_as_if_it_had_been_silent) and `cargo fmt` wants to rewrap src/features/raw.rs; then the reviews and the confirmation. If a new model is to compete, it must be chosen BEFORE the reserved period is opened.
* The interrupted reviewers left their numbers in s12/leakage/*.log (no leak found: inputs and forecasts reproduced, nothing before c+25/c+49/c+73 moves when the future is destroyed) and s12/production/out.
