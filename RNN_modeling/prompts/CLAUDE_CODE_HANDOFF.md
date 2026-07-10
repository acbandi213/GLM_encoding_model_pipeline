# Claude Code handoff — RNN coupling model (session 2026-07-09/10)

Work in `RNN_modeling/` inside the `GLM_encoding_model` repo, git branch
`rnn-recurrence-model`. Same rules as before: **core logic in `.py` classes, thin
notebooks, import the GLM pipeline (never fork it), small commits, surface
assumptions, ask before any RNN training run over a few minutes.** Read
`prompts/PPC_RNN_recurrence_model_PLAN.md`, `prompts/RESULTS_SUMMARY.md`, and the
memory files (`rnn-modeling-subproject`, `rnn-coupling-result`) for background.
**Nothing this session was committed** — review the diff and commit when you're happy.

---

## THE HEADLINE: the model now reproduces the core biological coupling finding

Real data (Akhil's Fig): coupling gain ΔFDE(coupling−base) to the **whole population,
target excluded from the PCA**, plotted vs **|CPI|**, has a **NEGATIVE slope
r≈−0.27** → **CD neurons are LESS coupled than CI** (CI = the coupled backbone).
Reproducing this is THE success criterion of the whole modeling experiment.

- The original latent net **FAILED** it: slope **+0.55** (CD *more* coupled).
- After the fixes below the enriched net **PASSES**: slope **−0.13** (right sign),
  CI coupling 0.42 > CD 0.34, base-FDE CI 0.20 ≈ CD 0.18, with a genuine two-sided
  CD population (13 visual-CD + 15 audio-CD) and matched behavior (0.80 steady acc).
  Checkpoint `results/checkpoints/enriched_g1.2_s1_cgp.pt`; plot
  `report/fig_coupling_enriched_g1.2_s1_cgp.png`; regenerate with
  `python RNN_modeling/analysis/run_enriched.py --seed 1`.

### Why it was broken and how it was fixed (the mechanism — don't re-derive)
Model CD units were **behaviorally impoverished**: base-GLM FDE CD=0.12 << CI=0.22,
because they only encoded a per-trial **context/belief DC offset** the GLM can't
capture. That unmodeled, population-wide signal **leaked into the coupling term**, so
context-encoding (CD) units read as over-coupled. It was NOT trial imbalance (a
balanced context×choice×outcome battery didn't fix it) and NOT recurrence level.
The fix is the §2.2 redesign:
1. **`rnn/task_enriched.py` — within-trial two-segment rollout**: approach (evidence
   accumulates + corridor navigation + bell velocity) → commit turn L/R → choice-
   conditioned ARM navigation + OUTCOME. Gives every unit rich GLM-readable behavior
   (position, velocity, choice×position, outcome) so the base GLM regresses it out.
   This ALSO solved the audio-CD problem (two-sided CD in one net).
2. **context-gated place fields** (`context_gated_place=True`): two approach corridor
   banks, only the current context's bank active → CD units are place cells in ONE
   context only (remapping), genuinely SILENT in the other. GLM predicts ~0 there (no
   residual) → they carry LOW coupling. THIS flipped the slope negative.

---

## Standard READOUT HYGIENE established this session (apply everywhere)
1. **Coupling PCA must EXCLUDE the target neuron.** Use
   `core.session_pipeline.subpop_coupling_gain_loo` (per-target leave-one-out) or
   `add_coupling_predictor(..., exclude_col=i)`. The naive shared-PCA self-inclusion
   fabricated a 5× backbone/periphery "double dissociation" that COLLAPSES under LOO
   (CI arm 5.4×→0.82×). This affects the REAL-data model too:
   `models/unisensory/GLM_all_ctx_cpl_subpop.py` (warned in its docstring); the
   corrected real-data driver is `models/unisensory/GLM_subpop_coupling_loo.py` —
   **Akhil should re-run the real Fig-4 backbone numbers with it.**
2. **Balanced battery**: equal counts per context×choice×outcome via
   `readout.export_latent.balance_trials(gdd, keys=('context','choice','outcome'))`.
3. **≥16 export streams** — 8 streams gave a 64% visual imbalance that biased CD
   identification (small-sample artifact, not systematic).

---

## Phase 1 hardening (DONE, regression-locked) — `analysis/phase1_hardening.py`
Methods added to `readout/glm_readout.py`, panels in notebook 04, test in
`tests/test_phase1_regression.py`:
- §1.1 `block_coupling` (raw, self-inclusive — kept for regression) + **`block_coupling_loo`**
  (leakage-corrected; the real one). Raw 5.4×/4.9× → LOO 0.82×/1.36× (collapses).
- §1.2 `validate_coupling_lesion`: nested gain vs canonical `network_pc` lesion,
  r=0.972 (partial 0.82 controlling shared FDE), BA bias +0.004±0.036. Nested gain OK.
- §1.3 `weak_vs_strong_cd`: 7 weak + 1 marginal remap (0 CV-robust) on the old net.
- §1.4 `hidden_dimensionality`: recurrent PR 17.4 < ff 26.7 (de-noising-specific, 1 seed).
- `global_coupling_loo`: the CI-vs-CD / slope-vs-|CPI| test used above.
Adversarial audit (5 agents) validated all of this and caught the §1.1 leakage.

---

## Files created/modified this session (the map)
**Pipeline (`core/session_pipeline.py`)**: `subpop_coupling_gain_loo`, `exclude_col`
on `add_coupling_predictor`/`_make_pc_lag_features`, `audio_start_position` param on
`generate_predictors`, leakage warnings on `add_subpop_coupling_predictors`.
**Readout (`readout/glm_readout.py`)**: block_coupling(_loo), validate_coupling_lesion,
weak_vs_strong_cd, dimensionality, hidden_dimensionality, global_coupling_loo;
ReadoutConfig.audio_start_position (default 0 for RNN).
**§2.2 enriched**: `rnn/task_enriched.py`, `rnn/train_enriched.py`,
`readout/export_enriched.py`, `analysis/run_enriched.py`.
**Real data**: `models/unisensory/GLM_subpop_coupling_loo.py` (new corrected driver);
warning added to `models/unisensory/GLM_all_ctx_cpl_subpop.py`.
**Symmetric cue** (`rnn/task_latent.py`): signed cue → two one-hot channels
`cue_visual`/`cue_audio`. ⚠️ **This broke v1 latent checkpoints** (n_inputs 14→15) —
they can't be re-exported under current code (their saved pkls remain valid). Enriched
task is 37-input.
**Analysis drivers**: `analysis/{test_couplings, test_balance, sweep_coupling,
sweep_audio_cd, rerun_readout, make_coupling_plot, inject_phase1_report,
retrain_symcue}.py`. **Tests**: `tests/test_phase1_regression.py`.
**Docs**: `README.md` (Phase 1 section), `report/rnn_results_report.html` (Phase 1
panel), `report/results_2026-07-09_leakage_audio.html` (published Artifact:
https://claude.ai/code/artifact/23f3b882-f8f2-4ba6-8074-deb44e8077fc), figures
`report/fig_phase1_*.png`, `report/fig_coupling_*.png`, `report/audio_cd metrics csvs`.
**Memory**: `rnn-coupling-result.md`, `results-doc-preference.md`, updated
`rnn-modeling-subproject.md`.

---

## NEXT STEPS (priority order)
1. **Strengthen the slope toward −0.27** (currently −0.13, ~half magnitude; a bump
   remains at |CPI|≈1 from residual belief-gated CD units). Levers in
   `rnn/task_enriched.py`: stronger `place_field_gain`, and/or add a small training
   penalty on non-preferred-context activity so extreme-CPI units go fully silent
   (place-gated, not belief-gated). Iterate `run_enriched.py`, watch the slope.
2. **Multiple seeds** (5–10) → mean±SEM on slope, CD counts, base FDE. Turns the
   single run into a result. (Config knobs already in `run_enriched.py --seed`.)
3. **Feedforward control** on the enriched task (`run_enriched.py --recurrent 0`):
   confirm it gives ~no coupling structure (the negative control).
4. **M3 recurrence sweep** on the enriched net — now that the readout reproduces the
   finding, sweep L1(`W_rec`) / spectral gain `g` × seeds; at each point compute the
   coupling slope, CI/CD fractions, dimensionality. Tests Kong's prediction that the
   backbone/periphery architecture strengthens with recurrence. `analysis/sweep_coupling.py`
   is a starting scaffold (add the enriched task + LOO + per-g slope).
5. **Update the results doc** (Akhil wants a question→method→result+figures doc EVERY
   round — see `results-doc-preference` memory). Cover: leakage fix, two-sided CD,
   coupling reproduced. `analysis/inject_phase1_report.py` shows the pattern.

## Gotchas / environment
- Coupling is **directional evidence** (model magnitudes inflated vs data ~0.06–0.09),
  never a quantitative anchor — state this wherever coupling is reported.
- Timing: RNN train ~4 min (1200 iters), export+base+coupling ~4 min, global LOO
  (~45 single-unit fits) ~10 min. Run heavy things in the background.
- No GPU / external drive needed. `BASE_DATA_PATH` is monkeypatched to
  `RNN_modeling/results`, `mouse_ID='RNN'`; each net's readout lives under
  `results/RNN/<date>/`.
- `torch.set_num_threads(6)`; `Date.now`/`random` fine in scripts (only workflow
  scripts forbid them).
- Stray sweep checkpoints may exist under `results/checkpoints/` (`cpl_*`, `acd_*`) —
  harmless, delete if you like.
