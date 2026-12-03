# RUNLOG — adapted methods (AM1–AM4)

Prompt: `~/Downloads/claude_code_prompt_adapted_methods_2026-10-11.md`. Machine: Mac Studio M2 Ultra (24 cores, 128 GB).
Environment: `~/anaconda3/envs/runyan_lab_alignment` (Python 3.11.7; numpy 1.26.4, pandas 2.1.4, scipy 1.11.4,
scikit-learn 1.2.2, statsmodels 0.14.0, joblib 1.2.0, matplotlib 3.8.0). Installed for this analysis:
`diptest 0.11.0` (`pip install --no-deps`, nothing else changed). `umap-learn` was not needed (t-SNE from scikit-learn).

Seeds: every generator is `numpy.random.default_rng([20261011, species code, session index in the paper's order, salt…])`
(`lib/subsets.py: rng_for`); cluster-mass sign flips use `[20261011, 77, seed]`. The label / decode split is the
paper's `make_halves(seed=7, mode='interleaved')`.

## Pre-specified choices (fixed 2026-10-11, before any AM result existed)

These are the places where the data or the pipeline differ from what the prompt assumed. Each is the default carried
into the smoke test and is open for change at STOP 1; nothing below was chosen after looking at an AM result.

| # | Prompt | What the data / pipeline are | Choice |
|---|---|---|---|
| 1 | One label half and one decode half | Figure 4 has no single label half: 10 interleaved splits × 2 directions, labels recomputed on each half. | **Canonical split = `make_halves(seed 7)`, labels on half A, readouts on half B.** It is the default split of `setup_population.py` (Fig 3, Fig 7 and FigS3 take the class from its half `'0'`) and one of Figure 4's 20 units. The gate reproduces the audited numbers on all 20 and reports this split beside them. |
| 2 | Cuts TI ≥ 0.644, TD ≤ 0.500 (mouse); 0.570, 0.464 (FEF) | Those are the all-trial quartiles; no decoding analysis uses them. Label-half A quartiles: mouse 0.6442 / 0.4868, FEF 0.5745 / 0.4651. | The pipeline's pooled quartile labels of half A (TI 2,049 / Int 4,090 / TD 2,048 mouse; 281 / 561 / 281 FEF). |
| 3 | Pipeline readout with a regularisation λ | The readout of Figs 4 and 7 is `cd_decode`: class-mean difference, unit norm, midpoint threshold, plain accuracy, no λ, per-task z-score (`zctx`) applied by the caller. | Accuracies (gate, AM2, AM4 axes) use `cd_decode`, batched in closed form over time bins (`lib/readout.py`); it is the same estimator, not an approximation. AM3's weight analysis additionally needs a multivariate readout: L2 logistic, λ = 1/20 in the mean-loss parameterisation (Osako; sklearn C = 20 / n_trials), with λ × 0.1 and × 10. The coding-direction weights are shown beside it. |
| 4 | Across-task readouts "keep the Task 1 intercept"? | The threshold of the training task is kept, but `zctx` centres each task's data on its own mean first, so the task baseline never reaches the readout. | Primary = the pipeline's convention, per task and per time bin (`ztask`), which is also Tafazoli's per-task mean subtraction. Secondary = one z-score per neuron over both tasks and all bins (`zfixed`): the readout applied truly unchanged. Both are reported for the across-task maps. |
| 5 | Mouse decode window −2 to −1 s before turn onset | The TI/TD pipeline's window is `fig3f` (frames 0:60 and 75:120 of the 179-frame array: trial start 0–4 s, ITI start −2…0 s and ≈ 0…+1 s). −2…−1 s is the Figure 2 window. | Labels, snCCGP and the gate: `fig3f` (unchanged). AM3 single-window readouts: `fig3f` primary, −2…−1 s as a second row. Time-local uses (AM1 epochs, AM2 summary window, AM4 axes): −2…−1 s before the turn anchor, as the prompt states. |
| 6 | Mouse turn onset | No turn-onset frame is stored. The paper's "turn onset" (Fig 2) is ITI start = arrival at the arm end (reward on correct trials). The animal enters the turn (maze y > 505) a median of 1.0 s earlier. | **Anchor = ITI start** (so the decode window sits where the paper has it). The turn-entry frame is cached per trial; `run_am2.py --anchor entry` reruns the mouse maps and summary on it (T_min 3.5 s, outputs in `am2_entry/`). AM3 and AM4 run on ITI start only. |
| 7 | T_min = 10th percentile of cue-to-turn duration, rounded down to 0.5 s | Pooled over the 8,273 pipeline trials: cue → ITI start 10th percentile 69 frames (4.60 s); cue → turn entry 55 frames (3.67 s). | T_min = 4.5 s (67 frames) for the ITI-start anchor, 3.5 s (52 frames) for turn entry. `run_inventory.py` asserts both. |
| 8 | 200 ms windows stepped 100 ms (mouse) | Imaging is 15.0 Hz (66.7 ms per frame); 100 ms is not on the frame grid. | 3-frame windows (200 ms) stepped 1 frame (66.7 ms). |
| 9 | "the activity the pipeline uses (prefer deconvolved)" | The pipeline uses dF/F: minus the previous trial's last second, × 100, Gaussian σ = 0.8 frames. Deconvolved activity is 98% zeros at frame resolution. | dF/F (pipeline definition) everywhere; deconvolved is cached and used only as the AM4 Part A timing sensitivity. |
| 10 | FEF target-locked bins from the stored files | Stored binned epochs are movement-locked (25 ms); target-locked bins exist for 4 of 48 probes. | 10-ms counts re-cut from the raw spike trains for five alignments; checked exactly against the pipeline's decode-window and pre-target matrices on every session. |
| 11 | "the target steps to the side opposite the motion" | True for every Monkey Y trial; Monkey S has forward-step trials too (50% in 0136a–0141a, 25% later), stored per trial (`jump`). | Target (step) side = 1 − hemifield only on backward-step trials. AM2 T1 is scored separately on backward-step and forward-step trials; the forward-step trials dissociate target side from movement side inside the pursuit task. |
| 12 | Mouse readouts on correct and error trials together | Yes (pipeline trials include errors). FEF derived data are correct trials only (errors are aborts with no movement). | As the pipeline. AM4 projections use correct trials (primary) and all trials (secondary) in the mouse; FEF is correct-only throughout. |
| 13 | Session counts | Mouse 39 sessions; FEF 26. | Counted per analysis in the results tables; sessions below the paper's floors (8 trials per task × side cell in the decode half, 6 neurons per subset, 12 for whole-group quantities) drop out and are listed. |
| 14 | ePAIRS "exactly as above" (Gaussian null) | The FigS_7 calibration (2026-09-25) found single-Gaussian nulls give false positives on skewed or uneven-variance populations. | Osako's test is run as specified (primary, P2). A copula null with the data's marginals is added as a robustness row, decided now. |

## Phase log

### Phase 0 — inventory (2026-10-11)
`INVENTORY.md`; numbers from `run_inventory.py` (`results/inventory_*.csv`, `results/inventory_summary.json`). T_min
asserted: cue → ITI start 10th percentile 69 frames → 4.5 s; cue → turn entry 54 frames → 3.5 s.

### Phase 1 — gate (2026-10-11, `run_gate.py`, 105 s; `results/gate_table.csv`, `results/gate_summary.json`)
| quantity | mouse target / reproduced | FEF target / reproduced | code path |
|---|---|---|---|
| three-point across TD | 0.548 / 0.5477 | 0.321 / 0.3213 | the notebook's `three_point_job`, 10 splits × 2 directions |
| three-point across random | 0.808 / 0.8081 | 0.580 / 0.5804 | same |
| three-point across TI | 0.908 / 0.9080 | 0.778 / 0.7781 | same |
| three-point n sessions | 35 / 35 | 17 / 17 | same |
| population within, across (Fig 2, all neurons) | 0.90, 0.83 / 0.9044, 0.8286 (40 sessions) | 0.85, 0.63 / 0.8459, 0.6297 | `setup_fig2.py` |
| coding-direction cosine (Fig 2, all neurons) | 0.40 / 0.4023 | 0.14 / 0.1402 | `pg_alignment`, split-half `cos_across` |
| choice-group within, across, cosine | 0.9215, 0.8731, 0.6220 (n = 37), reproduced exactly | 0.8776, 0.6471, 0.2277 (n = 21), reproduced exactly | `cd_decode`, 10 splits × 2 directions |

All audited rows pass at ± 0.01. The Figure 2 rows are all-neuron numbers from a different loader, trial set, window
and normalisation; they are not a code path of the new analyses, so their choice-group equivalents are gated beside them.

This analysis' own path (shared cache → canonical split → `lib/readout.py`):
- with the notebook's neuron draws on split 7, A → B: identical to the notebook's 141 rows (max |difference| 0.0);
- `lib/readout.single` against `cd_decode` on identical data, 63 sessions: max |difference| 0 (cosine 4e-16);
- canonical-split numbers the new analyses inherit (own 50 draws): mouse three-point across TD / random / TI
  0.554 / 0.819 / 0.914 (n = 34), tuning-matched to TD 0.726, group 0.920 / 0.876, cosine 0.636 (n = 37); FEF
  0.311 / 0.609 / 0.809 (n = 13, all Monkey S), tuning-matched to TD 0.708, group 0.885 / 0.644, cosine 0.225 (n = 21).
  One split-direction has fewer sessions than the union over 20 (FEF 13 vs 17).

Source hashes equal the stored ones (setup_population `22e11422e9af6c9a`, Fig4 `35a46a441e324ce1`, setup_fig2
`8e865ddb983ff5cb`, fig2_alignment `698e273b80bc37fc`).

### Phase 2 — shared cache and fast-readout validation (2026-10-11)
- `run_cache.py`: 65 sessions in 712 s at 8 workers (I/O bound on the server; mouse median 31 s per session, FEF median
  77 s, one FEF session 539 s under contention). 3.7 GB in `~/scratch/adapted_methods/cache/`. `results/cache_build.csv`.
- FEF: 10-ms counts equal the pipeline's decode-window and pre-target matrices on all 26 sessions (max difference 0);
  no saturated bins; eye traces complete.
- Mouse: decode-window response rebuilt from the whole-trial signal vs the pipeline's matrix: per-neuron r ≥ 0.9998
  (all 8,187 neurons > 0.99).
- `run_validate.py` (28 s): readout used everywhere = the pipeline readout in closed form (logged: **pipeline readout,
  no approximate fast readout**). FEF: the time-resolved window at t = 0 is the pipeline's decode window (exact), within
  / across / cosine differences 0. Mouse: session-mean within 0.9195 vs 0.9188, across 0.8759 vs 0.8761 (differences
  0.0007 and 0.0003; criterion 0.005), weight correlation ≥ 0.99997 (criterion 0.9). `results/validate_summary.json`.
- The FEF window grid is shifted so that one 100-ms window is centred on the event (the prompt's 100 / 20 ms grid from
  −400 ms has no window on [−50, +50)).

### Phase 3 — smoke test of AM1–AM4 (2026-10-11)
Sessions: mouse IS-2-1L_2025-03-10, KO-5-1L_2026-03-05; FEF 0136a, 0145a. Each analysis was written, reviewed against
the prompt by a second pass (independent recomputation of the smoke numbers from the raw cache; no leakage between
label and decode halves found in any of the four), fixed, and rerun. Final clean rerun, 4 workers, `--overwrite`:

| analysis | wall, smoke | seconds per session (mouse; FEF) | projected full run, 20 workers |
|---|---|---|---|
| AM1 | 38 s | stage 1: 4.0, 1.4; 0.5, 0.8 (cost is in the pooled stage) | 15–25 min (pooled ePAIRS nulls on 8,187 neurons dominate) |
| AM2 | 40 s | 28.4, 11.9; 3.8, 7.4 | about 1 min compute + 1 min statistics |
| AM3 | 90 s | 76.5, 52.3; 18.3, 26.2 | about 3 min |
| AM4 | 41 s | 29.2, 29.1; 15.5, 23.9 | about 2 min |

Total projected: under 35 minutes. No draw count or bin step was cut. The four smoke notebooks build and execute
(`build_notebooks.py --smoke --execute`, written to `~/scratch/adapted_methods/smoke_notebooks/`).

Readout logged per analysis: AM2 and AM4 use the pipeline readout (class-mean difference, closed form over bins);
AM3 uses the L2-logistic readout for weights with the pipeline readout beside it; AM1 uses no readout.

Shared-library changes made after review: windowed covariates are now the mean of the finite frames (`lib/cache.py:
_slide_cov`; the mouse movement traces have NaN in about 3% of frames, clustered before turn onset, and were
zero-filled); `style.stars` returns an empty string for an undefined test.

## Deviations logged after the smoke test (before any full run)

Each of these was decided on 2-session smoke data, synthetic checks or the review, never on a full-run result. Where a
pre-specified quantity changed, both versions are computed and reported.

**Common to AM2 and AM4 Part A — balanced accuracy.** The pipeline scores plain accuracy. With unequal numbers of left
and right trials the midpoint-threshold readout calls the majority side more often, so chance is above 0.5 for the
within-task score (KO-5-1L visual task, 24% right-choice trials: pre-cue within-task accuracy 0.712 plain vs 0.541
balanced; label shuffle 0.639 vs 0.495). Every accuracy that is drawn, cluster-tested or tested against 0.5 is the
mean of the two per-side accuracies; plain accuracy is tabulated beside it. FEF is unaffected (difference ≤ 0.001).
The gate numbers stay plain accuracy, as in the paper.

**AM1.**
1. P2 is read on the copula null as well as Osako's Gaussian null. Checked on synthetic populations with the data's
   mean and covariance and no clusters: Osako's null (Gaussian fitted to the already z-scored matrix, then z-scored
   again) puts them 3.5–8 deg below the null in 19–20 of 20 cases. Osako's row is still reported unchanged as P2, with
   its calibration offset; `P2.calibrated` is the copula version; `verdict_v1` keeps the Gaussian-only reading.
2. Pooled ePAIRS is confounded by session identity (same-session share of the 3 nearest neighbours 0.80 in the mouse
   smoke pool vs 0.57 expected). Added: neighbours restricted to other sessions, the test inside each session against
   that session's own null, and the same-session share. "Supports" requires the departure to hold with other-session
   neighbours or inside sessions.
3. P1 power: the prompt's power (two groups at the TI and TD medians) is reported, and the verdict is read at the
   largest two-group separation compatible with the observed total SD and measurement noise, because the medians of
   the noisy tails overstate the separation. Per-animal power uses each animal's own parameters.
4. P3 thresholds (set here, not by the prompt: within-cluster SD / total SD ≤ 0.7 "line up", ≥ 0.9 "cut across") are
   applied to the ratio corrected for the split-half reliability of snCCGP; the raw reading is `verdict_v1`. Cluster
   composition by session and animal is reported.
5. FEF pursuit epochs of the prompt overlap (early target motion and peri-movement share 75–82 of 100 ms in Monkey S);
   the 16 features stay primary and a 14-feature set without early target motion is added.
6. The FEF 8-direction set is read from `~/scratch/ti_nulls/partb_sessions/fef/` (exact match with the cache checked on
   all 26 sessions); two Monkey Y sessions fail the 5-trial floor for it. The optional noise-correlation check was not
   run. Embedding is t-SNE.

**AM2.**
1. P4 is scored on backward-step trials with pursuit latency > 120 ms (only there is the target opposite to the
   movement); all-trial and target-side versions are exploratory rows.
2. P6: the verdict rests on the pre-specified comparison (across-task accuracy, early cue window vs decode window);
   whether the transfer gap is early is read from the transfer fraction (across − 0.5) / (within − 0.5), because
   within-task accuracy is also low early.
3. The fixed-scale minus per-task z-score difference is tested only where train and test bins match (map diagonal,
   decode-window entry): off the diagonal the fixed scale also leaves the time-varying mean response in.
4. Verdicts have a fifth value, "not decided" (no component significant in either direction); "against" needs
   opposite-sign evidence.
5. Tuning-matched-to-TD sets are nearly one set where the TD tail is the smaller tail (0136a: 6 distinct sets in 50
   draws); reported per session. The optional choice-history extension was not implemented.

**AM3.**
1. **P8 is fixed by construction.** 98% of FEF TD neurons in eligible sessions (269 of 274) have opposite label-half
   preferred sides in the two tasks, so a pooled weight signed by sign(d1 + d2) follows the dominant task and is
   positive mechanically; signed by each task separately it is +x and −x. The row and its rule are kept;
   `leading_verdict` = "not testable". Added before the full run: the weight signed by each task, TD in the
   within-task readouts, and TD against tuning-matched neurons (|weight| and signed weight).
2. In FEF the XOR readout under one z-score over both tasks is largely a saccade-choice readout (saccade tuning at
   movement onset is much stronger; r(|XOR weight|, |saccade weight|) 0.82 and 0.98 for patterns in the smoke
   sessions). Added: accuracy per task, a label-shuffle null, all four readouts with each task z-scored on its own.
3. The stability bootstrap resamples trials within task × side cell and repeats the whole estimator (mean of 20
   balanced subsamples). Activation patterns are computed on each balanced subsample and averaged.
4. Group means (TI, intermediate, TD) need ≥ 6 neurons of that part of the index, so they rest on different numbers of
   sessions (FEF: TI 14, TD 16, both 13); n is printed per group.

**AM4.**
1. P9 onset: the Gaussian-CDF fit covers the rising phase only (first bin to the post-event peak), base fixed at the
   pre-event mean; a half-rise at or before the event, within one bin of the peak, or with R² < 0.5 is not an onset.
   The unconstrained fit returned half-rise times before the event and was biased toward "TD earlier" for transient
   curves. A half-peak crossing is added as a shape-free secondary.
2. P11 compares the own-history gain minus the mean of its own trial-shuffle null. The raw cross-validated gain carries
   an overfitting penalty that differs between directions when the two residuals differ in persistence (two
   independent AR(1) signals gave a raw difference with p = 0.0009 and a corrected one with p = 0.96). Raw is `P11.raw`.
3. FEF residuals remove the mean within movement direction × step type (6 conditions in saccade, 12 in pursuit), not
   within hemifield: a hemifield pools three directions (and two step types), so part of the hemifield residual is a
   stimulus-locked condition mean. Hemifield-only is the `hemifield` variant.
4. P10 stays the signed asymmetry index as pre-specified. The sign of the TD–TI residual correlation is not fixed (3 of
   8 mouse smoke units negative), so leads can cancel in the mean; the sign-corrected index is reported beside it.
5. Part B floors are per task; P10c compares the matched random axis with a size-matched TD subsample of the same
   draw; the Gaussian peak-lag fit is bounded and reported only with R² ≥ 0.5 and the peak inside the lag range;
   own-history lags need ≥ 5 stackable bins (pursuit: up to 90 ms).
6. FEF Part B sessions are all Monkey S, so its confidence intervals are session-level, not hierarchical.

The complete lists are in the module docstrings of `lib/am{1..4}.py` and in `results/am{k}/meta.json` or `summary.json`.

## Open at STOP 1 (decisions for Akhil before the full runs)
1. Mouse anchor: ITI start (default) or turn entry.
2. AM3 window: `fig3f` primary with −2…−1 s as a second row (default), or the reverse.
3. P8: fixed by construction as written. Replace it by "TD |weight| in the pooled readout is lower than in
   tuning-matched neurons" (already computed as an exploratory row), or keep it as "not testable".
4. P10: signed asymmetry index (default) or the sign-corrected one as primary.
5. AM4 FEF residual condition: direction × step type (default) or hemifield.
6. P4: backward-step trials with latency > 120 ms (default) or all pursuit trials scored against target side.
7. Canonical split only (default), or also the reverse direction (labels on B, readouts on A) as a replication.

## Decisions at STOP 1 (Akhil, 2026-10-11, before any full run)
| # | Question | Answer | What was done |
|---|---|---|---|
| 1 | Mouse anchor | "ITI start can be 1 s after turn onset" | Read as: keep ITI start as the anchor, knowing that the animal enters the turn up to about 1 s earlier. Every "turn onset" axis is ITI start; figures say so. The turn-entry rerun of AM2 (`--anchor entry`) is kept as a sensitivity. |
| 2 | Mouse window in AM3 | "−2 to −1 s from turn onset is our choice epoch" | The choice epoch is the primary AM3 window; `fig3f` (the window snCCGP comes from) is the second row. The smoke test had them the other way round; no full-run result existed. |
| 3 | P8 | "sure you can try that out" | P8b added as a primary test: in the pooled readout, FEF TD neurons get a lower mean \|weight\| than tuning-matched neurons outside the TD tail. P8 as written stays in the table, marked fixed by construction. |
| 4 | P10 index | not clear as asked | Pre-specified signed index stays primary; the sign-corrected index is reported beside it and both are explained in plain words in the notebook. |
| 5 | AM4 FEF residual condition | direction × step | as the default |
| 6 | P4 trial set | ok | backward-step trials with pursuit latency > 120 ms |
| 7 | Split | canonical only | seed 7, labels on A, readouts on B |

### Phase 4 — full runs (2026-10-11)
Order run: AM1 → AM3 → AM2 → AM2 (turn-entry anchor, mouse) → AM4. AM3's time-resolved part reads the shared cache,
not AM2's outputs, so it ran together with its single-window part.

| analysis | wall time, 20 workers | sessions run / failed | notes |
|---|---|---|---|
| AM1 | 824 s (per-session stage 37 s; pooled nulls 622 s mouse; mixtures 111 s) | 65 / 0 | pooled over 8,187 mouse and 1,123 macaque neurons |
| AM3 | 231 s | 65 / 0 | 37 mouse and 21 macaque sessions pass the floors |
| AM2 | 125 s (compute 69 s, statistics 48 s) | 65 / 0 | maps: 35 mouse, 21 macaque sessions; subsets 32 and 13 |
| AM2, turn-entry anchor (mouse) | 88 s | 39 / 0 | sensitivity only; outputs in `results/am2_entry/` |
| AM4 | 149 s (compute 110 s) | 65 / 0 | Part B: 36 mouse, 13 macaque sessions (all Monkey S) |

Total 24 minutes. Readout per analysis: AM2 and AM4 the pipeline readout in closed form; AM3 the L2-logistic readout
(λ = 1/20) with the pipeline readout beside it; AM1 none.

### After the full run: independent verification and what changed (2026-10-11)
Each analysis was recomputed by an independent pass, from the shared cache with separate code for at least one primary
test per species and from the per-session checkpoints for the rest. Deterministic quantities agree exactly (index,
split, response profiles, accuracies, onsets); stochastic ones agree within Monte-Carlo error. The reference numbers
of the gate were reproduced through each analysis (mouse 0.920 / 0.876, macaque 0.885 / 0.644; subsets 0.554 / 0.819 /
0.914 and 0.311 / 0.609 / 0.809). **No per-session computation was changed and no compute stage was rerun.** Changes:

- **AM4 verdict words.** A result that is not significant in either direction is now "not decided", not "against"
  (the rule AM2 already used). P11 moved from "against" to "not decided", P10 macaque likewise. No number changed.
- **AM1 additions (exploratory).** 16 refits of the mixture and k = 18–30 beyond the sweep (`cluster_stability.csv`):
  in the mouse BIC is still falling at 15 and is lowest at 27, so there is no preferred number of clusters; the P3
  deciding ratio is 0.902 in the run and 0.883–0.901 over refits (threshold 0.9), so the mouse verdict sits on its
  threshold. Tail stability across trial halves added (`E1.tails`). ePAIRS p values at the floor of 500 null
  populations are printed as "p ≤ 0.004".
- **AM3.** P8b added to the per-animal table; its "by construction" note reworded (not mechanical, but the expected
  outcome if the opposite preferred sides of TD neurons are real).
- **Figures.** Labels and legends fixed in AM1 Figs 1–5, AM2 Figs 2–4 and AM4 Figs 3–5 (overlaps, plain names, colour
  bars attached to the right panels). No plotted value changed.
- **Notebooks.** The text cells of all four notebooks were rewritten in plain language (five-line summary, methods,
  "what is plotted / how to read it / what it shows" before every figure, compact results and verdict tables,
  interpretation). Numbers in the text are read from the result tables when the notebook is built, so a notebook must
  be rebuilt after any rerun (`build_notebooks.py --execute`).
- **Key figures.** `lib/plots_key.py` draws eleven plain panels (one to three per analysis) from the result tables
  into `figures/key/`.

Findings of the verification that qualify a verdict (all in the notebooks and README):
- AM1 P1: the dip test has power only against the most extreme two-group case in the mouse and none in the macaque.
- AM2 P4: underpowered (median 31 trials per session; TD vs TI from 9 sessions of one monkey).
- AM2 P5: carried by forward-step trials (0.641) and not significant on backward-step trials (0.515).
- AM2, not pre-specified: at pursuit onset the saccade-onset readout is 0.20 lower on backward-step than on forward-step
  trials for TI (0.613 vs 0.813) and TD (0.294 vs 0.501) alike (13 Monkey S sessions); the TI − TD difference is the
  same for both step types (0.319, 0.313).
- AM4 P9b: absent in the mouse on deconvolved activity (+0.01 s, n = 14).
- AM4 P10a: p = 0.005 across sessions, but the interval over the 7 mice includes 0, and it is absent with axes
  retrained at every time bin.
- Mouse activity before the cue predicts the coming choice slightly above 0.5 (about 0.53–0.54), probably trial
  history; the macaque value is 0.50.

## AM5 — single-neuron timing of choice selectivity, TD vs TI (added 2026-10-11 at Akhil's request)
Akhil, after the AM4 report: "Do identified TD neurons fire earlier than TI neurons? … within a task we should see if
the TD choice space decodes choice earlier than the TI space. … I need these analyses to be more understandable."
The readout version of this was AM4 Part A (TD set vs TI set within-task onset: no difference). AM5 asks the same
question neuron by neuron, without a readout. **Fixed before any AM5 result:**
- Signal: per neuron, activity on its preferred side minus the other side at every time step (preferred side from the
  label half, measured on the decode half), in units of the neuron's own SD; group curve = mean over the neurons of a tail.
- Latency: the time a curve reaches half of its own peak (start of the last stretch above half that runs up to the peak).
- **Primary test:** latency of the TD curve minus latency of the TI curve, equal numbers of neurons in the two sets
  (20 draws), aligned to cue onset (mouse) or target onset (macaque), inside each task, averaged over the two tasks;
  sessions where both curves beat a label-shuffle null; paired Wilcoxon across sessions, hierarchical bootstrap.
  Prediction if task-specific information comes first: TD earlier (difference below 0).
- Beside it (exploratory): all neurons of each tail; TD–TI pairs matched for tuning strength; each neuron's own latency
  (session medians); a version whose sign is free at every time step; the response itself regardless of side; alignment
  to movement / turn onset; two halves of TI as a check that the estimator returns 0 for one ensemble.
