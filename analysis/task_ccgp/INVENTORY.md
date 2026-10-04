# Inventory — task identity and CCGP(task) in TI vs TD neurons (Phase 0)

Written 2026-10-04 on the laptop (8 cores, 16 GB), server mounted at `/Volumes/Akhil Data` (SMB, **3.6 MB/s today**; it
was about 14 MB/s on 2026-10-03). Session store: `~/scratch/ti_td_profile/store/` (built 2026-10-03, read only). Paths
are relative to `GLM_encoding_model/`. Tables: `results/inventory_{mouse,fef}_{sessions,cells}.csv`
(`python -m analysis.task_ccgp.run_inventory`; counts only, no decoding). Items that differ from the task prompt are
collected in section 9; results that already existed before this analysis are in section 8.

## 1. Task blocks

A block is a run of one task in time among the pipeline trials (`block` in the store; `ti_td_profile/lib/store.py:block_table`).

| | mouse PPC | macaque FEF |
|---|---|---|
| sessions / animals | 39 / 7 | 26 / 2 (16 S, 10 Y) |
| task blocks per session, median (range) | 4 (2–11) | 2 (2–4) |
| first block | visual 21, audio 18 | saccade 24, pursuit 2 |
| one block of each task (a single switch) | 6 | 23 |
| **≥ 2 blocks of each task** | **20** (IS-2-1L 10, JP-2-1L 5, KA-1-00 2, KO-5-1L 2, KA-2-00 1) | **2** (0145a, 0146a: S P S P) |
| trials per block, typical | 30–100 | saccade 300–400, pursuit 440–1,670 |

- Mouse blocks alternate (`V57 A88 V47 A79`). Sessions also contain congruent blocks between task blocks; the pipeline
  drops them, so an audio → visual transition is usually separated by a dropped block.
- FEF: 23 of 26 sessions are one saccade block followed by one pursuit block (two Y sessions start with pursuit;
  Ya_250522_s399 has one saccade and two pursuit blocks). **Task identity and time are confounded in every FEF session
  except 0145a and 0146a.**
- Block order and trials per block for every session: column `block_order` of the session tables.

## 2. Mouse trials per condition cell (decode half)

Variables: task (visual / audio), turn (L / R), outcome (correct = cue side == turn; `oc` = ±1 on every pipeline trial),
cue side = turn on correct trials and the other side on error trials (`error_trials/lib/trials.py:table`). Stimulus
identity (`Visual_Stim` 0 / 90°, `Audio_Stim`) is in `stim_locked_trials.csv` on the server and agrees with this.
Counts are over the 20 decode halves (10 interleaved splits × 2 directions).

| task | cue | turn | outcome | all trials, median (range) | decode half, median | sessions with < 10 (decode half) |
|---|---|---|---|---|---|---|
| visual | L | L | correct | 38 (8–64) | 19 | 3 |
| visual | R | R | correct | 29 (8–55) | 14.5 | 5 |
| visual | L | R | error | 9 (0–38) | 4.5 | 29 |
| visual | R | L | error | 13 (0–66) | 6.5 | 25 |
| audio | L | L | correct | 37 (17–62) | 18.5 | 2 |
| audio | R | R | correct | 38 (11–77) | 19 | 5 |
| audio | L | R | error | 12 (0–53) | 6 | 26 |
| audio | R | L | error | 18 (0–65) | 9 | 23 |

- **Correct trials, task × turn (4 cells):** fine in most sessions. With the pipeline floor of 8 trials per cell and the
  three-point size rule (n = min(n_TI, n_TD) ≥ 6), **34 sessions enter P1** (all 7 mice; 26 with all 20 units).
  Excluded: IS-2-1L_2025-03-20, IS-2-1L_2025-04-02 and KO-6-00_2026-03-23 (fewer than 8 correct trials in a cell),
  KA-1-00_2026-01-08 and KO-6-00_2026-03-12 (n < 6). The Fig. 4 gate has 35 sessions because it counts error trials.
- **Error cells are small.** With the prompt's rule (≥ 10 trials in each of the 8 cells of the decode half) **one
  session** qualifies (KO-5-1L_2026-04-27). With ≥ 5 per cell: 9 sessions (5 mice). The across-cue-side and
  across-outcome splits are therefore not testable as written (section 9).
- **Previous turn** (for the ITI / pre-stimulus split): valid when the previous trial was in the same task block
  (median 209 of 215 trials per session); 36 sessions have ≥ 8 trials per task × previous-turn cell in the decode half.

## 3. FEF trials, incorrect trials, step side

Trials per task × movement direction (8 directions, 16 cells), all valid correct trials (the pipeline's validity mask
without the hemifield restriction; the pipeline matrix itself holds the six hemifield directions only):

| | Monkey S (16) | Monkey Y (10) |
|---|---|---|
| saccade trials per session, median (range) | 400 (320–640) | 159 (96–1,405) |
| pursuit trials per session | 1,246 (440–1,669) | 676 (108–1,560) |
| smallest task × direction cell, all trials | 50 (39–79) | 12 (6–65) |
| smallest cell in a decode half | 22 (16–34) | 4 (3–32) |
| direction neurons / n = min(n_TI, n_TD) | 54 (7–105) / 12 (2–30) | 16 (2–42) / 2 (0–5) |

- **17 sessions enter P2** (n ≥ 6 and ≥ 4 trials in each of the 16 cells of the decode half): 15 S and 2 Y — the same
  17 sessions as the Fig. 4 gate. Three are thin (0149a 2 of 20 units, Ya_250522_s399 6, Ya_250609_s405 1).
- **Direction label = measured movement direction** (`trial_movement_direction`, binned to 45°), as in the pipeline.
  It differs from the commanded direction on 1–11 trials per S session and 13–169 per Y session.
- **Step side is stored per pursuit trial** (`trial_jump` in the epoch files: −1 = target steps opposite to the motion,
  +1 = forward; never missing). Monkey S: 50% forward in 0136a–0141a, 25% forward from 0142a on; Monkey Y: backward only.
  Recorded per trial in the 8-direction table (`jump`) and per cell in `inventory_fef_cells.csv`.
- **Incorrect trials are not wrong-direction movements.** The raw files label attempts CORRECT / BROKE_FIX /
  BROKE_TARG / BROKE_PURSUIT / NO_CHOICE / IGNORED; every derived file keeps CORRECT only
  (`NHP_FEF/FEF_v2/scripts/wp1_extract_epochs.py`). Attempted → correct (`WP0_session_survey.csv`): S saccade
  7,658 → 6,795, pursuit 24,584 → 20,782; Y saccade 6,803 → 3,747, pursuit 19,328 → 7,160. There is no per-direction
  or per-type table of aborts, and an aborted trial has no movement window. **The FEF across-outcome split is not run.**

## 4. Epochs that can be extracted, and bin sizes

**Mouse** (15 Hz frames, 66.7 ms; pipeline convention for time courses: 5-frame windows stepped by 3 frames).

| epoch | stored array | where |
|---|---|---|
| trial start | `baseline` (frames 0:15) and `stimulus` (15:60), locked to trial start | server, `neural_activity_windows_dff.npz` (1.1 GB per session, float64) |
| stimulus onset | −2..+2 s around stimulus onset (61 frames) | server, `stim_locked_windows.npz`; pre-stimulus means are already in the local store (`Xpre`, `Xpre_1s`) |
| turn | **no turn-onset frame is stored.** `choice` (60:105) = the 45 frames before ITI start, which is about 0.3 s after the turn | server |
| outcome | = ITI start (reward / no reward at the end of the turn) | server |
| ITI | `iti` (105:179), 74 frames ≈ 4.9 s from ITI start (median ITI 75 frames) | server |

The decision window "−2 to −1 s before the turn" is the Fig. 2 window `premove` (`analysis/paper/setup_fig2.py`):
trial frames 75:90, i.e. −2..−1 s before ITI start. It is not in the local store; the labels and Figs 3–4 use the
`fig3f` window (frames 0:60 and 75:120).

**FEF** (spike counts; pipeline convention: 100-ms windows stepped by 25 ms).

| epoch | stored array | where |
|---|---|---|
| target onset | 25-ms bins, −400..+600 ms, both tasks | local, `store/fef_target_binned/` |
| movement onset | 25-ms bins, −400..+400 ms; single windows −50..+50 ms (decode window), target +50..+150 ms, −100..0 ms before target | server, `epochs_binned/` (168 MB in total) and `epochs/` (39 MB) |
| go cue | `trial_go_cue_ms` (FIX_OFF), **saccade task only**; pursuit has no go cue | epoch files |
| fixation onset, reward, trial end, ITI | **not in any derived file**; raw `.mat` only (26 files, 86 GB) | server |
| eye position, saccades (for microsaccades) | raw `.mat` only (`eyePos` 1 kHz, `saccades`) | server |

## 5. snCCGP: is the Task 1 threshold applied unchanged in Task 2?

**Yes — fixed threshold, on responses that are not normalised per task.**

`analysis/sn_ccgp.py:_centroid_acc` (lines 218–222), called for the cross-task entries by `_decode_matrix` (line 277,
train on all trials of task a, score all trials of task b) and averaged over both directions by `_summarise` (line 291):

```python
c0, c1 = wmean(Xtr, m0, wtr), wmean(Xtr, m1, wtr)
thr = (c0 + c1) / 2.0
sgn = np.sign(c1 - c0)
pred = (((Xte - thr) * sgn) > 0).astype(np.int8)
...
M[key] = _centroid_acc(X[ia], y[ia], X[ib], y[ib], ...)
ccgp = np.nanmean([M['1_2'], M['2_1']], axis=0)
```

The wrapper is `analysis/paper/setup_population.py:snccgp` (lines 73–77). The labels call it on the un-normalised
matrix: `Fig4_composition.ipynb` cell 4, `comp_labels`: `cc, ww = snccgp(e['X'][m][:, e['group']], e['y'][m], e['ctx'][m])`,
next to `COMP_NORM = 'zctx'  # decoder normalisation (index stays raw, as in RES)`. Accuracy is plain (not balanced
across choices) and is not folded about 0.5.

Consequences: a neuron whose two choice means in Task 2 both lie on one side of the Task 1 midpoint scores ≈ 0.5 (or the
fraction of the majority choice) whatever its tuning. Mouse TD cut ≤ 0.500 includes such neurons.

One qualification for the mouse: "raw" here is the pipeline response — ΔF/F minus the mean of the **previous trial's
last 15 frames**, × 100, smoothed (`analysis/notebooks/data_loading.py:normalize_activity_previous_trial`). Drift slower
than a trial and any tonic task offset are already subtracted trial by trial. A task offset in this signal is a
task-dependent response relative to the preceding ITI, not a shift in resting fluorescence. FEF responses are raw
spike counts with no such subtraction.

## 6. Fig. 4 decoders: is the Task 1 intercept kept fixed across tasks?

**The threshold is fixed, but the inputs are z-scored within each task first, so a task offset never reaches the decoder.**

`analysis/paper/setup_population.py:cd_decode` (lines 205–231):

```python
cd = cd / n; pr = Xt @ cd; thr = .5 * (pr[yt == 1].mean() + pr[yt == 0].mean()); return cd, thr
...
cd, thr = model; return float(((Xe @ cd > thr).astype(int) == ye).mean())
...
m1, m2 = fit(Xs[1], ys[1]), fit(Xs[2], ys[2])
across_cd=.5 * (score(m1, Xs[2], ys[2]) + score(m2, Xs[1], ys[1]))
```

Its input comes from `comp_setup` (`Fig4_composition.ipynb` cell 4): `prep(e['X'][m], e['ctx'][m], COMP_NORM)` with
`COMP_NORM = 'zctx'`, and `zctx` (`setup_population.py` lines 65–70) subtracts each task's own mean and divides by its own
SD, per neuron, over all decode-half trials of that task without using labels.

So the Fig. 4 three-point is already computed with a label-free Task 2 centring (and rescaling). The check of Phase 4.6
therefore has to run in the other direction as well: the same sets with a pooled z-score and the Task 1 intercept truly
fixed. That version exists as a by-product of the gate engine (`ccgp_choice`; section 8).

## 7. Activity level and full-model FDE

- **FDE:** `test_frac_dev` in `~/scratch/ti_td_profile/store/neurons_{mouse,fef}.parquet` (60,495 and 37,331 fitted
  neurons; from `GLM_uni_results/glm_uni_full.pkl` and `fits/<probe>/GLM_base_results/glm_base_full.pkl`), with the
  lesion ΔFDE of every predictor group. `ti_td_profile/lib/store.py:neurons`.
- **Mouse activity level: not stored anywhere.** It is computed here as the mean raw ΔF/F in the decision window on the
  label half (from the window cache, section 9.2). No analysis package reads the deconvolved traces.
- **FEF firing rate:** whole-session rate in `WP0.5/unit_qc.csv` (`firing_rate_hz`), per-task rates in
  `WP1/task_relevance.csv` and `WP2/dgi_units.csv` (server). For matching it is computed here from the decode-window
  counts on the label half, so that it refers to the same trials as the tuning strength.
- **Groups:** choice / direction population = `e['group']` (mouse 8,187 neurons; FEF 1,123, QC-passed);
  GLM context class and non-choice pool = `reuse_separation/lib/data.py:pools` (mouse classes Visual / Audio, FEF class
  Context; non-choice = every responsive neuron outside the group). Median per session: mouse context 59 (1–174),
  non-choice 436; FEF context 65–68, non-choice 94–116. 26 mouse sessions have at least n context-class neurons.
- **Tuning + activity matching does not exist.** All earlier matching is one-dimensional on label-half mean |d′|
  (`nulls_labelfree/a0_tuning.py:nn_pairs`). The two-dimensional version is new code in this module. There is also no
  per-neuron cosine or von Mises tuning-curve fit in the repository (only a vector-sum preferred direction,
  `nulls_labelfree/fef_dirs.py:vector_sum`).

## 8. What was already known before this analysis

These numbers exist in earlier runs and were seen before the pre-registration was written.

| quantity | mouse | FEF | source |
|---|---|---|---|
| CCGP(task) across turn / hemifield, TI vs TD, `fig3f` / movement window, all trials, trial-shuffled balancing | 0.551 vs 0.662 (p = 1.8e-8, n = 35) | 0.540 vs 0.548 (n.s., n = 17) | `reuse_separation/results/q3_*.csv` (2026-10-02) |
| task decoding, 5-fold, same sets | 0.675 vs 0.761 | 0.857 vs 0.834 | same |
| task decoding, size-matched, TD − tuning-matched | +0.037 (decode window) | −0.030 | `ti_td_profile/summary.json` (2026-10-03) |
| FEF pre-target task accuracy | — | 0.69–0.77 in every group | same; logged as a possible drift effect |
| choice transfer TD / random / TI, pooled z-score, intercept fixed | 0.549 / 0.795 / 0.917 | 0.377 / 0.568 / 0.731 | gate engine, `ccgp_choice` |
| the same with per-task z-score (Fig. 4) | 0.549 / 0.808 / 0.908 | 0.322 / 0.591 / 0.778 | gate engine, 50 draws |

Not run before: block-held-out or any drift control for task, matched sets for CCGP(task), the 8-direction splits,
correct-trial-only CCGP(task), the decision window, the per-neuron decomposition, offset-invariant labels.

The gate engine reused in Phase 1 (`reuse_separation/lib/geometry.py:session_job`) writes `acc_task`, `ccgp_task`,
`task_heldout` and `pseudo_task` columns for TI / TD / random as a by-product. They are in
`~/scratch/task_ccgp/gate_store/` and were not read.

## 9. Where the data differ from the prompt

1. **Turn onset.** No turn-onset frame is stored. "−2 to −1 s before turn" is taken as the Fig. 2 window (frames 75:90,
   −2..−1 s before ITI start, which is about 0.3 s after the turn).
2. **The decision window is not the window the labels were made on.** Labels (and the gate) use `fig3f`. P1 is run in
   the decision window as the prompt asks, on the pipeline response, with the `fig3f` window and raw ΔF/F as secondary
   versions. The decision-window arrays are rebuilt from the server into `~/scratch/task_ccgp/cache/mouse/` (candidate
   neurons, pipeline trials, float32; checked against the stored pipeline matrix).
3. **Label-half cuts.** The quoted cuts (mouse 0.644 / 0.500, FEF 0.570 / 0.464) are the all-trial cuts. Decoding uses
   the paper's per-split label-half quartile cuts (mean 0.646 / 0.490 and 0.573 / 0.461), as Fig. 4 does.
4. **Error-trial splits (mouse).** One session meets the ≥ 10-per-cell rule; see section 2.
5. **Block-held-out CV.** Possible in 20 mouse sessions (15 after the trial floors of the pre-registration) and in 2
   FEF sessions. P3 in FEF rests on those two sessions and on the pseudo-task and within-block nulls.
6. **Alternation test.** With 4–6 blocks and 4 coefficients a regression on block means has 0–2 residual degrees of
   freedom; it is run on trials instead (pre-registration).
7. **FEF 90° / 270° trials** were never part of a label or decode half (the pipeline uses hemifield trials). They are
   assigned to halves at random within task × direction, seeded, and used for decoding only.
8. **FEF incorrect trials** are aborts and are not stored; the across-outcome split is dropped for FEF.
9. **FEF ITI, fixation onset and eye covariates** need a new extraction from the raw files (86 GB over a 3.6 MB/s link).
10. **Colours.** Context class `#8C6BB1` and non-choice `#BBBBBB` are new entries (earlier modules used `#9467BD` and
    `#B0B0B0`); matched sets keep the tints of the earlier figures (`#9CC4E0`, `#8A8A8A`).
11. **Untracked dependencies.** `analysis/reuse_separation/` and `analysis/nulls_labelfree/` are imported but are not
    tracked on this branch (they live on the `reuse-separation` and `nulls-labelfree` branches and in the working tree).
