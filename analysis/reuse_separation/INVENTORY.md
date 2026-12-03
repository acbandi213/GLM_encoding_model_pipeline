# Inventory — reuse vs separation (Phase 0)

Written 2026-10-02, before any full run. Paths are relative to `GLM_encoding_model/`. Everything below was checked
against the code or the data on that date; items that differ from the task prompt are collected in section 8.

## 1. Trial-level responses and decode windows

| | mouse PPC | macaque FEF |
|---|---|---|
| loader | `analysis/paper/setup_population.py` cell 2: `sn.prepare_session(G0[k], 'fig3f')` on `gate0_epoch_cache.pkl` | same cell: `counts_saccade` / `counts_pursuit` of `model_results_v2/epochs/<session>_<probe>.npz`, probes of a session concatenated |
| response | dF/F minus the previous trial's last 15 frames, ×100, smoothed (`analysis/notebooks/data_loading.py: DataLoader.normalize_activity_previous_trial`), averaged over the window | spike count in the window |
| **decode window** | **`fig3f` = raw frames 0:60 and 75:120** of the 179-frame trial array (`analysis/sn_ccgp.py: WINDOWS`; built by `analysis/reports/geometry_battery/code/build_cache.py`) | **−50..+50 ms around movement onset** (`NHP_FEF/FEF_v2/fef/config.py: EPOCH_SACCADE / EPOCH_PURSUIT`; extracted by `scripts/wp1_extract_epochs.py`) |
| trials | task 1 = visual, task 2 = audio blocks; valid choice, outcome and previous choice; **error trials included** | **correct trials only**; not truncated; hemifield left = directions 135/180/225°, right = 315/0/45° (90° and 270° dropped) |
| label | upcoming turn (0 left, 1 right) | movement hemifield |
| sessions | 39 (7 mice) | 26 (16 Monkey S, 10 Monkey Y) |
| group | Choice lesion class, FDE > 0.10: 8,187 neurons | Direction lesion class, FDE > 0.05, spike-sorting QC: 1,123 neurons |

Group definition: `analysis/glm_classes.py: classify, group_neurons`. Both verified in the store build
(`analysis/reuse_separation/lib/data.py: build_store`), which asserts equality with the paper's matrices.

## 2. The linear decoder and its regularisation

`analysis/paper/setup_population.py: cd_decode` — coding direction: weights = difference of the two class means on the
training trials, unit norm; threshold = midpoint of the two class-mean projections. **No regularisation and no free
parameter.** Features are z-scored within each task over the decode-half trials (`zctx`, label-agnostic). `within` =
5-fold `StratifiedKFold(shuffle=True, random_state=seed)` inside each task; `across` = train on all of one task, test on
the other, both directions averaged. A session needs ≥ 8 trials per (task × choice) cell (`MIN_PER`).

`cd_decode` only handles the choice dichotomy, so the same rule is re-expressed for any dichotomy of the four conditions
in `lib/decoders.py` (batched over neuron draws and time bins). Validated on real data (`lib/gate.py: validate`):
across-task accuracy identical to `cd_decode` on identical trials (max |Δ| = 0.0, 61 sessions); 5-fold within-task
accuracy 0.9111 vs 0.9116 (mouse), 0.8563 vs 0.8561 (FEF).

## 3. Label / decode halves

`analysis/paper/setup_population.py: make_halves(y, ctx, seed, mode='interleaved')` — random halves balanced within
every (task × choice) cell. `analysis/notebooks/Fig4_composition.ipynb` cell 4: `SPLITS` = 10 interleaved seeds (+ 1
blocked split, not used here), `comp_labels` computes snCCGP on each half and applies the pooled quartile rule per
species, split and half; `comp_setup` pairs labels from one half with decoding on the other, in both directions.
Reused through `analysis/nulls_labelfree/reuse.py` (AST extraction, nothing copied) by `lib/labels.py`.

Cuts: the all-trial quartile cuts reproduce the audited values (mouse TI ≥ 0.644, TD ≤ 0.500; FEF TI ≥ 0.570,
TD ≤ 0.464). The per-split label-half cuts that the decoding analyses use are slightly different numbers (mean over
splits: mouse 0.646 / 0.490, FEF 0.573 / 0.461) because snCCGP on half the trials is noisier.

## 4. Size-matched subsets

`Fig4_composition.ipynb` cell 6 `three_point_job`: n = min(n_TI, n_TD), ≥ 6 neurons (`MIN_UNITS`), 5 draws per set,
RNG `comp_rng` re-created for each direction. Cell 10 `ablation_job`: remove all TI (TD) vs the same number of random
group neurons, 10 draws, group ≥ 12. Tuning-matched controls: `analysis/nulls_labelfree/a0_tuning.py: nn_match,
nn_pairs` (nearest neighbour without replacement on label-half mean |d′|; caliper 0.1). All reused by
`lib/geometry.py: _draw_sets` with 50 draws.

## 5. Pre-stimulus window

**Mouse — not extractable from the stored decode-window responses, but extractable from an existing cache.**
The 179-frame array's first 60 frames are trial-start-locked and contiguous (checked: the `stimulus` block starts at
trial frame 15 in 60/60 trials). Stimulus onset (maze position 50, in both tasks) is a median of 10 frames after trial
start (5th–95th percentile 6–30), so the `baseline` block overlaps the stimulus on 81% of trials. The stimulus-locked
cache `stim_locked_windows.npz` (`prestim/build_stim_locked_cache.py`; raw dF/F, ±2 s around onset, all 39 sessions)
is used instead. Pre-stimulus window = trial start → stimulus onset, per trial (`lib/data.py: _build_mouse`); a fixed
−1..0 s window is the sensitivity analysis. Raw dF/F, because the pipeline's previous-trial baseline subtraction would
remove a tonic task signal. 209 of 8,273 trials (2.5%) lack a valid window (previous trial not contiguous).

**FEF — stored.** `counts_baseline` = −100..0 ms before target onset (`EPOCH_BASELINE`), every pipeline trial.
Target onset is ≥ 374 ms (saccade) and ≥ 472 ms (pursuit) after trial start at the 5th percentile of every session,
so the window is inside the pre-target period; time since trial start differs between the tasks (median about 550 vs
870–1,030 ms).

## 6. GLM context class per neuron

Stored per neuron in both species. Mouse: `mdf.neuron_class` ∈ {Visual, Audio}, the merged lesion classes built from
`visual_context + visual_stim` and `audio_context + audio_stim` (`glm_classes.MERGE`); 2,558 neurons, median 59 per
session (one session has 1). The paper has no class built from the context predictors alone; the raw ΔFDE of
`visual_context` / `audio_context` exist per neuron. FEF: `LES.neuron_class == 'Context'` (single `context` predictor),
1,894 QC-passed responsive neurons, median 66.5 per session (minimum 9) — larger than the Direction group.

## 7. Event times per trial

Mouse: `task_df_pruned.csv` column `sound onset` (frames from trial start to stimulus onset; equal to
`stim_locked_trials.csv: sound_onset`), `iti start`. FEF: `trial_target_on_ms`, `trial_move_onset_ms`,
`trial_go_cue_ms` in every epochs npz. Movement-locked binned counts exist (`epochs_binned`, 25 ms, −400..+400 ms);
**target-locked binned counts did not exist** and are built by `lib/fef_target.py` from the raw session files
(same trial loop as `scripts/wp1b_extract_binned.py`; verified against `counts_baseline`).

## 8. Where the data differ from the prompt

1. **Mouse decode window.** The prompt says −2 to −1 s before the turn. That is the Figure 2 window. The TI / TD
   pipeline (Figures 3–4, and the gate numbers) uses `fig3f`: the first 4 s from trial start plus the last 2 s before
   the turn and the first second of the ITI. All analyses here use `fig3f`, since it produced the labels and the gate.
2. **Task identity is confounded with time.** Tasks are blocked. Only 20 of 39 mouse sessions and 2 of 26 FEF sessions
   have two or more blocks of both tasks; in the other FEF sessions task is one saccade block followed by one pursuit
   block. Any slow drift decodes "task". Two exploratory controls are therefore computed for every neuron set:
   a task decoder trained on the early block (or time half) of each task and tested on the late one, and early-vs-late
   decoding within a task.
3. **FEF is effectively Monkey S.** 17 FEF sessions pass the three-point criterion: 15 Monkey S, 2 Monkey Y (the two
   contribute 8 and 1 of 20 split × direction rows). A hierarchical bootstrap over two animals is degenerate; sessions
   are resampled within monkey and per-monkey rows are reported.
4. **Subsets are size n = min(n_TI, n_TD)** (the paper's rule), not "the TI count": a session with fewer TD than TI
   neurons cannot supply a TD set of the TI size.
5. **Nearest-neighbour tuning matching cannot match TI neurons** (they are the most strongly tuned; standardised
   difference > 1 in the smoke test). It works for TD. Caliper-matched pairs are computed alongside.
6. **z-scoring.** The paper's per-task z-score removes the task main effect by construction, so task identity cannot be
   decoded after it. Task, XOR and SD use a pooled z-score; the paper's CCGP(choice) keeps the per-task z-score. XOR is
   also reported under the per-task z-score (a readout that is told the task).
