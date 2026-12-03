# INVENTORY — adapted methods (Phase 0, 2026-10-11)

Paths are relative to the repository root unless absolute. `DATA` = `/Volumes/Akhil Data/Akhil/ProcessedData`,
`FEFDATA` = `/Volumes/Akhil Data/Akhil/FEF_Data`. Numbers marked † are computed by `run_inventory.py` from the shared
cache (`results/inventory_{mouse,fef}_sessions.csv`, `results/inventory_summary.json`), so they describe exactly the
trials and neurons the analyses use; the rest were measured from the source files on 2026-10-11.

The eight items are answered in order. A short list of what the data force comes first.

## What the data force

1. **Mouse turn onset is not stored.** The paper's "turn onset" (Fig 2) is ITI start, the frame the animal reaches the arm
   end; the animal enters the turn (maze y > 505) a median of 15 frames (1.0 s) earlier†. Anchor used: ITI start;
   turn entry is cached per trial as a sensitivity anchor.
2. **The mouse pipeline window is not −2 to −1 s before the turn.** snCCGP, TI/TD and Figure 4 use `fig3f` (frames 0:60
   and 75:120 of the 179-frame array). −2…−1 s is the Figure 2 window.
3. **The 179-frame array is four blocks with three alignments**, so turn-aligned and long cue-aligned windows must be cut
   from the whole-trial files on the server (54.5 GB; read once into the cache).
4. **15.0 Hz imaging**: 200 ms windows can step by 66.7 ms or 133 ms, not 100 ms.
5. **The pipeline signal is dF/F, not deconvolved.**
6. **The pipeline readout has no regularisation parameter**; it is a class-mean-difference readout on per-task z-scored
   data, and the per-task z-score removes the task baseline before any across-task test.
7. **Figure 4 has no single label half** (10 splits × 2 directions). One of them (seed 7, A → B) is used here.
8. **FEF**: correct trials only; 90° / 270° trials are dropped; target-locked bins had to be re-cut from raw spikes;
   Monkey S has forward-step pursuit trials, so step side is not always opposite to the motion; task ≡ time in 24 of 26
   sessions; all 13 sessions with ≥ 8 TI and ≥ 8 TD are Monkey S†.
9. **The gate table mixes two pipelines**: 0.90 / 0.83, 0.85 / 0.63 and the cosines 0.40 / 0.14 are Figure 2 all-neuron
   numbers; the three-point numbers are the Figure 4 choice-group pipeline.
10. **Prior runs**: `reuse_separation`, `nulls_labelfree`, `error_trials` and `task_ccgp` all exist with results (the
    prompt says they were never run). Three of them point their loaders at a laptop-only store and are not imported.

## 1. Stored activity

### Mouse
- **Decode-window summaries.** `DATA/gate0_epoch_cache.pkl` (309 MB, 39 sessions): per-trial means of the windows `stim`,
  `choice`, `fig3f`, `fig3f_cd`, `fig2_out`, `iti` for every ROI, with the trial table. Built by
  `analysis/reports/geometry_battery/code/build_cache.py:main` and `analysis/reports/gate0_snccgp/code/extend_cache.py:main`;
  read by `analysis/sn_ccgp.py:prepare_session` (the only supported way to get aligned trials and features) and from
  there by `analysis/paper/setup_population.py` (lines 89–107).
- **179-frame array.** `DATA/<mouse>/<date>/neural_activity_windows_{dff,deconv}.npz` (25.8 GB each for 39 sessions),
  built by `core/prepare_glm_data.py:TrialDataHandler.extract_task_period_activity`. It is not a continuous trial:

  | frames | block | slice of the trial | locked to |
  |---|---|---|---|
  | 0:15 | `baseline` | `x[0:15]` | trial start |
  | 15:60 | `stimulus` | `x[15:60]` | trial start (not cue onset) |
  | 60:105 | `choice` | `x[iti_start−45 : iti_start]` | ITI start |
  | 105:179 | `iti` | `x[T−75 : T−1]` | trial end |

  Short blocks are edge-padded, long ones truncated. `stimulus` and `choice` overlap on 43% of trials and leave a gap on 56%.
- **Whole trial (trial start through the end of the ITI).** `DATA/<mouse>/<date>/glm_data_dict.pkl.gz` (54.5 GB for 39
  sessions), written by `core/prepare_glm_data.py:build_glm_trials`: one entry per pruned trial, same row order as
  `task_df_pruned.csv` and the npz arrays, with `neural` (`dff`, `deconv`, `z_dff`; frames × ROIs), `movement` and
  `events`. Trials tile the imaging stream, so a window can be stitched to the previous trial when the `Trial` numbers
  are consecutive. This is the source of the shared cache (`lib/cache_mouse.py:build`).
- **Cue-locked ±2 s.** `DATA/<mouse>/<date>/stim_locked_windows.npz` (`prestim/build_stim_locked_cache.py`).
- **Bin size and frame rate.** 15.0 Hz (suite2p `ops['fs']`, `prestim/cache_build_log.csv`); one frame = 66.7 ms; nothing
  is binned further. The 15.6 in `core/predictor_builder.py:97` and `core/session_pipeline.py:91` is stale.
- **Deconvolved or ΔF/F.** Both are stored. The TI/TD pipeline (snCCGP, Figs 3–4) and Figure 2 use **ΔF/F**, normalised by
  `analysis/notebooks/data_loading.py:DataLoader.normalize_activity_previous_trial`: minus the mean of the previous row's
  last 15 frames, × 100, Gaussian σ = 0.8 frames along time. The GLM that defines the Choice class uses deconvolved
  activity (`core/session_pipeline.py`). Deconvolved values below 0.05 are zero; 98% of entries are zero.

### FEF
- **Raw spikes.** `FEFDATA/data/<name>_g0-044e61186379fd29.mat` (26 files, 1.7–5.6 GB, 87 GB): `sorting.spike_times`, one
  flat vector of 30 kHz sample indices per probe, and `sorting.spike_clusters`. Reader:
  `NHP_FEF/FEF_v2/fef/io/matio.py:NHPMatFile.sorting_field`. The train is continuous, so any window can be cut.
- **Decode-window counts (what the pipeline uses).** `FEFDATA/model_results_v2/epochs/<name>_<lFEF|rFEF>.npz` (48 files):
  int32 counts per correct trial and unit in −50…+50 ms around movement onset (`counts_saccade`, `counts_pursuit`),
  +50…+150 ms after target (`counts_visual`, saccade only) and −100…0 ms before target (`counts_baseline`), plus all
  `trial_*` metadata. Written by `NHP_FEF/FEF_v2/scripts/wp1_extract_epochs.py:extract_probe`.
- **Binned.** `model_results_v2/epochs_binned/` has 25-ms bins, −400…+400 ms around movement onset, for all 48 probes
  (`scripts/wp1b_extract_binned.py`). Target-locked 25-ms bins exist for 4 probes only
  (`analysis/reuse_separation/lib/fef_target.py`). There is no 1-ms or 10-ms store.
- **Resolution used here.** 10-ms counts re-cut from the raw trains for five alignments (`lib/cache_fef.py:build`),
  checked exactly against `counts_saccade` / `counts_pursuit` and `counts_baseline` on all 26 sessions (maximum
  difference 0; `results/cache_build.csv`).

## 2. Event times per trial

### Mouse (frame indices from trial start)
| event | stored as | definition |
|---|---|---|
| trial start | frame 0 | ViRMEn `start_it` |
| cue onset | `task_df_pruned.csv` `sound onset`; `events['sound_onset']` | first frame with maze y > 50, both tasks (`core/prepare_glm_data.py:task_event_frames`) |
| turn onset | **not stored** | the paper's "turn onset" is ITI start. The only rule in code is the GLM's (`core/predictor_builder.py:_derive_events`: y > 505 and lateral velocity beyond ±20); it finds a frame in the last 3 s before ITI start on only 53% of pipeline trials. A position rule (first frame with y > 505) is defined on every pipeline trial† and is cached as `r_entry`. |
| ITI start (reward on correct trials) | `iti start`; `events['iti_start']` | first frame with `in_ITI > 0` |
| next trial start | `trial length` | the next trial begins at that frame when `Trial` numbers are consecutive |

### FEF (ms from `START_TRIAL`; trial start on the spike clock is `trial_imec_sec`)
- In the epochs files: `trial_target_on_ms`, `trial_go_cue_ms` (saccade; NaN in pursuit), `trial_move_onset_ms`,
  `trial_jump`, `trial_angle`, `trial_speed`, `trial_delay`, `trial_block`, `trial_trial`.
- Only in the raw table: `FIX_ON`, `FIXATE` (fixation onset / acquisition), `TARG_OFF`, `saccadeOffset`, `REWARD`,
  `END_TRIAL`, `targetOnsetDelay`, `fixDuration` (read with `fef/io/convert.py:_scalar_col`).
- **Saccade task**: fixation → target flash (117 ms in S, 220 ms in Y) → memory delay → go cue (fixation offset) →
  saccade. Movement onset = `tbl.saccadeOnset`.
- **Pursuit task**: fixation → target-motion onset (`PURSUIT_TARG_ON`; step and ramp start together; there is no go
  cue) → pursuit. Movement onset = `tbl.pursuitOnset`. Both onsets are the authors' offline detections.
- **Delay durations.** `delay` has five levels (500–900 ms). Target onset → go cue = delay + 133 ms (S) or + 240 ms (Y):
  minimum 632 ms across all sessions†, median 833 ms (S) / 940 ms (Y). A target-aligned window ending at +630 ms is
  go-cue-free on every trial.
- **Step side** is stored per pursuit trial (`trial_jump`: −1 backward, +1 forward) and does **not** follow from the
  motion direction in Monkey S: 50% forward in 0136a–0141a, 25% forward from 0142a on; Monkey Y is backward-only†.
  Target side = 1 − hemifield on backward-step trials, = hemifield on forward-step trials
  (`analysis/xor_removal/lib/confound_fef.py:trial_table`).

## 3. Durations

### Mouse†
| interval | pooled 10th percentile | pooled median |
|---|---|---|
| trial start → cue onset | — | 10 frames (0.67 s) |
| cue onset → turn entry | 54 frames (3.6 s) | 80 frames (5.3 s) |
| cue onset → ITI start | 69 frames (4.6 s) | 99 frames (6.6 s) |
| turn entry → ITI start | — | 15 frames (1.0 s) |

Session medians of cue → ITI start run from 65 to 185 frames (per session in `results/inventory_mouse_sessions.csv`).
T_min = 4.5 s (67 frames) for the ITI-start anchor and 3.5 s (52 frames) for turn entry. Trials shorter than T_min:
634 of 8,273 (7.7%) drop from the turn-aligned window and 764 (9.2%) from the cue-aligned window (which also needs a
contiguous previous trial for its −1 s).

### FEF†
| | Monkey S | Monkey Y |
|---|---|---|
| pursuit latency, median of session medians | 95 ms | 134.5 ms |
| pursuit trials with pursuit onset > 120 ms | 17.7% | 62.7% |
| saccade latency after go cue, median | about 200 ms | about 215 ms |

The AM2 T1 restriction (pursuit onset > 120 ms) keeps about one pursuit trial in six in Monkey S.

## 4. snCCGP and the pipeline readout

- **snCCGP.** `analysis/paper/setup_population.py:snccgp` → `analysis/sn_ccgp.py:_decode_matrix(method='fast')` →
  `_summarise`. Per neuron, a nearest-centroid threshold (`_centroid_acc`: threshold = midpoint of the two class means,
  sign from training) trained on all trials of one task and scored on all trials of the other with the threshold fixed;
  snCCGP = mean of the two directions. Plain accuracy, never folded about 0.5, raw (un-z-scored) response, no trial
  balancing. `sn_within` is the 5-fold within-task accuracy of the same rule.
- **Trials and windows.** Mouse: pipeline trials (both tasks, errors included), `fig3f` window. FEF: correct, untruncated,
  left / right hemifield trials, −50…+50 ms around movement onset.
- **Cuts.** `setup_population.py:classify`, `PROP_TI = PROP_TD = 0.25`: quartiles pooled over all sessions of a species,
  separately for each index half. All-trial cuts are 0.6435 / 0.5001 (mouse) and 0.5698 / 0.4636 (FEF): these are the
  0.644 / 0.500 and 0.570 / 0.464 of the prompt. On label half A of the canonical split they are 0.6442 / 0.4868 and
  0.5745 / 0.4651.
- **Halves.** `setup_population.py:make_halves(y, ctx, seed=7, mode='interleaved')`: within every task × side cell,
  shuffle and put the first half in A. Figure 4 (`analysis/notebooks/Fig4_composition.ipynb`: `comp_labels`,
  `comp_setup`) uses seeds 0–9 and both directions, recomputing labels on each half: 20 split-directions per session,
  no canonical label half. Here: seed 7, labels on A, readouts on B (label tables:
  `~/scratch/reuse_separation/labels/{mouse,fef}_interleaved_s7.parquet`, equal to the paper cache's index half `'0'`
  to 1e-16).
- **Readout.** `setup_population.py:cd_decode`: weights = difference of class means on the training trials, unit norm;
  threshold = midpoint of the two class-mean projections; plain accuracy; within = 5-fold inside each task, averaged;
  across = train on all of one task, score the other, both directions averaged. **No regularisation, no trial
  balancing**; a session needs ≥ 8 trials per task × side cell (`MIN_PER`).
- **Intercept.** The training task's threshold is kept, but callers z-score every neuron within each task first
  (`zctx`), so the test task's data are already centred on their own mean. Figure 4's across-task accuracy is in effect a
  re-centred readout. A fixed-intercept version exists (`analysis/reuse_separation/lib/decoders.py:zpool`, `ccgp`).

## 5. Neuron counts per session (simultaneously recorded; label half A)†

Totals: mouse 8,187 choice neurons (TI 2,049 / intermediate 4,090 / TD 2,048); FEF 1,123 (281 / 561 / 281).

**Mouse**: 36 of 39 sessions have ≥ 8 TI and ≥ 8 TD. Below: KA-1-00_2026-01-08 (2 TI), KA-2-00_2026-01-14 (5 TI),
KO-6-00_2026-03-12 (1 TI, 3 TD). Per session in `results/inventory_mouse_sessions.csv`.

**FEF** (flag = fewer than 8 TI or 8 TD):

| session | monkey | choice | TI | intermediate | TD | flag |
|---|---|---|---|---|---|---|
| 0136a | S | 42 | 14 | 17 | 11 | |
| 0137a | S | 59 | 14 | 33 | 12 | |
| 0138a | S | 43 | 13 | 17 | 13 | |
| 0139a | S | 72 | 25 | 26 | 21 | |
| 0140a | S | 7 | 2 | 3 | 2 | < 8 |
| 0141a | S | 24 | 8 | 5 | 11 | |
| 0142a | S | 55 | 14 | 26 | 15 | |
| 0143a | S | 47 | 18 | 25 | 4 | < 8 |
| 0144a | S | 105 | 33 | 45 | 27 | |
| 0145a | S | 82 | 14 | 57 | 11 | |
| 0146a | S | 92 | 15 | 53 | 24 | |
| 0147a | S | 52 | 19 | 18 | 15 | |
| 0149a | S | 36 | 5 | 16 | 15 | < 8 |
| 0158a | S | 94 | 33 | 33 | 28 | |
| 0159a | S | 86 | 23 | 42 | 21 | |
| 0160a | S | 42 | 10 | 24 | 8 | |
| Ya_250429_s385 | Y | 7 | 1 | 5 | 1 | < 8 |
| Ya_250430_s386 | Y | 6 | 2 | 1 | 3 | < 8 |
| Ya_250506_s390 | Y | 3 | 2 | 1 | 0 | < 8 |
| Ya_250514_s394 | Y | 2 | 0 | 1 | 1 | < 8 |
| Ya_250515_s395 | Y | 27 | 3 | 20 | 4 | < 8 |
| Ya_250520_s397 | Y | 13 | 3 | 7 | 3 | < 8 |
| Ya_250522_s399 | Y | 39 | 5 | 23 | 11 | < 8 |
| Ya_250609_s405 | Y | 42 | 2 | 29 | 11 | < 8 |
| Ya_250619_s412 | Y | 27 | 0 | 23 | 4 | < 8 |
| Ya_250721_s422 | Y | 19 | 3 | 11 | 5 | < 8 |

13 sessions qualify for AM4 Part B, all Monkey S, so no tertile fallback is needed, but Monkey Y contributes nothing
there. 21 sessions have ≥ 12 choice neurons (whole-group analyses): 15 Monkey S, 6 Monkey Y. Every FEF session has
≥ 18 decode-half trials per task × side cell; with pursuit onset > 120 ms the smallest side still has ≥ 11.

## 6. Covariates per bin

- **Mouse.** `glm_data_dict[i]['movement']`: `y_position`, `x_position`, `y_velocity` (forward running), `x_velocity`
  (lateral), `view_angle`, on the imaging frame clock (each frame takes the first ViRMEn iteration in it). Cached per
  frame (`mov`). 2.5–3.8% of frames are NaN. **View angle is constant in 15 of 39 sessions**† (it is dropped as a
  covariate there). Velocity scale differs between sessions, so covariates are z-scored within session.
- **FEF.** Eye position and velocity exist only in the raw files: `tbl.eyePos`, `tbl.eyeVel`, (ms, 2) = horizontal,
  vertical at 1 kHz per trial. Cached as 10-ms bin means on each alignment (`eye_<alignment>`). Movement latency per
  trial is `latency_ms`.

## 7. Mouse trial counts (decode half B)†

Pipeline trials: 8,273 (median 215 per session, range 84–320). Decode half: 2,852 correct and 1,322 error trials.
Per task per session, decode half (median, range): visual correct 34 (8–54), visual error 12 (0–42); auditory correct
39 (12–67), auditory error 19 (0–48). Decode-half trials per session: median 109 (43–161). Full table:
`results/inventory_mouse_sessions.csv` (`dec_T1_correct`, `dec_T1_error`, `dec_T2_correct`, `dec_T2_error`, and the
four task × side cells).

| requirement | sessions |
|---|---|
| ≥ 8 decode-half trials in every task × side cell (the paper's floor) | 37 of 39 (IS-2-1L_2025-04-02 and KO-6-00_2026-03-23 fail) |
| the same after the T_min requirement of the time-resolved windows | 35 (IS-2-1L_2025-05-30 and JP-2-1L_2025-08-19 also fail) |
| floor and ≥ 6 TI and ≥ 6 TD (subset analyses) | 34; 32 after T_min |
| floor after T_min and ≥ 8 TI and ≥ 8 TD (AM4 Part B) | 32 |

## 8. Prior runs and what is reused

| folder | state on this machine | reused |
|---|---|---|
| `analysis/reuse_separation/` | Q1, Q3 run; session store and label tables in `~/scratch/reuse_separation/` | `lib/data.py:load`, `sessions`; `lib/labels.py:session_labels`; `lib/geometry.py:session_job`, `paper_three_point_sets`; `lib/gate.py:_reference_task`, `reference_stats`; `lib/stats.py:wsr`, `hier_boot_ci`, `paired`, `one_sample`, `cluster_latency` |
| `analysis/nulls_labelfree/` | done | `reuse.py:function_namespace` (the paper's `make_halves`, `zctx`, `cd_decode`, `three_point_job` by AST extraction, with source hashes), `load_fig2`; `a0_tuning.py:nn_pairs` (algorithm); `surrogate.py:task_stats` (d′) |
| `analysis/xor_removal/` | done | `lib/paths.py` (pattern for store detection and worker imports) |
| `analysis/task_ccgp/` | done on the laptop | `lib/groups.py:nn_match2` (two-feature matching; copied, see below) |
| `analysis/categorical_structure.py` | done (FigS_7) | ePAIRS nulls (`fit_null`, `sample_null` with the copula option) |
| `analysis/ti_td_profile/`, `analysis/error_trials/` | results exist; their loaders point at `~/scratch/ti_td_profile/store`, which is not on this machine | results tables only (trial counts cross-checked) |
| `analysis/ti_all_vs_choice.py` | present | not needed |

`task_ccgp/lib/groups.py` cannot be imported here (it redirects the store to the laptop path), so its ten-line
`nn_match2` is copied into `lib/subsets.py` with the reference.

## Code references for the new package

| purpose | file |
|---|---|
| paths, canonical split, windows, pre-specified constants | `analysis/adapted_methods/lib/paths.py` |
| mouse cache (whole trial, both signals, covariates) | `lib/cache_mouse.py:build`, `validate` |
| FEF cache (10-ms counts, five alignments, eye traces) | `lib/cache_fef.py:build` |
| cache accessors (`aligned`, `epoch`, `precue`, `neurons`, `trials`) | `lib/cache.py` |
| pipeline readout batched over bins; logistic readout; activation patterns | `lib/readout.py` |
| subset draws (size- and tuning-matched) | `lib/subsets.py` |
| cluster-mass sign-flip, bootstrap, tests | `lib/stats.py` |
| gate | `lib/gate.py`, `run_gate.py`, `run_validate.py` |
