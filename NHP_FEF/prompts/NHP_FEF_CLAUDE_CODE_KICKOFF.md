# Claude Code kickoff — NHP FEF GLM/CPI (real neural data)

## Goal
Read `NHP_FEF_GLM_conversion_PLAN.md` (the full spec). Your job **this session**: stand up the `NHP_FEF/` subproject and get the **convert → GLM → CPI path working end to end** on one macaque FEF session (`kendra_scrappy_0136a`, both probes), producing a per-neuron **saccade-vs-pursuit CPI** table. **Stop before coupling and the other v2 metrics** and report.

This is real Neuropixels data (Noneman/Mayo/Smith, macaque FEF). It is unrelated to any modeling/simulation subproject — you are only **reusing the existing GLM fitting code** that was run on the real mouse recordings. Do not touch or import anything under `RNN_modeling/`.

## Where to build
New subpackage at the repo root: `GLM_encoding_model/NHP_FEF/`. Structure per the plan (`nhp/*.py` classes; `notebooks/*` thin run-to-validate drivers; `matlab/export_nhp_tables.m`; `results/`; `tests/`). Copy `NHP_FEF_GLM_conversion_PLAN.md` into `NHP_FEF/` so it travels with the code.

## The idea in one line
Mouse "context" (visual/audio) → monkey **task (saccade/pursuit)**, same neurons in separate blocks. Fit one Poisson GLM per neuron on both tasks pooled; **CPI = (FDE_saccade − FDE_pursuit)/(FDE_saccade + FDE_pursuit)** on held-out task-split trials.

## Locked design (do NOT redesign)
- 2-way **saccade-vs-pursuit CPI only**. No cross-task transfer, no 3-way VSP (v2).
- **Time-resolved** GLM (~10 ms spike-count bins), not epoch-mean-rate.
- **Coupling deferred to v2.** First build = direction + event kernels + eye kinematics.
- Multi-session pipeline, but `kendra_scrappy_0136a` is the dev/test case.

## Reuse the existing pipeline — do NOT reimplement the GLM
Same functions used on the mouse data:
- `core/session_pipeline.py`: `generate_predictors`, `stack_design_matrices`, `prepare_features_for_glm`, `fit_glm_single_session`, `run_lesion_models`, `BASE_DATA_PATH`.
- `core/glm_class.py`: `GLM_CV` (Poisson, exp link, group-lasso, 3-fold).
- `analysis/cpi_reliability.py`: `frac_dev_explained`, CPI (`vis_aud_ci`), `get_ci_cd_masks`.
- raised-cosine basis `create_cosine_bumps`.

**Two integration tricks (the whole point):**
1. Write `NHPPredictorBuilder` to return the **same `(design_matrix, names, predictor_info)` contract** as the mouse `generate_predictors`, so everything downstream is reused unchanged.
2. Label **saccade trials `context=1`, pursuit trials `context=2`**, and `cpi_reliability`'s `vis_aud_ci` **is** the saccade-vs-pursuit CPI (rename to `sac_pur_cpi` in output).

**Critical:** the mouse path does `deconv×10` + σ=5-frame smoothing (calcium-specific). For spike counts, **disable both** — Poisson on raw binned counts. Find where `Y_SCALE`/`Y_SMOOTH_SIGMA` are applied and set to identity for the NHP path; confirm `neural_metric` source.

## Verified data facts (from `kendra_scrappy_0136a`; re-check per session)
- Struct `S`: `sorting` (Kilosort, per-probe), `mdir1` (memory-guided **saccade**, 432 trials), `purs1` (step-ramp **pursuit**, 1467 trials), `rfmp1` (RF mapping, unused), `metadata`.
- **Two probes = bilateral FEF**: `probe_label={lFEF,rFEF}`, **374 / 430 units**, pre-QC'd, same unit index across all blocks. Treat each probe as its own population/fit.
- `S.<block>.tbl` per-trial table (the interface, all **aligned to START_TRIAL, ms**): `angle` (8-way direction), `result` (outcome), `eyePos/Vel/Acc` (1 ms), `spiketimes_1/2` (per-probe per-neuron), plus `TARG_ON`+`saccadeOnset` (saccade) / `PURSUIT_TARG_ON`+`pursuitOnset`+`speed`+`jump` (pursuit).
- Filters: **correct trials only**; pursuit **`jump == -1`** (backward step) only; ≥5 reps/condition/task; drop 3-SD population-rate trials.
- `tbl` is a MATLAB MCOS table → not `h5py`-readable. **Akhil runs `matlab/export_nhp_tables.m` once** (writes plain `-v7` structs `scipy.io.loadmat` reads). Per-unit depth: from `S.sorting.spike_positions` (plain arrays, `h5py`-readable) — no table needed.

## STEP 0 — confirm before writing (report back)
Open the four pipeline files above. Confirm: the exact `predictor_info`/`groups` structure `stack_design_matrices` expects; where/how to disable Y scaling+smoothing; `fit_glm_single_session(..., contexts=[1,2])` signature and how `frac_dev_explained` splits by context; how `BASE_DATA_PATH/{mouse_ID}/{date}/` caching works (use `mouse_ID='scrappy'`, `date='0136a_lFEF'`/`'0136a_rFEF'`). Report a short confirmation + any discrepancy. **If the pipeline won't import (paths/TF/deps), stop and tell Akhil — do not reimplement it.**

## STEP 1 — export + convert
- Write `matlab/export_nhp_tables.m` (script in the plan). Note in your report that **Akhil must run it** to produce `*__mdir1.mat` / `*__purs1.mat`; point `SESSIONS_DIR` at them.
- `NHPSessionConverter`: per probe, build `{trial_idx: trial_dict}` with **both tasks in one dict** — `neural.spikes` (n_bins×n_units counts), `movement` (eye h/v/speed/acc resampled to grid), `events` (target_on/go/move_onset/reward in bins), `angle`, `context` (1=sac,2=pur), `outcome`, `speed`/`distance`. Trial window ≈ −200 ms pre-target → +150 ms post-movement; anchor to target_on. Apply the filters above.

## STEP 2 — `NHPPredictorBuilder`
Emit `(dm, names, pinfo)` with group-lasso groups: `target`, `movement`, `go`, `reward` (raised-cosine kernels); `direction` (`[cosθ,sinθ,cos2θ,sin2θ]` × target/movement kernels); `context` (task main effect + context×direction + context×movement); `eye` (position/speed/accel, optional lags); task nuisance (`delay` for saccade, `pursuit_speed`/`step` for pursuit); per-neuron intercept. Reuse `create_cosine_bumps`. Keep groups in one dict for clean lesion bookkeeping. **No coupling group yet.**

## STEP 3 — fit + CPI (reuse)
Per probe: `stack_design_matrices(..., neural_metric='spikes')` (no ×10/smoothing) → `prepare_features_for_glm` → `fit_glm_single_session(..., contexts=[1,2])` → `frac_dev_explained` per context → `FDE_saccade`, `FDE_pursuit`, `FDE_full`, `CPI`. Restrict to `FDE_full>0.1`. Balance CV folds across **task × direction** (extend the stratifier if it only balances by context).

## STEP 4 — output table
One row per unit: `session, monkey, hemisphere, unit_id, depth_mm, n_spikes, FDE_full, FDE_saccade, FDE_pursuit, CPI, |CPI|, ci_cd_label, PD/SI per task`. Save under `results/`.

## Validation gates (show in notebook 02)
1. **Positive control:** clear 8-way FEF direction tuning + population VSP shift toward saccade (paper ≈ [0.31,0.38,0.31]). If basic tuning isn't recovered, binning/alignment is wrong.
2. **Alignment:** `movement` kernel mass peaks near `move_onset`; `reward` after reward.
3. **CPI artifact guard:** joint `(FDE_saccade, FDE_pursuit)` for CD units — both meaningfully positive, not one near zero/negative.
4. **The result:** histogram FEF `|CPI|` + CI/CD fractions, next to the mouse PPC distribution.
5. Converter unit test (trial/unit counts 374/430, balanced directions).

## STOP and report
Deliver: (1) Step-0 confirmation, (2) notebook 01 (converter round-trip + direction-tuning control), (3) notebook 02 (FDE per task + CPI distribution + gates) for `kendra_scrappy_0136a`. **Do not add coupling or v2 metrics** until Akhil confirms the base CPI looks sensible.

## Working style
- Core logic in `.py` classes; notebooks are thin, run-to-validate drivers.
- Small self-contained commits; one module per commit where sensible.
- Surface every assumption — especially any schema field, event window, or scaling step you had to guess.
- Ask before any fit expected to exceed a few minutes.
- If the GLM pipeline won't import cleanly, stop and tell Akhil — do not reimplement it.
