# NHP FEF GLM conversion — implementation plan

Port the existing **GLM encoding-model pipeline** (built for mouse PPC 2-photon data) to **macaque FEF Neuropixels data** (Noneman, Lopez, Smith & Mayo), and test whether the mouse **CPI (Context Preference Index)** trend appears in FEF, with **task type (saccade vs pursuit) as the "context" axis.**

This is a real-neural-data project. It has nothing to do with any modeling/simulation subproject; it only **reuses the same GLM fitting code** that was run on the real mouse recordings.

---

## 0. Success criterion (first pass)

For each recording session, produce a per-neuron table with `FDE_full`, `FDE_saccade`, `FDE_pursuit`, and

> **CPI = (FDE_saccade − FDE_pursuit) / (FDE_saccade + FDE_pursuit)**

computed by training one Poisson GLM per neuron on **both tasks pooled** and evaluating held-out deviance-explained **split by task**. Then compare the FEF |CPI| distribution (fraction context-invariant vs context-dependent) against the mouse PPC result. `|CPI|≈0` = abstract/context-invariant oculomotor code; `|CPI|≈1` = task-specific.

Done when the pipeline runs end-to-end on `kendra_scrappy_0136a` (both FEF probes) and emits that table, structured so the remaining sessions batch in.

---

## 1. Inputs the user must provide

- **Sessions directory** containing the per-session `.mat` files (same schema as `kendra_scrappy_0136a_g0-171af6ac94149c62.mat`). Only that one session is currently available; the pipeline must accept a folder + glob. Set `SESSIONS_DIR` in config.
- **MATLAB access** to run the one-time export script in Step 1 (the user generated these `.mat` files in MATLAB, so this is available). A pure-Python fallback is described but is more fragile.

---

## 2. Locked design decisions (do not redesign)

Chosen with Akhil on 2026-07-20:

1. **Context axis = saccade task vs pursuit task.** CPI is the 2-way saccade-vs-pursuit split only. (Cross-task transfer and the 3-way visual/saccade/pursuit simplex are **v2**, not now.)
2. **Time-resolved GLM** over the whole trial (bin spikes ~10 ms; raised-cosine event kernels + direction tuning + eye kinematics). Not epoch-mean-rate.
3. **Coupling predictors deferred to v2.** First build = direction + event kernels + eye kinematics, producing CPI. The coupling hooks (`add_coupling_predictor`) exist in the pipeline and get added later, computed **within-probe**.
4. **Full multi-session pipeline**, but `kendra_scrappy_0136a` is the development/test case.

---

## 3. Scientific mapping (mouse → monkey)

| Mouse (PPC) | Monkey (FEF) |
|---|---|
| "context" = visual vs auditory rule | **task = saccade vs pursuit** (same neurons, separate blocks) |
| visual/audio stimulus | **target direction** (8-way, 0–315°) |
| choice L/R | (subsumed by direction — the movement vector) |
| position / velocity / turn kernels | **event kernels**: target onset, go cue, movement onset, reward |
| running kinematics | **eye kinematics**: position, velocity, acceleration (1 ms in the data) |
| deconvolved calcium (Poisson) | **real spike counts** (Poisson — cleaner, no OASIS) |
| CPI = (FDE_visual − FDE_audio)/(sum) | **CPI = (FDE_saccade − FDE_pursuit)/(sum)** |

Note: the **paper itself uses no GLM** — its metric is a mean-rate VSP (visual/saccade/pursuit) barycentric profile. This pipeline is a model-based upgrade, not a reimplementation of the paper.

---

## 4. Data schema — VERIFIED against `kendra_scrappy_0136a` (use this; re-check per session)

Top-level MATLAB struct `S`:

- `S.sess_name` — e.g. `kendra_scrappy_0136a` (`EXPERIMENTER_SUBJECT_NUMBER`).
- `S.metadata` — `monkey` (`scrappy`), `probe_label` = `{lFEF, rFEF}`, `probe_depth_mm` = `[7.2, 9.8]`, `probe_type` = neuropixel ×2, etc. **Two simultaneous probes = bilateral FEF.**
- `S.sorting` — Kilosort output, **per probe** (all fields are 1×2 cells, index 0 = probe 1/lFEF, 1 = probe 2/rFEF). `spike_times`, `spike_clusters`, `spike_positions` (2×Nspikes; row 2 = depth), `channel_positions`, `clusters` (a MATLAB **table** of per-unit QC — see caveat). **Unit counts: 374 (lFEF), 430 (rFEF)**, already QC-passed, and **the same unit index is used across every task block** (verified: unique clusters == per-block unit count).
- `S.mdir1` — **memory-guided saccade** task (`ex_SaccadeTask_varDelays`). 432 trials.
- `S.purs1` — **step-ramp pursuit** task (`ex_PursuitTask`). 1467 trials.
- `S.rfmp1` — dot RF-mapping (`ex_activeFixation`), 314 trials. **Not used** (optional v2 spatial-RF regressors).

### The per-block trial table `S.<block>.tbl` — the interface to use

Per the format notes, each block's `tbl` is a **per-trial (one row per trial)** table, everything **aligned to `START_TRIAL`, in ms**:

Shared columns: `trialName`, `xmlName`, `angle` (target direction deg, 0=right), `result` (outcome, categorical), `eyePos` (deg, 1 ms), `eyeVel` (deg/s), `eyeAcc` (deg/s²), `spiketimes_1` (probe-1 spikes, cell `nNeurons×1`, each `{i}` = neuron i spike times in ms), `spiketimes_2` (probe 2).

`mdir1` only: `distance` (eccentricity deg), `TARG_ON` (target onset ms), `saccadeOnset` (movement onset ms).

`purs1` only: `speed` (deg/s), `jump` (−1 backward / 0 none / +1 forward), `PURSUIT_TARG_ON` (target onset ms), `pursuitOnset` (movement onset ms).

This is the golden path: **all event times and spikes are already per-trial and aligned to trial start.** No absolute-clock reconstruction needed. (Verified: direction is balanced ~180/dir in pursuit; `result` code 150 = correct/rewarded dominates; other codes = aborts/errors.)

### Data caveats
- **`tbl` and `sorting.clusters` are MATLAB tables (MCOS-encoded)** → not cleanly readable by `h5py`/`scipy`. **Solution = the Step-1 MATLAB export.** We do *not* need `clusters` for the first pass (units are pre-filtered; per-unit depth comes from `spike_positions`).
- **Pursuit: keep only backward-step trials (`jump == -1`)** to match the paper's analysis.
- **Correct trials only** for the first pass (`result` == correct/150). Confirm the categorical label string on export.
- Drop trials where session-wide population rate exceeds 3 SD of the session mean (paper's artifact rejection).

---

## 5. Integration strategy — reuse the existing GLM pipeline

**Do not fork or reimplement the GLM.** The real pipeline (same one used on the mouse recordings) lives in the `GLM_encoding_model` repo:

- `core/session_pipeline.py` — `generate_predictors`, `stack_design_matrices`, `prepare_features_for_glm`, `fit_glm_single_session`, `run_lesion_models`, `add_coupling_predictor` (v2), `BASE_DATA_PATH`.
- `core/glm_class.py` — `GLM_CV` (Poisson, exp link, group-lasso, 3-fold CV; `deviance`/`null_deviance`).
- `analysis/cpi_reliability.py` — `frac_dev_explained`, CPI column (`vis_aud_ci`), `get_ci_cd_masks`.
- basis helper `create_cosine_bumps` (raised cosines).

**The seam:** write an NHP-specific predictor builder that returns the **same `(design_matrix, names, predictor_info)` contract** the mouse `generate_predictors` returns, so `stack_design_matrices → prepare_features_for_glm → fit_glm_single_session → run_lesion_models` and the CPI code are reused **unchanged**.

**The CPI trick:** the CPI code is context-label-agnostic — it splits held-out trials by the integer `context` field. So label **saccade trials `context = 1`, pursuit trials `context = 2`**, and `cpi_reliability`'s `vis_aud_ci` becomes exactly our saccade-vs-pursuit CPI with zero new math. (Rename in reporting to `sac_pur_cpi`.)

**Critical scaling caveat:** the mouse path scales `deconv × 10` and Gaussian-smooths σ=5 frames (calcium-specific). For **spike counts we want neither.** In Step 0, find where `Y_SCALE`/`Y_SMOOTH_SIGMA` are applied (`stack_design_matrices` vs `save/open_glm_stacked_data`) and set them to identity (1.0 / 0) for the NHP path. Poisson GLM runs on **raw binned counts**. Confirm `neural_metric` handling (reuse the `'deconv'` slot with raw counts, or add a `'spikes'` key).

---

## 6. Repo layout (build here)

New self-contained subpackage at the repo root: `GLM_encoding_model/NHP_FEF/`. Core logic in `.py` classes; notebooks are thin run-to-validate drivers.

```
NHP_FEF/
  matlab/
    export_nhp_tables.m       # tbl (MCOS) -> plain -v7 structs Python reads
  nhp/
    convert.py                # class NHPSessionConverter  -> glm_data_dict (per probe, per task)
    predictors.py             # class NHPPredictorBuilder   -> (dm, names, pinfo) matching mouse contract
    train.py                  # class NHPGLMRunner          -> reuse fit/CV/lesion; per-probe
    cpi.py                    # sac-vs-pur CPI + FDE_full filter + artifact guard
    config.py                 # SESSIONS_DIR, BIN_MS, trial window, thresholds
    run_session.py            # one .mat -> per-unit CPI table
    run_all_sessions.py       # batch over SESSIONS_DIR, aggregate
  notebooks/
    01_convert_and_inspect.ipynb   # schema round-trip, rasters, eye traces, direction tuning
    02_glm_and_cpi.ipynb           # FDE per task, CPI distribution, validation gates
  results/                     # per-session outputs (BASE_DATA_PATH root; fake IDs per probe)
  tests/
```

---

## 7. STEP 0 — read the pipeline, confirm contracts (before writing anything)

Open `core/session_pipeline.py`, `core/glm_class.py`, `analysis/cpi_reliability.py`, and the basis helper. Confirm and report:

1. Exact structure of `predictor_info` / `groups` that `stack_design_matrices` and `prepare_features_for_glm` expect (group names, column-index bookkeeping, how group-lasso penalties map to groups).
2. Where Y scaling/smoothing is applied and how to disable it for spike counts; how `neural_metric` selects the Y source.
3. `fit_glm_single_session(..., contexts=[1,2])` signature and outputs; how `frac_dev_explained` is computed per context; where `vis_aud_ci`/`get_ci_cd_masks` read from.
4. How `BASE_DATA_PATH/{mouse_ID}/{date}/` is used for caching (point at `NHP_FEF/results/`; use `mouse_ID='scrappy'`, `date='0136a_lFEF'` / `'0136a_rFEF'` per probe).

Report a short confirmation + any discrepancy, then proceed. **If the pipeline won't import (paths/TF/deps), stop and tell Akhil — do not reimplement it.**

---

## 8. STEP 1 — export + convert

### 1a. MATLAB export (one-time, per session)
`export_nhp_tables.m` — convert the MCOS tables to plain `-v7` structs `scipy.io.loadmat` reads directly:

```matlab
sessDir = getenv('NHP_SESSIONS');            % or hardcode
files = dir(fullfile(sessDir, '*_g0-*.mat'));
for i = 1:numel(files)
    L = load(fullfile(files(i).folder, files(i).name));  S = L.S;
    [~, base] = fileparts(files(i).name);
    for blk = {'mdir1','purs1'}
        b = blk{1};
        if ~isfield(S,b) || ~istable(S.(b).tbl), continue; end
        out = table2struct(S.(b).tbl, 'ToScalar', true);   % each column -> array/cell
        out.result = cellstr(string(S.(b).tbl.result));     % categorical -> strings
        out.sess_name     = char(S.sess_name);
        out.probe_label   = S.metadata.probe_label;
        out.probe_depth_mm = S.metadata.probe_depth_mm;
        save(fullfile(sessDir, sprintf('%s__%s.mat', base, b)), '-struct','out','-v7');
    end
end
```
Also export per-unit depth per probe (median of `S.sorting.spike_positions{p}(2,:)` grouped by `spike_clusters{p}`), or compute it in Python from `S.sorting` (those fields are plain arrays, `h5py`-readable — no table involved).

Fallback (pure Python, if MATLAB is unavailable): read `S.<block>.dat` via `h5py` (`params{t}.trial.angle`, `result{t}`, `eyedata{t}`, `trialcodes{t}`) and per-block `spike_times{probe}{unit}`; derive movement onset from eye-velocity thresholds (paper: saccade >30°/s or accel >1000°/s²; pursuit >2×fixation-SD). More code, more alignment risk — prefer the MATLAB export.

### 1b. `NHPSessionConverter` → `glm_data_dict`
For each probe (population), build `{trial_idx: trial_dict}` matching the mouse schema, adapted:

```python
trial_dict = {
  'neural':   {'spikes': ndarray (n_bins, n_units)},   # binned counts on the trial grid
  'movement': {'eye_h','eye_v','eye_speed','eye_acc'},  # each (n_bins,), resampled to the grid
  'events':   {'trial_length','target_on','go_cue','move_onset','reward'},  # in BIN units
  'angle':    float,          # 0..315 target direction
  'context':  int,            # 1 = saccade (mdir1),  2 = pursuit (purs1)
  'outcome':  int,            # 1 correct / 0 error
  'speed':    float or nan,   # pursuit only
  'distance': float or nan,   # saccade eccentricity only
}
```
- **Bin** each unit's `spiketimes` into `BIN_MS`-ms bins (default 10 ms) on a per-trial grid.
- **Trial window:** from `−200 ms` before `target_on` to `+150 ms` after `move_onset` (+ a short reward tail). Anchor bins to `target_on`; store event times as bin indices. Confirm exact bounds in notebook 01.
- **Resample** `eyePos/Vel/Acc` (1 ms) to the bin grid.
- **Filter** at build time: correct only; pursuit `jump == -1`; ≥5 reps/condition/task; drop 3-SD population-rate trials.
- Keep **saccade and pursuit trials in the same `glm_data_dict`** (that's what enables the pooled fit + CPI split).

---

## 9. STEP 2 — `NHPPredictorBuilder` (oculomotor design matrix)

Emit `(design_matrix, names, predictor_info)` matching the mouse contract, with these groups (group-lasso = one penalty budget per group). Reuse `create_cosine_bumps` for all temporal kernels.

- **`target`** — raised-cosine kernels aligned to `target_on` (visual response).
- **`movement`** — raised-cosine kernels aligned to `move_onset` (saccade/pursuit onset).
- **`go`** — kernels aligned to go cue / FP-offset (saccade task).
- **`reward`** — kernels aligned to `reward`.
- **`direction`** — circular tuning via `[cos θ, sin θ, cos 2θ, sin 2θ]` (2 harmonics), interacted with the `target` and `movement` kernels so tuning is time-resolved.
- **`context`** — task indicator (saccade/pursuit) main effect **+ context×direction and context×movement interactions** (the analogue of the mouse context and context×choice groups; lets a neuron's tuning differ by task).
- **`eye`** — eye position (h, v), speed, acceleration as continuous regressors (optionally a few lags).
- **task-specific nuisance:** `delay` boxcar/kernels (saccade memory period); `pursuit_speed`/`step` (pursuit).
- per-neuron intercept.

Keep group definitions in one dict so the lesion/`prepare_features_for_glm` bookkeeping stays clean. **Coupling group deferred to v2** (`add_coupling_predictor`, within-probe, `n_pcs≈5 × lag bases`).

---

## 10. STEP 3 — fit, CV, FDE, CPI (reuse the mouse code)

Per probe:
```
dm, names, pinfo   = NHPPredictorBuilder(...).build(glm_data_dict)
X, Y, meta, groups = stack_design_matrices(glm_data_dict, dm, pinfo, neural_metric='spikes')  # NO ×10, NO smoothing
pinfo_split, fgs   = prepare_features_for_glm(pinfo)
model_cv, results, *_ = fit_glm_single_session(X, Y, meta, fgs, pinfo_split,
                                               mouse_ID='scrappy', date='0136a_<probe>',
                                               contexts=[1, 2])   # 1=saccade, 2=pursuit
```
Then `frac_dev_explained` per context → `FDE_saccade`, `FDE_pursuit`, `FDE_full`; **CPI = (FDE_sac − FDE_pur)/(FDE_sac + FDE_pur)** (the existing `vis_aud_ci`). Restrict to responsive units `FDE_full > 0.1`.

**CV note:** balance folds across **task × direction** (not just task). Confirm `fit_glm_single_session`'s stratification and extend if it only balances by context.

---

## 11. STEP 4 — output table

One row per unit (aggregate across probes and, later, sessions):

`session, monkey, probe_label(hemisphere), unit_id, depth_mm, n_spikes, FDE_full, FDE_saccade, FDE_pursuit, CPI, |CPI|, ci_cd_label, PD_sac, SI_sac, PD_pur, SI_pur`

(PD/SI = preferred direction / selectivity index per task — cheap positive-control tuning stats from the converter.) Save per session as parquet/CSV under `results/`; `run_all_sessions.py` concatenates.

---

## 12. STEP 5 — validation gates (show in notebook 02)

1. **Alignment sanity:** the `movement` kernel mass peaks near `move_onset`; `reward` kernel after reward. Overlay a PSTH.
2. **Positive control:** clear 8-way direction tuning in FEF, and a population VSP shift toward the saccade corner (paper: mean VSP ≈ [0.31, 0.38, 0.31]). If the converter can't reproduce basic FEF direction tuning, the binning/alignment is wrong.
3. **CPI artifact guard:** plot the joint `(FDE_saccade, FDE_pursuit)` for CD-tagged units — both should be meaningfully positive. `|CPI|→1` driven by one FDE near zero/negative is an edge effect, not real task-specificity (same caveat as the mouse).
4. **The scientific comparison:** histogram of FEF `|CPI|` and CI/CD fractions, side-by-side with the mouse PPC distribution.
5. **Converter unit test** on `kendra_scrappy_0136a` (trial counts, unit counts 374/430, balanced directions).

---

## 13. STEP 6 — batch over sessions

`run_all_sessions.py`: glob `SESSIONS_DIR` for exported `*__mdir1.mat` / `*__purs1.mat` pairs, run per session, **per probe** (each hemisphere = its own population/fit, since coupling in v2 is within-probe and the paper defines a session as a single probe). Parallelize per session. Aggregate to one master unit table with `session` + `hemisphere` keys. Handle sessions with a single probe gracefully.

---

## 14. STOP and report
Deliver: (1) Step-0 pipeline confirmation, (2) notebook 01 (converter round-trip + direction tuning positive control), (3) notebook 02 (FDE per task + CPI distribution + validation gates) for `kendra_scrappy_0136a`. **Do not add coupling or the v2 metrics** until Akhil confirms the base CPI looks sensible.

---

## 15. Deferred to v2 (explicitly out of scope now)
- **Functional coupling** predictors (within-probe PCs × lag bases; cross-hemisphere coupling as a bonus).
- **Cross-task transfer** metric (train saccade → test pursuit and back).
- **3-way visual/saccade/pursuit** simplex (model-based VSP).
- **`rfmp1`** RF-mapping spatial regressors.

## 16. Open items to confirm during Step 0/1
- Exact `result` categorical string for "correct"; full error-code set.
- `BIN_MS` (default 10) and trial-window bounds — set in notebook 01 against real rasters.
- Direction-basis harmonic order (start with 2).
- Whether to keep both pursuit speeds (Monkey S) as a nuisance or subset to one.
- Group-lasso λ selection (reuse the mouse CV λ path; confirm it's not hard-coded to calcium scale).
