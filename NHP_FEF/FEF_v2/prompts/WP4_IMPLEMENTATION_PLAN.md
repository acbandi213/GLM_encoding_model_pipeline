# WP4 implementation plan — design-matrix port + QC

*Produced 2026-08-11 by a read-only planning pass over the v1 code,
PLAN.md WP4 + A5/A6, docs/05_PREDICTORS.md, docs/03_PORT_AUDIT.md and
STANDING_RULES S5/S7/S9. No code was written; this is the execution
blueprint for the next GLM-arm session.*

I have read everything needed: PLAN.md (WP4 + A5/A6), docs/05_PREDICTORS.md, docs/03_PORT_AUDIT.md, STANDING_RULES (S5, S7, S9), the v1 code (`nhp/predictors.py`, `nhp/train.py`, `nhp/run_pipeline.py`, `nhp/config.py`, `nhp/convert.py`, `nhp/plot_design.py`, v1 `tests/test_converter.py` design tests), v1 DESIGN_MATRIX.md/VARIABLES.md, the mouse `core/session_pipeline.py` signatures, and the current state of `FEF_v2/fef/` (config, io, empty design scaffold, v2 tests). Here is the implementation plan.

---

# WP4 implementation plan — design-matrix port + QC (no fits)

## 0. Current state (verified, not assumed)

- `FEF_v2/fef/design/` contains only an empty `__init__.py`.
- `FEF_v2/fef/io/convert.py` is already a near-verbatim port of v1 `nhp/convert.py` (diff: import path + a `sorting_field()` layout guard in matio). The trial dicts it emits already carry everything the v2 groups need **except pupil**: `events` (`target_on`, `move_onset`, `go_cue`, `reward`, `stim_offset`, `catchup_saccades`, `catchup_dirs`, **`catchup_amps`**), `movement` (eye h/v, speed/acc, vx/vy, ax/ay, target/slip), `angle`, `context`, `jump`, `step_direction`, `magnitude_code`, `time_norm`, `abs_time`, `block`.
- `FEF_v2/fef/config.py` has inventory/degeneracy facts (`MONKEY_CONDITIONS`, `SESSION_CONDITION_EXCEPTIONS`, `STEP_DIRECTION_ERAS`, `JUMP_DEGENERATE_MONKEYS`, `REPEATED_BLOCK_SESSIONS`) but **no predictor-basis constants at all** — the entire `N_TARGET_BASES … EYE_LAG_WIN_MS` block and all `INCLUDE_*` flags must be brought over from v1 `nhp/config.py` with v2 defaults.
- v2 `tests/test_converter.py` has converter-level tests only; none of v1's design QC tests (`test_design_matrix_full_rank`, `test_no_predictor_aliases_context`, `test_shared_groups_live_in_both_tasks`, `test_additions_*`, `test_step_direction_only_changes_target_locked_columns`) have been ported. They arrive with WP4.
- The mouse core the builder must stay contract-compatible with lives at `/Users/akhilbandi/Documents/Portfolio/code_projects/Context Paper Code/GLM_encoding_model/core/`. Key signatures (verified):
  - `create_cosine_bumps(lag_ms, centers, widths)` in `core/predictor_builder.py`
  - `stack_design_matrices(glm_data_dict, design_matrices, predictor_info, neural_metric='deconv', print_summary=False)` (z-scores X)
  - `prepare_features_for_glm(predictor_info) -> (predictor_info_split, feature_group_size)`
  - `fit_glm_single_session(..., balance_key='choice', balance_levels=(0,1), seed=42, split_random_state=0, equalize_contexts=False)` — note the **defaults are the S5 trap** (`choice`, equalization off); v1 `train.py` overrides to `balance_key='trial_type'`, `balance_levels=None`, `equalize_contexts=True`, `contexts=[1, 2]`.
  - Note on paths: v1 modules bootstrap `core` via `_REPO = 3 × dirname(__file__)`. From `FEF_v2/fef/design/predictors.py` the repo root is **4 levels up** — this must be adjusted or centralized in `fef/__init__.py`.

## 1. Port vs rewrite — v1 module → v2 module map

| v1 source | disposition | v2 target |
|---|---|---|
| `nhp/predictors.py` primitives: `_kernel_bank`, `_event_kernels`, `_multi_event_kernels`, `_event_weights`, `_lagged`, `_direction_basis`, `_zsafe`, the `build()` contiguity contract and asserts | **port unchanged** (PLAN WP4 step 1: "keeping the group architecture and the raised-cosine basis code unchanged") | `fef/design/predictors.py` |
| `nhp/predictors.py::_build_trial` direction + context_direction blocks | **rewrite**: `direction` (48) + `context_direction` (24) → `direction_shared` (48) + `direction_diff` (48); add a `direction_param` switch that instead emits `direction_sac`/`direction_pur` (the WP7 comparison variant) | `fef/design/predictors.py` |
| `nhp/predictors.py::_center_nuisance_within_task` | **port + generalize**: currently centers single-task-support columns (delay boxcar) over their own task's frames; extend to also remove **per-task means from both tasks** for shared columns with a task offset (pupil) | `fef/design/predictors.py` |
| `nhp/config.py` basis/flag block (`N_TARGET_BASES` … `INCLUDE_MAGNITUDE`, `SHARED_PREDICTORS_ONLY`, `REWARD_WIN_SHARED_MS`, `CATCHUP_*`, `EYE_LAG_*`) | **port with v2 defaults** (03_PORT_AUDIT: "keep the flag structure — it is what made the ablations possible"); new flags `INCLUDE_PUPIL=False`, `INCLUDE_CATCHUP_AMPLITUDE=False`, `INCLUDE_MAGNITUDE=False` (all off until WP5, per WP4 step 3), `DIRECTION_PARAM='shared_diff'` | `fef/config.py` (append; do not duplicate what is already there) |
| `nhp/convert.py` | already ported; **small extension only**: read the per-trial `pupil` (n_ms, 1) cell (never read in v1 per VARIABLES.md), NaN/blink-gap interpolation, `_resample_1ms` to bins, store as `trial['movement']['pupil']` | `fef/io/convert.py` |
| `nhp/plot_design.py` | **port with retargets** (paths, `fef` imports, 40 ms default, group list incl. new groups) — this is WP4 step 6's design-vs-behaviour QC plot | `scripts/wp4_design_figure.py` |
| v1 `tests/test_converter.py` lines ~370–560 (design QC tests) | **port + extend** (Monkey-Y case, reparameterization tests, pupil, catchup_amplitude) | `tests/test_design.py` |
| `nhp/train.py`, `nhp/run_pipeline.py` | **NOT ported in WP4** — they are fit machinery (WP5/WP6). WP4 takes only two things from `train.py`: (a) the exact production fit kwargs (for the S5 invariant module, §4), (b) the `prepare()` staging pattern (`convert → build → stack_design_matrices → prepare_features_for_glm` + the `feature_group_size` sum check) which the QC script reuses **without calling any fit** | `fef/design/qc.py` staging helper; `fef/fit/invariants.py` |

New (no v1 counterpart): `fef/design/reparam.py` (closed-form recovery, §2.2), `fef/design/qc.py`, `scripts/wp4_design_qc.py`, `fef/fit/invariants.py`.

## 2. The v2 design spec and every A5/A6 handling point

### 2.1 Groups and column counts (40 ms bins, `BIN_MS=40` already in `fef/config.py`)

Per `docs/05_PREDICTORS.md` §2 — 19 groups; verified sum:

- Always on (Monkey S): `target` 6, `movement` 6, `stim_offset` 4, `go` 4 (sac), `delay` 1 (sac), `jump` 6 (pur), `reward` 4, `direction_shared` 48, `direction_diff` 48, `sustained` 8, `sustained_direction` 32, `catchup_saccade` 6, `catchup_direction` 12, `eye_position` 10, `eye_velocity` 20, `context` 13 → **228 columns** (the WP5-rejects-all floor).
- Behind flags, off by default: `magnitude` 12 (K_targ + K_move × `magnitude_code`), `pupil` 5 (pupil × 5 lags on `EYE_LAG_WIN_MS`, within-task centered), `catchup_amplitude` 6 (`_multi_event_kernels` with `weights=events['catchup_amps']` — the converter already emits aligned `catchup_amps`) → **251 total**, matching the PLAN's upper bound.
- `direction_shared` = [cos θ, sin θ, cos 2θ, sin 2θ] × (6 target + 6 movement kernels); `direction_diff` = same × `ctx_code` (+1 saccade / −1 pursuit sum coding). Target-locked halves of both use the **step-direction-re-signed** angle (`tbasis`), movement-locked halves use `angle` (`dbasis`), exactly as v1's `direction` group did.
- No intercept column; sum coding for context; contiguous `predictor_info` ranges — all contract-preserving so `stack_design_matrices → prepare_features_for_glm → GLM_CV` are reused verbatim later.

### 2.2 Closed-form per-task recovery (`fef/design/reparam.py`)

Because `shared = d⊗K` on all trials and `diff = ctx·d⊗K`, per-task weights are exactly `w_sac = w_shared + w_diff`, `w_pur = w_shared − w_diff`, and the per-task-variant design satisfies `X_per_task = X_shared_diff @ T` for an exact sparse `T` (dir_sac = (shared+diff)/2, dir_pur = (shared−diff)/2). Ship: `recover_per_task_direction_weights(weights, predictor_info)`, the transform `T`, and a test asserting `max|X_pt − X_sd·T| < 1e-9` on real trials. Document that recovered **target-locked** tuning is in stimulus (step-re-signed) coordinates, movement-locked in movement coordinates — WP7's tuning-curve reconstruction depends on this convention.

### 2.3 A5/A6 — every place the degeneracies must be handled

**A5-1: `jump` is degenerate for Monkey Y (0% forward-step, all 10 sessions).** With `jump ≡ −1` on every pursuit trial, the group's columns equal `−K_targ·1[pursuit] = −(target − ctx_targ)/2` — an **exact linear combination** of the `target` and `context` groups → rank-deficient design. Handling:
  - `fef/design/predictors.py`: builder takes the trial set's jump levels (computed from the glm dict, not hardcoded) and **drops the `jump` group** when pursuit trials carry <2 jump levels. Dropping, not zero-width: a zero-width group breaks `feature_group_size` and an all-zero group breaks the rank test after z-scoring. Group order for the remaining groups is unchanged, so S-arm indexing is untouched (PLAN WP4 step 4's requirement) — downstream code must key groups by **name** via `predictor_info`, never by position; add a test that asserts this.
  - Cross-check the data-driven decision against `fef/config.py::JUMP_DEGENERATE_MONKEYS` and fail loudly on mismatch (an S session with one jump level would be new information, not something to silently absorb).
  - `fef/design/qc.py` degeneracy report: per session, jump levels present, forward-step fraction (era 1 ~50%, era 2 ~25%, Y 0% per `STEP_DIRECTION_ERAS`), and which groups were dropped.
  - Note in `results/WP4_design.md`: with `jump` dropped, Monkey Y's budget is asymmetric (saccade-exclusive `go`+`delay` = 5 cols, pursuit-exclusive = 0). v1's symmetric-budget test (`|sac_only − pur_only| ≤ 4`) therefore applies to **Monkey S designs only**; for Y it asserts the asymmetry is exactly the documented one.

**A5-2: `step_direction` for Monkey Y (all-backward).** The re-sign stays **on** — it is geometry, not a fitted contrast (backward-step targets appear at `angle+180`). But with all pursuit trials backward, `tbasis_h1 = ctx·dbasis_h1`, so the harmonic-1 target-locked columns of `direction_shared` and `direction_diff` **swap roles** (shared_h1_targ = ctx·d₁⊗K_targ, diff_h1_targ = d₁⊗K_targ); harmonic-2 does not flip (cos 2(θ+180) = cos 2θ). No rank deficiency (verify with the Y rank test), but the closed-form recovery and any interpretation of "shared vs diff" target-locked h1 weights for Y must apply the same convention. Document in `reparam.py` and the results doc; add a Y-specific test that the design is still full rank and that recovered per-task target tuning round-trips correctly through the swap.

**A5-3: `magnitude` degenerate for Monkey Y (one eccentricity, one ramp speed).** `_add_magnitude_code`'s `sd if sd > 0 else 1.0` guard makes `magnitude_code ≡ 0` for Y → 12 all-zero columns → NaN under z-scoring → rank failure. Handling: builder drops `magnitude` when **both** tasks are single-level (Y), even when `include_magnitude=True` — the flag-on path must be safe for Y because WP5's sensitivity sweeps and any future Y ablation will toggle it. If only **one** task is single-level (no current session, but assert anyway), the group becomes task-specific — warn and record, because that changes its aliasing class. Test on a Y session with `include_magnitude=True`.

**A5-4: magnitude levels non-universal within Monkey S** — `0142a` ramp speeds {15, 20}, `0147a` eccentricities {10, 15, 20}. The per-session, within-task z-scoring in `_add_magnitude_code` keeps the columns valid (≥2 levels is non-degenerate; 0147a's 3 levels just make it a graded regressor), so no builder change — but three handling points:
  - QC script **measures** the levels per session from the data and asserts they match `MONKEY_CONDITIONS` + `SESSION_CONDITION_EXCEPTIONS`; a mismatch is a stop-and-report, per the S10 spirit.
  - Degeneracy report records the level sets so WP5's `magnitude` ablation (S probes only, per amendment to WP5 step 1) and any cross-session weight comparison know 0142a/0147a are not level-comparable with the rest.
  - `results/WP4_design.md` states explicitly that `magnitude_code` is a within-session z-score, so its fitted weights are per-session contrasts, not deg-comparable across sessions.

**A6-1: four repeated-block sessions** (`0145a` mdir1/mdir2/purs1/purs2; `Ya_250522_s399` purs1/purs2/purs3 join `0146a`, `0147a`). The ported converter's `task_blocks()` already pools by prefix (`mdir*`/`purs*`) so the three-way `purs` repeat is handled by existing code — but it has never been **exercised** on the two new sessions in the design path. Handling: the WP4 QC run builds designs for all four; the per-session report lists blocks pooled and per-block trial counts; `tests/test_design.py` pins that `0145a` and `Ya_250522_s399` produce one contiguous design with both contexts present and the expected pooled trial counts (from `results/WP0_data_validation.md`).

**A6-2: time-vs-task decorrelation un-measured for the two new repeated-block sessions.** A6 says the decorrelation argument "has not been re-measured". WP4's aliasing QC is exactly the place to close this at zero cost: the QC script computes `r(abs_time, ctx_main)` per session (frame-level, from `trial['abs_time']`/`time_norm` already in the dict) and reports it for all 26, flagging the four repeated-block sessions against v1's measured 0.512/0.773 vs the 0.72–0.87 band. This lands in the degeneracy report and discharges the config comment "do so before relying on it".

## 3. QC checks and scripts (WP4 acceptance)

### 3.1 `fef/design/qc.py` — the measurements as library functions

All computed on the **same X the GLM will see**: `stack_design_matrices(glm, dm, pinfo, neural_metric='spikes')` (which z-scores), not a hand-rolled zscore, so the QC numbers are the fit's numbers. Functions:

- `design_qc(X, names, pinfo, ctx_frames) -> dict` with:
  - **rank**: `matrix_rank` == n_cols (via eigvals of the 251×251 Gram matrix — cheap at ~200k frames);
  - **condition number** (v1: 77.4 at 204 cols; target < 100; **must be re-measured**, 05_PREDICTORS §2 "v1's QC numbers do not carry over");
  - **aliasing**: max |r| of every column with `ctx_main` (v1: 0.299; target < 0.35), plus the top-10 offending columns by name — the new risk columns are `pupil` (before/after within-task centering, per 05_PREDICTORS §4), `direction_diff` (ctx-signed) and `jump`;
  - cross-group max |r| summary (v1 expected within-family 0.84–0.85; flag anything new above that);
  - per-group task-liveness class (shared / sac-only / pur-only / **partially dead = failure**), the v1 `test_shared_groups_live_in_both_tasks` logic as a callable;
  - `feature_group_size` sum check against `X.shape[1]` (ported from `train.py::prepare`).
- `degeneracy_report(session, glm) -> dict`: monkey/arm, blocks pooled + per-block trial counts, jump levels + forward fraction, magnitude levels per task (vs config expectation), groups dropped and why, `r(abs_time, ctx_main)`, condition-level exceptions.

### 3.2 `scripts/wp4_design_qc.py` — the driver (the "~1 h, no fits" compute)

For **all 26 sessions × each probe** (per-probe because artifact rejection uses the probe's population rate, so trial sets differ by hemisphere; 48 builds): build the converter dict, run the builder in **three configurations** — (a) v2 default 228-col, (b) all-flags-on 251-col, (c) `direction_param='per_task'` variant — and emit:

- `results/WP4_design_qc.csv` — one row per session × probe × config: n_cols, rank, cond, max|r| vs ctx, worst column, groups dropped;
- `results/WP4_degeneracy_report.csv` — one row per session (the A5/A6 artifact WP5 reads);
- `results/WP4_design.md` — the QC table, the degeneracy report, the acceptance verdict per criterion, and the documented fallback: **if cond ≥ 100, reduce `DIRECTION_HARMONICS` before dropping groups, and report the change** (PLAN WP4 acceptance).

If the full 26-session sweep overruns the ~1 h budget (the .mat loads dominate), the fallback split is: full three-config QC on DEV4 + `0142a` + `0147a` + the four repeated-block sessions + 2 representative Y sessions, and default-config-only on the remainder — but state in the results doc which sessions got which.

### 3.3 `scripts/wp4_design_figure.py`

Port of `nhp/plot_design.py`: behaviour rows, one heatmap row per group (now 17–19 rows incl. `direction_shared`/`direction_diff`), spike raster; run on `0136a` lFEF at 40 ms and on one Monkey Y session (where the missing `jump`/`magnitude` rows make the degeneracy handling visible). Output to `figures/wp4/design_vs_behaviour_{session}.png/.svg`.

### 3.4 `tests/test_design.py`

Ported from v1 + new, all runnable on `0136a` (plus one Y `.mat` fixture):

1. group contiguity / names-width contract (port)
2. full rank, default config (port; now 228 cols)
3. full rank with every optional group on (port; 251 cols) — 05_PREDICTORS §7 "every optional group toggled on still full rank"
4. no predictor aliases context, default and all-on (port; assert < 0.5 hard, report the 0.35 target in QC)
5. shared-or-cleanly-task-specific, with the symmetric-budget assert **conditioned on arm** (S: |sac_only − pur_only| ≤ 4; Y: documented asymmetry)
6. `step_direction` changes only target-locked columns (port)
7. **Monkey-Y case** (PLAN WP4 step 4 "Test it"): jump + magnitude dropped, design full rank, group order stable, S indexing unchanged
8. reparameterization: `X_per_task == X_shared_diff @ T` to 1e-9; closed-form recovery round-trip; the Y h1-swap case
9. pupil: present in trial dict, within-task centered → |r| with ctx_main below threshold
10. `catchup_amplitude`: weights aligned with `catchup_saccades` (the `_multi_event_kernels` length-mismatch raise is the guard)
11. repeated-block sessions `0145a` / `Ya_250522_s399` build one design with both contexts and expected counts
12. S5 invariant module contents (see §4)

## 4. S5 balancing invariants to assert in code (`fef/fit/invariants.py`)

WP4 fits nothing, but it is where the invariant becomes code so WP5's harness cannot recreate v1's two failures:

- One canonical dict, e.g. `PRODUCTION_FIT_KWARGS = dict(contexts=[CTX_SACCADE, CTX_PURSUIT], balance_key='trial_type', balance_levels=None, equalize_contexts=True, seed=42, split_random_state=0, context_names=CONTEXT_LABEL)` — the exact overrides v1 `train.py::fit` passes, against `fit_glm_single_session`'s dangerous defaults (`balance_key='choice'`, `equalize_contexts=False`).
- `assert_production_balancing(fit_kwargs)` — raises listing every mismatched key. Any comparison harness (ablation, coupling, subpop LOO) must call it on **both arms**; this is the check that would have caught both v1 failures (equalization-off `dFDE_pur = +0.0183` artifact; `subpop_loo`'s `balance_key='choice'` vs base `'trial_type'`).
- `assert_no_trial_subsetting(...)` — refuse a `trial_step`/subset argument in any two-arm comparison (S5: "never run a comparison on a `--trial-step N` subset").
- A pytest pinning `PRODUCTION_FIT_KWARGS` values literally, so drift in either the dict or `fit_glm_single_session`'s call site fails a test rather than a science claim (05_PREDICTORS §7: "Assert the balancing kwargs in the harness; do not rely on remembering").

## 5. File-by-file work list with rough effort

| file | work | effort |
|---|---|---|
| `FEF_v2/fef/config.py` | append predictor-basis block from v1 `nhp/config.py` (`N_TARGET_BASES`…`EYE_LAG_WIN_MS`, windows, `SHARED_PREDICTORS_ONLY`, catchup constants) + v2 flags (`INCLUDE_MAGNITUDE/PUPIL/CATCHUP_AMPLITUDE = False`, `DIRECTION_PARAM='shared_diff'`), each with its measurement comment | ~1 h |
| `FEF_v2/fef/design/predictors.py` | port `NHPPredictorBuilder` (~600 lines) with: shared/diff reparameterization + `direction_param` switch, new groups, data-driven degenerate-group dropping with config cross-check, generalized within-task centering, repo-root path fix (4 dirnames) | ~4–6 h (largest item) |
| `FEF_v2/fef/design/reparam.py` | transform `T`, `recover_per_task_direction_weights`, step-direction convention docs | ~1–2 h |
| `FEF_v2/fef/design/qc.py` | `design_qc`, `degeneracy_report`, liveness classifier, staging helper reusing `stack_design_matrices`/`prepare_features_for_glm` | ~2 h |
| `FEF_v2/fef/io/convert.py` | pupil extraction (read `tbl['pupil']` (n_ms,1) cell, blink-gap interpolation, `_resample_1ms`, store in `movement`) | ~1–2 h |
| `FEF_v2/fef/fit/invariants.py` | `PRODUCTION_FIT_KWARGS`, `assert_production_balancing`, `assert_no_trial_subsetting` | ~1 h |
| `FEF_v2/scripts/wp4_design_qc.py` | 26-session × probe × 3-config sweep, CSVs + `results/WP4_design.md` writer | ~2–3 h + ~1 h runtime |
| `FEF_v2/scripts/wp4_design_figure.py` | port of `nhp/plot_design.py`, 0136a + one Y session | ~1 h |
| `FEF_v2/tests/test_design.py` | ~12 tests per §3.4 (ported + new) | ~3–4 h |
| `FEF_v2/results/WP4_design.md` | QC table, degeneracy report, acceptance verdicts, caveats (Y budget asymmetry, magnitude non-comparability, h1 swap) | ~1 h |

Total: roughly 2–3 working sessions. Sequencing: config → predictors port with the v1 group set (get v1 parity green) → reparameterization swap → new groups + degeneracy handling → QC module/tests → 26-session sweep → figure + results doc.

**Open items to flag in the results doc (not scope creep, just decisions):** (1) the GLM trial filter still uses `DROP_DEAD_TRIALS`; WP1/WP0.5 made the recording-truncation gate primary — recommend wiring `results/WP0.5_recording_truncation.csv` into the converter's trial filter in WP5's staging rather than WP4, but say so; (2) `catchup_amplitude` weight scale (raw deg vs centered) — recommend raw, decided before the WP5 ablation; (3) S9 guard: nothing here reopens retinal slip / target velocity / signed accel / drift — the flags port over but stay off with their v1 evidence comments intact.

### Critical Files for Implementation

- /Users/akhilbandi/Documents/Portfolio/code_projects/Context Paper Code/GLM_encoding_model/NHP_FEF/nhp/predictors.py (the port source — group architecture, basis primitives, centering, build contract)
- /Users/akhilbandi/Documents/Portfolio/code_projects/Context Paper Code/GLM_encoding_model/NHP_FEF/FEF_v2/fef/design/predictors.py (the port target; currently empty scaffold)
- /Users/akhilbandi/Documents/Portfolio/code_projects/Context Paper Code/GLM_encoding_model/NHP_FEF/FEF_v2/fef/config.py (degeneracy facts already present; predictor-basis block and flags must be added)
- /Users/akhilbandi/Documents/Portfolio/code_projects/Context Paper Code/GLM_encoding_model/NHP_FEF/FEF_v2/fef/io/convert.py (trial-dict supplier; pupil extraction is the one required change)
- /Users/akhilbandi/Documents/Portfolio/code_projects/Context Paper Code/GLM_encoding_model/core/session_pipeline.py (the contract WP4 must not break: `stack_design_matrices`, `prepare_features_for_glm`, and the `fit_glm_single_session` defaults the S5 invariants guard against)