# Port audit — what to keep from v1, change, or discard

v1 (`../..`) is a mature project: ~180 KB of Python, 84 passing tests, an
ablation harness, and two completed coupling analyses. Almost none of it should
be rewritten. The failures in v1 were **scientific-framing** failures, not
engineering ones — and the engineering is where the hard-won correctness lives.

---

## Port as-is (highest value, most expensive to rebuild)

| module | why |
|---|---|
| **`nhp/matio.py`** (32 KB) | reverse-engineered MCOS / v7.3 `.mat` reader — reads the authors' processed MATLAB tables **without MATLAB**, including `eyePos` in degrees and the event times, rather than re-deriving them from event codes. Resolves the repeated-block ambiguity (0146a `mdir1/mdir2/purs1/purs2`, 0147a `mdir1/mdir2/purs1`) with three independent witnesses (`_dat_conditions`, `_outcome_agreement`, `_structure_agreement`). Without those, 0147a silently mis-decodes and reads the **photodiode trace as `eyePos`**. Pinned by `tests/test_matio.py`. |
| **`nhp/convert.py`** (29 KB) | spike binning, event extraction, derived kinematics, and the dead-trial stability gate. Contains the `_is_empty_cell` fix: MATLAB stores `[]` in a cell as a uint64 dataset holding the array's *dimensions* tagged `MATLAB_empty=1`, so naive reading gave every silent unit fabricated spikes at t = 0 and 1 ms (64/374 units, 128 fabricated spikes per trial). |
| **`nhp/subpop_loo.py`** | the leakage-free within-target LOO subpopulation model — **the analysis that worked.** Includes the `fit_kwargs` passthrough that fixed the base/coupling balancing mismatch. |
| **`tests/test_matio.py`, `tests/test_converter.py`** | 84 tests, including the fix for the failure mode where the test suite globbed for data in the repo only, so once data moved to the server **23 data-dependent tests silently skipped** and the suite was green while exercising nothing. That is how the loader bug reached the pipeline. |
| **raised-cosine basis + group-lasso Poisson GLM core** (`core/session_pipeline.py`, mouse repo) | shared with the mouse analysis; keeping it shared is what makes the two datasets comparable. |

## Port with changes

| module | change |
|---|---|
| `nhp/predictors.py` | keep the group architecture and basis code; reparameterize direction into `direction_shared` / `direction_diff`; add `pupil`, `catchup_amplitude`; turn `magnitude` on pending ablation. See `05_PREDICTORS.md`. |
| `nhp/config.py` | keep the flag structure (it is what made the ablations possible). New defaults: `BIN_MS = 40`, coupling `exclude_col` **on**, 26-session inventory, Monkey Y handling (single eccentricity, single ramp speed). |
| `nhp/cpi.py` | keep `classify` and the whole artifact-guard apparatus — the `either` gate, `credible`/`cd_credible`, `cpi_edge_artifact`, `suggest_threshold`. That logic is correct and was expensive to get right. **Add** DGI, reliability, and `CPI_dir` as first-class columns. |
| `nhp/coupling.py` | keep the structure and `slope_report` (raw + rate-partial). **Fix `exclude_col=None` -> proper leave-one-out.** Add per-task gain reporting. |
| `nhp/run_pipeline.py` | keep the resumable batch driver, shared runner, per-session try/except. Retarget to 26 sessions and the model-centric output tree. |
| `nhp/aggregate.py` | keep `build_registry()` auto-discovery and the session-level slope report (per-probe r -> mean +/- SEM). Session-level is the right unit of analysis and v1 got that right. |
| `notebooks/Figure_4_FEF_analysis_plots.ipynb` | keep as the template for the v2 figure notebook — registry-driven, matches the mouse notebook conventions. |

## Discard / archive

| item | reason |
|---|---|
| everything under `results/scrappy/` | pre-gate, pre-design-fix, 25 ms era, and **fit on a superseded export** (see below). v1's own README says `cpi_units_v1.csv` and friends "should not be interpreted". |
| v1 / v1.1 design matrices and their figures | superseded by the 204-column design |
| `notebooks/01_convert_and_inspect.ipynb`, `02_glm_and_cpi.ipynb` | superseded |
| flat `figures/` dump (60+ files, mixed eras) | replace with per-model figure directories |
| `matlab/export_nhp_tables.m` | keep as a documented fallback; unused since `matio.py` works |

---

## BLOCKER — re-validate before porting any constant

Every stored v1 result was computed on `*_g0-171af6ac94149c62.mat`. The data on
disk is now **`*_g0-044e61186379fd29.mat`** — a different export, uniformly
across all 26 files. The sorting, QC, or table construction may have changed.

**Do this first, before anything else:**

1. Load `kendra_scrappy_0136a` with the ported `matio.py` and confirm it decodes
   at all (the MCOS layout could have moved).
2. Check against v1's verified data facts:
   - lFEF **374** units, rFEF **430** units, probe depths 7.2 / 9.8 mm
   - saccade `mdir1`: 432 trials -> **400 correct**, exactly 50 per direction
   - pursuit `purs1`: 1467 trials -> **1330 correct**, 82-84 per direction
   - event medians: `TARG_ON` 533, `FIX_OFF` 1360, `saccadeOnset` 1562,
     `PURSUIT_TARG_ON` 1028, `pursuitOnset` 1142 ms
   - mean rates 7.7 Hz (sac) / 3.6 Hz (pur)
   - measured saccade amplitudes 10.45 / 19.51 deg vs commanded 10 / 20
3. Run `pytest tests/` against the new files. **Gate on 0 skipped, not on a
   count** — the v1 docs report 37, 75, and 84 passing at different dates. A
   skipped data-dependent test means the discovery glob is pointing at the wrong
   place again.

If (2) does not match, **every ported threshold, expected number, and sanity
check in the v1 docs is stale** and has to be re-derived. Say so loudly rather
than assuming continuity.

Also new in the data and never analyzed: **5 additional Monkey S sessions**
(0139a, 0142a, 0145a, 0158a, 0159a) and **all 10 Monkey Y sessions**. 

**Both monkeys are pooled from the start** (decision of 2026-08-03) — there is no
held-out replication set. All 26 sessions enter every analysis, with the four
guards in `../prompts/STANDING_RULES.md` S1 substituting for it. The animals are
not exchangeable, though: Monkey Y has one target eccentricity and one ramp speed
where S has two, plus larger fixation windows and different target sizes. The
`magnitude` predictor group is degenerate for Y, and monkey enters every
session-level statistic as a factor.
