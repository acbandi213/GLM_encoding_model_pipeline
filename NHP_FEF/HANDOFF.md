# NHP FEF GLM — session handoff

Purpose: run the finalized behavior-only GLM on **all neurons, both hemispheres**
of `kendra_scrappy_0136a` (and additional sessions as they arrive), producing the
per-neuron saccade-vs-pursuit CPI table. The design matrix, trial gating, and
balancing are **locked and validated** — this run is meant to execute, sanity-
check against the numbers below, and stop before coupling.

> **One-liner if you read nothing else:**
> `cd NHP_FEF && python -u -m nhp.run_session kendra_scrappy_0136a_g0-171af6ac94149c62.mat --model-dir GLM_cpi_v2 --model-prefix glm_cpi_v2`
> runs both probes at the locked settings (25 ms bins, dead-trial gate on, equal
> saccade/pursuit balancing on). ~15 min/probe on this Mac; faster on M2 Ultra.

---

## 0. The project in one paragraph

Port the mouse-PPC Poisson GLM encoding pipeline to macaque FEF Neuropixels
(Noneman/Lopez/Smith/Mayo). One GLM per neuron fit on **both tasks pooled**
(memory-guided saccade + step-ramp pursuit), then held-out fractional deviance
explained (FDE) evaluated **separately per task**:

```
CPI = (FDE_saccade - FDE_pursuit) / (FDE_saccade + FDE_pursuit)
```

Saccade = context 1, pursuit = context 2, so the mouse `vis_aud_ci` code becomes
this CPI unchanged. **Goal downstream:** add functional coupling and test whether
context-invariant neurons couple more than context-dependent ones (mouse r≈−0.27).
Coupling is NOT part of this run — see §7.

---

## 1. Environment / prerequisites

- **Repo:** `GLM_encoding_model/` with the subpackage `NHP_FEF/`. Run everything
  from inside `NHP_FEF/` (the modules add the repo root to `sys.path`).
- **Deps (known-good):** Python 3.11, numpy 1.26, scipy, pandas, scikit-learn
  1.2, tensorflow 2.16 (the GLM uses TF), h5py, matplotlib, PyPDF2 (only for
  reading papers). No MATLAB needed — the `.mat` is read directly by
  `nhp/matio.py` (a reverse-engineered MCOS/v7.3 reader).
- **Data:** the session `.mat` (`kendra_scrappy_0136a_g0-171af6ac94149c62.mat`)
  in `NHP_FEF/`. Additional sessions: same schema, drop them in and glob.
- **Results root:** `NHP_FEF/results/` (set via `use_nhp_results_dir()`, which
  rebinds `core.session_pipeline.BASE_DATA_PATH` — already wired in the runner).
- **M2 Ultra note:** the GLM is TF-based and CPU-bound here; the 374/430-unit
  fits parallelize across units, so more cores = faster. Expect well under
  15 min/probe. Nothing is GPU-specific.

---

## 2. What to run

**Both probes, locked settings (this is the deliverable):**
```bash
cd NHP_FEF
python -u -m nhp.run_session kendra_scrappy_0136a_g0-171af6ac94149c62.mat \
    --model-dir GLM_cpi_v2 --model-prefix glm_cpi_v2
```
Outputs, per probe `p ∈ {0=lFEF, 1=rFEF}`:
- `results/scrappy/0136a_<hemi>/cpi_units.csv` — per-unit table (one row/unit).
- `results/scrappy/0136a_<hemi>/GLM_cpi_v2/glm_cpi_v2_full.pkl` — raw fit results.
- `results/scrappy/0136a_cpi_units.csv` — both hemispheres concatenated.
- A printed CPI summary per probe + pooled.
- **`figures/cpi_distribution_0136a.png`** — the CPI figure (the mouse panel-d
  reproduction: histogram + KDE with Pursuit/Saccade poles, and CI/CD bars). This
  is auto-generated at the end of `run_session`. Regenerate or point at another
  table with `python -m nhp.plot_cpi [table.csv] [--recenter]`. `--recenter`
  subtracts the median for the baseline-corrected view (see §6).

**Multiple sessions:** `python -u -m nhp.run_all_sessions` globs `SESSIONS_DIR`
(`nhp/config.py`) for session `.mat`s and runs each per probe, aggregating to one
master table. Confirm `SESSIONS_DIR` points at the folder of `.mat`s first.

All defaults are already correct — do NOT pass `--bin-ms` etc. unless
experimenting. The locked config (`nhp/config.py`): `BIN_MS=25`,
`DROP_DEAD_TRIALS=True`, `DEAD_RATE_FRAC=0.30`, `INCLUDE_GO/DELAY=True`,
`INCLUDE_RETINAL_SLIP/TARGET_VELOCITY/DRIFT=False`, and the runner passes
`equalize_contexts=True`.

---

## 3. Expected numbers — sanity-check against these

From this Mac, `0136a_lFEF` (probe 0), gated + 25 ms + equal balancing:

| quantity | value |
|---|---|
| units | 374 |
| trials after gate | 397 saccade / 340 pursuit (was 397 / 661) |
| firing-rate ratio sac/pur | **1.10×** (was 2.14× before gate) |
| gated units (`FDE_full>0.1` & both per-task FDE>0.02) | **60** (was 45 pre-gate) |
| median `FDE_saccade` / `FDE_pursuit` (gated) | 0.131 / 0.098 → **ratio 1.34×** |
| median signed CPI (gated) | **+0.207** (mouse: ~0.00) |
| median \|CPI\| (gated) | 0.358 (mouse: 0.226) |

`0136a_rFEF` (probe 1) has 430 units and fits the same way; it historically shows
the same qualitative pattern (its pre-gate gated-n was ~20, expect more post-gate).
If lFEF's gated-n, rate ratio, and signed CPI land near the table above, the run
is correct. **Red flags:** `FDE_pursuit` median ~0.000, rate ratio ~2×, or gated-n
in single digits → the dead-trial gate did not run (check `DROP_DEAD_TRIALS`).

---

## 4. Design matrix (locked) — see DESIGN_MATRIX.md for full detail

182 predictors, 13 groups, full rank, condition number 62.7, max correlation with
the task indicator 0.298. Built by `nhp/predictors.py`, config in `nhp/config.py`.
Shared groups (target, movement, reward, direction, context, context×direction,
sustained, sustained_direction, catchup_saccade, eye_position, eye_velocity) +
saccade-only `go`, `delay`. Pursuit is served by the shared sustained + signed
eye_velocity groups. Retinal slip / target velocity were **dropped** (ablation:
neither lifts FDE_pursuit over eye velocity). Drift regressor **dropped** (0.886
collinear with task; handled by trial gating instead).

---

## 5. Trial gating & balancing (locked) — the step that got us here

Two problems fixed, both because the tasks are recorded in **time-segregated
blocks** (saccade 0–18 min, then pursuit 19–86 min):

1. **Dead-recording tail.** The pursuit block runs down toward zero spikes
   (r=−0.87 with session time); ~321 of 661 pursuit trials are near-dead. The
   converter stability gate (`_reject_artifacts`, `DROP_DEAD_TRIALS`) drops them
   task-blind (population rate < 0.30 × the alive baseline). This is the lever
   that took the FDE ratio from 2.71× → 1.34× and rate ratio 2.14× → 1.10×.
2. **Unequal counts.** `equalize_contexts=True` caps both tasks at the global
   per-direction minimum so training sees equal saccade/pursuit trials. Measured
   to NOT change FDE here (the gate already rate-matched), but keeps the training
   set cleanly symmetric.

---

## 6. THE key open item — residual FDE asymmetry

The gated result still has **signed CPI +0.207 / FDE ratio 1.34×** — saccade is
fit better than pursuit. This is NOT closable by more balancing (cross-task
equalization tested: no effect; the top-50 units are already at 1.07×, so the
residual lives in lower-SNR units). It is most likely **intrinsic**: a saccade is
a sharp, high-rate, well-timed burst that a Poisson GLM predicts well; pursuit is
a smooth, sustained, lower-modulation response that is harder to predict per
neuron even when rate-matched.

Why it matters: the mouse had signed CPI = 0 (visual/audio are two cues for the
*same* behavior), which is what makes its |CPI| a clean preference measure. A +0.2
baseline offset here biases the CI/CD classification toward CD. **Decision needed
in step 3 (not this run):** either (a) accept and baseline-correct (subtract the
population-median signed CPI before classifying), (b) report signed + |CPI| with
the offset stated, or (c) a rank/within-task-normalized CPI. Do not silently
compare |CPI| or CI/CD fractions to the mouse without addressing this.

Secondary caveats: (i) `go`/`delay` give saccade two groups pursuit lacks
(legitimate task structure, but it contributes to the asymmetry — worth an
ablation if you want to bound it); (ii) the slip ablation ran pre-gate and could
be re-confirmed on clean trials (effect was +0.0003, so don't expect a change).

---

## 7. What NOT to do

- **Do not run coupling yet.** `nhp/coupling.py` + `nhp/run_coupling.py` exist and
  are a faithful port of the mouse readout, but they must run on the **gated**
  data and only after the residual-asymmetry decision (§6). Earlier coupling
  results in `results/` were on drift-contaminated data — ignore them.
- **Do not trust old result CSVs.** `cpi_units_v1.csv`, `cpi_units_v11_10ms.csv`,
  `cpi_units_v11_25ms.csv` are superseded (pre-gate / older design). The v2 run
  above overwrites `cpi_units.csv` with the current pipeline.
- **Do not re-enable drift or slip** without re-checking the collinearity /
  ablation (config flags exist for experiments, but the defaults are the
  validated choices).
- **Do not change `BIN_MS` or the gate** for the production run — they are the
  validated settings.

---

## 8. Orientation — key files

| file | role |
|---|---|
| `nhp/matio.py` | MCOS/v7.3 `.mat` reader (no MATLAB needed) |
| `nhp/convert.py` | `NHPSessionConverter`: bin spikes, filters, **stability gate** |
| `nhp/predictors.py` | `NHPPredictorBuilder`: the 182-predictor design |
| `nhp/train.py` | `NHPGLMRunner`: stack → fit → CPI table; sets `equalize_contexts` |
| `nhp/cpi.py` | CPI math, gating (`classify`), summary |
| `nhp/run_session.py` | one session, both probes → tables (**run this**) |
| `nhp/run_all_sessions.py` | batch over `SESSIONS_DIR` |
| `nhp/coupling.py`, `run_coupling.py` | coupling readout (v2 — do not run yet) |
| `nhp/plot_design.py` | design-vs-behavior QC plot |
| `nhp/plot_cpi.py` | the CPI figure (mouse panel-d reproduction); auto-run by run_session |
| `core/session_pipeline.py` | shared mouse pipeline: `fit_glm_single_session` (now takes `seed`, `split_random_state`, `equalize_contexts`), `add_coupling_predictor` |
| `DESIGN_MATRIX.md` | full design reference |
| `tests/` | `test_converter.py`, `test_stratifier_backcompat.py` (run `pytest tests/` — 37 pass), plus `ab_*.py`/`bin_size_sweep.py` experiment scripts |

Sanity before the big run: `python -m pytest tests/ -q` (expect ~37 pass), and
`python -m nhp.plot_design` to regenerate `figures/design_vs_behaviour.png`.

---

## 9. Next steps after this run (for reference, not this session)

1. Decide the residual-asymmetry handling (§6) → finalize the CPI/CI-CD readout.
2. Run coupling (`nhp/run_coupling.py`) on the gated data, multi-seed, with the
   rate-controlled partial correlation — test the |CPI|-vs-coupling-gain slope
   against the mouse r≈−0.27. Note the RNN work found this slope noise-dominated,
   so read it multi-seed, not single-fit.
3. Batch additional sessions; aggregate; compare the FEF |CPI| distribution to
   the mouse PPC distribution (after the §6 correction).
