# NHP FEF GLM — session handoff (2026-07-24)

Self-contained prompt for a fresh Claude Code session. The encoding-model
predictor design has been re-evaluated and is settled; your job is to fit the
model across all sessions on the server, then run the coupling readout, being
careful NOT to conclude anything about PPC-generalization until the modeling is
solid. Read this whole file first. Deeper detail lives in the auto-memory files
(see §9).

---

## 0. One-liner

Data + results now live ONLY on the lab server. The predictor testing showed
**pursuit is shot-noise-limited, not predictor-limited — the lever is bin size
(40 ms), not new regressors.** Fit the base model on all 11 sessions at 40 ms,
then base+coupling, then recompute CPI and the |CPI|-vs-ΔFDE coupling slope —
and do NOT declare "FEF doesn't generalize to PPC" until the pursuit fit is as
good as it can be and the sac>pur performance imbalance is understood.

---

## 1. Server setup (IMPORTANT — nothing local)

- **Data (11 sessions, read-only):** `/Volumes/Akhil Data/Akhil/FEF_Data/*_g0-*.mat`
  (Pitt runyan-fs mount). Sessions: 0136a 0137a 0138a 0140a 0141a 0143a 0144a
  0146a 0147a 0149a 0160a.
- **Results (write here, NOT locally):** `/Volumes/Akhil Data/Akhil/FEF_Data/model_results/`
- `nhp/config.py` already defaults `SESSIONS_DIR`/`RESULTS_DIR` to the server
  (env overrides `NHP_SESSIONS` / `NHP_RESULTS`). Verify the mount is up:
  `python -c "from nhp import config as C,run_pipeline as p; print(len(p.find_sessions()),'sessions',C.RESULTS_DIR)"`
  → should print `11 sessions .../model_results`.
- Do NOT write fits to the local repo. Old local results (`NHP_FEF/results/`,
  `NHP_FEF/data/`) are from prior sessions — treat as scratch/history; the user
  wants the server used going forward.

Run everything from inside `NHP_FEF/` (modules add the repo root to `sys.path`).
Env: anaconda py3.11, tensorflow 2.17; `python -m pytest tests/ -q` → 38 pass.

---

## 2. Project + goal

Port the mouse-PPC Poisson-GLM functional-coupling result to macaque FEF. One
GLM per neuron, fit on saccade + pursuit pooled, held-out fractional deviance
explained (FDE) read per task. `CPI = (FDE_sac − FDE_pur)/(FDE_sac + FDE_pur)`
(saccade=ctx 1, pursuit=ctx 2). Downstream: does adding population-coupling
predictors help context-INVARIANT (|CPI|≈0) neurons more than context-DEPENDENT
(|CPI|≈1) ones? Mouse PPC: r(|CPI|, coupling-gain) ≈ −0.27.

---

## 3. What's built (all in `nhp/`)

- `run_session.py` — base GLM per probe (=hemisphere) → `cpi_units.csv`. Accepts
  a shared `runner`.
- `run_coupling.py` — base + coupling (5 pop-PCs × causal lag bases) → per-neuron
  ΔFDE/gain; `run_coupling_session(runner=, seeds=, skip_existing=)`.
- `run_pipeline.py` — **the batch driver.** `python -m nhp.run_pipeline
  [--seeds 0 …] [--bin-ms 40] [--skip-existing] [--stages base coupling]
  [--aggregate-only]`. One HDF5 load/session (shared runner), robust per-session
  try/except, resumable. Writes `model_results/all_sessions_{cpi_units,coupling}.csv`.
- `aggregate.py` — `build_registry()` auto-discovers fitted probes; pooled CPI +
  coupling-slope reports incl. SESSION-LEVEL slope (per-probe r → mean±SEM).
- `cpi.py` — `classify()` with `GATE_MODE='either'` (responsive if EITHER
  per-task FDE > 0.1). `coupling.py` — `slope_report()` (Pearson + rate-partial-r).
- Figure-4 replica notebook `notebooks/Figure_4_FEF_analysis_plots.ipynb` is
  registry-driven (pools every fitted session automatically; matches the mouse
  `analysis/notebooks/Figure_4_analysis_plots.ipynb` cell-13 style).

---

## 4. Scientific findings so far (the arc — so you don't repeat it)

1. **Base pipeline validated** on 0136a; **either-context gate** adopted (keeps
   the CD/edge population a both-tasks gate discards).
2. **L/R disparity = FEFsac vs FEFsem.** lFEF saccade-dominant, rFEF pursuit-
   shifted; ANALYZE HEMISPHERES SEPARATELY (opposite CPI baselines).
3. **5-session coupling: flat slope** (Pearson ≈ 0, rate-partial-r positive),
   robust to gate threshold and to CPI-bias correction. BUT — see #6 — do not
   call this a real null yet.
4. **"Only ~10% responsive" is mostly a calcium-threshold artifact.** The 0.1
   FDE cut is calcium-calibrated; even PSTH-R²>0.2 neurons floor at single-trial
   FDE ~0.05 on spikes. Re-gating on **PSTH R²>0.2 → 40.5% responsive = the
   mouse's 40.6%.** Report responsiveness on tuning capture, not the calcium cut.
5. **The CPI distribution is saccade-skewed (signed CPI +0.45) because the model
   fits saccade 1.49× better than pursuit EVEN among neurons tuned in both
   contexts** (Wilcoxon p≈1e-46) — a real methodological imbalance — plus a
   genuine 1.51× biological excess of saccade cells (FEF is a saccade area).
   Quantile-matching the two contexts' FDE (equal performance) recovers the
   mouse's center+2-tails shape (|CPI| 0.25 vs mouse 0.23, CI 59% vs 62.5%).
   **The FEF context structure DOES look like PPC once performance is equalized.**
6. **USER DIRECTIVE (do not violate): fix the pursuit encoding BEFORE trusting
   CPI/coupling.** If pursuit is under-fit, FDE_pur is unreliable → CPI biased
   AND coupling ΔFDE (a difference of two poor pursuit fits) is noise. So the
   flat coupling slope may be a modeling artifact. Do NOT conclude
   non-generalization. See [[fef-pursuit-first-feedback]].

---

## 5. The settled model design (predictor testing — DONE this session)

Goal was a SHARED predictor set that models BOTH tasks well (not a metric hack).
Tested on clean gated data (0136a rFEF, pursuit-rich):

- **Kinematic pursuit predictors do NOT help.** `target_velocity` & `retinal_slip`
  (computed in `convert.py`, gated by `INCLUDE_TARGET_VELOCITY/RETINAL_SLIP`,
  both False) → negligible ΔFDE_pur (tuned subset +0.0008). Redundant with the
  existing signed `eye_velocity`/`sustained` (any two of {eye,target,slip} span
  the third). The pre-gate ablation's conclusion holds on clean data.
- **Signed eye acceleration** (`eye_ax/ay`, newly wired: `INCLUDE_SIGNED_ACCEL`,
  convert.py + predictors.py) → also NO help (tuned ΔFDE_pur +0.0005, one unit).
  Confirms pursuit is not predictor-limited.
- **Bin size is the real lever.** 25→40→50 ms roughly DOUBLED median FDE_pur
  (0.012→0.022) AND raised PSTH R²_pur (0.20→0.34) and responsive% (18→32%),
  same neurons (rank corr 0.97), CPI stable (+0.19→+0.21). At 25 ms the pursuit
  PSTH itself is shot-noise-corrupted. **Pursuit is shot-noise-limited on a
  smooth low-rate signal, not predictor-limited.**

**DECISION: fit production at 40 ms bins with the current shared predictor set.**
40 ms is the pursuit lever; the predictor set is adequate (additions don't close
the gap). `COUPLING_LAG_FRAMES` already retuned 20→12 for 40 ms (~480 ms window).

Still-open (lower priority, optional before/with fitting):
- **go/delay ablation** — saccade has go+delay (5 exclusive predictors); the
  clean causal test of how much of the 1.49× matched gap is design-asymmetry vs
  intrinsic burst-vs-smooth. Refit without them, check the matched sac/pur ratio.
- **target-speed tuning** (pursuit has 2 speeds: 10/20 deg/s, only direction is
  tuned) — untested; but `target_velocity` (linear speed×direction) already did
  nothing, so expect marginal. Not yet implemented.

---

## 6. YOUR TASK (in order)

1. **Verify server mount** (§1) and `pytest tests/ -q` (38 pass).
2. **(Optional, quick) go/delay ablation** on 1–2 sessions to quantify the
   design-symmetry contribution to the sac>pur imbalance. If it shrinks the
   matched ratio materially, consider dropping them for CPI validity.
3. **Fit base on all 11 sessions at 40 ms:**
   `python -m nhp.run_pipeline --bin-ms 40 --stages base` (writes to server).
   Sanity: responsive% and CPI per session; watch for dead-recording sessions
   like 0141a (was 3% responsive at 25 ms — a dense-sort/QC issue, not modeling).
4. **Fit base+coupling on all 11** (seed 0 first; multi-seed only if the slope
   is a clear negative): `python -m nhp.run_pipeline --bin-ms 40 --seeds 0`.
5. **Recompute, per hemisphere + session-level:** the FDE_sac-vs-FDE_pur scatter,
   the CPI distribution (report BOTH the either-gate and the PSTH-R²/quantile-
   matched views), and the |CPI|-vs-ΔFDE coupling slope. Use the registry
   notebook / `aggregate.report_coupling_slope`.
6. **Only then** weigh generalization — with the pursuit fit at its 40 ms best
   and the sac>pur imbalance characterized. If the slope is still flat AFTER all
   that, it is a defensible result; until then it is not.
7. **Build the results file tree** (deferred, model-centric — see §8) once the
   set of model versions to keep is known, and migrate keepers.

Do NOT re-derive the findings in §4–5; build on them. Keep hemispheres separate.

---

## 7. Key commands / files

- Discover: `python -m nhp.run_pipeline --aggregate-only`
- Base all, 40 ms: `python -m nhp.run_pipeline --bin-ms 40 --stages base`
- Base+coupling all, 40 ms: `python -m nhp.run_pipeline --bin-ms 40 --seeds 0`
- Predictor flags (`nhp/config.py`): `INCLUDE_TARGET_VELOCITY/RETINAL_SLIP=False`
  (tested, no help), `INCLUDE_SIGNED_ACCEL=False` (new), `BIN_MS=25` default
  (pass `--bin-ms 40`), `GATE_MODE='either'`, `COUPLING_LAG_FRAMES=12` (for 40 ms).
- Design detail: `DESIGN_MATRIX.md`. Prior handoff: `HANDOFF.md` (25 ms era).
- Scratch analysis figures from this session are in local `NHP_FEF/figures/`
  (responsiveness_reframe, cpi_balance_correction, all_sessions_*, pursuit_ab).

---

## 8. Deferred decision: results file tree (model-centric)

User chose **model-centric**, build AFTER the design settles (now it has):
```
model_results/
  models/<model_id>/            # e.g. base_40ms, base_40ms_nogodelay
    manifest.json               # config snapshot, bin, predictor flags, git SHA, date
    sessions/<monkey>/<sess>_<hemi>/{base_full.pkl, coupling_s<seed>.pkl, cpi_units.csv, coupling.csv}
    aggregate/{cpi_units.csv, coupling.csv, summary.json}
    figures/
  registry.json                 # model_id -> {desc, date, n_sessions, key metrics}
logs/<model_id>/<sess>.log
```
The current pipeline writes `results/{monkey}/{sess}_{hemi}/GLM_*/…` — migrate to
the above and add a `manifest.json` per model. Do this once, then point the
pipeline's output at it.

---

## 9. Memory pointers (read for full detail)

- [[nhp-fef-glm-subproject]] — the whole subproject state, all results.
- [[fef-pursuit-first-feedback]] — the "fix pursuit before concluding coupling"
  directive + the pursuit design re-assessment + file-tree decision. READ THIS.
- [[results-doc-preference]] — Akhil wants readable question→method→result docs
  with figures each round; follow `Figure_4_analysis_plots.ipynb` conventions.
