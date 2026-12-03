"""Builds analysis/nulls_labelfree/Nulls_labelfree.ipynb — the single deliverable of the nulls / label-free analysis.

    python analysis/nulls_labelfree/build_notebook.py          # write the notebook (does not execute it)

Execute with (env runyan_lab_alignment first on PATH):
    jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 analysis/nulls_labelfree/Nulls_labelfree.ipynb

Heavy compute lives in the modules (reuse.py, engine.py, phase1.py) with caches in ~/scratch/ti_nulls/, so re-executing
the notebook is fast. Sections are appended phase by phase; only a few essential plots.
"""
import os
import nbformat as nbf

HERE = os.path.dirname(os.path.abspath(__file__))
NB = os.path.join(HERE, 'Nulls_labelfree.ipynb')

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = []

# ═══ title ═══════════════════════════════════════════════════════════════════════════════════════════════════════════
cells.append(md(r"""# Null models and single-task identification of TI neurons

**Question.** The choice (mouse PPC) and direction (macaque FEF) neurons have a continuous distribution of single-neuron
cross-task generalisation (snCCGP). Its upper and lower quartiles — task-independent (TI) and task-dependent (TD)
neurons — set how well a population transfers across tasks (Fig. 4). Two things are open:

* **A. Is this more than an unstructured population would give?** Surrogate data that keep every neuron's noise and
  trial structure but replace its task-B tuning under a null model (N1 uniform partial transfer, N2 sign kept,
  N3 random mixed selectivity, N4 rotation for FEF), run through the unchanged pipeline.
* **B. Can TI neurons be found from one task alone?** Features computed on task A only, tested by decoding held-out
  task-B trials.

**Status.** Phases 0–3 complete (inventory, reproduction gate, Part A nulls, Part B single-task identification).

**Constraints (Akhil, 2026-09-24).** No GLM refits. This notebook is the one deliverable, with only a few essential
plots. No existing notebook is modified: the paper's functions are read from `setup_population.py`, `setup_fig2.py`,
`Fig4_composition.ipynb` and `Fig2_population_generalization.ipynb` by AST extraction and executed unchanged
(`reuse.py`); any write those scripts would make into the repository or the data drive is redirected to
`~/scratch/ti_nulls/redirected/`.

TI / TD are the quartile tails of a continuous distribution, not cell types. Mouse n = 39 sessions (Fig. 2 uses 40).
FEF group = 1,123 direction neurons (spike-sorting QC passed)."""))

cells.append(code(r"""import os, sys, json
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from matplotlib import rcParams
ROOT = '/Users/akhilbandi/Documents/Portfolio/code_projects/Context Paper Code/GLM_encoding_model'
if ROOT not in sys.path: sys.path.insert(0, ROOT)
fig_dir = '/Users/akhilbandi/Documents/Portfolio/code_projects/Context Paper Code/GLM_encoding_model/analysis/nulls_labelfree/figures/'
os.makedirs(fig_dir, exist_ok=True)
rcParams['font.family']       = 'Arial'
rcParams['axes.spines.right'] = False
rcParams['axes.spines.top']   = False
rcParams['axes.labelsize']    = 7
rcParams['xtick.labelsize']   = 7
rcParams['ytick.labelsize']   = 7
rcParams['figure.dpi']        = 800
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40); pd.set_option('display.max_rows', 200)
from analysis.nulls_labelfree import reuse, engine, phase1 as P1"""))

# ═══ Phase 0 ═════════════════════════════════════════════════════════════════════════════════════════════════════════
cells.append(md(r"""## 0 · Inventory

Paths: `ROOT` = the repository; `BASE` = `/Volumes/Akhil Data/Akhil/ProcessedData` (`core/session_pipeline.py:45`);
`RES` = `/Volumes/Akhil Data/Akhil/FEF_Data/model_results_v2` (`NHP_FEF/FEF_v2/fef/config.py:18`).

**1 · Trial-level responses and decode windows.**
* *Mouse* — `BASE/gate0_epoch_cache.pkl`, 39 sessions (built by `analysis/reports/geometry_battery/code/build_cache.py`
  and `analysis/reports/gate0_snccgp/code/extend_cache.py` from `task_df_pruned.csv` + `neural_activity_windows_dff.npz`;
  previous-trial-baselined dF/F, Gaussian σ = 0.8 frames). Per session: `trials` (context, ch, oc, stim = ch·oc) and
  `epochs` (trials × neurons window means). `sn.prepare_session(G0[k], 'fig3f')` (`analysis/sn_ccgp.py:104`) returns
  the precomputed **fig3f** window = mean over raw frames 0:60 + 75:120 of the 179-frame trial (frames 105:120 are
  after the turn). All trials of contexts 1 (visual) and 2 (auditory), **error trials included**; y = choice.
  Loaded in `analysis/paper/setup_population.py:89-108` (`MOUSE[sid] = dict(X, y, ctx, group, animal)`).
* *FEF* — `RES/epochs/<session>_<hemi>.npz` (`NHP_FEF/FEF_v2/scripts/wp1_extract_epochs.py:extract_probe`),
  **correct trials only**; `counts_saccade` / `counts_pursuit` = spike counts −50…+50 ms around saccade / pursuit
  onset (also `counts_visual` +50…150 ms after target on, saccade task only; `counts_baseline`; no delay epoch).
  `setup_population.py:110-145` concatenates both hemispheres' probes of a session into one matrix and labels
  hemifield in screen coordinates: RIGHT = 315°/0°/45°, LEFT = 135°/180°/225°; 90° and 270° dropped; truncated trials
  dropped.
* *Figure 2 (different data)* — `analysis/paper/setup_fig2.py`: mouse `AVC_data_normalized.pkl` (iCloud, 26 GB,
  **40 sessions**, all ROIs, window 'premove' = raw frames 75:90, −2…−1 s before the turn); FEF `RES/epochs_binned`
  (25 ms bins, ±50 ms 'move' window), all QC units per probe, probes averaged to 26 sessions.

**2 · snCCGP** (`sn_ccgp.py:_decode_matrix(method='fast')` + `_summarise`, wrapped by `setup_population.py:73 snccgp`).
One neuron at a time, **raw** window features (`norm='raw'`). Decoder = nearest-centroid threshold (`_centroid_acc`,
`sn_ccgp.py:207`): midpoint of the two class means, sign from their order — no regularisation, no intercept term,
no class weighting or trial balancing (plain accuracy; error trials in). Within = stratified 5-fold CV inside each
context (seed 42), averaged over the two contexts (`sn_within`). Across = train on all trials of one context, score
all trials of the other; **A→B and B→A are averaged** (`snCCGP`). **The audited TI / TD labels are not gated on
`sn_within`**: the `sn_within ≥ 0.55` filter exists only in `analysis/build_snccgp_lesion_classes_notebook.py:110,290`
and `analysis/ti_all_vs_choice.py:83,279`.

**3 · Cuts and halves.** `setup_population.py:166 classify`: quartiles pooled over all sessions of a species
(`PROP_TI = PROP_TD = 0.25`), separately per index half. Audited cuts = the all-trials index: mouse TI ≥ 0.644 /
TD ≤ 0.500, FEF TI ≥ 0.570 / TD ≤ 0.464. Fig. 4 labels come from `Fig4_composition.ipynb` cell 4 `comp_labels`: trial
halves from `make_halves` (`setup_population.py:49`) — **interleaved** (random, balanced within every context × label
cell), seeds 0–9, plus one **blocked** split (first vs second half of each context in time). snCCGP on half A labels
the neurons decoded on half B and vice versa; cuts are pooled per (split, half).

**4 · Three-point, sweep, ablation** (`Fig4_composition.ipynb` cells 6, 8, 10). Decoder `cd_decode`
(`setup_population.py:205`): coding direction = difference of class means, unit norm, midpoint threshold on training
trials; within = 5-fold per context; across = the train-context rule frozen and scored on the other context, both
directions averaged; `cos_cd` = cosine of the two contexts' CDs. The decode half is z-scored per context (`zctx`,
label-free). Three-point: TI-only / random / TD-only of size n = min(nTI, nTD) ≥ 6, 5 draws each. Sweep: N = 10,
0–100 % TI (or TD). Ablation: remove all TI (TD) from the whole group vs 10 size-matched random removals. A session's
value is the mean over 10 interleaved splits × 2 directions; tests are Wilcoxon over sessions (`wsr`).

**5 · Choice / direction neurons.** `analysis/glm_classes.py`: unique ΔFDE per predictor group = full − lesioned
(lesions are refits), merged into classes; dominant class; responsive = pooled held-out FDE > 0.10 (mouse) / 0.05
(FEF); `group_neurons` = Choice / Direction class ∩ responsive ∩ QC. **Both GLMs are fit jointly on both tasks.**
Mouse: `models/unisensory/GLM_uni.py` (`CONTEXTS = [1, 2]`, l.65) → `core/session_pipeline.py:fit_glm_single_session`
(l.1110), error trials included, 70/30 split by trial within each context, choice subsample-balanced, no choice ×
context term. FEF: `NHP_FEF/FEF_v2/models/GLM_base.py` with `PRODUCTION_FIT_KWARGS` (`fef/fit/invariants.py:27`),
saccade + pursuit pooled, `direction_diff` = shared direction × task sign (`fef/design/predictors.py:357-360`),
correct trials only, `equalize_contexts=True`. ΔFDE and responsiveness are measured on held-out trials of both tasks.

**6 · Coupling (Fig. 5 / S5).** Labels = the all-trials (`half='all'`) quartiles.
* Mouse per-block fits (`models/unisensory/GLM_ti_td_side_coupling.py`): GLM_uni design + one source block
  (same-side / opposite-side TI, TD, FDE-matched control; 4 causal lags), both contexts, GLM_uni's test trials;
  stored per target: `fde_base`, `fde_<block>` (± per context) in `GLM_ti_td_side_results/side_session.pkl`. Source
  blocks are baked in → **cannot be relabelled**. ~7–10 min per fit, 12 fits per session (12.6 h for 33 sessions).
* Mouse joint weights (`GLM_ti_td_side_joint.py`): per-pair `w_sum`, `w_norm` for ~50 sources per fold
  (`side_joint_session.pkl`) → only partial relabelling (sources were drawn under the old labels).
* FEF task-split single-neuron fits (`NHP_FEF/FEF_v2/models/GLM_single_neuron_coupling_tasksplit.py`): every other
  labelled unit (≥ 100 µm away) as a source, per-task lags; stored per target×source×task weights
  (`RES/single_neuron_coupling/edges_tasksplit.pkl`, 96,500 rows). Labels are attached at `collect()` (l.181) →
  **can be relabelled** for any TI / TD split of the 1,123 units. ~67 s per target (~2 h wall).
* ΔFDE by source category without refits: `analysis/ti_td_unique_gain.py:build`. Noise correlations:
  `analysis/ti_td_noise_corr.py` (residuals from the joint-task GLM weights).

**7 · Mouse error trials.** Stored with responses (they are in `X`). 8,273 trials in 39 sessions, 31.6 % errors; per
session median 24 errors in context 1 and 34 in context 2 (min 0 and 1: IS-2-1L 2025-03-13 has no context-1 errors);
split by choice the medians are 13 / 9 and 18 / 12, and some cells are empty → any error-trial feature needs shrinkage.
FEF has no error trials in the epoch files.

**8 · FEF directions and anatomy.** Per-trial `trial_movement_direction` (eye-measured, 0° = right, screen
coordinates) and `trial_angle`; all 8 directions in all 48 probes. Per-unit tuning tables: `RES/WP2/dgi_units.csv`
(`pd_sac`, `pd_pur`, `pd_shift`, `tuning_depth_*`, `depth_um`) and 8-direction curves `RES/GLM_FIG2/move_tuning.npz`.
90° and 270° are excluded from the hemifield labels. Depth: `unit_depth_um` in every epoch npz (no channel column).
**Penetration = probe** (one acute insertion per day); grid holes are reused across days (monkey S lFEF 6 sessions,
rFEF 3; monkey Y 2), recorded only in the raw `.mat` metadata. Because each FEF session pools both hemispheres in
screen coordinates, "right" is contralateral for lFEF units and ipsilateral for rFEF units.

**9 · Mouse ROIs.** suite2p `stat.npy` (`med`) per session (`BASE/<mouse>/<date>/suite2p/plane0/`), read only by
`ti_td_noise_corr.py:416`. **60,495 = cell-sessions** (sum of iscell ROIs over 39 sessions). There is no FOV registry;
FOVs were probably revisited (same window, repeated imaging depth) but this can be verified for one ROICaT pair only
(IS-2-1L 2025-05-28 / 05-30, 1,032 matched clusters).

### Differences from the prompt's assumptions
* No `sn_within` gate in the audited labels (see 2).
* The audited population within / across and cosine (0.90 / 0.83, 0.85 / 0.63; 0.40 / 0.14) are **Figure 2
  all-neuron** numbers, on a different window and (mouse) a 40-session file — not the choice / direction group the
  TI / TD labels live in. The nulls need a population statistic on the same neurons and window as the labels; the
  group-level `cd_decode` numbers are recorded below for that purpose.
* The cosine 0.40 / 0.14 is the split-half "across" cosine of Fig. 2h (`pg_alignment`, 50 half-splits); the
  full-data cosine is 0.49 / 0.16.
* Figure numbering moved: coupling is Fig. 5 / S5; the rule switch is Fig. 6 / S4.
* Fig. 4 colours: TI `#1E86B5`, random `#D9B44A`, TD `#111111`.

### Leakage risks (Part B must avoid all of them)
1. Choice / direction class membership = lesion ΔFDE of GLMs fit on **both** tasks (task-B trials in training and test).
2. The responsiveness gate uses pooled held-out FDE over both tasks.
3. The GLM design matrix is z-scored over both tasks' frames; FEF trial counts are equalised across tasks.
4. `zctx` z-scores the decode half per task with that task's (unlabelled) trials, including CV test folds —
   label-free but transductive for the across-task test.
5. snCCGP, `sn_within` and the pooled quartile cuts use task-B trials by definition, and other sessions.
6. Coupling outputs and noise-correlation residuals use all-trial labels and joint-task fits.
7. Mouse GLM targets are smoothed (σ = 5 frames) across trial boundaries (GLM only; snCCGP features unaffected).
8. Label and decode halves share neurons and slow drift in the interleaved split (the blocked split is the control).
9. FEF "preferred side" mixes contra- and ipsilateral preferences (both hemispheres, screen coordinates)."""))

# ═══ Phase 1 ═════════════════════════════════════════════════════════════════════════════════════════════════════════
cells.append(md(r"""## 1 · Reproduction gate

Everything the nulls will be compared against, recomputed from the session matrices with the paper's own code
(`phase1.run`; nothing is read from the paper's result caches except for the row-level comparison):
the snCCGP cuts (`index_table` + `classify` into scratch), the Fig. 4 labels, three-point and ablation for all
11 splits (`engine.run_split`: `comp_labels` → `three_point_job` / `ablation_job`, 20 workers), and the Fig. 2
population numbers (`pg_headline`, `pg_alignment`). Sessions are stored reduced to their group columns; the row
check below shows this is exact. Pass = every audited number within ±0.01 (Fig. 2 numbers, audited to two
decimals, within ±0.005)."""))

cells.append(code(r"""R = P1.run()          # cached in ~/scratch/ti_nulls/cache/phase1 (P1.run(recompute=True) rebuilds)
REP = R['reproduction']
print(f"all audited numbers within tolerance: {bool(REP.within_tol.dropna().astype(bool).all())}")
REP.round(4)"""))

cells.append(md(r"""**Row-level check.** Recomputed rows against the notebook's own cached tables in
`BASE/_ti_td_snccgp_dial_cache/` (snCCGP index, the 22 per-split label tables, every three-point and ablation row).
`n_unmatched` counts rows present on one side only; `max_abs_diff` is over all numeric columns. On the uncached run
(in-memory values vs the paper's CSVs) the largest difference anywhere was 1.1e-16 (float rounding) and every TI / Int /
TD label was identical; a cached re-run compares CSV with CSV and shows 0."""))
cells.append(code(r"""R['rowcheck']"""))

cells.append(md(r"""**The population statistic for the nulls.** Full choice / direction group decoded with `cd_decode` on the
decode half (the ablation `none` rows, 10 interleaved splits × 2 directions per session). Recorded here, before any
null is run, as the target that N1 (within) and N3 (across, cosine) are calibrated to. Fig. 2's all-neuron numbers are
shown for comparison, with the mouse on both 40 and 39 sessions."""))
cells.append(code(r"""display(R['stats']['POP_GROUP'].round(3))
f2 = R['fig2']
print(f2.groupby('species')[['within', 'across', 'cos_across', 'cos_within', 'cos_full']].agg(['mean', 'sem', 'size']).round(3).to_string())"""))

cells.append(md(r"""**Run log and cost of one surrogate.** One surrogate pass = labels + three-point + ablation for the 10 interleaved
splits of one species (single core). The estimate multiplies by 200 surrogates × 5 variants (N1, N2, N3, N3b, one
role swap) on 20 workers; calibration grids, A3, A4 and Part B come on top and are small by comparison."""))
cells.append(code(r"""log = R['runlog']
print(json.dumps({k: log[k] for k in ('date', 'python', 'numpy', 'pandas', 'scipy', 'sklearn', 'joblib', 'machine', 'n_jobs')}))
h, hw = log['source_hash'], log['worker_source_hash']
print('extracted-source hashes, this process vs workers:', {k: (h[k], hw[k]) for k in hw}, '| equal:', all(h[k] == hw[k] for k in hw))
print('whole-file hash of setup_population.py:', h['setup_population_file'], '| Fig 2 sources:', log['fig2_source_hash'])
print('trial splits:', ', '.join(f'{m} {s}' for m, s in log['seeds']['splits']))
for k, v in log['seeds'].items():
    if k != 'splits': print(f'seed {k}: {v}')
print('writes redirected away from the repository / data drive:', log['redirected_writes'])
print('timings (s):', {k: round(v, 1) for k, v in log['timings'].items()})
t = R['comp']['timing']; print(t.groupby(['tag', 'mode']).seconds.agg(['count', 'mean', 'sum']).round(1).to_string())
R['estimate'].round(2)"""))

exec(open(os.path.join(HERE, 'build_notebook_parts23.py')).read())

nb = nbf.v4.new_notebook()
nb['cells'] = cells
nb['metadata'] = {'kernelspec': {'display_name': 'runyan_lab_alignment', 'language': 'python', 'name': 'python3'},
                  'language_info': {'name': 'python'}}
nbf.write(nb, NB)
print('wrote', NB, len(cells), 'cells')
