"""Builds analysis/reviewer_checks/stage0_verify.ipynb (Stage 0 of the reviewer checks: read-only verification).

Nothing here computes a new index or readout. Every cell loads an existing output (sandbox caches, paper tables, the gate-0 epoch
cache, the FEF epoch files, the GLM lesion table) and prints it. Nothing is written outside analysis/reviewer_checks/.

    python analysis/reviewer_checks/build_stage0.py
    jupyter nbconvert --to notebook --execute --inplace analysis/reviewer_checks/stage0_verify.ipynb
"""
import os
import nbformat as nbf

HERE = os.path.dirname(os.path.abspath(__file__))
nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s))
code = lambda s: C.append(nbf.v4.new_code_cell(s))

md(r"""# Reviewer checks · Stage 0 — read-only verification

Answers 0a–0f from the code and from outputs that already exist. No index, label or readout is recomputed; the only computations are
counts and summaries of stored tables. Full setting = sandbox hash `447cc4c5` (readouts) with label table `21d052f8`
(10 interleaved splits × 2 halves + all trials, 20 % tails). Report: `REPORT_stage0.md`.""")

code(r"""import os, sys, json, pickle, warnings
import numpy as np, pandas as pd
from scipy.stats import wilcoxon, pearsonr, spearmanr
warnings.filterwarnings('ignore')
ROOT = '/Users/akhilbandi/Documents/Portfolio/code_projects/Context Paper Code/GLM_encoding_model'
sys.path.insert(0, ROOT)
OUT = os.path.join(ROOT, 'analysis', 'reviewer_checks'); TAB = os.path.join(OUT, 'tables', ''); FIG = os.path.join(OUT, 'figures', '')
os.makedirs(TAB, exist_ok=True); os.makedirs(FIG, exist_ok=True)
BASE = '/Volumes/Akhil Data/Akhil/ProcessedData'                     # core.session_pipeline.BASE_DATA_PATH
FEF_RES = '/Volumes/Akhil Data/Akhil/FEF_Data/model_results_v2'      # fef.config.RESULTS_DIR
FULL = os.path.join(ROOT, 'analysis', 'sandbox', 'cache', '447cc4c5', '')   # full-setting readouts (read only)
LABELS = os.path.join(ROOT, 'analysis', 'sandbox', 'cache', '21d052f8', 'labels.csv')
FS = 15.6                                                            # mouse imaging rate, Hz
MOUSE, FEF = 'Mouse PPC — choice', 'Macaque FEF — hemifield'
pd.set_option('display.width', 220); pd.set_option('display.max_columns', 40)
L = pd.read_csv(LABELS)
print('label table', LABELS, '·', len(L), 'rows ·', json.load(open(os.path.join(os.path.dirname(LABELS), 'settings.json'))))
print('readouts   ', FULL, '·', json.load(open(FULL + 'settings.json')))""")

# ───────────────────────────────────────────────────────── 0a
md(r"""## 0a · Which window the index uses

**Mouse.** The 179-frame trial array is four epochs concatenated (`core/prepare_glm_data.py:276-305`, saved as
`neural_activity_windows_dff.npz`): frames 0–14 = trial frames 0–14; 15–59 = trial frames 15–59 (trial-start-locked); 60–104 = the 45
frames before ITI start; 105–178 = the **last 74 frames of the trial** (`iti_start_idx = trial_length − 75`, line 302 — not
ITI-start-locked). Activity = dF/F minus the previous trial's last 15 frames, ×100, Gaussian σ = 0.8 frames
(`analysis/notebooks/data_loading.py:103-114`). Turn onset in the paper's convention = ITI start = arrival at the end of the arm
(`analysis/adapted_methods/nb_am1.py:93`).

`fig3f` = mean over array frames 0:60 and 75:120 (`analysis/sn_ccgp.py:51`), loaded from `gate0_epoch_cache.pkl` by
`setup_population.py:105`. The cell below re-derives it from the raw epochs for one session to confirm, then measures, from the trial
tables, where each piece falls relative to turn onset.""")

code(r"""from scipy.ndimage import gaussian_filter1d
with open(os.path.join(BASE, 'gate0_epoch_cache.pkl'), 'rb') as f: G0 = pickle.load(f)
# (1) fig3f in the cache == mean of array frames 0:60 + 75:120 of the normalised 179-frame array (one session)
k = 'IS-2-1L/2025-03-10'; m_, d_ = k.split('/')
w = np.load(os.path.join(BASE, m_, d_, 'neural_activity_windows_dff.npz'))
dff = np.concatenate([w[q] for q in ('baseline', 'stimulus', 'choice', 'iti')], 1).astype(np.float32)
na = np.empty_like(dff); na[0] = (dff[0] - dff[0, :15].mean(0)) * 100; na[1:] = (dff[1:] - dff[:-1, -15:].mean(1)[:, None]) * 100
na = gaussian_filter1d(na, sigma=.8, axis=1)[G0[k]['trials'].trial_row.to_numpy()]
rebuilt = np.concatenate([na[:, 0:60], na[:, 75:120]], 1).mean(1); stored = np.asarray(G0[k]['epochs']['fig3f'])
print(f'{k}: array {dff.shape}, fig3f rebuilt vs stored: max |diff| / max |x| = {np.abs(rebuilt - stored).max() / np.abs(stored).max():.2e}')
del dff, na, w""")

code(r"""# (2) where the fig3f pieces fall, from the trial tables of all 39 sessions (unisensory trials that enter the index)
rows, per_trial = [], []
for k, e in G0.items():
    m_, d_ = k.split('/'); t = pd.read_csv(os.path.join(BASE, m_, d_, 'task_df_pruned.csv')).reset_index(drop=True)
    tt = t.iloc[e['trials'].trial_row.to_numpy()]; assert (tt.context.to_numpy() == e['trials'].context.to_numpy()).all()
    Lt, I = tt['trial length'].to_numpy(), tt['iti start'].to_numpy(); D = Lt - I
    yc = np.load(os.path.join(BASE, m_, d_, 'movement_windows.npz'))['choice'][e['trials'].trial_row.to_numpy(), 0]   # maze y, 45 frames ending at ITI start
    entry = np.array([np.argmax(r >= 500) - 45 if (r >= 500).any() else np.nan for r in yc])                         # first frame at y >= 500 (turn entry)
    per_trial.append(pd.DataFrame(dict(sid=k, iti_start=I, D=D, entry=entry, sound=tt['sound onset'].to_numpy())))
P = pd.concat(per_trial, ignore_index=True)
def fr(x): return f'{x:.0f} fr ({x / FS:+.2f} s)'
print(f'{len(P):,} trials, 39 sessions')
print('ITI start (= turn onset), frames after trial start: median', fr(P.iti_start.median()), '· 5–95 %', fr(P.iti_start.quantile(.05)), '–', fr(P.iti_start.quantile(.95)))
print('sound onset (cue), frames after trial start: median', fr(P.sound.median()))
print('ITI length D = trial length − ITI start: median', fr(P.D.median()), f'· D == 75 in {100 * (P.D == 75).mean():.0f} %, D < 75 in {100 * (P.D < 75).mean():.0f} %, range {P.D.min()}–{P.D.max()}')
print('turn entry (maze y >= 500) relative to turn onset: median', fr(P.entry.median()), '· IQR', fr(P.entry.quantile(.25)), 'to', fr(P.entry.quantile(.75)))
seg3_lo, seg3_hi = P.D - 75, P.D - 61                    # array frames 105:120 = trial frames L-75 .. L-61 -> relative to ITI start
seg1_rel_lo, seg1_rel_hi = -P.iti_start, 59 - P.iti_start
print('\nfig3f pieces (105 frames in all), relative to turn onset:')
print(f'  A  array 0:60   trial frames 0–59 (0 to +3.78 s after trial start); relative to turn onset median {fr(seg1_rel_lo.median())} to {fr(seg1_rel_hi.median())}')
print(f'  B  array 75:105 the 30 frames before ITI start: -30 to -1 fr (-1.92 to -0.06 s)')
print(f'  C  array 105:120 first 15 frames of the last-74-frame block: median {fr(seg3_lo.median())} to {fr(seg3_hi.median())}; '
      f'starts before turn onset on {100 * (seg3_lo < 0).mean():.0f} % of trials (earliest {fr(seg3_lo.min())})')
print(f'  A and B overlap in time (ITI start − 30 < 60) on {100 * ((P.iti_start - 30) < 60).mean():.0f} % of trials')
print(f'  frames of B at or after turn entry: median {(-P.entry).clip(0, 30).median():.0f} of 30')
W = pd.DataFrame([dict(piece='A trial start', frames=60, start_s_turn=seg1_rel_lo.median() / FS, end_s_turn=(seg1_rel_hi.median() + 1) / FS),
                  dict(piece='B pre-turn', frames=30, start_s_turn=-30 / FS, end_s_turn=0.0),
                  dict(piece='C post-turn', frames=15, start_s_turn=seg3_lo.median() / FS, end_s_turn=(seg3_hi.median() + 1) / FS)])
W.to_csv(TAB + 'stage0_index_window_mouse.csv', index=False); print(W.round(3).to_string(index=False))""")

md(r"""**Population readouts.** Sandbox (Figs 4–5, ED 4–5): `e['X']` is the same `fig3f` matrix (`setup_population.py:105`, used by
`sandbox.prep_X`, `sandbox.py:267`), so the index and these readouts share one window — but it is not the decision window.
Fig. 2 (`setup_fig2.py`): concatenation `EPOCHS_MOUSE = [(0,45),(60,105),(105,150)]` (line 76), primary window `premove` = concatenated
frames 60:75 (line 88) = array frames 75:90 = the 30th to 16th frame before ITI start = **−1.92 to −0.96 s before turn onset** — the
paper's "2 to 1 s before turn onset". **Macaque**: index and sandbox readouts use `counts_saccade` / `counts_pursuit`
(`setup_population.py:137`) = spike counts in [−50, +50) ms around saccade / pursuit onset (`fef/config.py:188-189`, anchored at
`move_onset` in `scripts/wp1_extract_epochs.py:53-54`; bin-sum check in `wp1b_extract_binned.py:116-131`). Fig. 2 macaque window
`move` = 25-ms bins 14:18 = −50 to +50 ms (`setup_fig2.py:97`). Same window everywhere for the macaque.""")

# ───────────────────────────────────────────────────────── 0b / 0c
md(r"""## 0b · Normalization in every population readout

| readout | (i) z-score | (ii) recentred per task | (iii) statistics from | (iv) inside CV folds | evidence |
|---|---|---|---|---|---|
| Fig. 2 within / across (`per_context-meandiff-rc-corrected`) | per task, over trials × all time bins of the 135-frame (mouse) / −400…+400 ms (macaque) trace | yes: window mean minus its per-task mean | all trials of that task (the session) | no — z-score and recentring done once before `StratifiedKFold`; rule (axis, threshold, sign) fit on training folds | `setup_fig2.py:253-277`, `pg_within` 317, `pg_across` 323 |
| Sandbox Figs 4–5, ED 4 (three-point, sweep, % TI dial), ED 5 removal choice readouts (`norm='zctx'`, `axis='meandiff'`) | per task, window means | yes (z-scoring subtracts the per-task mean) | all trials of that task **in the decoding half** (labels come from the other half) | no — `zctx` on the decoding half before the 5-fold split; axis + midpoint threshold on training folds | `sandbox.py:33-37` (`zctx`), 267 (`prep_X`), 237-265 (`cd_decode`), 474 (removal) |
| XOR / task readouts (sandbox s7, ED 5 XOR / task panels, s9 bins) | **pooled** over both tasks | no (would remove the task signal) | all decoding-half trials | no — `zpool` before balanced draws and 5-fold CV | `sandbox.py:419` (`zpool`), 438, 474, 531 |
| ED 2e,f task identity + task-axis cosine | **pooled** over both tasks (trials × time) | no | all trials of the session | no — `Xctx` built once; `pg_within` folds on task labels | `setup_fig2.py:268, 277`; `paper_figures/figure_s2.ipynb` cell 13 (`pg_context`) |
| ED 7 frozen-weights SVM (uni ↔ conflict) | per **recording** (uni block pooled over visual + audio; conflict block pooled over both rules) | per recording only, not per task / rule | all trials of that recording | n/a (train on all of one recording, test on the other); no scaler inside the SVM | `paper_figures/figure_s7.ipynb` cell 8 (`_z`, `_frozen`) |
| ED 7 other switch readouts (`decode_two_context`, `fit_predict`) | `StandardScaler` inside the pipeline | via the scaler's training mean | training trials only | **yes** (scaler fit per fold / per training set) | `setup_switch.py:40, 43-55` |

In every choice readout of Figs 2 and 4 the target task is normalized with its own mean and s.d. (target-side recentring); the
statistics are never fit inside a CV fold. Only the ED 7 `StandardScaler` readouts estimate them on training trials.

## 0c · Index normalization

* Raw window means: `_index_job` passes `e['X'][m][:, g]` straight to `neuron_index` (`sandbox.py:164`); `setup_population.index_table`
  defaults to `norm='raw'` (`setup_population.py:149, 162`). Raw = previous-trial-baseline dF/F ×100 (mouse) / spike counts (macaque);
  no z-score, no per-task recentring.
* Midpoint threshold, plain accuracy: `_centroid_acc` (`sn_ccgp.py:207-225`): threshold = (c0 + c1)/2 from training trials, sign from
  c1 − c0, accuracy = `ok.mean(0)` (unweighted; `sn_weights=None` in the paper setting).
* `sn_within`: `StratifiedKFold(n_splits=min(5, smaller class), shuffle=True, random_state=42)` within each task (`sn_ccgp.py:193-204`);
  the across-task entries train on all trials of one task and test on all trials of the other (`sn_ccgp.py:270-282`).
* The cell below confirms it numerically: the stored all-trial index of one session equals a fresh call on raw `fig3f`.""")

code(r"""import analysis.sn_ccgp as sn
sid = 'IS-2-1L_2025-03-10'; g = L[(L.dataset == MOUSE) & (L.sid == sid) & (L.half == 'all')].sort_values('col')
t, X = sn.prepare_session(G0[sid.replace('_', '/', 1)], 'fig3f'); y = (t['ch'].to_numpy() > 0).astype(int); ctx = t['context'].to_numpy().astype(int)
r = sn._summarise(sn._decode_matrix(X[:, g.col.to_numpy()], y, ctx, method='fast'))
print(f'{sid}: {len(g)} choice neurons; max |stored − recomputed| snCCGP {np.nanmax(np.abs(r["snCCGP"] - g.snCCGP.to_numpy())):.1e}, sn_within {np.nanmax(np.abs(r["sn_within"] - g.sn_within.to_numpy())):.1e}')""")

# ───────────────────────────────────────────────────────── 0d
md(r"""## 0d · Existing results the reviewer asked for""")
code(r"""# (1) blocked-split control — exists only in the OLD quartile-label notebook (analysis/notebooks/Fig4_composition.ipynb, cell 12,
#     run 2026-09-20): labels = top / bottom 25 % (quartiles), 1 blocked split x 2 directions vs 10 interleaved splits x 2, zctx readout.
F4 = os.path.join(ROOT, 'figures', 'paper', 'Fig4', '')
B3 = pd.concat([pd.read_csv(F4 + 'comp_three_point_stats.csv'), pd.read_csv(F4 + 'comp_three_point_stats_blocked.csv')])
B3 = B3[B3.y == 'across_cd'][['dataset', 'mode', 'n', 'TD', 'random', 'TI', 'p_TI_random', 'p_TD_random']]
print(B3.to_string(index=False)); print(pd.read_csv(F4 + 'comp_blocked_vs_interleaved.csv').to_string(index=False))
B3.to_csv(TAB + 'stage0_blocked_split_quartile_labels.csv', index=False)""")

code(r"""# (2) retained fraction (across − 0.5) / (within − 0.5), full setting 447cc4c5 three-point table (20 % tails)
T5 = pd.read_csv(FULL + 's5_three_point.csv')
C5 = T5.groupby(['dataset', 'sid', 'pop'], as_index=False)[['within_cd', 'across_cd']].mean()     # = sandbox.three_point
C5['retained'] = (C5.across_cd - .5) / (C5.within_cd - .5)
rows = []
for name, d in C5.groupby('dataset', sort=False):
    W = d.pivot(index='sid', columns='pop', values=['within_cd', 'across_cd', 'retained']).dropna()
    for pop in ('TI', 'random', 'TD'):
        rows.append(dict(dataset=name, pop=pop, n=len(W), within=W.within_cd[pop].mean(), across=W.across_cd[pop].mean(),
                         retained_of_means=(W.across_cd[pop].mean() - .5) / (W.within_cd[pop].mean() - .5),
                         retained_session_mean=W.retained[pop].mean(), retained_session_median=W.retained[pop].median()))
RF = pd.DataFrame(rows); RF.to_csv(TAB + 'stage0_retained_fraction_full.csv', index=False); print(RF.round(3).to_string(index=False))""")

code(r"""# (3) within-monkey Pearson r, % TI (and % TD) vs across-task accuracy, Fig. 4l,m design ('neuron_split'), full setting 447cc4c5;
#     next to the same numbers from the fast quartile sandbox run 0419f5e2 (the likely source of the quoted quartile values)
def within_monkey(path):
    T = pd.read_csv(path); D = T.groupby(['dataset', 'sid', 'design'], as_index=False)[['pct_TI', 'pct_TD', 'across_cd']].mean()
    D = D[(D.design == 'neuron_split') & (D.dataset == FEF)].copy(); D['monkey'] = np.where(D.sid.str.startswith('Ya_'), 'Y', 'S'); out = []
    for mk, g in list(D.groupby('monkey')) + [('both', D)]:
        for cls in ('TI', 'TD'):
            r, p = pearsonr(g[f'pct_{cls}'], g.across_cd); out.append(dict(monkey=mk, cls=cls, n=len(g), r=r, p=p, slope_per_10pct=10 * np.polyfit(g[f'pct_{cls}'], g.across_cd, 1)[0]))
    return pd.DataFrame(out)
WM = within_monkey(FULL + 's4_heterogeneity.csv').assign(source='447cc4c5 full, 20 % tails')
WQ = within_monkey(os.path.join(ROOT, 'analysis', 'sandbox', 'cache', '0419f5e2', 's4_heterogeneity.csv')).assign(source='0419f5e2 fast, quartiles')
WMQ = pd.concat([WM, WQ]); WMQ.to_csv(TAB + 'stage0_within_monkey_composition.csv', index=False); print(WMQ.round(4).to_string(index=False))""")

code(r"""# (4) ED 1a raw (unfloored) mouse % correct and the Wilcoxon on those values (paper_figures/figure_s1.ipynb cell 3 floors at 55 %)
sys.path.insert(0, os.path.join(ROOT, 'analysis', 'behavior_supp')); import metrics as M
MS, _ = M.load_mouse(); MS_SESS = M.mouse_session_summary(MS)
Wr = MS_SESS.pivot(index='sid', columns='ctx', values='pct_correct')[['Visual', 'Audio']]
Wf = Wr.clip(lower=55.0); pr, pf = wilcoxon(Wr.Visual, Wr.Audio).pvalue, wilcoxon(Wf.Visual, Wf.Audio).pvalue
print(f'raw:     visual {Wr.Visual.mean():.2f} ± {Wr.Visual.sem():.2f}, audio {Wr.Audio.mean():.2f} ± {Wr.Audio.sem():.2f} %, Wilcoxon P = {pr!r}, n = {len(Wr)}')
print(f'floored: visual {Wf.Visual.mean():.2f}, audio {Wf.Audio.mean():.2f} %, Wilcoxon P = {pf!r}; {int((Wr < 55).sum().sum())} session × task values below 55 % '
      f'(min visual {Wr.Visual.min():.1f}, min audio {Wr.Audio.min():.1f})')
Wr.reset_index().to_csv(TAB + 'stage0_ed1a_mouse_pct_correct_raw.csv', index=False)""")

code(r"""# (5) split-half reliability of the index in the data
# (a) Gate 1 (analysis/reports/gate1_snccgp/V4_reliability_all39.csv): sn_ccgp.split_half_reliability, 20 repeats, mouse only, ALL neurons of
#     the 39 sessions (not the 8,187 choice neurons), Pearson between stratified halves + Spearman-Brown; no macaque, no shuffle null.
V4 = pd.read_csv(os.path.join(ROOT, 'analysis', 'reports', 'gate1_snccgp', 'V4_reliability_all39.csv'))
print(V4.groupby('stat')[['r_half', 'r_sb']].agg(['mean', 'median']).round(3), '\n', V4.session_id.nunique(), 'sessions, median', V4.n_neurons.median(), 'neurons per session')
# (b) what the paper's own label table already contains: the index on halves A and B of each of the 10 interleaved splits
#     (choice / direction neurons only). Spearman between halves, pooled over neurons and per session. No shuffle null yet (Stage 2).
rel = []
for (name, seed), d in L[L.seed >= 0].groupby(['dataset', 'seed']):
    A = d[d.half == 'A'].set_index(['sid', 'col']).snCCGP; B = d[d.half == 'B'].set_index(['sid', 'col']).snCCGP; ix = A.index.intersection(B.index); A, B = A[ix], B[ix]
    per = [spearmanr(A.xs(s, level='sid'), B.xs(s, level='sid')).correlation for s in A.index.get_level_values('sid').unique() if len(A.xs(s, level='sid')) >= 5]
    rel.append(dict(dataset=name, seed=seed, rho_pooled=spearmanr(A, B).correlation, rho_session_median=np.median(per), n_sessions=len(per), n_neurons=len(ix)))
REL = pd.DataFrame(rel); REL.to_csv(TAB + 'stage0_index_split_half_from_labels.csv', index=False)
print(REL.groupby('dataset')[['rho_pooled', 'rho_session_median', 'n_sessions', 'n_neurons']].mean().round(3))""")

# ───────────────────────────────────────────────────────── 0e
md(r"""## 0e · Pursuit step feasibility

Trial set = the one `setup_population.py` builds for the macaque (correct trials only — `wp1_extract_epochs.py:100`; not truncated on
any probe; finite measured movement direction; hemifield from the measured direction rounded to 45°, right = {315°, 0°, 45°},
left = {135°, 180°, 225°}, verticals dropped). Step direction from `trial_jump` (+1 forward, −1 backward; `wp1_extract_epochs.py:149`).
Direction-group units = the paper's labels (`21d052f8`, half `all`).""")
code(r"""sys.path.insert(0, os.path.join(ROOT, 'NHP_FEF', 'FEF_v2')); from fef import config as CFG
FITS, EPD = os.path.join(FEF_RES, 'fits'), os.path.join(FEF_RES, 'epochs')
probes = sorted(k for k in os.listdir(FITS) if os.path.exists(os.path.join(FITS, k, 'GLM_base_results', 'glm_base_full.pkl')))
sess_probes = {}
for p in probes: sess_probes.setdefault(p.rsplit('_', 1)[0], []).append(p)
def epoch_path(probe):
    s, h = probe.rsplit('_', 1); return os.path.join(EPD, f'{s if s.startswith("Ya_") else "kendra_scrappy_" + s}_{h}.npz')
RIGHT, LEFT = {7, 0, 1}, {3, 4, 5}; LF = L[(L.dataset == FEF) & (L.half == 'all')]; rows = []; COLMAP = []
for s, ps in sess_probes.items():
    ref = None; off = 0
    for p in sorted(ps):
        z = np.load(epoch_path(p), allow_pickle=True); trunc = z['trial_truncated'].astype(bool)
        if ref is None: ref = dict(ctx=z['trial_context'].astype(int), ang=z['trial_movement_direction'], jump=z['trial_jump'], trunc=trunc.copy())
        else: ref['trunc'] |= trunc
        nu = z['counts_saccade'].shape[1]; COLMAP.append(pd.DataFrame(dict(sid=s, col=off + np.arange(nu), unit_key=p, neuron_idx=np.arange(nu)))); off += nu
    ctx, ang, jump = ref['ctx'], ref['ang'], ref['jump']; dirs = np.where(np.isfinite(ang), np.round(ang / 45.0) % 8, -1).astype(int)
    hemi = np.full(len(ctx), -1); hemi[np.isin(dirs, list(RIGHT))] = 1; hemi[np.isin(dirs, list(LEFT))] = 0
    ok = (~ref['trunc']) & np.isfinite(ang) & np.isin(ctx, [1, 2]) & (hemi >= 0); pur = ok & (ctx == 2); sac = ok & (ctx == 1)
    r = dict(session=s, monkey='Y' if s.startswith('Ya_') else 'S', era=next((e for e, v in CFG.STEP_DIRECTION_ERAS.items() if s in v), 'Y'),
             sac_L=int((sac & (hemi == 0)).sum()), sac_R=int((sac & (hemi == 1)).sum()),
             pur_fwd_L=int((pur & (jump > 0) & (hemi == 0)).sum()), pur_fwd_R=int((pur & (jump > 0) & (hemi == 1)).sum()),
             pur_bwd_L=int((pur & (jump < 0) & (hemi == 0)).sum()), pur_bwd_R=int((pur & (jump < 0) & (hemi == 1)).sum()),
             pur_jump_other=int((pur & ~(np.abs(jump) == 1)).sum()), n_direction_units=int((LF.sid == s).sum()))
    r['usable_stage3'] = min(r['pur_fwd_L'], r['pur_fwd_R'], r['pur_bwd_L'], r['pur_bwd_R']) >= 8
    rows.append(r)
STEP = pd.DataFrame(rows); STEP.to_csv(TAB + 'stage0_pursuit_step_counts.csv', index=False); print(STEP.to_string(index=False))
print(f"\nusable (>= 8 pursuit trials per hemifield in both step directions): {int(STEP.usable_stage3.sum())} sessions, "
      f"{int(STEP[STEP.usable_stage3].n_direction_units.sum())} direction units; with >= 6 direction units: {int((STEP.usable_stage3 & (STEP.n_direction_units >= 6)).sum())}")
print('monkey Y pursuit jump values:', sorted(set(np.concatenate([np.unique(np.load(epoch_path(p), allow_pickle=True)['trial_jump'][np.load(epoch_path(p), allow_pickle=True)['trial_context'] == 2]) for p in probes if p.startswith('Ya_')]).tolist())))
COLMAP = pd.concat(COLMAP, ignore_index=True)""")

# ───────────────────────────────────────────────────────── 0f
md(r"""## 0f · Step-direction predictor in the macaque GLM

The base GLM has a `jump` group (`fef/design/predictors.py:516-520`): step direction (±1) × the target-onset kernels, pursuit only,
part of the `Target` class (`analysis/glm_classes.py:31`). It is dropped when a session has one step level (monkey Y,
`predictors.py:323-326`). It is a main effect of step direction — not a direction × step (target-side) term. Its unique ΔFDE per unit is
`delta_jump` in `paper_figures/figures/figure_3/per_neuron_fef.csv`.""")
code(r"""PN = pd.read_csv(os.path.join(ROOT, 'paper_figures', 'figures', 'figure_3', 'per_neuron_fef.csv'))
LJ = LF.merge(COLMAP, on=['sid', 'col'], how='left').merge(PN[['unit_key', 'neuron_idx', 'neuron_class', 'is_responsive', 'pass_qc', 'delta_jump', 'delta_target', 'delta_direction_shared']], on=['unit_key', 'neuron_idx'], how='left')
assert LJ.unit_key.notna().all() and (LJ.neuron_class == 'Direction').all() and LJ.is_responsive.all() and LJ.pass_qc.astype(bool).all(), 'label -> GLM unit mapping failed'
LJ['monkey'] = np.where(LJ.sid.str.startswith('Ya_'), 'Y', 'S')
J = LJ.groupby(['monkey', 'cls']).agg(n=('delta_jump', 'size'), n_finite=('delta_jump', lambda v: int(np.isfinite(v).sum())), mean_delta_jump=('delta_jump', 'mean'),
                                      median_delta_jump=('delta_jump', 'median'), frac_gt_0p01=('delta_jump', lambda v: float((v > .01).mean())),
                                      mean_delta_target=('delta_target', 'mean'), mean_delta_direction_shared=('delta_direction_shared', 'mean')).reindex(['TI', 'Int', 'TD'], level='cls')
J.to_csv(TAB + 'stage0_delta_jump_by_class.csv'); print(J.round(5).to_string())""")

nb['cells'] = C
nb.metadata['kernelspec'] = {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}
nbf.write(nb, os.path.join(HERE, 'stage0_verify.ipynb'))
print('written', os.path.join(HERE, 'stage0_verify.ipynb'))
