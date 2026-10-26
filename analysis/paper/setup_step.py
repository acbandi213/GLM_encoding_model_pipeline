"""Figure S10 setup: the macaque choice code by pursuit step direction (monkey S). Forward step = the pursuit target appears on the side of
the eye movement; backward step = on the opposite side (`trial_jump` +1 / -1 in the WP1 epochs; monkey Y has backward steps only).

Run from a figure notebook with `%run -i ../paper/setup_step.py` AFTER defining fig_dir. Builds on the sandbox (`analysis/sandbox/sandbox.py`)
at the paper's full setting and labels (Figure 4), and adds per session:
  META[sid]   step direction and measured movement direction (8 directions) of every trial, aligned to the paper's trial arrays
  masks()     one balanced subsample: every hemifield movement direction gets the same number of pursuit trials in each step condition
              (the smallest direction x step cell of the session); 'mixed' = the same count, half from each step. Saccade trials: all.
  U           per direction unit: the cross-task generalization index (paper estimator, raw spike counts) on saccade trials + one balanced
              pursuit condition, mean of N_SUB_UNIT subsamples; plus its saccade -> pursuit / pursuit -> saccade / within-pursuit accuracies
  T3          TD-only / random / TI-only readouts of Figure 4n (labels, halves and draws unchanged) with the readout half restricted to one
              condition (sandbox e['decode_mask']), N_SUB_POP subsamples
Both tables are cached in ProcessedData/_paper_step_cache/. Same code as analysis/reviewer_checks/stage3_pursuit_step.ipynb.
"""
import os, sys, warnings
import numpy as np, pandas as pd
from joblib import Parallel, delayed
warnings.filterwarnings('ignore')
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
for p in (ROOT, os.path.join(ROOT, 'paper_figures'), os.path.join(ROOT, 'NHP_FEF', 'FEF_v2')):
    if p not in sys.path: sys.path.insert(0, p)
assert 'fig_dir' in globals(), 'define fig_dir in the figure notebook before running this setup script'
from analysis.sandbox import sandbox as sb
import analysis.sn_ccgp as sn
from fef import config as CFG
WIN = __import__('windows')
MOUSE, FEF = 'Mouse PPC — choice', 'Macaque FEF — hemifield'
N_SUB_UNIT, N_SUB_POP = 20, 5
S = sb.settings(mode='full', window=WIN.PAPER_WINDOW, sn_method='fast', sn_weights=None, gate=None, index='snCCGP', rule=('bins', {MOUSE: 2, FEF: 1}),
                n_bins={MOUSE: 10, FEF: 5}, norm='zctx', axis='meandiff', min_units=6, n_per_bin={MOUSE: 10, FEF: 6})
sb.init(fig_dir, window=WIN.PAPER_WINDOW)
L = sb.label_table(S, verbose=False); LF = L[L.dataset == FEF]
LAB = LF[LF.half == 'all'].set_index(['sid', 'col']); CUT_TD, CUT_TI = float(LAB.cut_lo.iloc[0]), float(LAB.cut_hi.iloc[0])
CACHE = os.path.join(WIN.BASE_DATA_PATH, '_paper_step_cache'); os.makedirs(CACHE, exist_ok=True)

# ── trial metadata, aligned to the paper's FEF arrays (same mask as setup_population) ──
FITS, EPD = os.path.join(CFG.RESULTS_DIR, 'fits'), os.path.join(CFG.RESULTS_DIR, 'epochs')
def epoch_path(probe):
    s, h = probe.rsplit('_', 1); return os.path.join(EPD, f'{s if s.startswith("Ya_") else "kendra_scrappy_" + s}_{h}.npz')
PROBES = sorted(k for k in os.listdir(FITS) if os.path.exists(os.path.join(FITS, k, 'GLM_base_results', 'glm_base_full.pkl')))
RIGHT, LEFT = {7, 0, 1}, {3, 4, 5}; HDIRS = sorted(RIGHT | LEFT)
META, BAL = {}, []
for sid, e in sb.SESS_OF[FEF].items():
    if sid.startswith('Ya_'): continue                       # monkey Y: backward steps only
    ref = None
    for p in sorted(q for q in PROBES if q.rsplit('_', 1)[0] == sid):
        z = np.load(epoch_path(p), allow_pickle=True); tr = z['trial_truncated'].astype(bool)
        if ref is None: ref = dict(ctx=z['trial_context'].astype(int), ang=z['trial_movement_direction'], jump=z['trial_jump'], trunc=tr.copy())
        else: ref['trunc'] |= tr
    ang = ref['ang']; dirs = np.where(np.isfinite(ang), np.round(np.nan_to_num(ang) / 45.0) % 8, -1).astype(int)
    hemi = np.full(len(dirs), -1); hemi[np.isin(dirs, list(RIGHT))] = 1; hemi[np.isin(dirs, list(LEFT))] = 0
    ok = (~ref['trunc']) & np.isfinite(ang) & np.isin(ref['ctx'], [1, 2]) & (hemi >= 0)
    assert np.array_equal(ref['ctx'][ok], e['ctx']) and np.array_equal(hemi[ok], e['y']), f'{sid}: trial mask differs from the paper loader'
    jump, d8 = ref['jump'][ok], dirs[ok]; pur = e['ctx'] == 2
    cnt = {(d, s_): int((pur & (d8 == d) & (jump == s_)).sum()) for d in HDIRS for s_ in (1, -1)}
    META[sid] = dict(jump=jump, d8=d8, n_min=min(cnt.values()))
    BAL.append(dict(session=sid, forward=int((pur & (jump > 0)).sum()), backward=int((pur & (jump < 0)).sum()), per_direction=META[sid]['n_min'],
                    per_hemifield=3 * META[sid]['n_min'], saccade=int((e['ctx'] == 1).sum()), direction_units=len(e['group'])))
BAL = pd.DataFrame(BAL)
assert (BAL.per_hemifield >= 8).all()

def masks(e, m, rng):
    """One balanced subsample (e = session entry, m = META[sid]); self-contained for joblib workers."""
    pur = e['ctx'] == 2; out = {k: np.zeros(len(e['y']), bool) for k in ('forward', 'backward', 'mixed')}; h = m['n_min'] // 2
    for d in HDIRS:
        for s_, k in ((1, 'forward'), (-1, 'backward')):
            pick = rng.permutation(np.flatnonzero(pur & (m['d8'] == d) & (m['jump'] == s_)))
            out[k][pick[:m['n_min']]] = True; out['mixed'][pick[:h]] = True
    return {k: v | (e['ctx'] == 1) for k, v in out.items()}

# ── per-unit index by step condition ──
f = os.path.join(CACHE, 'unit_index.csv')
if os.path.exists(f): U = pd.read_csv(f, float_precision='round_trip')
else:
    rows = []
    for sid, e in sb.SESS_OF[FEF].items():
        if sid not in META: continue
        g = np.asarray(e['group'], int); acc = {k: [] for k in ('forward', 'backward', 'mixed')}
        for r in range(N_SUB_UNIT):
            for k, m in masks(e, META[sid], np.random.default_rng([31, r, sb.SID_IX[FEF][sid]])).items():
                M = sn._decode_matrix(e['X'][m][:, g].astype(float), e['y'][m], e['ctx'][m], method='fast'); s_ = sn._summarise(M)
                acc[k].append(np.vstack([s_['snCCGP'], s_['sn_within'], M['1_2'], M['2_1'], M['2_2']]))
        A = {k: np.nanmean(v, 0) for k, v in acc.items()}
        rows.append(pd.DataFrame(dict(sid=sid, col=g, **{f'{q}_{k}': A[k][i] for k in A for i, q in enumerate(('index', 'within', 'sac_to_pur', 'pur_to_sac', 'within_pur'))})))
    U = pd.concat(rows, ignore_index=True); U.to_csv(f, index=False, float_format='%.17g')
U = U.drop(columns=[c for c in ('snCCGP', 'cls') if c in U]).merge(LAB[['snCCGP', 'cls']].reset_index(), on=['sid', 'col'], how='left')

# ── Figure 4n readouts by step condition ──
def _pop_job(sid, e, meta, six, Ls, cond, r):
    m = masks(e, meta, np.random.default_rng([31, r, six]))[cond]; e2 = dict(e, decode_mask=m); rows = []
    for seed in range(S['splits']):
        for x in sb._three_job(FEF, sid, seed, e2, six, Ls[Ls.seed == seed], S): rows.append(dict(x, cond=cond, sub=r))
    return rows
f = os.path.join(CACHE, 'three_point_rows.csv')
if os.path.exists(f): T3 = pd.read_csv(f, float_precision='round_trip')
else:
    out = Parallel(n_jobs=-1)(delayed(_pop_job)(sid, sb.SESS_OF[FEF][sid], META[sid], sb.SID_IX[FEF][sid], LF[LF.sid == sid], cond, r)
                              for sid in META for cond in ('forward', 'backward', 'mixed') for r in range(N_SUB_POP))
    T3 = pd.DataFrame([x for xx in out for x in xx]); T3.to_csv(f, index=False, float_format='%.17g')
C3 = T3.groupby(['sid', 'cond', 'pop'], as_index=False)[['within_cd', 'across_cd', 'across_12', 'across_21', 'within_2']].mean()
print(f'monkey S: {len(META)} sessions, {len(U)} direction units; pursuit trials per hemifield per condition {BAL.per_hemifield.min()}–{BAL.per_hemifield.max()}; '
      f'readout sessions (>= 6 TI and >= 6 TD units) {C3.sid.nunique()}; paper cuts TD <= {CUT_TD:.3f}, TI >= {CUT_TI:.3f}')
