"""Generate notebooks/Hemifield_axis_angle.ipynb — does the FEF population's
left/right (hemifield) direction axis share anything with its up/down axis?
Figure-3 house style (Arial 7pt, spines off, SVG only)."""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, 'notebooks', 'Hemifield_axis_angle.ipynb')

cells = []


def md(src):
    cells.append({'cell_type': 'markdown', 'metadata': {},
                  'source': src.splitlines(keepends=True)})


def code(src):
    cells.append({'cell_type': 'code', 'metadata': {}, 'execution_count': None,
                  'outputs': [], 'source': src.splitlines(keepends=True)})


md("""# Does the FEF hemifield axis carry vertical direction? — axis-angle analysis

**Question (Akhil, 2026-09-22).** Train a decoder on saccade + pursuit trials
(balanced) to read left vs right hemifield, then look at what it does with
the held-out 90° and 270° trials. Does the population "transfer" direction
information between the horizontal and the vertical axis?

**Why the headline is an angle, not an accuracy.** A left/right decoder has
no correct answer on a vertical trial, so "accuracy on 90/270" is undefined.
The well-posed version of the question is geometric: fit the population's
**L/R axis** (right {315, 0, 45} vs left {135, 180, 225}) and its **U/D axis**
(90 vs 270, the held-out directions) and measure the **angle between them**.
Isotropic cosine tuning — preferred directions spread evenly around the
circle — puts the two axes exactly at 90° (the cos and sin components of the
code are orthogonal). An angle reliably below 90° means the two axes share
neurons in a lopsided way (an oblique anisotropy of preferred directions), and
that is the only sense in which a L/R decoder can "transfer" to up/down.

The decoder version Akhil described is run as a secondary read-out: the L/R
SVM's decision value on vertical trials, scored as an up-vs-down AUC (sign
free) and as a side bias.

**Data.** `epochs/*.npz` movement-locked ±50 ms spike counts (the WP2/WP3
canonical epochs), the **Figure-3 QC unit set** (`pass_qc` in
`WP1/task_relevance.csv`, 11,878 units, no tuning gate), **both monkeys**, 48
probes. Direction = measured eye-movement direction, as in WP3.
Saccade and pursuit are z-scored separately (label-free), then pooled and
balanced by subsampling every (task × direction) cell to the common minimum;
everything is averaged over 20 balanced draws.

**Nulls and calibration.** Permuting the up/down labels gives the angle a
noise-only null (centred on 90°). Two positive controls calibrate the scale:
the angle between the L/R axis and itself from disjoint trial halves (should
be small) and the angle between the L/R axis and the 45°-vs-225° diagonal
axis (cosine tuning predicts exactly 45°). Finite-trial noise pushes every
raw angle toward 90°, so each angle is also reported disattenuated by the
split-half reliability of both axes.

Figures save to `figures/hemifield_axis_angle/` (SVG). Results doc:
`results/Hemifield_axis_angle.md`.""")

code("""import os, sys, glob, json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import rcParams
import seaborn as sns
from scipy import stats
from scipy.stats import wilcoxon
from sklearn.svm import LinearSVC
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import roc_auc_score

_V2 = os.path.abspath('..')
if _V2 not in sys.path:
    sys.path.insert(0, _V2)
from fef import config as CFG

fig_dir = '/Users/akhilbandi/Documents/Portfolio/code_projects/Context Paper Code/GLM_encoding_model/NHP_FEF/FEF_v2/figures/hemifield_axis_angle/'
os.makedirs(fig_dir, exist_ok=True)

rcParams['font.family']       = 'Arial'
rcParams['axes.spines.right'] = False
rcParams['axes.spines.top']   = False
rcParams['axes.labelsize']    = 7
rcParams['xtick.labelsize']   = 7
rcParams['ytick.labelsize']   = 7
rcParams['figure.dpi']        = 150

SAC_COL, PUR_COL = '#EC008C', '#27AAE1'
S_COL, Y_COL = '#2b6cb0', '#c05621'
MK_COL = {'S': S_COL, 'Y': Y_COL}
LR_COL, UD_COL = '#333333', '#8E44AD'

EPOCHDIR = os.path.join(CFG.RESULTS_DIR, 'epochs')
REL_CSV  = os.path.join(CFG.RESULTS_DIR, 'WP1', 'task_relevance.csv')

RIGHT, LEFT = {7, 0, 1}, {3, 4, 5}      # 315/0/45 vs 135/180/225
UP, DOWN = 2, 6                         # 90 vs 270 — never in the L/R sets
DIAG_A, DIAG_B = 1, 5                   # 45 vs 225: calibration axis (45 deg from L/R)
MIN_PER_CELL = 5                        # CFG.MIN_REPS_PER_CONDITION
N_DRAWS = 20
N_PERM_PER_DRAW = 10
SEED = 0
WIN_S = 0.1                             # ±50 ms epoch -> Hz = counts / 0.1
print('setup ok; results dir', CFG.RESULTS_DIR)""")

md("""## Load: QC units and movement-epoch counts""")

code("""rel = pd.read_csv(REL_CSV)
QC = {(r.session, r.probe, int(r.unit)): bool(r.pass_qc) for r in rel.itertuples()}
print(f'Figure-3 QC set: {sum(QC.values()):,} pass_qc units of {len(QC):,}')


def load_probe(f):
    d = np.load(f, allow_pickle=True)
    sess, probe, mk = str(d['sess_name']), str(d['probe']), str(d['monkey'])
    n_units = int(d['n_units'])
    qc_idx = np.array([j for j in range(n_units) if QC.get((sess, probe, j), False)], int)
    ctx = d['trial_context']
    ang = d['trial_movement_direction']
    ok = (~d['trial_truncated'].astype(bool)) & np.isfinite(ang)
    with np.errstate(invalid='ignore'):
        dirs = np.where(np.isfinite(ang), np.round(ang / 45.0) % 8, -1).astype(int)
    out = dict(session=sess, probe=probe, monkey=mk,
               hemi='L' if probe.lower().startswith('l') else 'R',
               key=f"{sess.replace('kendra_scrappy_', '')}_{probe}",
               n_units=int(qc_idx.size), raw={}, X={}, y={})
    for t, cval, k in (('s', CFG.CTX_SACCADE, 'counts_saccade'),
                       ('p', CFG.CTX_PURSUIT, 'counts_pursuit')):
        m = ok & (ctx == cval)
        T = d[k][m][:, qc_idx].astype(float)
        sd = T.std(0)
        Xz = (T - T.mean(0)) / np.where(sd > 1e-9, sd, 1.0)   # label-free, per task
        out['raw'][t] = T / WIN_S                             # Hz, for tuning curves
        out['X'][t] = Xz
        out['y'][t] = dirs[m]
    return out


PROBES = [load_probe(f) for f in sorted(glob.glob(os.path.join(EPOCHDIR, '*.npz')))]
PROBES = [p for p in PROBES if p['n_units'] >= 5]
print(f'{len(PROBES)} probes | units: S {sum(p["n_units"] for p in PROBES if p["monkey"]=="S"):,}  '
      f'Y {sum(p["n_units"] for p in PROBES if p["monkey"]=="Y"):,}')


def balanced_draw(p, rng, tasks=('s', 'p')):
    \"\"\"Pool tasks; subsample every (task x direction) cell to the common minimum.\"\"\"
    n_cell = min(int((p['y'][t] == k).sum()) for t in tasks for k in range(8))
    if n_cell < MIN_PER_CELL:
        return None
    Xs, ys, ts = [], [], []
    for t in tasks:
        for k in range(8):
            idx = rng.choice(np.flatnonzero(p['y'][t] == k), n_cell, replace=False)
            Xs.append(p['X'][t][idx]); ys.append(np.full(n_cell, k)); ts.append(np.full(n_cell, t))
    return np.vstack(Xs), np.concatenate(ys), np.concatenate(ts), n_cell


for p in PROBES:
    p['n_cell'] = min(int((p['y'][t] == k).sum()) for t in ('s', 'p') for k in range(8))
print('per-(task x direction) cell size after balancing: '
      + ', '.join(f"{p['key']}={p['n_cell']}" for p in PROBES if p['n_cell'] < 15))""")

md("""## 1. Raw preference scatter: every unit's horizontal vs vertical weight

For every QC unit (pooled, balanced, z-scored data, one draw) the cosine fit
gives a horizontal coefficient *a* (positive = prefers right) and a vertical
coefficient *b* (positive = prefers up). Left: the scatter, both monkeys.
Right: preferred-direction rose per hemisphere for units with R² > 0.1.

Under isotropic tuning the cloud is round and *a* and *b* are uncorrelated.
The population L/R axis is (up to noise) the vector *a* and the U/D axis the
vector *b*, so the cosine of the angle between them is the *correlation of
this scatter* — that is the whole headline in one picture.""")

code("""ANG = np.deg2rad(np.arange(8) * 45.0)


def cos_sin_fit(X, y):
    \"\"\"Per-unit regression of z-scored rate on [cos, sin] of direction.
    Returns a (cos coef), b (sin coef), R2 per unit.\"\"\"
    D = np.column_stack([np.ones(len(y)), np.cos(ANG[y]), np.sin(ANG[y])])
    beta, *_ = np.linalg.lstsq(D, X, rcond=None)
    pred = D @ beta
    ss_res = ((X - pred) ** 2).sum(0); ss_tot = ((X - X.mean(0)) ** 2).sum(0)
    r2 = 1 - ss_res / np.where(ss_tot > 1e-12, ss_tot, 1.0)
    return beta[1], beta[2], r2


def tuning_curve(p, t, unit):
    R = p['raw'][t][:, unit]; y = p['y'][t]
    m = np.array([R[y == k].mean() for k in range(8)])
    se = np.array([R[y == k].std(ddof=1) / np.sqrt((y == k).sum()) for k in range(8)])
    return m, se


rows = []
rng = np.random.default_rng(SEED)
for p in PROBES:
    dr = balanced_draw(p, rng)
    if dr is None:
        continue
    Xb, yb, tb, _ = dr
    a, b, r2 = cos_sin_fit(Xb, yb)
    contra = 1.0 if p['hemi'] == 'L' else -1.0     # left FEF -> contra is right
    for j in range(len(a)):
        rows.append(dict(key=p['key'], monkey=p['monkey'], hemi=p['hemi'], unit=j,
                         a=a[j], b=b[j], a_contra=a[j] * contra, r2=r2[j],
                         pd=np.rad2deg(np.arctan2(b[j], a[j])) % 360))
UNITS = pd.DataFrame(rows)
print(f'{len(UNITS):,} units; R2>0.1: {(UNITS.r2 > 0.1).sum():,}')

fig = plt.figure(figsize=(7.2, 2.3))
gs = fig.add_gridspec(2, 5, width_ratios=[1.5, 0.75, 0.75, 0.2, 1.3])
ax = fig.add_subplot(gs[:, 0])
for mk, col in MK_COL.items():
    u = UNITS[UNITS.monkey == mk]
    ax.scatter(u.a, u.b, s=3, alpha=0.35, color=col, lw=0, label=f'Monkey {mk} (n={len(u):,})')
    r = np.corrcoef(u.a, u.b)[0, 1]
    print(f'Monkey {mk}: corr(a, b) = {r:+.3f}  (n={len(u):,})')
lim = np.percentile(np.abs(UNITS[['a', 'b']].values), 99.5)
ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
ax.axhline(0, color='k', lw=0.4); ax.axvline(0, color='k', lw=0.4)
ax.set_xlabel('horizontal coef a (+ = right)'); ax.set_ylabel('vertical coef b (+ = up)')
ax.legend(fontsize=5.5, frameon=False, loc='upper left')
axs_pol = [fig.add_subplot(gs[i, j], projection='polar') for i in (0, 1) for j in (1, 2)]
for axp, (mk, h) in zip(axs_pol, [('S', 'L'), ('S', 'R'), ('Y', 'L'), ('Y', 'R')]):
    u = UNITS[(UNITS.monkey == mk) & (UNITS.hemi == h) & (UNITS.r2 > 0.1)]
    cnt, edges = np.histogram(np.deg2rad(u.pd), bins=16, range=(0, 2 * np.pi))
    axp.bar(edges[:-1], cnt, width=np.diff(edges), align='edge', color=MK_COL[mk], alpha=0.7)
    axp.set_title(f'{mk} {h}FEF (n={len(u)})', fontsize=6, pad=2)
    axp.set_xticks(np.deg2rad([0, 90, 180, 270])); axp.set_xticklabels(['R', 'U', 'L', 'D'], fontsize=5)
    axp.set_yticks([]); axp.grid(lw=0.3)
ax2 = fig.add_subplot(gs[:, 4])
for mk, col in MK_COL.items():
    u = UNITS[(UNITS.monkey == mk) & (UNITS.r2 > 0.1)]
    ax2.hist(u.pd, bins=16, range=(0, 360), histtype='step', color=col, lw=1, density=True)
ax2.set_xticks([0, 90, 180, 270, 360]); ax2.set_xticklabels(['0', '', '180', '', '360']); ax2.set_xlabel('preferred direction (deg)'); ax2.set_ylabel('density')
ax2.set_title('PD distribution, R2 > 0.1', fontsize=7)
sns.despine(ax=ax); sns.despine(ax=ax2); plt.tight_layout()
plt.savefig(fig_dir + 'unit_cos_sin_scatter.svg', bbox_inches='tight', facecolor='white', edgecolor='none')
plt.show()""")

md("""## 2. Look at the neurons: single-unit direction tuning

Three Monkey S units chosen from the cosine fits of section 1 (R² > 0.1):
the strongest horizontal unit, the strongest vertical unit, and the strongest
oblique unit. Each panel is the
mean rate (Hz) in the ±50 ms movement window at the eight directions, saccade
in magenta and pursuit in cyan. The point of the figure is the oblique unit:
it carries both horizontal and vertical information, and it is only the
*imbalance* of such units across the four obliques that can make the
population's L/R axis non-orthogonal to its U/D axis.""")

code("""U = UNITS[(UNITS.monkey == 'S') & (UNITS.r2 > 0.1)].copy()
U['amp'] = np.hypot(U.a, U.b); U['ratio'] = np.abs(U.b) / np.maximum(np.abs(U.a), 1e-9)
picks = [U[U.ratio < 0.3].sort_values('amp').iloc[-1],
         U[U.ratio > 3.0].sort_values('amp').iloc[-1],
         U[(U.ratio > 0.7) & (U.ratio < 1.4)].sort_values('amp').iloc[-1]]
labels = ['horizontal unit', 'vertical unit', 'oblique unit']
BYKEY = {p['key']: p for p in PROBES}

fig, axs = plt.subplots(1, 3, figsize=(5.4, 1.6))
for ax, r, lab in zip(axs, picks, labels):
    for t, col in (('s', SAC_COL), ('p', PUR_COL)):
        m, se = tuning_curve(BYKEY[r.key], t, int(r.unit))
        ax.errorbar(np.arange(8) * 45, m, se, color=col, lw=1, marker='o', ms=2.5, capsize=1.5)
    ax.set_xticks([0, 90, 180, 270]); ax.set_xlabel('direction (deg)')
    ax.set_title(f'{lab} ({r.key} u{int(r.unit)})\\nPD {r.pd:.0f} deg, R2 {r.r2:.2f}', fontsize=7)
axs[0].set_ylabel('rate (Hz)')
sns.despine(); plt.tight_layout()
plt.savefig(fig_dir + 'example_units_tuning.svg', bbox_inches='tight', facecolor='white', edgecolor='none')
plt.show()
print(pd.DataFrame(picks)[['key', 'unit', 'a', 'b', 'r2', 'pd']].round(3))""")

md("""## 3. Headline: the angle between the L/R axis and the U/D axis, per probe

Axes are difference-of-means vectors on the pooled, balanced, per-task
z-scored data (the Figure-3 hemifield decoder's axis). Per probe and draw:

* `cos_LR_UD` — cosine between the L/R axis (6 hemifield directions, both
  tasks) and the U/D axis (90 vs 270, both tasks). The two axes use disjoint
  trials by construction, so their noise is independent and the raw cosine
  is unbiased but **attenuated** toward 0.
* split-half reliabilities of each axis (Spearman–Brown corrected) give the
  disattenuated cosine `cos / sqrt(rel_LR * rel_UD)`.
* null: permute up/down labels within the vertical trials (10 per draw, 200
  per probe).
* calibration: cosine between L/R and the 45°–225° diagonal axis (expected
  `cos 45° = 0.707` for isotropic cosine tuning; the strong horizontal PD bias
  of FEF pulls it lower), and between the saccade-only and
  pursuit-only L/R axes (the cross-task angle of WP3/Figure 3).

Signed cosines use right = positive and up = positive, and a contra-referenced
copy flips the sign for right-hemisphere probes (positive = up leans contra).""")

code("""def axis(X, y, pos, neg):
    w = X[np.isin(y, list(pos))].mean(0) - X[np.isin(y, list(neg))].mean(0)
    return w


def cosine(u, v):
    nu, nv = np.linalg.norm(u), np.linalg.norm(v)
    return float(u @ v / (nu * nv)) if nu > 1e-12 and nv > 1e-12 else np.nan


def split_half_rel(X, y, t, pos, neg, rng):
    \"\"\"Cosine between the axis from two stratified trial halves, Spearman-Brown corrected.\"\"\"
    strat = y * 2 + (t == 'p')
    A = np.zeros(len(y), bool)
    for s in np.unique(strat):
        idx = np.flatnonzero(strat == s); rng.shuffle(idx)
        A[idx[: len(idx) // 2]] = True
    r = cosine(axis(X[A], y[A], pos, neg), axis(X[~A], y[~A], pos, neg))
    r = max(r, 1e-3)
    return 2 * r / (1 + r)


def probe_axes(p, rng, tasks=('s', 'p'), ud=(UP,), dd=(DOWN,)):
    recs = []
    for _ in range(N_DRAWS):
        dr = balanced_draw(p, rng, tasks)
        if dr is None:
            return None
        X, y, t, n_cell = dr
        w_lr, w_ud = axis(X, y, RIGHT, LEFT), axis(X, y, ud, dd)
        w_dg = axis(X, y, {DIAG_A}, {DIAG_B})
        rel_lr = split_half_rel(X, y, t, RIGHT, LEFT, rng)
        rel_ud = split_half_rel(X, y, t, ud, dd, rng)
        c = cosine(w_lr, w_ud)
        c_dg = cosine(w_lr, w_dg)
        rel_dg = split_half_rel(X, y, t, {DIAG_A}, {DIAG_B}, rng)
        # cross-task L/R angle (pooled draw split by task)
        c_xt = cosine(axis(X[t == 's'], y[t == 's'], RIGHT, LEFT),
                      axis(X[t == 'p'], y[t == 'p'], RIGHT, LEFT)) if len(tasks) == 2 else np.nan
        # null: permute up/down labels among vertical trials
        vm = np.isin(y, list(ud) + list(dd))
        nulls = []
        for _ in range(N_PERM_PER_DRAW):
            yv = y.copy(); yv[vm] = rng.permutation(y[vm])
            nulls.append(cosine(w_lr, axis(X, yv, ud, dd)))
        recs.append(dict(cos=c, rel_lr=rel_lr, rel_ud=rel_ud, rel_dg=rel_dg,
                         cos_diag=c_dg, cos_xtask=c_xt, n_cell=n_cell, nulls=nulls))
    cos = np.array([r['cos'] for r in recs]); nulls = np.concatenate([r['nulls'] for r in recs])
    rel_lr = np.mean([r['rel_lr'] for r in recs]); rel_ud = np.mean([r['rel_ud'] for r in recs])
    rel_dg = np.mean([r['rel_dg'] for r in recs])
    c_raw = float(cos.mean()); c_dis = float(np.clip(c_raw / np.sqrt(rel_lr * rel_ud), -1, 1))
    c_dg = float(np.mean([r['cos_diag'] for r in recs]))
    c_dg_dis = float(np.clip(c_dg / np.sqrt(rel_lr * rel_dg), -1, 1))
    return dict(cos=c_raw, cos_dis=c_dis, abs_cos=float(np.abs(cos).mean()),
                null_cos_mean=float(nulls.mean()), null_abs_mean=float(np.abs(nulls).mean()),
                null_abs_95=float(np.percentile(np.abs(nulls), 95)),
                p_perm=float((np.abs(nulls) >= abs(c_raw)).mean()),
                rel_lr=float(rel_lr), rel_ud=float(rel_ud),
                cos_diag=c_dg, cos_diag_dis=c_dg_dis,
                cos_xtask=float(np.nanmean([r['cos_xtask'] for r in recs])),
                n_cell=int(recs[0]['n_cell']))


def run_all(tasks=('s', 'p'), ud=(UP,), dd=(DOWN,), tag=''):
    rows = []
    for p in PROBES:
        r = probe_axes(p, np.random.default_rng(SEED), tasks, ud, dd)
        if r is None:
            print(f'  {p["key"]}: < {MIN_PER_CELL} trials per cell, skipped'); continue
        contra = 1.0 if p['hemi'] == 'L' else -1.0
        r.update(key=p['key'], session=p['session'], monkey=p['monkey'], hemi=p['hemi'],
                 n_units=p['n_units'], cos_contra=r['cos'] * contra,
                 cos_dis_contra=r['cos_dis'] * contra)
        rows.append(r)
    df = pd.DataFrame(rows)
    df['angle_raw'] = np.degrees(np.arccos(np.abs(df.cos)))
    df['angle_dis'] = np.degrees(np.arccos(np.abs(df.cos_dis)))
    df['angle_null'] = np.degrees(np.arccos(df.null_abs_mean))
    df['angle_diag_dis'] = np.degrees(np.arccos(np.abs(df.cos_diag_dis)))
    df['angle_diag_raw'] = np.degrees(np.arccos(np.abs(df.cos_diag)))
    df['angle_xtask'] = np.degrees(np.arccos(np.abs(df.cos_xtask)))
    df['angle_lr_self'] = np.degrees(np.arccos(np.clip(df.rel_lr, 0, 1)))
    df['angle_ud_self'] = np.degrees(np.arccos(np.clip(df.rel_ud, 0, 1)))
    if tag:
        df['variant'] = tag
    return df


AX = run_all()
print(f'{len(AX)} probes')
AX[['key', 'monkey', 'n_units', 'n_cell', 'cos', 'cos_dis', 'cos_contra', 'null_abs_95', 'p_perm',
    'rel_lr', 'rel_ud', 'angle_raw', 'angle_dis', 'angle_diag_dis', 'angle_xtask']].round(3)""")

code("""def report(df, label):
    print(f'== {label} ==')
    out = {}
    for mk in ('S', 'Y'):
        d = df[df.monkey == mk]
        if d.empty:
            continue
        w_abs = wilcoxon(np.abs(d.cos) - d.null_abs_mean)         # |cos| above its noise null?
        w_sgn = wilcoxon(d.cos) if (d.cos != 0).any() else None    # consistent sign (right~up)?
        w_con = wilcoxon(d.cos_contra)                            # consistent sign (contra~up)?
        n_sig = int((d.p_perm < 0.05).sum())
        print(f'Monkey {mk} ({len(d)} probes): angle raw {d.angle_raw.mean():.1f} +/- {d.angle_raw.sem():.1f} deg '
              f'| disattenuated {d.angle_dis.mean():.1f} +/- {d.angle_dis.sem():.1f} | null {d.angle_null.mean():.1f}')
        print(f'   |cos| {np.abs(d.cos).mean():.3f} vs null {d.null_abs_mean.mean():.3f}: Wilcoxon p={w_abs.pvalue:.3g}; '
              f'{n_sig}/{len(d)} probes beat their own permutation null (p<0.05)')
        print(f'   signed cos (right~up) {d.cos.mean():+.3f} p={w_sgn.pvalue:.3g} | contra-referenced (contra~up) '
              f'{d.cos_contra.mean():+.3f} p={w_con.pvalue:.3g}')
        print(f'   calibration: L/R self {d.angle_lr_self.mean():.1f} deg, U/D self {d.angle_ud_self.mean():.1f} deg, '
              f'L/R vs diagonal (expect 45) raw {d.angle_diag_raw.mean():.1f} / disatt. {d.angle_diag_dis.mean():.1f} deg, '
              f'saccade-L/R vs pursuit-L/R {d.angle_xtask.mean():.1f} deg')
        out[mk] = dict(n_probes=int(len(d)), angle_raw=[float(d.angle_raw.mean()), float(d.angle_raw.sem())],
                       angle_dis=[float(d.angle_dis.mean()), float(d.angle_dis.sem())],
                       angle_null=float(d.angle_null.mean()), abs_cos=float(np.abs(d.cos).mean()),
                       null_abs=float(d.null_abs_mean.mean()), p_abs_vs_null=float(w_abs.pvalue),
                       n_probes_sig=n_sig, cos_signed=float(d.cos.mean()), p_signed=float(w_sgn.pvalue),
                       cos_contra=float(d.cos_contra.mean()), p_contra=float(w_con.pvalue),
                       angle_diag_dis=float(d.angle_diag_dis.mean()), angle_diag_raw=float(d.angle_diag_raw.mean()),
                       angle_xtask=float(d.angle_xtask.mean()),
                       rel_lr=float(d.rel_lr.mean()), rel_ud=float(d.rel_ud.mean()))
    return out


SUMMARY = {'headline': report(AX, 'pooled saccade+pursuit, L/R vs 90-270')}""")

code("""fig, axs = plt.subplots(1, 3, figsize=(6.4, 1.9), gridspec_kw=dict(width_ratios=[1.6, 1.2, 1]))
rng = np.random.default_rng(1)
# (a) angle per probe: raw, disattenuated, null
ax = axs[0]
cols = [('angle_null', 'null'), ('angle_raw', 'raw'), ('angle_dis', 'disattenuated')]
for i, mk in enumerate(('S', 'Y')):
    d = AX[AX.monkey == mk]
    for j, (c, lab) in enumerate(cols):
        x = i * 4 + j
        ax.bar(x, d[c].mean(), yerr=d[c].sem(), color=MK_COL[mk], alpha=[0.25, 0.55, 0.9][j],
               error_kw=dict(elinewidth=0.8, capsize=2), zorder=2)
        ax.scatter(x + rng.uniform(-0.2, 0.2, len(d)), d[c], s=5, color='#222222', alpha=0.5, zorder=3)
ax.axhline(90, color='k', lw=0.6, ls='--'); ax.axhline(45, color='grey', lw=0.5, ls=':')
ax.set_xticks([0, 1, 2, 4, 5, 6]); ax.set_xticklabels(['null', 'raw', 'disatt.'] * 2, rotation=45, ha='right')
ax.text(1, 97, 'Monkey S', ha='center', fontsize=6, color=S_COL); ax.text(5, 97, 'Monkey Y', ha='center', fontsize=6, color=Y_COL)
ax.set_ylim(0, 105); ax.set_ylabel('angle L/R vs U/D axis (deg)')
# (b) calibration angles (disattenuated where applicable)
ax = axs[1]
cal = [('angle_lr_self', 'L/R\\nself'), ('angle_ud_self', 'U/D\\nself'), ('angle_diag_raw', 'L/R vs\\n45-225'),
       ('angle_xtask', 'L/R sac\\nvs pur'), ('angle_raw', 'L/R vs\\nU/D')]
for j, (c, lab) in enumerate(cal):
    for i, mk in enumerate(('S', 'Y')):
        d = AX[AX.monkey == mk]; x = j + (i - 0.5) * 0.35
        ax.bar(x, d[c].mean(), width=0.33, yerr=d[c].sem(), color=MK_COL[mk], alpha=0.8,
               error_kw=dict(elinewidth=0.8, capsize=1.5), zorder=2)
ax.axhline(90, color='k', lw=0.6, ls='--'); ax.axhline(45, color='grey', lw=0.5, ls=':')
ax.set_xticks(range(len(cal))); ax.set_xticklabels([l for _, l in cal], fontsize=5.5)
ax.set_ylim(0, 105); ax.set_ylabel('angle (deg)'); ax.set_title('calibration (raw angles)', fontsize=7)
# (c) signed cosine, contra-referenced
ax = axs[2]
for i, mk in enumerate(('S', 'Y')):
    d = AX[AX.monkey == mk]
    ax.scatter(i + rng.uniform(-0.2, 0.2, len(d)), d.cos_dis_contra, s=6, color=MK_COL[mk], alpha=0.7)
    ax.errorbar(i, d.cos_dis_contra.mean(), d.cos_dis_contra.sem(), color='k', capsize=3, lw=1, marker='_', ms=10)
ax.axhline(0, color='k', lw=0.6, ls='--'); ax.set_xticks([0, 1]); ax.set_xticklabels(['S', 'Y'])
ax.set_ylabel('signed cos (disatt.)\\n+ = up leans contra'); ax.set_ylim(-1, 1)
sns.despine(); plt.tight_layout()
plt.savefig(fig_dir + 'axis_angle_per_probe.svg', bbox_inches='tight', facecolor='white', edgecolor='none')
plt.show()""")

md("""## 4. The decoder read-out Akhil asked for

Train a linear SVM (C = 1) on the pooled, balanced hemifield trials to read
right vs left, then apply it to the 90° and 270° trials, which it never saw.
Three numbers per probe, averaged over draws:

* **up-vs-down AUC** of the decision value — 0.5 if the L/R axis is blind to
  vertical direction; |AUC − 0.5| is compared with a label-permutation null
  (free: the decoder does not depend on the vertical labels).
* **side bias** — the mean decision value on vertical trials, in units of the
  L/R class separation (0 = midway between right and left; contra-referenced).
* **within-vertical ceiling** — 5-fold CV accuracy of an up-vs-down SVM
  trained *on* vertical trials, i.e. how much vertical information the same
  population carries when asked directly. Also the L/R within-CV accuracy.""")

code("""def decoder_probe(p, rng):
    recs = []
    for _ in range(N_DRAWS):
        dr = balanced_draw(p, rng)
        if dr is None:
            return None
        X, y, t, n_cell = dr
        m_lr = np.isin(y, list(RIGHT | LEFT)); m_v = np.isin(y, [UP, DOWN])
        lab = np.isin(y[m_lr], list(RIGHT)).astype(int)
        clf = LinearSVC(dual='auto', max_iter=5000, C=1.0).fit(X[m_lr], lab)
        dv = clf.decision_function(X[m_v]); up = (y[m_v] == UP).astype(int)
        d_lr = clf.decision_function(X[m_lr])
        sep = d_lr[lab == 1].mean() - d_lr[lab == 0].mean()
        auc = roc_auc_score(up, dv)
        nulls = [abs(roc_auc_score(rng.permutation(up), dv) - 0.5) for _ in range(N_PERM_PER_DRAW)]
        p_perm = np.mean([n >= abs(auc - 0.5) for n in nulls])
        cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
        acc_v = cross_val_score(LinearSVC(dual='auto', max_iter=5000, C=1.0), X[m_v], up, cv=cv).mean()
        acc_lr = cross_val_score(LinearSVC(dual='auto', max_iter=5000, C=1.0), X[m_lr], lab, cv=cv).mean()
        recs.append(dict(auc=auc, null_abs=np.mean(nulls), null_95=np.percentile(nulls, 95), p_perm=p_perm,
                         bias=dv.mean() / sep, bias_up=dv[up == 1].mean() / sep, bias_down=dv[up == 0].mean() / sep,
                         frac_right=(dv > 0).mean(), acc_vert=acc_v, acc_lr=acc_lr, n_cell=n_cell,
                         dv_example=(d_lr, lab, dv, up)))
    d = pd.DataFrame(recs)
    contra = 1.0 if p['hemi'] == 'L' else -1.0
    return dict(key=p['key'], monkey=p['monkey'], hemi=p['hemi'], n_units=p['n_units'], n_cell=int(d.n_cell[0]),
                auc=float(d.auc.mean()), abs_auc=float(np.abs(d.auc - 0.5).mean()),
                null_abs=float(d.null_abs.mean()), null_95=float(d.null_95.mean()),
                p_perm=float(d.p_perm.mean()),
                bias_contra=float(d.bias.mean() * contra), bias_up_contra=float(d.bias_up.mean() * contra),
                bias_down_contra=float(d.bias_down.mean() * contra), frac_right=float(d.frac_right.mean()),
                acc_vert=float(d.acc_vert.mean()), acc_lr=float(d.acc_lr.mean()),
                example=recs[0]['dv_example'])


DEC_ROWS = [decoder_probe(p, np.random.default_rng(SEED)) for p in PROBES]
DEC = pd.DataFrame([r for r in DEC_ROWS if r is not None]).drop(columns='example')
EXAMPLES = {r['key']: r['example'] for r in DEC_ROWS if r is not None}
print(f'{len(DEC)} probes')
for mk in ('S', 'Y'):
    d = DEC[DEC.monkey == mk]
    w = wilcoxon(d.abs_auc - d.null_abs); wb = wilcoxon(d.bias_contra)
    print(f'Monkey {mk} ({len(d)}): up-vs-down AUC {d.auc.mean():.3f} | |AUC-0.5| {d.abs_auc.mean():.3f} vs null '
          f'{d.null_abs.mean():.3f} p={w.pvalue:.3g} ({int((d.abs_auc > d.null_95).sum())}/{len(d)} probes > null 95%) | '
          f'within-vertical CV {d.acc_vert.mean():.3f} | within-L/R CV {d.acc_lr.mean():.3f} | '
          f'side bias (contra, in L/R separations) {d.bias_contra.mean():+.3f} p={wb.pvalue:.3g}')
    SUMMARY.setdefault('decoder', {})[mk] = dict(
        n_probes=int(len(d)), auc=float(d.auc.mean()), abs_auc=float(d.abs_auc.mean()), null_abs=float(d.null_abs.mean()),
        p_abs_vs_null=float(w.pvalue), n_probes_sig=int((d.abs_auc > d.null_95).sum()),
        acc_vert=float(d.acc_vert.mean()), acc_lr=float(d.acc_lr.mean()),
        bias_contra=float(d.bias_contra.mean()), p_bias=float(wb.pvalue))
DEC.round(3)""")

code("""fig, axs = plt.subplots(1, 3, figsize=(6.4, 1.8))
# (a) example probe: L/R decision values for right, left, up, down
d_lr, lab, dv, up = EXAMPLES['0140a_rFEF']
ax = axs[0]
bins = np.linspace(min(d_lr.min(), dv.min()), max(d_lr.max(), dv.max()), 25)
ax.hist(d_lr[lab == 1], bins, color='#E74C3C', alpha=0.5, label='right (train)')
ax.hist(d_lr[lab == 0], bins, color='#3498DB', alpha=0.5, label='left (train)')
ax.hist(dv[up == 1], bins, histtype='step', color=UD_COL, lw=1.2, label='up (held out)')
ax.hist(dv[up == 0], bins, histtype='step', color='#27AE60', lw=1.2, label='down (held out)')
ax.axvline(0, color='k', lw=0.5); ax.set_xlabel('L/R decision value'); ax.set_ylabel('trials')
ax.legend(fontsize=5, frameon=False); ax.set_title('0140a rFEF', fontsize=7)
# (b) |AUC-0.5| vs null, per probe
ax = axs[1]
rng = np.random.default_rng(2)
for i, mk in enumerate(('S', 'Y')):
    d = DEC[DEC.monkey == mk]
    for j, (c, al) in enumerate((('null_abs', 0.3), ('abs_auc', 0.9))):
        x = i * 3 + j
        ax.bar(x, d[c].mean(), yerr=d[c].sem(), color=MK_COL[mk], alpha=al, error_kw=dict(elinewidth=0.8, capsize=2), zorder=2)
        ax.scatter(x + rng.uniform(-0.2, 0.2, len(d)), d[c], s=5, color='#222222', alpha=0.5, zorder=3)
ax.set_xticks([0, 1, 3, 4]); ax.set_xticklabels(['null', 'S', 'null', 'Y'])
ax.set_ylabel('|up-vs-down AUC - 0.5|\\non L/R decoder'); ax.set_ylim(0, 0.5)
# (c) ceilings
ax = axs[2]
for i, mk in enumerate(('S', 'Y')):
    d = DEC[DEC.monkey == mk]
    for j, (c, al) in enumerate((('acc_lr', 0.5), ('acc_vert', 0.9))):
        x = i * 3 + j
        ax.bar(x, d[c].mean(), yerr=d[c].sem(), color=MK_COL[mk], alpha=al, error_kw=dict(elinewidth=0.8, capsize=2), zorder=2)
        ax.scatter(x + rng.uniform(-0.2, 0.2, len(d)), d[c], s=5, color='#222222', alpha=0.5, zorder=3)
ax.axhline(0.5, color='k', lw=0.6, ls='--')
ax.set_xticks([0, 1, 3, 4]); ax.set_xticklabels(['L/R', 'U/D', 'L/R', 'U/D'])
ax.set_ylabel('within-axis CV accuracy'); ax.set_ylim(0.4, 1.02)
ax.text(0.5, 1.0, 'S', ha='center', fontsize=6, color=S_COL); ax.text(3.5, 1.0, 'Y', ha='center', fontsize=6, color=Y_COL)
sns.despine(); plt.tight_layout()
plt.savefig(fig_dir + 'decoder_projection.svg', bbox_inches='tight', facecolor='white', edgecolor='none')
plt.show()""")

md("""## 5. Variants: per task, and a hemifield-style U/D axis

* **saccade only / pursuit only** — the same angle with the axes fit inside
  one task (no pooling), to check the pooled result is not a task mixture.
* **hemifield-style U/D** — U/D axis from {45, 90, 135} vs {225, 270, 315},
  mirroring the L/R definition. This shares the four obliques with the L/R
  sets, so it is *not* a held-out test, but it is the symmetric definition.
* **SVM axes** — the angle between the two LinearSVC weight vectors instead of
  difference-of-means, on the pooled data (one draw), as a robustness check.""")

code("""VAR = {}
VAR['saccade only'] = run_all(tasks=('s',), tag='saccade only')
VAR['pursuit only'] = run_all(tasks=('p',), tag='pursuit only')
VAR['hemifield U/D'] = run_all(ud=(1, 2, 3), dd=(5, 6, 7), tag='hemifield U/D')
SUMMARY['variants'] = {k: report(v, k) for k, v in VAR.items()}

# SVM-weight axes
svm_rows = []
for p in PROBES:
    rng = np.random.default_rng(SEED)
    cs = []
    for _ in range(5):
        dr = balanced_draw(p, rng)
        if dr is None:
            break
        X, y, t, _ = dr
        m_lr = np.isin(y, list(RIGHT | LEFT)); m_v = np.isin(y, [UP, DOWN])
        w1 = LinearSVC(dual='auto', max_iter=5000, C=1.0).fit(X[m_lr], np.isin(y[m_lr], list(RIGHT)).astype(int)).coef_[0]
        w2 = LinearSVC(dual='auto', max_iter=5000, C=1.0).fit(X[m_v], (y[m_v] == UP).astype(int)).coef_[0]
        cs.append(cosine(w1, w2))
    if cs:
        svm_rows.append(dict(key=p['key'], monkey=p['monkey'], cos_svm=np.mean(cs)))
SVM = pd.DataFrame(svm_rows)
for mk in ('S', 'Y'):
    d = SVM[SVM.monkey == mk]
    print(f'SVM axes, Monkey {mk}: |cos| {np.abs(d.cos_svm).mean():.3f}, angle {np.degrees(np.arccos(np.abs(d.cos_svm))).mean():.1f} deg, '
          f'signed {d.cos_svm.mean():+.3f}')
    SUMMARY.setdefault('svm_axes', {})[mk] = dict(abs_cos=float(np.abs(d.cos_svm).mean()),
                                                  angle=float(np.degrees(np.arccos(np.abs(d.cos_svm))).mean()))

fig, ax = plt.subplots(figsize=(3.6, 1.8))
variants = [('pooled', AX)] + list(VAR.items())
for j, (name, df) in enumerate(variants):
    for i, mk in enumerate(('S', 'Y')):
        d = df[df.monkey == mk]; x = j + (i - 0.5) * 0.35
        ax.bar(x, d.angle_dis.mean(), width=0.33, yerr=d.angle_dis.sem(), color=MK_COL[mk], alpha=0.85,
               error_kw=dict(elinewidth=0.8, capsize=1.5), zorder=2)
        ax.scatter(x + np.random.default_rng(j).uniform(-0.1, 0.1, len(d)), d.angle_dis, s=4, color='#222222', alpha=0.5, zorder=3)
ax.axhline(90, color='k', lw=0.6, ls='--')
ax.set_xticks(range(len(variants))); ax.set_xticklabels([n for n, _ in variants], fontsize=6)
ax.set_ylim(0, 105); ax.set_ylabel('disattenuated angle\\nL/R vs U/D (deg)')
sns.despine(); plt.tight_layout()
plt.savefig(fig_dir + 'variants.svg', bbox_inches='tight', facecolor='white', edgecolor='none')
plt.show()""")

md("""## 6. Save""")

code("""res_dir = os.path.join(_V2, 'results')
AX.to_csv(os.path.join(res_dir, 'hemifield_axis_angle_per_probe.csv'), index=False)
DEC.to_csv(os.path.join(res_dir, 'hemifield_axis_decoder_per_probe.csv'), index=False)
pd.concat(VAR.values()).to_csv(os.path.join(res_dir, 'hemifield_axis_angle_variants.csv'), index=False)
SUMMARY['unit_scatter_corr'] = {mk: float(np.corrcoef(UNITS[UNITS.monkey == mk].a, UNITS[UNITS.monkey == mk].b)[0, 1])
                                for mk in ('S', 'Y')}
SUMMARY['n_units'] = {mk: int(sum(p['n_units'] for p in PROBES if p['monkey'] == mk)) for mk in ('S', 'Y')}
with open(os.path.join(res_dir, 'hemifield_axis_angle_summary.json'), 'w') as f:
    json.dump(SUMMARY, f, indent=1)
print(json.dumps(SUMMARY['headline'], indent=1))""")

nb = {'cells': cells,
      'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                   'language_info': {'name': 'python'}},
      'nbformat': 4, 'nbformat_minor': 5}
with open(OUT, 'w') as f:
    json.dump(nb, f, indent=1)
print('wrote', OUT)
