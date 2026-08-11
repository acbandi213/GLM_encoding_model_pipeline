"""Generate notebooks/WP3_cross_task_decoding_plots.ipynb — the WP2/WP3
analysis in Figure_2_analysis_plots.ipynb style (Arial 7pt, dpi 800, spines
off, compact paper panels, saccade #EC008C / pursuit #27AAE1)."""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, 'notebooks', 'WP3_cross_task_decoding_plots.ipynb')

cells = []


def md(src):
    cells.append({'cell_type': 'markdown', 'metadata': {},
                  'source': src.splitlines(keepends=True)})


def code(src):
    cells.append({'cell_type': 'code', 'metadata': {}, 'execution_count': None,
                  'outputs': [], 'source': src.splitlines(keepends=True)})


md("""# FEF cross-task direction tuning & decoding — paper-style figures

Reproduces the WP2 (direction-tuning generalization) and WP3 (population
cross-task decoding) analyses as compact paper figures, styled after
`analysis/notebooks/Figure_2_analysis_plots.ipynb` (Arial 7 pt, dpi 800,
top/right spines off, saccade = pink `#EC008C`, pursuit = blue `#27AAE1`).

**The question:** does an FEF neuron encode movement direction the same way
whether the eye saccades or pursues — and does the population direction code
transfer across the two tasks the way mouse PPC's does?

All heavy computation was done by `scripts/wp2_dgi.py` and
`scripts/wp3_decode.py`; this notebook only loads their outputs and plots.
Full writeups: `results/WP2_dgi.md`, `results/WP3_decoding.md`.
Figures are saved to `figures/paper_style/`.""")

code("""import os, sys, csv, json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib import rcParams
from scipy import stats

ROOT = os.path.abspath('..')
sys.path.insert(0, ROOT)
from fef import config as C

# ---- Figure_2_analysis_plots.ipynb style ----
rcParams['font.family']       = 'Arial'
rcParams['font.size']         = 7
rcParams['axes.spines.right'] = False
rcParams['axes.spines.top']   = False
rcParams['axes.labelsize']    = 7
rcParams['xtick.labelsize']   = 7
rcParams['ytick.labelsize']   = 7
rcParams['figure.dpi']        = 150      # notebook display; savefig uses dpi=800
rcParams['savefig.dpi']       = 800

SAC_COL, PUR_COL = '#EC008C', '#27AAE1'          # context colors, as in Fig 2
CI_COL, INT_COL, CD_COL = '#2ECC71', '#B0B7C0', '#E74C3C'
S_COL, Y_COL = '#2b6cb0', '#c05621'              # monkeys

fig_dir = os.path.join(ROOT, 'figures', 'paper_style')
os.makedirs(fig_dir, exist_ok=True)
DIRS_DEG = np.arange(0, 360, 45)
print('figures ->', fig_dir)""")

md("""## Load data

Everything comes from the finished WP2/WP3 outputs — per-unit tuning table,
per-probe decoding table, decoding summary, and the saved cross-task confusion
matrices. Nothing is recomputed here except one small within-task confusion
matrix for the example probe.""")

code("""units = pd.read_csv(os.path.join(C.RESULTS_DIR, 'WP2', 'dgi_units.csv'))
dec   = pd.read_csv(os.path.join(C.RESULTS_DIR, 'WP3', 'decoding.csv'))
DSUM  = json.load(open(os.path.join(ROOT, 'results', 'WP3_decoding_summary.json')))
CUTS  = json.load(open(os.path.join(ROOT, 'results', 'WP2_analysis_summary.json')))['cuts']
CONF  = np.load(os.path.join(ROOT, 'results', 'WP3_confusions.npz'))

sample = units[(units.pass_qc) & (units.usable) & (units['bin'] == 'both')].copy()
print(f"✓ {len(units):,} units total; DGI sample (both-tuned & usable & QC): {len(sample)}")
print(f"✓ decoding table: {len(dec)} probes; confusion matrices: {len(CONF.files)}")""")

md("""## 1 — Example neurons

Each panel is one neuron's direction tuning curve (mean ± SEM firing rate in
the ±50 ms movement-locked window) — **pink = saccade trials, blue = pursuit
trials**. Three rows, three phenomena:

* **A — same preference, similar amplitude**: the curves genuinely superimpose
  (rare: ~18% of high-quality same-preference units).
* **B — same preference, different gain**: peaks align, pursuit tuning is far
  shallower (the common case: ~77%).
* **C — preference flips ~180°**: strongly tuned in both tasks, opposite
  directions — the remapped units.""")

code("""def tuning_mean_sem(sess, probe, unit):
    d = np.load(os.path.join(C.RESULTS_DIR, 'epochs', f'{sess}_{probe}.npz'),
                allow_pickle=True)
    ctx = d['trial_context']; kept = ~d['trial_truncated'].astype(bool)
    ang = d['trial_movement_direction']; ok = kept & np.isfinite(ang)
    with np.errstate(invalid='ignore'):
        dirs = np.where(np.isfinite(ang), np.round(ang / 45.0) % 8, -1).astype(int)
    out = {}
    for task, mask, counts in (('sac', ok & (ctx == C.CTX_SACCADE), d['counts_saccade']),
                               ('pur', ok & (ctx == C.CTX_PURSUIT), d['counts_pursuit'])):
        m, s = np.zeros(8), np.zeros(8)
        for k in range(8):
            v = counts[mask & (dirs == k), unit] / 0.1        # 100 ms -> Hz
            m[k] = v.mean(); s[k] = v.std(ddof=1) / np.sqrt(len(v))
        out[task] = (m, s)
    return out

EXAMPLES = {
    'A  same pref, same gain': [('kendra_scrappy_0136a', 'rFEF', 263),
                                ('kendra_scrappy_0137a', 'lFEF', 198),
                                ('kendra_scrappy_0159a', 'rFEF', 1079),
                                ('kendra_scrappy_0136a', 'rFEF', 4)],
    'B  same pref, diff gain': [('kendra_scrappy_0158a', 'rFEF', 1405),
                                ('kendra_scrappy_0136a', 'rFEF', 93),
                                ('kendra_scrappy_0145a', 'rFEF', 201),
                                ('kendra_scrappy_0137a', 'rFEF', 110)],
    'C  preference flips':     [('kendra_scrappy_0141a', 'lFEF', 707),
                                ('kendra_scrappy_0144a', 'rFEF', 962),
                                ('kendra_scrappy_0149a', 'lFEF', 452),
                                ('kendra_scrappy_0159a', 'lFEF', 1135)],
}

for row_name, ex in EXAMPLES.items():
    fig, axes = plt.subplots(1, 4, figsize=(7, 1.5))
    for ax, (sess, probe, u) in zip(axes, ex):
        t = tuning_mean_sem(sess, probe, u)
        for task, col in (('sac', SAC_COL), ('pur', PUR_COL)):
            m, s = t[task]
            ax.plot(DIRS_DEG, m, '-', color=col, lw=1.2)
            ax.fill_between(DIRS_DEG, m - s, m + s, color=col, alpha=0.25, lw=0)
        ax.set_title(f"{sess[-5:]} {probe} u{u}", fontsize=6)
        ax.set_xticks([0, 180, 360]); ax.set_xlim(-10, 325)
        ax.set_ylim(bottom=0)
        ax.tick_params(labelsize=6)
    axes[0].set_ylabel('Firing rate (Hz)')
    axes[0].text(0, 1.28, row_name, transform=axes[0].transAxes, fontsize=8,
                 fontweight='bold')
    fig.text(0.5, -0.06, 'Movement direction (deg)', ha='center', fontsize=7)
    fig.subplots_adjust(wspace=0.35)
    tag = row_name[0]
    plt.savefig(os.path.join(fig_dir, f'example_neurons_{tag}.svg'),
                bbox_inches='tight')
    plt.show()""")

md("""## 2 — Preferred-direction scatter (the Figure-2-style selectivity scatter)

Every both-tuned neuron is one dot: preferred direction on saccade trials (x)
vs pursuit trials (y). Direction wraps at 360°, so "same preference" is the
solid diagonal **and** its corner copies; "opposite preference" is the dashed
lines offset 180°. Colors: the registered classification (green = invariant,
gray = intermediate, red = remapped). Dots pile on **both** loci — the mixture,
visible raw.""")

code("""pd_s, pd_p = sample.pd_sac.values, sample.pd_pur.values
dgi = sample.dgi_corrected.values
cls = np.where(dgi >= CUTS['primary']['ci_thresh'], 'CI',
               np.where(dgi <= CUTS['primary']['cd_thresh'], 'CD', 'Int'))

fig, ax = plt.subplots(figsize=(2.4, 2.4))
for c, col, z, s in (('Int', INT_COL, 1, 4), ('CI', CI_COL, 2, 5), ('CD', CD_COL, 2, 5)):
    m = cls == c
    ax.scatter(pd_s[m], pd_p[m], s=s, color=col, alpha=0.7, zorder=z, lw=0,
               label=f'{c} ({m.sum()})')
for off in (-360, 0, 360):
    ax.plot([0, 360], [off, 360 + off], 'k-', alpha=0.5, lw=1, zorder=0)
for off in (-180, 180):
    ax.plot([0, 360], [off, 360 + off], 'k--', alpha=0.5, lw=0.8, zorder=0)
ax.set_xlim(0, 360); ax.set_ylim(0, 360)
ax.set_xticks([0, 180, 360]); ax.set_yticks([0, 180, 360])
ax.set_xlabel('Pref. direction, saccade (deg)', color=SAC_COL)
ax.set_ylabel('Pref. direction, pursuit (deg)', color=PUR_COL)
ax.legend(frameon=False, fontsize=5, loc='upper left', handletextpad=0.1)
plt.savefig(os.path.join(fig_dir, 'pd_scatter.svg'), bbox_inches='tight')
plt.show()""")

md("""## 3 — Direction Preference Index

The scatter as one number per neuron: **DPI = cos(PD_sac − PD_pur)** — +1 same
preference, 0 orthogonal, −1 opposite. The distribution is U-shaped: most FEF
neurons either keep their preference across tasks (45% > +0.7) or reverse it
(19% < −0.7); few are merely unrelated.""")

code("""dshift = np.abs((pd_s - pd_p + 180) % 360 - 180)
dpi_idx = np.cos(np.deg2rad(dshift))

fig, axes = plt.subplots(1, 2, figsize=(4.6, 1.6), gridspec_kw={'wspace': 0.45})
axes[0].hist(dshift, bins=np.arange(0, 195, 15), color='#555')
axes[0].set_xlabel('|PD shift| (deg)'); axes[0].set_ylabel('Neurons')
axes[0].set_xticks([0, 90, 180])
axes[1].hist(dpi_idx, bins=np.linspace(-1, 1, 33), color='#555')
axes[1].axvline(0, color='k', lw=0.6)
axes[1].set_xlabel(r'DPI = cos(PD$_{sac}$ − PD$_{pur}$)')
axes[1].set_ylabel('Neurons')
fr_s, fr_o = (dpi_idx > 0.7).mean(), (dpi_idx < -0.7).mean()
axes[1].text(0.03, 0.92, f'{100*fr_o:.0f}% < −0.7', transform=axes[1].transAxes,
             fontsize=6, color=CD_COL)
axes[1].text(0.03, 0.78, f'{100*fr_s:.0f}% > +0.7', transform=axes[1].transAxes,
             fontsize=6, color=CI_COL)
plt.savefig(os.path.join(fig_dir, 'dpi_distribution.svg'), bbox_inches='tight')
plt.show()""")

md("""## 4 — Cross-task population decoding: confusion matrices

Linear SVM per probe: rows = true movement direction, columns = decoded.
Left: train and test within the saccade task (near-perfect diagonal). Middle:
**train on saccade, test on pursuit** for the same example probe. Right: the
cross-task matrix averaged over all 32 Monkey S probes — the diagonal survives
but blurs into neighbors: **the direction code transfers partially**.""")

code("""from sklearn.model_selection import StratifiedKFold
from sklearn.svm import LinearSVC
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
from wp3_decode import balanced_idx, zscore, SEED

EX_S, EX_P = 'kendra_scrappy_0136a', 'rFEF'
d = np.load(os.path.join(C.RESULTS_DIR, 'epochs', f'{EX_S}_{EX_P}.npz'),
            allow_pickle=True)
rel = pd.read_csv(os.path.join(C.RESULTS_DIR, 'WP1', 'task_relevance.csv'))
qc_ok = rel[(rel.session == EX_S) & (rel.probe == EX_P) & rel.pass_qc].unit.values
rng = np.random.default_rng(SEED)
ctx = d['trial_context']; kept = ~d['trial_truncated'].astype(bool)
ang = d['trial_movement_direction']; ok = kept & np.isfinite(ang)
with np.errstate(invalid='ignore'):
    dirs = np.where(np.isfinite(ang), np.round(ang / 45.0) % 8, -1).astype(int)
sac = ok & (ctx == C.CTX_SACCADE)
idx_s = balanced_idx(dirs, sac, rng)
Xs, _, _ = zscore(d['counts_saccade'][idx_s][:, qc_ok].astype(float))
ys = dirs[idx_s]
cm_w = np.zeros((8, 8))
for tr, te in StratifiedKFold(5, shuffle=True, random_state=SEED).split(Xs, ys):
    svc = LinearSVC(dual='auto', max_iter=10000, C=1e-3).fit(Xs[tr], ys[tr])
    for t, p in zip(ys[te], svc.predict(Xs[te])):
        cm_w[t, p] += 1
cm_w /= cm_w.sum(1, keepdims=True)

cm_x = CONF[f'{EX_S}|{EX_P}'].astype(float)
cm_x /= cm_x.sum(1, keepdims=True)
S_keys = [k for k in CONF.files if 'kendra' in k]
cm_avg = np.mean([CONF[k] / CONF[k].sum(1, keepdims=True) for k in S_keys], axis=0)

fig, axes = plt.subplots(1, 3, figsize=(6.4, 1.9), gridspec_kw={'wspace': 0.5})
for ax, m, title in ((axes[0], cm_w, 'Within saccade'),
                     (axes[1], cm_x, 'Train sac → test pursuit'),
                     (axes[2], cm_avg, 'Train sac → test pursuit\\n(all 32 S probes)')):
    im = ax.imshow(m, vmin=0, vmax=0.75, cmap='viridis')
    ax.set_xticks([0, 4]); ax.set_xticklabels(['0', '180'], fontsize=6)
    ax.set_yticks([0, 4]); ax.set_yticklabels(['0', '180'], fontsize=6)
    ax.set_title(title, fontsize=6)
    ax.set_xlabel('Decoded dir. (deg)', fontsize=6)
axes[0].set_ylabel('True dir. (deg)', fontsize=6)
cb = fig.colorbar(im, ax=axes, shrink=0.85)
cb.set_label('P(decoded | true)', fontsize=6); cb.ax.tick_params(labelsize=5)
plt.savefig(os.path.join(fig_dir, 'decoding_confusions.svg'), bbox_inches='tight')
plt.show()""")

md("""## 5 — Every probe: within-task vs across-task accuracy

One dot per probe. The red dotted line is chance (1/8); the black diagonal is
a fully shared code. Monkey S sits between the two — partial generalization
(23/32 probes beat their permutation null in both transfer directions).
Monkey Y hugs chance — no detectable transfer (0/16).""")

code("""w = 0.5 * (dec.within_sac + dec.within_pur)
x = 0.5 * (dec.cross_sp + dec.cross_ps)
fig, ax = plt.subplots(figsize=(2.2, 2.2))
for mk, col in (('S', S_COL), ('Y', Y_COL)):
    m = dec.monkey == mk
    ax.scatter(w[m], x[m], s=9, color=col, alpha=0.8, lw=0,
               label=f'Monkey {mk}')
ax.plot([0, 0.9], [0, 0.9], 'k-', alpha=0.5, lw=1)
ax.axhline(0.125, color='r', ls=':', lw=1)
ax.set_xlim(0, 0.9); ax.set_ylim(0, 0.9)
ax.set_xlabel('Within-task accuracy')
ax.set_ylabel('Across-task accuracy')
ax.legend(frameon=False, fontsize=6, loc='upper left')
plt.savefig(os.path.join(fig_dir, 'within_vs_cross.svg'), bbox_inches='tight')
plt.show()""")

md("""## 6 — The mouse comparison (binary contrast)

Left-vs-right hemifield decoding, chance 0.5 — the number the mouse paper
reports (PPC: 0.93 within / 0.73 across, black diamonds). Monkey S: 0.90 /
0.63 — the same partial-generalization signature.

*Caveat:* these bars come from the SVM pipeline; the mouse numbers come from
their coding-direction convention. The **method-matched** comparison is in
section 9, where the same diamonds sit next to our mouse-literal CD line.""")

code("""S_, Y_ = DSUM['S'], DSUM['Y']
fig, ax = plt.subplots(figsize=(2.2, 1.75))
xpos = np.arange(2)
ax.bar(xpos - 0.18, [S_['bin_within'][0], S_['bin_cross'][0]], 0.32,
       yerr=[S_['bin_within'][1], S_['bin_cross'][1]], color=S_COL,
       capsize=2, label='Monkey S', error_kw=dict(lw=0.8))
ax.bar(xpos + 0.18, [Y_['bin_within'][0], Y_['bin_cross'][0]], 0.32,
       yerr=[Y_['bin_within'][1], Y_['bin_cross'][1]], color=Y_COL,
       capsize=2, label='Monkey Y', error_kw=dict(lw=0.8))
ax.scatter([-0.28, 0.72], [0.93, 0.73], marker='D', s=18, color='k', zorder=5,
           label='Mouse PPC')
ax.axhline(0.5, color='r', ls=':', lw=1)
ax.set_xticks(xpos); ax.set_xticklabels(['Within\\ntask', 'Across\\ntasks'])
ax.set_ylim(0.4, 1.02); ax.set_ylabel('L vs R accuracy')
ax.legend(frameon=False, fontsize=5, loc='upper right')
plt.savefig(os.path.join(fig_dir, 'binary_vs_mouse.svg'), bbox_inches='tight')
plt.show()""")

md("""## 7 — Is the CI/CD partition functional?

Left: probes richer in invariant neurons transfer better (Spearman ρ = 0.41,
p = 0.019; mouse: r = 0.69). Right — the decisive test: decode from **only**
the invariant units vs **only** the remapped units of the same probe,
unit-count matched. CI transfers (0.20); **CD lands below chance (0.08)** —
remapped units actively mislead a saccade-trained decoder, exactly what 180°
remapping predicts. 13/13 probes, Wilcoxon p = 2.4e-4.""")

code("""fig, axes = plt.subplots(1, 2, figsize=(4.8, 1.9), gridspec_kw={'wspace': 0.5})
sub = dec[(dec.monkey == 'S') & dec.ci_frac_secondary.notna()]
cr = 0.5 * (sub.cross_sp + sub.cross_ps)
axes[0].scatter(sub.ci_frac_secondary, cr, s=9, color=S_COL, alpha=0.8, lw=0)
b = np.polyfit(sub.ci_frac_secondary, cr, 1)
xs = np.linspace(sub.ci_frac_secondary.min(), sub.ci_frac_secondary.max(), 10)
axes[0].plot(xs, np.polyval(b, xs), '--', color=S_COL, lw=1)
axes[0].axhline(0.125, color='r', ls=':', lw=1)
axes[0].set_xlabel('Probe CI fraction')
axes[0].set_ylabel('Across-task accuracy')
rho, p = stats.spearmanr(sub.ci_frac_secondary, cr)
axes[0].set_title(f'ρ = {rho:.2f}, p = {p:.3f}', fontsize=6)

sq = dec[dec.sub_ci_cross.notna()]
for _, r in sq.iterrows():
    axes[1].plot([0, 1], [r.sub_ci_cross, r.sub_cd_cross], '-', color='#999',
                 lw=0.6, zorder=1)
axes[1].scatter(np.zeros(len(sq)), sq.sub_ci_cross, s=12, color=CI_COL, zorder=2)
axes[1].scatter(np.ones(len(sq)), sq.sub_cd_cross, s=12, color=CD_COL, zorder=2)
axes[1].axhline(0.125, color='r', ls=':', lw=1)
axes[1].set_xticks([0, 1]); axes[1].set_xticklabels(['CI only', 'CD only'])
axes[1].set_xlim(-0.4, 1.4)
axes[1].set_ylabel('Across-task accuracy')
wt = stats.wilcoxon(sq.sub_ci_cross, sq.sub_cd_cross)
axes[1].set_title(f'matched n, {len(sq)} probes; p = {wt.pvalue:.1e}', fontsize=6)
plt.savefig(os.path.join(fig_dir, 'partition_tests.svg'), bbox_inches='tight')
plt.show()""")

md("""## 8 — Coding direction (CD): the mouse Figure-2 analysis on FEF

The mouse notebook's `CodingDirectionAnalyzer`, ported: a single population
axis **CD = mean(right trials) − mean(left trials)** (L1-normalized, per-task
z-scored activity in the ±50 ms movement window; right = {315°, 0°, 45°},
left = {135°, 180°, 225°}), then every single trial's activity projected onto
that axis **through time** (−400…+400 ms around movement onset, 25 ms bins).

Each panel below: the axis is computed in the *train* task, and the traces are
the mean ± SEM projection of *test*-task trials, separately for right (green)
and left (orange) trials — grand average over Monkey S probes. Diagonal
panels = within-task (the separation ceiling); off-diagonal = **the same axis
applied to the other task**. If the two tasks share a direction axis, the
green/orange separation survives in the off-diagonal panels.""")

code("""TC = np.load(os.path.join(ROOT, 'results', 'WP3b_cd_timecourses.npz'))
CDS = json.load(open(os.path.join(ROOT, 'results', 'WP3b_cd_summary.json')))
t = TC['bin_centers_ms']
R_COL, L_COL = '#2ECC71', '#E67E22'          # mouse choice colors

fig, axs = plt.subplots(2, 2, figsize=(2.9, 2), sharex=True)
panels = (('ss', 'Train sac, test sac'), ('sp', 'Train sac, test PUR'),
          ('ps', 'Train pur, test SAC'), ('pp', 'Train pur, test pur'))
for ax, (key, title) in zip(axs.ravel(), panels):
    for pole, col in (('R', R_COL), ('L', L_COL)):
        M = TC[f'{key}_{pole}']                    # (n_probes, n_bins)
        m, s = M.mean(0), M.std(0) / np.sqrt(M.shape[0])
        ax.plot(t, m, color=col, lw=1)
        ax.fill_between(t, m - s, m + s, color=col, alpha=0.3, lw=0)
    ax.axvline(0, color='gray', ls='--', lw=0.8, alpha=0.7)
    ax.set_title(title, fontsize=5)
    ax.tick_params(labelsize=4)
axs[1, 0].set_xlabel('Time from movement (ms)', fontsize=5)
axs[1, 1].set_xlabel('Time from movement (ms)', fontsize=5)
axs[0, 0].set_ylabel('CD$_{dir}$ projection\\n(a.u.)', fontsize=6)
axs[1, 0].set_ylabel('CD$_{dir}$ projection\\n(a.u.)', fontsize=6)
fig.subplots_adjust(hspace=0.5, wspace=0.35)
plt.savefig(os.path.join(fig_dir, 'cd_projection_grid.svg'), bbox_inches='tight')
plt.show()""")

md("""## 9 — CD decoding: corrected convention vs the literal mouse convention

Decoding from the CD projection (threshold halfway between the class means).
Two conventions, deliberately shown side by side:

* **Corrected (filled bars, headline):** axis, threshold *and sign* all fixed
  by the training task; within-task numbers are 5-fold cross-validated. An
  anti-aligned axis produces *below-chance* accuracy and stays visible.
* **Mouse-literal (open circles):** the Figure-2 notebook's exact convention —
  threshold on the *test* projections, best of both sign directions, no CV.
  It is mildly optimistic and, critically, **cannot report below-chance
  transfer** (sign flips are forgiven), so it is shown for comparability only.""")

code("""S_cd = CDS['S']
fig, ax = plt.subplots(figsize=(2.6, 1.75))
keys = ['acc_within_s', 'acc_within_p', 'acc_sp', 'acc_ps']
names = ['Within\\nsac', 'Within\\npur', 'Sac→pur', 'Pur→sac']
xpos = np.arange(4)
vals = [S_cd[k][0] for k in keys]
errs = [S_cd[k][1] for k in keys]
ax.bar(xpos, vals, 0.55, yerr=errs, color=S_COL, capsize=2,
       error_kw=dict(lw=0.8), label='corrected')
mvals = [S_cd[k + '_mouse'][0] for k in keys]
ax.scatter(xpos, mvals, s=14, facecolor='none', edgecolor='k', lw=0.8,
           zorder=5, label='mouse-literal convention')
ax.scatter([0.5, 2.5], [0.93, 0.73], marker='D', s=16, color='k', zorder=5,
           label='mouse PPC (0.93 / 0.73)')
ax.axhline(0.5, color='r', ls=':', lw=1)
ax.set_xticks(xpos); ax.set_xticklabels(names, fontsize=6)
ax.set_ylim(0.4, 1.03); ax.set_ylabel('L vs R accuracy')
ax.legend(frameon=False, fontsize=5, loc='lower left')
plt.savefig(os.path.join(fig_dir, 'cd_accuracy.svg'), bbox_inches='tight')
plt.show()
for k, n in zip(keys, names):
    print(f"{n.replace(chr(10), ' '):12s} corrected {S_cd[k][0]:.3f}  "
          f"mouse-literal {S_cd[k + '_mouse'][0]:.3f}")""")

md("""## 10 — Axis alignment: a population-level DGI

Is it the *same axis* in both tasks? **cos(CD_sac, CD_pur)** per probe,
noise-corrected exactly like DGI (divided by the split-half within-task axis
alignments). +1 = identical axis, 0 = orthogonal, −1 = opposite.

Right panel — the population version of the single-unit remapping result:
compute the alignment using **only the invariant (CI) units vs only the
remapped (CD) units** of the same probe, unit-count matched. Prediction from
the below-chance transfer in section 7: CD-only axes should be
**anti-aligned** (negative cosine).""")

code("""pr = pd.DataFrame(CDS['probes'])
prS = pr[(pr.monkey == 'S') & pr.align_usable]
fig, axes = plt.subplots(1, 2, figsize=(4.6, 1.9), gridspec_kw={'wspace': 0.5})
axes[0].scatter(np.random.default_rng(0).uniform(-0.08, 0.08, len(prS)),
                prS.align_corrected, s=9, color=S_COL, alpha=0.7, lw=0)
axes[0].errorbar([0.25], [prS.align_corrected.mean()],
                 yerr=[prS.align_corrected.sem()], fmt='o', ms=4, color='k',
                 capsize=3, lw=1)
axes[0].axhline(0, color='k', lw=0.6)
axes[0].set_xlim(-0.3, 0.5); axes[0].set_xticks([])
axes[0].set_ylabel('Axis alignment\\ncos(CD$_{sac}$, CD$_{pur}$), corrected')
axes[0].set_title(f'whole population, {len(prS)} S probes\\n'
                  f'mean {prS.align_corrected.mean():+.2f}', fontsize=6)

sq = pr[pr.sub_n > 0]
for _, r in sq.iterrows():
    axes[1].plot([0, 1], [r.align_ci, r.align_cd], '-', color='#999', lw=0.6,
                 zorder=1)
axes[1].scatter(np.zeros(len(sq)), sq.align_ci, s=12, color=CI_COL, zorder=2)
axes[1].scatter(np.ones(len(sq)), sq.align_cd, s=12, color=CD_COL, zorder=2)
axes[1].axhline(0, color='k', lw=0.6)
axes[1].set_xticks([0, 1]); axes[1].set_xticklabels(['CI only', 'CD only'])
axes[1].set_xlim(-0.4, 1.4)
axes[1].set_ylabel('Axis alignment (corrected)')
wt = stats.wilcoxon(sq.align_ci, sq.align_cd)
axes[1].set_title(f'matched n, {len(sq)} probes; p = {wt.pvalue:.1e}',
                  fontsize=6)
plt.savefig(os.path.join(fig_dir, 'cd_alignment.svg'), bbox_inches='tight')
plt.show()""")

md("""## Summary of the numbers

| quantity | Monkey S | Monkey Y | mouse PPC |
|---|---|---|---|
| 8-way within (sac / pur) | 0.66 / 0.43 | 0.32 / 0.17 | — |
| 8-way across (chance 0.125) | 0.17–0.22 | ≈ null | — |
| binary within / across | 0.90 / 0.63 | 0.72 / 0.51 | 0.93 / 0.73 |
| probes > null (both dirs) | 23/32 | 0/16 | — |
| CI-only vs CD-only across | 0.20 vs **0.08 (below chance)** | — | — |
| transfer × CI-fraction | ρ = 0.41, p = 0.019 | n.s. | r = 0.69 |
| CD-axis alignment (corrected) | see §10 | — | — |
| CD-axis alignment, CI-only vs CD-only | see §10 | — | — |

Provenance: `scripts/wp3_decode.py` + `scripts/wp3b_cd_analysis.py` (design
details in the docstrings), `results/WP3_decoding.md` (full writeup + caveats:
C-grid extension queued, window-sensitivity sweep owed, Monkey Y reported
separately throughout). CD conventions: corrected = train-side threshold,
fixed sign, CV; the mouse-literal line is comparability only.""")

nb = {'cells': cells,
      'metadata': {'kernelspec': {'display_name': 'Python 3',
                                  'language': 'python', 'name': 'python3'},
                   'language_info': {'name': 'python', 'version': '3.11'}},
      'nbformat': 4, 'nbformat_minor': 5}
os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, 'w') as fh:
    json.dump(nb, fh, indent=1)
print('wrote', OUT)
