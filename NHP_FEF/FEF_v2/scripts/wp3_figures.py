"""WP3 figures — intuitive first (standing rule): confusion matrices, then the
per-probe within-vs-cross scatter, then the binary contrast vs the mouse, then
the two functional-partition tests."""
from __future__ import annotations
import csv, json, os, sys
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt      # noqa: E402
import numpy as np                   # noqa: E402
from scipy import stats              # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from fef import config as C          # noqa: E402
from scripts.wp3_decode import (balanced_idx, zscore, fit_eval,   # noqa: E402
                                MIN_PER_DIR, SEED)

FIGDIR = os.path.join(ROOT, 'figures', 'WP3')
S_COL, Y_COL = '#2b6cb0', '#c05621'
CI_COL, CD_COL = '#2f855a', '#9b2c2c'
DIRS = [str(d) for d in range(0, 360, 45)]


def _save(fig, name):
    os.makedirs(FIGDIR, exist_ok=True)
    for e in ('svg', 'png'):
        fig.savefig(os.path.join(FIGDIR, f'{name}.{e}'), bbox_inches='tight', dpi=150)
    plt.close(fig); print(f'  wrote figures/WP3/{name}.svg (+ .png)')


rows = list(csv.DictReader(open(os.path.join(C.RESULTS_DIR, 'WP3', 'decoding.csv'))))
J = json.load(open(os.path.join(ROOT, 'results', 'WP3_decoding_summary.json')))
CONF = np.load(os.path.join(ROOT, 'results', 'WP3_confusions.npz'))
fv = lambda r, k: float(r[k]) if r[k] != '' else np.nan   # noqa: E731

# ---- Fig 1: confusion matrices --------------------------------------------
# example probe within-task confusion recomputed here (cheap); cross from file
EX_SESS, EX_PROBE = 'kendra_scrappy_0136a', 'rFEF'
d = np.load(os.path.join(C.RESULTS_DIR, 'epochs', f'{EX_SESS}_{EX_PROBE}.npz'),
            allow_pickle=True)
rel = {}
for r in csv.DictReader(open(os.path.join(C.RESULTS_DIR, 'WP1', 'task_relevance.csv'))):
    rel[(r['session'], r['probe'], int(r['unit']))] = r['pass_qc'] == 'True'
rng = np.random.default_rng(SEED)
ctx = d['trial_context']; kept = ~d['trial_truncated'].astype(bool)
ang = d['trial_movement_direction']; ok = kept & np.isfinite(ang)
with np.errstate(invalid='ignore'):
    dirs = np.where(np.isfinite(ang), np.round(ang / 45.0) % 8, -1).astype(int)
sac = ok & (ctx == C.CTX_SACCADE)
qc_idx = np.array([j for j in range(int(d['n_units']))
                   if rel.get((EX_SESS, EX_PROBE, j), False)])
idx_s = balanced_idx(dirs, sac, rng)
Xs, _, _ = zscore(d['counts_saccade'][idx_s][:, qc_idx].astype(float))
ys = dirs[idx_s]
from sklearn.model_selection import StratifiedKFold      # noqa: E402
from sklearn.svm import LinearSVC                        # noqa: E402
cm_within = np.zeros((8, 8))
for tr, te in StratifiedKFold(5, shuffle=True, random_state=SEED).split(Xs, ys):
    svc = LinearSVC(dual='auto', max_iter=5000, C=1.0).fit(Xs[tr], ys[tr])
    for t, p in zip(ys[te], svc.predict(Xs[te])):
        cm_within[t, p] += 1

cm_cross_ex = CONF[f'{EX_SESS}|{EX_PROBE}'].astype(float)
S_keys = [k for k in CONF.files if 'kendra' in k]
cm_cross_avg = np.zeros((8, 8))
for k in S_keys:
    m = CONF[k].astype(float)
    cm_cross_avg += m / m.sum(1, keepdims=True)
cm_cross_avg /= len(S_keys)

fig, axes = plt.subplots(1, 3, figsize=(14, 4.4))
mats = [(cm_within / cm_within.sum(1, keepdims=True),
         f'{EX_SESS[-5:]} {EX_PROBE}: WITHIN saccade\n(train saccade, test held-out saccade)'),
        (cm_cross_ex / cm_cross_ex.sum(1, keepdims=True),
         f'{EX_SESS[-5:]} {EX_PROBE}: ACROSS tasks\n(train saccade, test PURSUIT)'),
        (cm_cross_avg,
         f'ACROSS tasks, averaged over all\n{len(S_keys)} Monkey S probes')]
for a, (m, title) in zip(axes, mats):
    im = a.imshow(m, vmin=0, vmax=0.75, cmap='viridis')
    a.set_xticks(range(8)); a.set_yticks(range(8))
    a.set_xticklabels(DIRS, fontsize=7); a.set_yticklabels(DIRS, fontsize=7)
    a.set_xlabel('decoded direction (deg)', fontsize=9)
    a.set_ylabel('true direction (deg)', fontsize=9)
    a.set_title(title, fontsize=9)
fig.colorbar(im, ax=axes, shrink=0.8, label='P(decoded | true)')
fig.suptitle(
    'CAN A DECODER TRAINED ON SACCADES READ PURSUIT? Each matrix: rows = the direction the eye actually\n'
    'moved, columns = the direction the population decoder reported; a perfect decoder is a bright diagonal.\n'
    'Left: within-task decoding is nearly diagonal (ceiling). Middle + right: train on saccade trials, test on pursuit —\n'
    'the diagonal SURVIVES but blurs into neighboring directions: the direction code transfers PARTIALLY.',
    fontsize=10, y=1.12)
_save(fig, 'WP3_confusions')

# ---- Fig 2: per-probe within vs cross scatter ------------------------------
w = np.array([0.5 * (fv(r, 'within_sac') + fv(r, 'within_pur')) for r in rows])
x = np.array([0.5 * (fv(r, 'cross_sp') + fv(r, 'cross_ps')) for r in rows])
null95 = np.array([max(fv(r, 'cross_sp_null95'), fv(r, 'cross_ps_null95'))
                   for r in rows])
mks = np.array([r['monkey'] for r in rows])
fig, ax = plt.subplots(figsize=(6.4, 5.6))
for mk, col in (('S', S_COL), ('Y', Y_COL)):
    m = mks == mk
    ax.scatter(w[m], x[m], s=30, color=col, alpha=0.75,
               label=f'Monkey {mk} ({m.sum()} probes)')
ax.plot([0, 1], [0, 1], 'k-', lw=1, alpha=0.6)
ax.axhline(0.125, color='r', ls=':', lw=1.2)
ax.text(0.72, 0.135, 'chance (1/8)', color='r', fontsize=8)
ax.text(0.62, 0.60, 'perfect transfer\n(cross = within)', fontsize=8, rotation=38)
ax.set_xlim(0, 0.9); ax.set_ylim(0, 0.9)
ax.set_xlabel('WITHIN-task accuracy (avg of sac and pur)', fontsize=10)
ax.set_ylabel('ACROSS-task accuracy (avg of both directions)', fontsize=10)
ax.legend(fontsize=9)
ax.set_title(
    'One dot per probe. Dots on the red line = no transfer at all; dots on the black\n'
    'diagonal = the code is identical across tasks. Monkey S sits BETWEEN the two —\n'
    'partial generalization (23/32 probes beat their permutation null in both directions).\n'
    'Monkey Y hugs the chance line: no detectable transfer (0/16 probes).',
    fontsize=9, loc='left')
_save(fig, 'WP3_within_vs_cross')

# ---- Fig 3: binary contrast vs mouse ---------------------------------------
fig, ax = plt.subplots(figsize=(6.2, 4.2))
labels = ['within task', 'across tasks']
S_ = J['S']; Y_ = J['Y']
xpos = np.arange(2)
ax.bar(xpos - 0.18, [S_['bin_within'][0], S_['bin_cross'][0]], 0.32,
       yerr=[S_['bin_within'][1], S_['bin_cross'][1]], color=S_COL,
       label='FEF Monkey S', capsize=4)
ax.bar(xpos + 0.18, [Y_['bin_within'][0], Y_['bin_cross'][0]], 0.32,
       yerr=[Y_['bin_within'][1], Y_['bin_cross'][1]], color=Y_COL,
       label='FEF Monkey Y', capsize=4)
ax.scatter([-0.18 - 0.06, 0.82 - 0.06], [0.93, 0.73], marker='D', s=70,
           color='k', zorder=5, label='mouse PPC (0.93 / 0.73)')
ax.axhline(0.5, color='r', ls=':', lw=1.2)
ax.text(1.28, 0.505, 'chance', color='r', fontsize=8)
ax.set_xticks(xpos); ax.set_xticklabels(labels, fontsize=10)
ax.set_ylim(0.4, 1.02); ax.set_ylabel('left-vs-right decoding accuracy', fontsize=10)
ax.legend(fontsize=8, loc='upper right')
ax.set_title(
    'The number directly comparable to the mouse: decode left vs right hemifield.\n'
    'Monkey S: 0.90 within, 0.63 across (mouse PPC: 0.93 / 0.73) — the same\n'
    'partial-generalization signature. Monkey Y: 0.72 within, 0.51 across (no transfer).',
    fontsize=9, loc='left')
_save(fig, 'WP3_binary_vs_mouse')

# ---- Fig 4: the functional-partition tests ---------------------------------
fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.6), gridspec_kw={'wspace': 0.3})
sub = [r for r in rows if r['monkey'] == 'S' and r['ci_frac_secondary'] != '']
ci_f = np.array([fv(r, 'ci_frac_secondary') for r in sub])
cr = np.array([0.5 * (fv(r, 'cross_sp') + fv(r, 'cross_ps')) for r in sub])
axes[0].scatter(ci_f, cr, s=30, color=S_COL, alpha=0.8)
b = np.polyfit(ci_f, cr, 1)
xs = np.linspace(ci_f.min(), ci_f.max(), 10)
axes[0].plot(xs, np.polyval(b, xs), color=S_COL, lw=1.5, ls='--')
axes[0].axhline(0.125, color='r', ls=':', lw=1.2)
c = J['S']['ci_frac_vs_cross']
axes[0].set_xlabel('probe CI fraction (share of both-tuned units\nclassified invariant, secondary arm)', fontsize=9)
axes[0].set_ylabel('across-task accuracy', fontsize=9)
axes[0].set_title(
    f"Do probes with more INVARIANT neurons transfer better?\n"
    f"Yes, modestly: Spearman ρ = {c['spearman_rho']:.2f} (p = {c['p_rho']:.3f}), "
    f"Pearson r = {c['pearson_r']:.2f} (p = {c['p']:.3f})\n"
    f"(mouse PPC: r = 0.69). Monkey S, {c['n']} probes.", fontsize=9)

subq = [r for r in rows if r['sub_ci_cross'] != '']
a_ci = np.array([fv(r, 'sub_ci_cross') for r in subq])
a_cd = np.array([fv(r, 'sub_cd_cross') for r in subq])
for i in range(len(subq)):
    axes[1].plot([0, 1], [a_ci[i], a_cd[i]], '-', color='#999', lw=0.8, zorder=1)
axes[1].scatter(np.zeros(len(a_ci)), a_ci, s=40, color=CI_COL, zorder=2,
                label='CI units only')
axes[1].scatter(np.ones(len(a_cd)), a_cd, s=40, color=CD_COL, zorder=2,
                label='CD units only')
axes[1].axhline(0.125, color='r', ls=':', lw=1.2)
axes[1].text(1.12, 0.128, 'chance', color='r', fontsize=8)
wt = stats.wilcoxon(a_ci, a_cd)
axes[1].set_xticks([0, 1])
axes[1].set_xticklabels(['CI subpopulation', 'CD subpopulation'], fontsize=10)
axes[1].set_xlim(-0.4, 1.6)
axes[1].set_ylabel('across-task accuracy (train sac, test pur)', fontsize=9)
axes[1].set_title(
    f'Same probe, same number of units, only the CLASS differs\n'
    f'(unit-count matched; {len(subq)} probes with ≥6 of each). CI transfers\n'
    f'(mean {a_ci.mean():.2f}); CD lands BELOW chance (mean {a_cd.mean():.2f}) —\n'
    f'remapped units actively mislead the decoder. Wilcoxon p = {wt.pvalue:.1e}.',
    fontsize=9)
fig.suptitle(
    'IS THE CI/CD PARTITION FUNCTIONAL? Two tests: (left) probes richer in invariant neurons transfer better;\n'
    '(right) the decisive one — decoding from ONLY the invariant vs ONLY the remapped units of the same probe.',
    fontsize=10, y=1.10)
_save(fig, 'WP3_partition_tests')
print('done')
