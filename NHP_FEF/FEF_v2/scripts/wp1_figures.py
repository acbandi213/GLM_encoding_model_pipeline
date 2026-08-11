"""WP1 figures. Reads the task-relevance table; writes SVG+PNG to figures/WP1/."""
from __future__ import annotations
import csv, os, sys
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt      # noqa: E402
import numpy as np                   # noqa: E402
from scipy.stats import spearmanr    # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from fef import config as C          # noqa: E402
FIGDIR = os.path.join(ROOT, 'figures', 'WP1')
S_COL, Y_COL = '#2b6cb0', '#c05621'


def _save(fig, name):
    os.makedirs(FIGDIR, exist_ok=True)
    for e in ('svg', 'png'):
        fig.savefig(os.path.join(FIGDIR, f'{name}.{e}'), bbox_inches='tight', dpi=150)
    plt.close(fig); print(f'  wrote figures/WP1/{name}.svg (+ .png)')


rows = list(csv.DictReader(open(os.path.join(C.RESULTS_DIR, 'WP1', 'task_relevance.csv'))))
summ = list(csv.DictReader(open(os.path.join(ROOT, 'results', 'WP1_task_relevance_summary.csv'))))
b = lambda k: np.array([r[k] == 'True' for r in rows])          # noqa: E731
qc, sp, pp = b('pass_qc'), b('sac_pass'), b('pur_pass')
st = b('sac_tuned')
probe = np.array([f"{r['session']}|{r['probe']}" for r in rows])
mk = np.array([r['monkey'] for r in rows])

# ---- 1. the three bins -------------------------------------------------------
both = (sp & pp & qc).sum(); so = (sp & ~pp & qc).sum(); po = (~sp & pp & qc).sum()
rel = both + so + po
fig, ax = plt.subplots(1, 2, figsize=(10, 3.9), gridspec_kw={'width_ratios': [1, 1.5]})
ax[0].bar([0, 1, 2], [both, so, po], color=['#2f855a', '#c05621', '#805ad5'])
ax[0].set_xticks([0, 1, 2])
ax[0].set_xticklabels(['tuned in\nBOTH', 'saccade\nonly', 'pursuit\nonly'], fontsize=9)
for i, v in enumerate([both, so, po]):
    ax[0].text(i, v + 30, f'{v}\n{100*v/rel:.0f}%', ha='center', fontsize=9)
ax[0].set_ylabel('units (post-QC)')
ax[0].set_ylim(0, max(both, so, po) * 1.25)
ax[0].set_title(f'{rel:,} task-relevant units', fontsize=10)

per_probe = []
for p in np.unique(probe):
    m = (probe == p) & qc
    if m.sum() < 10:
        continue
    r_ = (sp & pp)[m].sum() + (sp & ~pp)[m].sum() + (~sp & pp)[m].sum()
    if r_ < 5:
        continue
    per_probe.append((100 * (sp & pp)[m].sum() / r_, mk[m][0]))
frac = np.array([x[0] for x in per_probe]); mks = [x[1] for x in per_probe]
o = np.argsort(frac)
ax[1].bar(np.arange(len(frac)), frac[o],
          color=[S_COL if mks[i] == 'S' else Y_COL for i in o])
ax[1].axhline(100 * both / rel, ls='--', color='k', lw=1.2)
ax[1].text(0.5, 100 * both / rel + 2, f'pooled {100*both/rel:.0f}%', fontsize=8)
ax[1].set_xticks([]); ax[1].set_ylabel('% of relevant units\ntuned in BOTH tasks')
ax[1].set_xlabel(f'{len(frac)} probes, sorted')
ax[1].set_title('blue = Monkey S, orange = Monkey Y', fontsize=9)
fig.suptitle('EXCLUSIVITY DOMINATES: 73% of task-relevant units are tuned in ONE task only.\n'
             'DGI is defined only on the 27% tuned in both — restricting the dependence '
             'analysis to those\nwould discard three quarters of the population '
             '(THRESHOLDS.json -> two_kinds_of_dependence).', fontsize=9.5, y=1.13)
_save(fig, 'WP1_three_bins')

# ---- 2. the failed acceptance check, and why ---------------------------------
x, y, m2 = [], [], []
tun = {}
for p in np.unique(probe):
    m = (probe == p) & qc
    if m.sum() >= 10:
        tun[p] = 100 * st[m].mean()
for s in summ:
    k = f"{s['session']}|{s['probe']}"
    if k in tun:
        x.append(int(s['sac_trials']) / 8); y.append(tun[k]); m2.append(s['monkey'])
x, y = np.array(x), np.array(y)
r, pv = spearmanr(x, y)
fig, ax = plt.subplots(figsize=(7.2, 4.2))
for k, c, lab in (('S', S_COL, 'Monkey S'), ('Y', Y_COL, 'Monkey Y')):
    m = np.array([q == k for q in m2])
    ax.scatter(x[m], y[m], c=c, s=34, alpha=0.8, label=lab)
ax.axhline(50, ls='--', color='#c53030', lw=1.4)
ax.text(x.max(), 51.5, 'PLAN acceptance bar: >50%', ha='right', color='#c53030', fontsize=8.5)
ax.axhline(5, ls=':', color='0.45', lw=1.2)
ax.text(x.max(), 6.5, 'permutation chance = 5%', ha='right', color='0.45', fontsize=8.5)
ax.axhline(np.median(y), ls='-', color='k', lw=1)
ax.text(x.min(), np.median(y) + 1.5, f'median probe {np.median(y):.1f}%', fontsize=8.5)
ax.set_xlabel('correct saccade trials per direction')
ax.set_ylabel('% units direction-tuned\n(saccade epoch, post-QC)')
ax.legend(fontsize=8, loc='lower right')
ax.set_title(f'Acceptance FAILS on the median probe, but alignment is not the cause.\n'
             f'Tuning scales with trial count (Spearman r={r:.2f}, p={pv:.1g}) and sits '
             f'{np.median(y)/5:.0f}x above chance.\n'
             f'The <25 trials/direction probes are all Monkey Y and sit near chance.',
             fontsize=9.5)
_save(fig, 'WP1_acceptance_tuning')
print('done')
