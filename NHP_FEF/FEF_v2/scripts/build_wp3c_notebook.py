"""Generate notebooks/WP3c_time_resolved_generalization.ipynb — WHEN is the
direction code shared? Figure-2 house style (Arial 7pt, dpi 800, spines off)."""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, 'notebooks', 'WP3c_time_resolved_generalization.ipynb')

cells = []


def md(src):
    cells.append({'cell_type': 'markdown', 'metadata': {},
                  'source': src.splitlines(keepends=True)})


def code(src):
    cells.append({'cell_type': 'code', 'metadata': {}, 'execution_count': None,
                  'outputs': [], 'source': src.splitlines(keepends=True)})


md("""# WHEN is the FEF direction code shared across saccade and pursuit?

The single-window analyses (WP2/WP3/WP3b) all took one snapshot at movement
onset. This notebook asks the question they can't: is the shared direction
code a **transient** that exists only at movement initiation, or a **stable
axis** that persists through the pursuit ramp? And does the CI/CD split hold
across the whole trial?

It also settles an open robustness item: the pursuit direction *label* was
measured 100–400 ms after pursuit onset (the steady state, past the initial
catch-up saccade) while the spike window was ±50 ms at onset. Here the
steady-state window is analyzed directly.

All computation was done by `scripts/wp3c_timeresolved.py` (parallelized;
verified trial alignment; per-probe arrays in `results/WP3c_timeresolved.npz`).
This notebook loads and plots. Style: `Figure_2_analysis_plots.ipynb`
conventions. Figures save to `figures/paper_style/`.""")

code("""import os, sys, json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import rcParams
from scipy import stats

ROOT = os.path.abspath('..')
rcParams['font.family'] = 'Arial'; rcParams['font.size'] = 7
rcParams['axes.spines.right'] = False; rcParams['axes.spines.top'] = False
rcParams['axes.labelsize'] = 7
rcParams['xtick.labelsize'] = 7; rcParams['ytick.labelsize'] = 7
rcParams['figure.dpi'] = 150; rcParams['savefig.dpi'] = 800

SAC_COL, PUR_COL = '#EC008C', '#27AAE1'
CI_COL, CD_COL = '#2ECC71', '#E74C3C'
S_COL, Y_COL = '#2b6cb0', '#c05621'
fig_dir = os.path.join(ROOT, 'figures', 'paper_style')

D = np.load(os.path.join(ROOT, 'results', 'WP3c_timeresolved.npz'),
            allow_pickle=True)
J = json.load(open(os.path.join(ROOT, 'results', 'WP3c_summary.json')))
t = D['bin_centers_ms']
mk = D['meta_monkey']
S = mk == 'S'
print(f"✓ {S.sum()} Monkey S probes, {(~S).sum()} Y; "
      f"{J['n_analyzed']} analyzed, {J['n_skipped']} skipped")""")

md("""## 1 — Time-resolved decoding accuracy

Left-vs-right hemifield decoding at each 25 ms bin (train and test at the
same time point). Solid = within-task (trained and tested on disjoint halves
of the same task), dashed = **across tasks**. Gray band = permutation null.
Monkey S grand average ± SEM across probes.

**How to read it:** where the dashed curves rise above the null band, the two
tasks share a readable direction code *at that moment*. The within/across gap
is the unshared (task-specific) part.""")

code("""def diag_stack(key, sel):
    A = D[key][sel]
    return np.stack([np.diag(a) for a in A])

fig, ax = plt.subplots(figsize=(3.2, 2.2))
for key, col, ls, lab in (('hemi_ss', SAC_COL, '-', 'within saccade'),
                          ('hemi_pp', PUR_COL, '-', 'within pursuit'),
                          ('hemi_sp', SAC_COL, '--', 'train sac → test pur'),
                          ('hemi_ps', PUR_COL, '--', 'train pur → test sac')):
    M = diag_stack(key, S)
    m, s = np.nanmean(M, 0), stats.sem(M, 0, nan_policy='omit')
    ax.plot(t, m, ls, color=col, lw=1.2, label=lab)
    ax.fill_between(t, m - s, m + s, color=col, alpha=0.2, lw=0)
null = float(np.mean(D['meta_hemi_null95'][S]))
ax.axhspan(0.5 - (null - 0.5), null, color='gray', alpha=0.25, lw=0)
ax.axhline(0.5, color='k', lw=0.6)
ax.axvline(0, color='gray', ls='--', lw=0.8)
ax.set_xlabel('Time from movement onset (ms)')
ax.set_ylabel('L vs R accuracy')
ax.legend(frameon=False, fontsize=5, loc='upper left')
plt.savefig(os.path.join(fig_dir, 'timecourse_accuracy.svg'),
            bbox_inches='tight')
plt.show()""")

md("""## 2 — Cross-temporal generalization matrices

The full train-time × test-time picture (King & Dehaene style): a decoder
trained at time *t* (rows) tested at every time *t′* (columns). A **stable**
code generalizes off the diagonal (square blocks); a **transient,
onset-locked** code is a thin diagonal stripe.

Diagonal panels: within task. Off-diagonal panels: **across tasks** — the
matrix that answers whether the saccade onset code matches the pursuit steady
state (right of the vertical line in the test axis).""")

code("""fig, axes = plt.subplots(2, 2, figsize=(4.6, 4.2))
panels = (('hemi_ss', 'Train SAC → test SAC'), ('hemi_sp', 'Train SAC → test PUR'),
          ('hemi_ps', 'Train PUR → test SAC'), ('hemi_pp', 'Train PUR → test PUR'))
ext = [t[0], t[-1], t[-1], t[0]]
for ax, (key, title) in zip(axes.ravel(), panels):
    M = np.nanmean(D[key][S], 0)
    im = ax.imshow(M, vmin=0.5, vmax=1.0, cmap='magma', extent=ext,
                   aspect='auto')
    ax.invert_yaxis()
    ax.axvline(0, color='w', ls='--', lw=0.6, alpha=0.8)
    ax.axhline(0, color='w', ls='--', lw=0.6, alpha=0.8)
    if 'PUR' in title.split('test ')[1]:
        ax.axvline(100, color='cyan', ls=':', lw=0.8)
        ax.axvline(400 - 12.5, color='cyan', ls=':', lw=0.8)
    ax.set_title(title, fontsize=6)
    ax.tick_params(labelsize=5)
for ax in axes[1]:
    ax.set_xlabel('Test time (ms)', fontsize=6)
for ax in axes[:, 0]:
    ax.set_ylabel('Train time (ms)', fontsize=6)
cb = fig.colorbar(im, ax=axes, shrink=0.7)
cb.set_label('L vs R accuracy', fontsize=6); cb.ax.tick_params(labelsize=5)
plt.savefig(os.path.join(fig_dir, 'cross_temporal_matrices.svg'),
            bbox_inches='tight')
plt.show()
# cyan dotted lines mark the pursuit steady-state label window (100-400 ms)""")

md("""## 3 — The pursuit steady-state check (the owed robustness item)

The pursuit direction label comes from the eye's 100–400 ms steady-state ramp;
the original spike window was ±50 ms at onset. If the shared code were an
onset artifact, decoding a saccade-trained axis on **steady-state pursuit
activity** would fail. It does the opposite.""")

code("""acc = np.array([J['S']['steady_hemi_acc_mean']])
fig, ax = plt.subplots(figsize=(2.0, 1.8))
labels = ['sac ±50\\n→ pur ±50\\n(WP3 window)', 'sac ±50\\n→ pur 100–400\\n(steady state)']
onset = np.nanmean(diag_stack('hemi_sp', S)[:, 14:18].mean(1))
steady = J['S']['steady_hemi_acc_mean']
ax.bar([0, 1], [onset, steady], 0.55, color=[S_COL, '#1a936f'],
       yerr=[0, J['S']['steady_hemi_acc_sem']], capsize=2,
       error_kw=dict(lw=0.8))
ax.axhline(0.5, color='r', ls=':', lw=1)
ax.set_xticks([0, 1]); ax.set_xticklabels(labels, fontsize=5)
ax.set_ylim(0.45, 1.0); ax.set_ylabel('L vs R accuracy')
ax.set_title(f'steady-state transfer {steady:.2f}\\n> onset transfer {onset:.2f}',
             fontsize=6)
plt.savefig(os.path.join(fig_dir, 'steady_state_check.svg'),
            bbox_inches='tight')
plt.show()
print(f"steady-state-window DGI, median of probe medians: "
      f"{J['S']['steady_dgi_median_of_medians']:+.3f}")""")

md("""## 4 — Axis alignment through time

cos(CD axis in saccade at *t*, CD axis in pursuit at *t*), noise-corrected per
bin (DGI construction). The moments when the two tasks' population axes point
the same way.""")

code("""fig, axes = plt.subplots(1, 2, figsize=(4.8, 2.0), gridspec_kw={'wspace': 0.45})
A = D['align_corrected_diag'][S]
m, s = np.nanmean(A, 0), stats.sem(A, 0, nan_policy='omit')
axes[0].plot(t, m, color=S_COL, lw=1.2)
axes[0].fill_between(t, m - s, m + s, color=S_COL, alpha=0.25, lw=0)
axes[0].axhline(0, color='k', lw=0.6)
axes[0].axvline(0, color='gray', ls='--', lw=0.8)
axes[0].set_xlabel('Time from movement onset (ms)')
axes[0].set_ylabel('Axis alignment\\n(corrected)')
axes[0].set_title('same-time alignment, S grand avg', fontsize=6)

M = np.nanmean(D['align_cross_mat'][S], 0)
im = axes[1].imshow(M, vmin=-0.3, vmax=0.3, cmap='RdBu_r',
                    extent=[t[0], t[-1], t[-1], t[0]], aspect='auto')
axes[1].invert_yaxis()
axes[1].axvline(0, color='k', ls='--', lw=0.6)
axes[1].axhline(0, color='k', ls='--', lw=0.6)
axes[1].set_xlabel('Pursuit axis time (ms)')
axes[1].set_ylabel('Saccade axis time (ms)')
axes[1].set_title('raw cross-task cosine, all time pairs', fontsize=6)
cb = fig.colorbar(im, ax=axes[1], shrink=0.85)
cb.ax.tick_params(labelsize=5)
plt.savefig(os.path.join(fig_dir, 'alignment_through_time.svg'),
            bbox_inches='tight')
plt.show()""")

md("""## 5 — CI vs CD subpopulations through time

The corrected same-time alignment computed from **only the invariant** vs
**only the remapped** units of each qualifying probe (unit-count matched).
Does the anti-alignment of the remapped subpopulation hold across the trial,
or only at movement onset?""")

code("""sub = np.array(D['meta_sub_n']) > 0
fig, ax = plt.subplots(figsize=(3.2, 2.0))
for key, col, lab in (('sub_align_ci', CI_COL, 'CI units only'),
                      ('sub_align_cd', CD_COL, 'CD units only')):
    A = D[key][sub]
    m, s = np.nanmean(A, 0), stats.sem(A, 0, nan_policy='omit')
    ax.plot(t, m, color=col, lw=1.2, label=lab)
    ax.fill_between(t, m - s, m + s, color=col, alpha=0.25, lw=0)
ax.axhline(0, color='k', lw=0.6)
ax.axvline(0, color='gray', ls='--', lw=0.8)
ax.set_xlabel('Time from movement onset (ms)')
ax.set_ylabel('Axis alignment (corrected)')
ax.legend(frameon=False, fontsize=6)
ax.set_title(f'{sub.sum()} probes with ≥6 CI and ≥6 CD units', fontsize=6)
plt.savefig(os.path.join(fig_dir, 'subpop_alignment_time.svg'),
            bbox_inches='tight')
plt.show()""")

md("""## Summary

Filled in by the run — see `results/WP3c_summary.json` and
`results/WP3c_findings.md` for the written interpretation, acceptance notes
and caveats (within-task = held-out half; 8-way requires ≥10 trials per
direction per task; skipped probes are listed with reasons in the JSON).""")

nb = {'cells': cells,
      'metadata': {'kernelspec': {'display_name': 'Python 3',
                                  'language': 'python', 'name': 'python3'},
                   'language_info': {'name': 'python', 'version': '3.11'}},
      'nbformat': 4, 'nbformat_minor': 5}
os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, 'w') as fh:
    json.dump(nb, fh, indent=1)
print('wrote', OUT)
