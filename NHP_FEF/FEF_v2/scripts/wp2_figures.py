"""WP2 figures. Reads dgi_units/dgi_classes/vsp_units + summary JSONs;
writes SVG+PNG to figures/WP2/."""
from __future__ import annotations
import csv, json, os, sys
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt      # noqa: E402
import numpy as np                   # noqa: E402
from scipy import stats              # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from fef import config as C          # noqa: E402
FIGDIR = os.path.join(ROOT, 'figures', 'WP2')
S_COL, Y_COL = '#2b6cb0', '#c05621'
CI_COL, INT_COL, CD_COL = '#2f855a', '#a0aec0', '#9b2c2c'


def _save(fig, name):
    os.makedirs(FIGDIR, exist_ok=True)
    for e in ('svg', 'png'):
        fig.savefig(os.path.join(FIGDIR, f'{name}.{e}'), bbox_inches='tight', dpi=150)
    plt.close(fig); print(f'  wrote figures/WP2/{name}.svg (+ .png)')


def fnum(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        return np.nan


rows = list(csv.DictReader(open(os.path.join(C.RESULTS_DIR, 'WP2', 'dgi_units.csv'))))
for r in rows:
    for k in ('dgi_raw', 'dgi_corrected', 'reliability_sac', 'reliability_pur',
              'rate_sac_hz', 'rate_pur_hz', 'tuning_depth_ratio', 'pd_shift'):
        r[k] = fnum(r[k])
    r['_u'] = r['usable'] == 'True'; r['_q'] = r['pass_qc'] == 'True'
J = json.load(open(os.path.join(ROOT, 'results', 'WP2_analysis_summary.json')))
DIAG = json.load(open(os.path.join(ROOT, 'results', 'WP2_acceptance_diagnosis.json')))
VSP = json.load(open(os.path.join(ROOT, 'results', 'WP2_vsp_summary.json')))
CUTS = J['cuts']

sample = [r for r in rows if r['_q'] and r['_u'] and r['bin'] == 'both']
dS = np.array([r['dgi_corrected'] for r in sample if r['monkey'] == 'S'])
dY = np.array([r['dgi_corrected'] for r in sample if r['monkey'] == 'Y'])

# ---- 1. THE distribution: is there a mixture? --------------------------------
fig, ax = plt.subplots(1, 2, figsize=(11, 4), gridspec_kw={'width_ratios': [1.5, 1]})
bins = np.linspace(-1.5, 1.6, 49)
ax[0].hist(dS, bins=bins, color=S_COL, alpha=0.75, label=f'Monkey S (n={len(dS)})')
ax[0].hist(dY, bins=bins, color=Y_COL, alpha=0.75, label=f'Monkey Y (n={len(dY)})')
for arm, ls in (('primary', '-'), ('secondary', '--')):
    ax[0].axvline(CUTS[arm]['ci_thresh'], color=CI_COL, ls=ls, lw=1.4)
    ax[0].axvline(CUTS[arm]['cd_thresh'], color=CD_COL, ls=ls, lw=1.4)
ax[0].axvline(0.7, color='k', ls=':', lw=1.2)
ax[0].text(0.71, ax[0].get_ylim()[1] * 0.93, 'GATE B\n0.7', fontsize=8)
ax[0].set_xlabel('DGI_corrected (noise-ceiling-corrected)')
ax[0].set_ylabel('both-tuned usable units')
ax[0].legend(fontsize=9, loc='upper left')
ax[0].set_title('solid = primary cuts (manuscript-matched), dashed = secondary (v1-matched)\n'
                'green = CI threshold, red = CD threshold', fontsize=9)

x = np.sort(dS); ax[1].plot(x, np.linspace(0, 1, x.size), color=S_COL, lw=2)
x = np.sort(dY); ax[1].plot(x, np.linspace(0, 1, x.size), color=Y_COL, lw=2)
ax[1].axvline(0.7, color='k', ls=':', lw=1.2)
ax[1].axhline(1 - 0.85, color='k', ls='-', lw=0.8, alpha=0.5)
ax[1].set_xlabel('DGI_corrected'); ax[1].set_ylabel('cumulative fraction')
frac = 100 * float((dS > 0.7).mean())
ax[1].set_title(f'GATE B needs >85% above 0.7;\nobserved {frac:.0f}% (S) '
                f'-> no firing', fontsize=9)
fig.suptitle('A REAL MIXTURE: FEF direction tuning only partially generalizes across '
             'saccade vs pursuit.\nMedian corrected DGI 0.44 (S) — far from the '
             'all-invariant pole; GATE B (no-mixture) does NOT fire.',
             fontsize=10, y=1.08)
_save(fig, 'WP2_dgi_distribution')

# ---- 2. reliability per task -------------------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
for a, mk, col in ((0, 'S', S_COL), (1, 'Y', Y_COL)):
    sub = [r for r in sample if r['monkey'] == mk]
    rs = np.array([r['reliability_sac'] for r in sub])
    rp = np.array([r['reliability_pur'] for r in sub])
    ax[a].scatter(rs, rp, s=6, alpha=0.4, color=col)
    ax[a].plot([0, 1], [0, 1], 'k--', lw=0.8)
    ax[a].axvline(0.2, color='r', ls=':', lw=1); ax[a].axhline(0.2, color='r', ls=':', lw=1)
    ax[a].set_xlabel('split-half reliability, saccade')
    ax[a].set_ylabel('split-half reliability, pursuit')
    ax[a].set_title(f'Monkey {mk}: median {np.median(rs):.2f} / {np.median(rp):.2f}',
                    fontsize=10)
    ax[a].set_xlim(0, 1.05); ax[a].set_ylim(0, 1.05)
fig.suptitle('Both-tuned units are measured RELIABLY in both tasks (floor 0.2, red).\n'
             'Pursuit reliability is only slightly below saccade — the noise ceiling '
             'correction has solid denominators.', fontsize=10, y=1.06)
_save(fig, 'WP2_reliability')

# ---- 3. the acceptance figure: DGI vs log rate -------------------------------
acc = [r for r in rows if r['_q'] and r['_u'] and np.isfinite(r['dgi_corrected'])]
lr = np.array([np.log10(0.5 * (r['rate_sac_hz'] + r['rate_pur_hz'])) for r in acc])
d = np.array([r['dgi_corrected'] for r in acc])
ok = np.isfinite(lr) & np.isfinite(d)
per_probe = list(csv.DictReader(open(os.path.join(ROOT, 'results',
                                                  'WP2_acceptance_rate_battery.csv'))))
rS = np.array([fnum(r['r_pearson']) for r in per_probe if r['monkey'] == 'S'])

fig, ax = plt.subplots(1, 3, figsize=(13.5, 4))
ax[0].scatter(lr[ok], d[ok], s=4, alpha=0.25, color='#444')
qs = np.quantile(lr[ok], np.linspace(0, 1, 11))
cent = 0.5 * (qs[1:] + qs[:-1])
ax[0].plot(cent, J['acceptance']['s4_battery']['decile_mean_dgi'], 'o-',
           color='#c53030', lw=2, ms=5)
ax[0].set_xlabel('log10 mean epoch rate (Hz)'); ax[0].set_ylabel('DGI_corrected')
r_p = J['acceptance']['s4_battery']['raw_pooled_r']
ax[0].set_title(f"pooled r = {r_p:+.3f}; partial | reliabilities = "
                f"{J['acceptance']['s4_battery']['partial_r_given_reliabilities']:+.3f} (n.s.)",
                fontsize=9)

ax[1].hist(rS, bins=np.arange(-0.45, 0.5, 0.05), color=S_COL, alpha=0.8)
ax[1].axvline(-0.1, color='r', ls='--'); ax[1].axvline(0.1, color='r', ls='--')
npass = int((np.abs(rS) < 0.1).sum())
ax[1].set_xlabel('within-probe r(DGI, log rate)'); ax[1].set_ylabel('Monkey S probes')
ax[1].set_title(f'{npass}/32 inside |r|<0.10 (registered bar: 28)', fontsize=9)

ne = DIAG['null_expectation']
ax[2].bar(['observed', 'expected if\ntrue r = 0'], [ne['observed_pass'],
          ne['expected_pass_of_32']], color=['#c53030', '#718096'])
ax[2].errorbar([1], [ne['expected_pass_of_32']],
               yerr=[[ne['expected_pass_of_32'] - ne['ci95'][0]],
                     [ne['ci95'][1] - ne['expected_pass_of_32']]],
               fmt='none', color='k', capsize=5)
ax[2].axhline(28, color='k', ls='--', lw=1.2)
ax[2].text(0.02, 28.4, 'registered bar (28)', fontsize=8)
ax[2].set_ylabel('probes passing |r| < 0.10')
ax[2].set_title(f"the bound needs n≈{ne['n_per_probe_needed_for_bound']}/probe;\n"
                f"max observed n = {ne['max_observed_n']}", fontsize=9)
fig.suptitle('ACCEPTANCE FAILS AS REGISTERED (15/32). Two causes: the bound is unattainable at these n\n'
             '(true-r=0 null expects 19.6/32, P(≥28)=0.0007; observed 15 sits at its 6th percentile), plus a small\n'
             'reliability-MEDIATED |r| inflation that vanishes under the reliability partial and at floor 0.5.',
             fontsize=9.5, y=1.11)
_save(fig, 'WP2_acceptance_rate')

# ---- 3b. the floor sweep -----------------------------------------------------
fig, ax = plt.subplots(figsize=(5.5, 3.8))
floors = sorted(DIAG['reliability_floor_sweep'])
rr = [DIAG['reliability_floor_sweep'][f]['r'] for f in floors]
nn = [DIAG['reliability_floor_sweep'][f]['n'] for f in floors]
ax.plot([float(f) for f in floors], rr, 'o-', color=S_COL, lw=2)
raw = DIAG['raw_vs_corrected']['r_raw']
ax.axhline(raw, color='#c53030', ls='--', lw=1.4)
ax.text(0.205, raw - 0.009, f'UNCORRECTED DGI: r = {raw:+.3f}', fontsize=8, color='#c53030')
ax.axhline(0, color='k', lw=0.8)
for f, r_, n_ in zip(floors, rr, nn):
    ax.annotate(f'n={n_}', (float(f), r_), textcoords='offset points',
                xytext=(0, -14), fontsize=7, ha='center')
ax.set_xlabel('reliability floor'); ax.set_ylabel('r(DGI_corrected, log rate), Monkey S')
ax.set_title('The correction works: the residual rate relation\n'
             'falls to zero as the reliability floor rises', fontsize=10)
_save(fig, 'WP2_floor_sweep')

# ---- 4. two kinds of dependence: DGI x depth ratio ---------------------------
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={'width_ratios': [1.3, 1]})
tdr = np.array([r['tuning_depth_ratio'] for r in sample])
dgi = np.array([r['dgi_corrected'] for r in sample])
okk = np.isfinite(tdr) & (tdr > 0)
ax[0].scatter(dgi[okk], np.log10(tdr[okk]), s=8, alpha=0.4, color='#444')
ax[0].axhline(0, color='k', lw=0.8)
ax[0].axvline(CUTS['primary']['ci_thresh'], color=CI_COL, lw=1.2)
ax[0].axvline(CUTS['primary']['cd_thresh'], color=CD_COL, lw=1.2)
rho, p = stats.spearmanr(dgi[okk], np.log10(tdr[okk]))
ax[0].set_xlabel('DGI_corrected (remapping axis)')
ax[0].set_ylabel('log10 depth(pursuit)/depth(saccade)\n(exclusivity axis)')
ax[0].set_title(f'both-tuned units: rho = {rho:+.2f} (p = {p:.2g}) — the axes are '
                f'near-orthogonal', fontsize=9)

ex = J['exclusivity_axis']
labels = ['saccade\nonly', 'both', 'pursuit\nonly']
meds = [ex['saccade_only']['median_finite_only'], ex['both']['median_finite_only'],
        ex['pursuit_only']['median_finite_only']]
meds_all = [ex['saccade_only']['median_depth_ratio'], ex['both']['median_depth_ratio'],
            ex['pursuit_only']['median_depth_ratio']]
iqrs = np.array([ex['saccade_only']['iqr_finite'], ex['both']['iqr_finite'],
                 ex['pursuit_only']['iqr_finite']])
ns = [ex['saccade_only']['n'], ex['both']['n'], ex['pursuit_only']['n']]
yv = np.log10(meds); ylo = yv - np.log10(iqrs[:, 0]); yhi = np.log10(iqrs[:, 1]) - yv
ax[1].errorbar([0, 1, 2], yv, yerr=[ylo, yhi], fmt='o', ms=8,
               color='#444', capsize=5, lw=1.5)
ax[1].axhline(0, color='k', lw=0.8)
ax[1].set_xticks([0, 1, 2]); ax[1].set_xticklabels(labels, fontsize=9)
for i, (m, ma, n_) in enumerate(zip(meds, meds_all, ns)):
    lbl = f'{m:.2f}\nn={n_}' if abs(ma - m) < 1e-9 else \
        f'{m:.2f} finite\n{ma:.2f} w/ inf\nn={n_}'
    ax[1].text(i + 0.1, np.log10(m), lbl, fontsize=7.5)
ax[1].set_ylabel('log10 depth ratio (median, IQR of finite values)')
ax[1].set_title('the exclusivity axis covers the 2,547 one-task-only units\n'
                'DGI cannot see; 86 pursuit-only have depth(sac)=0 (ratio\n'
                'diverges — maximal exclusivity, COUNTED in the w/-inf median)',
                fontsize=8)
fig.suptitle('TWO KINDS OF DEPENDENCE (THRESHOLDS -> two_kinds_of_dependence): remapping (DGI) '
             'and exclusivity (depth ratio)\nare separate axes; any "CD fraction" must name '
             'which it contains.', fontsize=10, y=1.08)
_save(fig, 'WP2_two_axes')

# ---- 5. PD shift -------------------------------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
cls = {}
for r in sample:
    dgi_v = r['dgi_corrected']
    c = ('CI' if dgi_v >= CUTS['primary']['ci_thresh'] else
         'CD' if dgi_v <= CUTS['primary']['cd_thresh'] else 'Int')
    cls.setdefault(c, []).append(r['pd_shift'])
bins = np.arange(0, 195, 15)
ax[0].hist([r['pd_shift'] for r in sample], bins=bins, color='#444', alpha=0.8)
ax[0].set_xlabel('|PD shift| saccade vs pursuit (deg)')
ax[0].set_ylabel('both-tuned usable units')
med = np.median([r['pd_shift'] for r in sample])
ax[0].set_title(f'all both-tuned: median {med:.0f} deg', fontsize=10)
for c, col in (('CI', CI_COL), ('Int', INT_COL), ('CD', CD_COL)):
    v = np.array(cls.get(c, []))
    ax[1].hist(v, bins=bins, histtype='step', lw=2, color=col, density=True,
               label=f'{c} (n={v.size}, med {np.median(v):.0f}°)')
ax[1].legend(fontsize=8)
ax[1].set_xlabel('|PD shift| (deg)'); ax[1].set_ylabel('density')
ax[1].set_title('by primary-arm class', fontsize=10)
fig.suptitle('LOW-DGI UNITS ARE ROTATED, NOT UNTUNED: CD units\' preferred direction '
             'shifts toward 90–180 deg\nwhile CI units stay aligned — the FEF analogue '
             'of mouse remapping (Fig 2d).', fontsize=10, y=1.09)
_save(fig, 'WP2_pd_shift')

# ---- 6. the 3x3 VSP matrix ---------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(9.5, 4))
for a, mk in ((0, 'S'), (1, 'Y')):
    s = VSP[mk]
    m = np.full((3, 3), np.nan)
    diag = s['diagonal_median_reliability']
    m[0, 0], m[1, 1], m[2, 2] = diag['V'], diag['S'], diag['P']
    mm = s['matrix_median_dgi_corr']
    m[0, 1] = m[1, 0] = mm['VS']; m[1, 2] = m[2, 1] = mm['SP']
    m[0, 2] = m[2, 0] = mm['VP']
    im = axes[a].imshow(m, vmin=0, vmax=1, cmap='viridis')
    for i in range(3):
        for j in range(3):
            axes[a].text(j, i, f'{m[i, j]:.2f}', ha='center', va='center',
                         color='w' if m[i, j] < 0.6 else 'k', fontsize=11)
    axes[a].set_xticks(range(3)); axes[a].set_yticks(range(3))
    axes[a].set_xticklabels(['visual', 'saccade', 'pursuit'])
    axes[a].set_yticklabels(['visual', 'saccade', 'pursuit'])
    n = s['n_usable_qc']
    axes[a].set_title(f"Monkey {mk} (n: VS {n['VS']}, SP {n['SP']}, VP {n['VP']})",
                      fontsize=9)
fig.colorbar(im, ax=axes, shrink=0.75, label='median DGI_corrected\n(diagonal: reliability)')
fig.suptitle('THE VSP MATRIX: partial generalization everywhere in S (0.30-0.37);\n'
             'Monkey Y matches on visual-saccade (0.37) but its cross-task terms collapse '
             '(0.07-0.09).', fontsize=10, y=1.04)
_save(fig, 'WP2_vsp_matrix')

# ---- 7. GATE A ---------------------------------------------------------------
v1 = list(csv.DictReader(open(os.path.join(os.path.dirname(C.RESULTS_DIR),
                                           'model_results',
                                           'all_sessions_cpi_units.csv'))))
v1_med = {}
for r in v1:
    if r['credible'] != 'True':
        continue
    k = (f"kendra_scrappy_{r['session']}", r['hemisphere'])
    v1_med.setdefault(k, []).append(fnum(r['abs_cpi']))
pm = {}
for r in sample:
    pm.setdefault((r['session'], r['probe']), []).append(r['dgi_corrected'])
shared = sorted(set(v1_med) & set(pm))
x = np.array([np.median(v1_med[k]) for k in shared])
y = np.array([np.median(pm[k]) for k in shared])
n_both = np.array([len(pm[k]) for k in shared])
fig, ax = plt.subplots(figsize=(5.5, 4.2))
sc = ax.scatter(x, y, s=8 + 3 * n_both, c=S_COL, alpha=0.7)
ga = J['gate_a']
ax.set_xlabel('v1 probe-median |CPI| (old export; high = task-DEPENDENT)')
ax.set_ylabel('probe-median DGI_corrected\n(high = task-INVARIANT)')
ax.set_title(f"GATE A (provisional): rho = {ga['spearman_dgi_vs_abscpi']:+.2f} "
             f"(p = {ga['p']:.2f}, {ga['n_shared_probes']} probes)\n"
             f"agreement bar |rho| >= 0.6 -> DISSOCIATE. Binding re-test at WP6.\n"
             f"marker size = n both-tuned units", fontsize=9)
_save(fig, 'WP2_gate_a')

print('done')
