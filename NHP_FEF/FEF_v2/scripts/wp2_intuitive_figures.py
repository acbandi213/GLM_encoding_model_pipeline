"""WP2 intuitive figures — the data seen directly, before any derived index.

Akhil's standing rule (2026-08-10): every analysis leads with (1) example-unit
tuning curves, (2) a raw preference scatter, (3) the simplest index derived
from that scatter — and every plot is explained in plain language. The
corrected DGI and the registered cuts come AFTER these, not instead of them.

Writes SVG+PNG to figures/WP2/:
  WP2_example_units   4 units with the SAME direction tuning in both tasks
                      + 4 units whose tuning FLIPS, raw rates, mean +/- SEM
  WP2_pd_scatter      preferred direction, saccade (x) vs pursuit (y),
                      one dot per both-tuned neuron
  WP2_dpi             the Direction Preference Index built from that scatter:
                      DPI = cos(PD_sac - PD_pur), +1 same / -1 opposite,
                      distribution across neurons + bridge to corrected DGI
"""
from __future__ import annotations
import csv, os, sys
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt      # noqa: E402
import numpy as np                   # noqa: E402
from scipy import stats              # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from fef import config as C          # noqa: E402

FIGDIR = os.path.join(ROOT, 'figures', 'WP2')
EPOCHDIR = os.path.join(C.RESULTS_DIR, 'epochs')
SAC_COL, PUR_COL = '#EC008C', '#27AAE1'          # Figure-4 notebook convention
CI_COL, INT_COL, CD_COL = '#2f855a', '#a0aec0', '#9b2c2c'
DIRS_DEG = np.arange(0, 360, 45)
WIN_S = 0.1                                       # both epochs are 100 ms

# hand-picked from the top of the quality-sorted candidate lists (high
# reliability in BOTH tasks, spread across sessions). Three rows, because
# "same tuning" splits into two visibly different phenomena (Akhil's catch,
# 2026-08-10 — the first version's row A mixed them and claimed "overlap"):
#   SUPERIMPOSE: same preference AND similar depth/rate (0.7<tdr<1.4,
#                rate ratio within 1.4x) -- RARE: 7 units pass this bar
#   GAIN:        same preference, depth differs >2.2x -- COMMON: 59 units
#   FLIP:        tuned in both, preference ~180 deg apart
SUPERIMPOSE_UNITS = [('kendra_scrappy_0136a', 'rFEF', 263),
                     ('kendra_scrappy_0137a', 'lFEF', 198),
                     ('kendra_scrappy_0159a', 'rFEF', 1079),
                     ('kendra_scrappy_0136a', 'rFEF', 4)]
GAIN_UNITS = [('kendra_scrappy_0158a', 'rFEF', 1405),
              ('kendra_scrappy_0136a', 'rFEF', 93),
              ('kendra_scrappy_0145a', 'rFEF', 201),
              ('kendra_scrappy_0137a', 'rFEF', 110)]
DIFF_UNITS = [('kendra_scrappy_0141a', 'lFEF', 707),
              ('kendra_scrappy_0144a', 'rFEF', 962),
              ('kendra_scrappy_0149a', 'lFEF', 452),
              ('kendra_scrappy_0159a', 'lFEF', 1135)]


def _save(fig, name):
    os.makedirs(FIGDIR, exist_ok=True)
    for e in ('svg', 'png'):
        fig.savefig(os.path.join(FIGDIR, f'{name}.{e}'), bbox_inches='tight', dpi=150)
    plt.close(fig); print(f'  wrote figures/WP2/{name}.svg (+ .png)')


def tuning_mean_sem(f, unit):
    """Per-direction mean +/- SEM firing rate (Hz) in the movement-locked
    epoch of each task, from the epoch npz."""
    d = np.load(f, allow_pickle=True)
    ctx = d['trial_context']
    kept = ~d['trial_truncated'].astype(bool)
    ang = d['trial_movement_direction']
    ok = kept & np.isfinite(ang)
    with np.errstate(invalid='ignore'):
        dirs = np.where(np.isfinite(ang), np.round(ang / 45.0) % 8, -1).astype(int)
    sac = ok & (ctx == C.CTX_SACCADE)
    pur = ok & (ctx == C.CTX_PURSUIT)
    out = {}
    for task, mask, counts in (('sac', sac, d['counts_saccade']),
                               ('pur', pur, d['counts_pursuit'])):
        m, s = np.zeros(8), np.zeros(8)
        for k in range(8):
            v = counts[mask & (dirs == k), unit] / WIN_S
            m[k] = v.mean()
            s[k] = v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0
        out[task] = (m, s)
    return out


def fmt_panel(ax, first_col):
    ax.set_xticks([0, 90, 180, 270])
    ax.set_xticklabels(['0', '90', '180', '270'], fontsize=8)
    ax.set_xlabel('movement direction (deg)', fontsize=8)
    if first_col:
        ax.set_ylabel('firing rate (Hz)', fontsize=9)
    ax.tick_params(labelsize=8)
    ax.set_ylim(bottom=0)


# ---------------------------------------------------------------------------
# load the per-unit table once (PDs, DGI, class cuts)
rows = list(csv.DictReader(open(os.path.join(C.RESULTS_DIR, 'WP2', 'dgi_units.csv'))))
f = lambda r, k: float(r[k]) if r[k] not in ('', 'nan') else np.nan   # noqa: E731
sample = [r for r in rows if r['pass_qc'] == 'True' and r['bin'] == 'both'
          and r['usable'] == 'True']
byid = {(r['session'], r['probe'], int(r['unit'])): r for r in rows}

import json                                                    # noqa: E402
CUTS = json.load(open(os.path.join(ROOT, 'results',
                                   'WP2_analysis_summary.json')))['cuts']['primary']

# ---- Figure 1: example units ----------------------------------------------
fig, axes = plt.subplots(3, 4, figsize=(14, 10.2))
ROWS = ((SUPERIMPOSE_UNITS, 'A — same preference, similar amplitude: the curves superimpose'),
        (GAIN_UNITS, 'B — same preference, DIFFERENT GAIN: peaks align, depth differs'),
        (DIFF_UNITS, 'C — preference FLIPS ~180° between tasks'))
for row_i, (units, label) in enumerate(ROWS):
    for col_i, (sess, probe, u) in enumerate(units):
        ax = axes[row_i, col_i]
        t = tuning_mean_sem(os.path.join(EPOCHDIR, f'{sess}_{probe}.npz'), u)
        for task, col, nm in (('sac', SAC_COL, 'saccade'), ('pur', PUR_COL, 'pursuit')):
            m, s = t[task]
            ax.plot(DIRS_DEG, m, 'o-', color=col, lw=2, ms=4, label=nm)
            ax.fill_between(DIRS_DEG, m - s, m + s, color=col, alpha=0.25, lw=0)
        r = byid[(sess, probe, u)]
        ax.set_title(f"{sess.replace('kendra_scrappy_', '')} {probe} unit {u}\n"
                     f"pref dir: sac {f(r,'pd_sac'):.0f}° / pur {f(r,'pd_pur'):.0f}°",
                     fontsize=8.5)
        fmt_panel(ax, col_i == 0)
        if row_i == 0 and col_i == 0:
            ax.legend(fontsize=8, loc='best')
    axes[row_i, 0].text(-0.32, 1.30, label, fontsize=11, fontweight='bold',
                        transform=axes[row_i, 0].transAxes)
fig.suptitle(
    'EXAMPLE FEF NEURONS. Each panel: one neuron\'s firing rate (mean ± SEM across trials) in the 100-ms\n'
    'window around movement onset, for the 8 movement directions — pink = saccade trials, blue = pursuit trials.\n'
    'Row A: same preferred direction AND similar modulation depth — the curves genuinely superimpose. This is\n'
    'RARE (7 units pass this bar). Row B: same preferred direction but the tuning is far shallower in one task\n'
    '(gain change; 59 units) — the COMMON form of "same tuning". Row C: strongly tuned in both tasks with\n'
    'preference flipped ~180° (113 units). Preference and gain are separate axes: DGI/DPI measure preference\n'
    'and deliberately ignore gain; the tuning-depth ratio (the exclusivity axis) measures the gain axis.',
    fontsize=9.5, y=1.10)
fig.subplots_adjust(hspace=0.66, wspace=0.28)
_save(fig, 'WP2_example_units')

# ---- Figure 2: PD scatter --------------------------------------------------
pd_s = np.array([f(r, 'pd_sac') for r in sample])
pd_p = np.array([f(r, 'pd_pur') for r in sample])
dgi = np.array([f(r, 'dgi_corrected') for r in sample])
cls = np.where(dgi >= CUTS['ci_thresh'], 'CI',
               np.where(dgi <= CUTS['cd_thresh'], 'CD', 'Int'))

fig, ax = plt.subplots(figsize=(6.8, 6.8))
for c, col, z in (('Int', INT_COL, 1), ('CI', CI_COL, 2), ('CD', CD_COL, 2)):
    m = cls == c
    ax.scatter(pd_s[m], pd_p[m], s=14, color=col, alpha=0.65, zorder=z,
               label=f'{c} (n={m.sum()})')
for off in (-360, 0, 360):
    ax.plot([0, 360], [off, 360 + off], color=CI_COL, lw=1.2, alpha=0.8,
            zorder=0)
for off in (-180, 180):
    ax.plot([0, 360], [off, 360 + off], color=CD_COL, lw=1.2, ls='--',
            alpha=0.8, zorder=0)
ax.text(190, 200, 'same preference', color=CI_COL, fontsize=9, rotation=45)
ax.text(30, 225, 'opposite\npreference', color=CD_COL, fontsize=9, rotation=45)
ax.set_xlim(0, 360); ax.set_ylim(0, 360)
ax.set_xticks([0, 90, 180, 270, 360]); ax.set_yticks([0, 90, 180, 270, 360])
ax.set_xlabel('preferred direction, SACCADE (deg)', fontsize=10)
ax.set_ylabel('preferred direction, PURSUIT (deg)', fontsize=10)
ax.legend(fontsize=9, loc='upper left', framealpha=0.9)
ax.set_title(
    'EVERY BOTH-TUNED NEURON (n=930): its preferred direction measured on saccade\n'
    'trials (x) vs on pursuit trials (y). A neuron with the same preference in both tasks\n'
    'falls on the green diagonal (note the axis wraps: (350°, 10°) is also "same").\n'
    'A neuron whose preference flips 180° falls on the dashed red lines. Dots cluster on\n'
    'BOTH loci — the population is a mixture, not one homogeneous class. Colors show the\n'
    'registered classification (green CI / gray intermediate / red CD) for reference.',
    fontsize=9, loc='left')
_save(fig, 'WP2_pd_scatter')

# ---- Figure 3: the Direction Preference Index ------------------------------
dshift = np.abs((pd_s - pd_p + 180) % 360 - 180)        # circular, 0..180 deg
dpi = np.cos(np.deg2rad(dshift))                        # +1 same, -1 opposite

fig, ax = plt.subplots(1, 3, figsize=(14, 4.1), gridspec_kw={'wspace': 0.32})
ax[0].hist(dshift, bins=np.arange(0, 195, 15), color='#555')
ax[0].set_xlabel('|PD difference| saccade vs pursuit (deg)', fontsize=9)
ax[0].set_ylabel('neurons', fontsize=9)
ax[0].set_title('Step 1 — the raw angle between the two\npreferred directions '
                '(0° = identical, 180° = opposite).\nBimodal: peaks near 0° AND near 180°.',
                fontsize=9)

ax[1].hist(dpi, bins=np.linspace(-1, 1, 33), color='#2b6cb0')
ax[1].axvline(0, color='k', lw=0.8)
fr_same = float((dpi > 0.7).mean()); fr_opp = float((dpi < -0.7).mean())
ax[1].text(0.04, 0.93, f'{100*fr_opp:.0f}% of neurons: DPI < −0.7 (opposite)',
           fontsize=9, color=CD_COL, transform=ax[1].transAxes)
ax[1].text(0.04, 0.84, f'{100*fr_same:.0f}% of neurons: DPI > +0.7 (same)',
           fontsize=9, color=CI_COL, transform=ax[1].transAxes)
ax[1].set_xlabel('Direction Preference Index  cos(PD_sac − PD_pur)', fontsize=9)
ax[1].set_ylabel('neurons', fontsize=9)
ax[1].set_title('Step 2 — the same thing as ONE number per neuron:\n'
                'DPI = cos(angle). +1 same preference, 0 orthogonal,\n'
                '−1 opposite. U-shaped: both poles are populated.', fontsize=9)

ax[2].scatter(dpi, dgi, s=8, alpha=0.35, color='#444')
rho, p = stats.spearmanr(dpi, dgi)
ax[2].axhline(0, color='k', lw=0.6); ax[2].axvline(0, color='k', lw=0.6)
ax[2].set_xlabel('DPI (this figure)', fontsize=9)
ax[2].set_ylabel('noise-corrected DGI (registered metric)', fontsize=9)
ax[2].set_title(f'Step 3 — sanity check: the simple index agrees with\n'
                f'the registered tuning-curve-correlation metric\n'
                f'(Spearman ρ = {rho:.2f}, n = 930).', fontsize=9)
fig.suptitle(
    'THE DIRECTION PREFERENCE INDEX, built directly from the scatter in the previous figure. '
    'Read left to right: angle between the two preferred directions → one intuitive number per neuron → '
    'agreement with the registered DGI.', fontsize=10, y=1.09)
_save(fig, 'WP2_dpi')

print(f'DPI: {100*fr_same:.1f}% > 0.7, {100*fr_opp:.1f}% < -0.7, '
      f'rho(DPI, DGI) = {rho:.3f}')
