"""
wp4_glm_schematic.py
====================
The mouse Figure-1 GLM schematic, rebuilt for FEF: behavioral variables (real
traces from one 0136a saccade + pursuit stretch) → raised-cosine basis
functions → weights fanning into Σ → "y = Xb, 3-fold cross-validation, group
lasso" → estimated neuronal activity: observed vs model on held-out trials
with per-task FDE, saccade in #EC008C / pursuit in #27AAE1.

Needs the demo fit first (scripts/wp4_demo_fit.py). The right-panel unit is
chosen by --unit (default: best summed held-out FDE).

    cd FEF_v2 && python scripts/wp4_glm_schematic.py

Output figures/wp4/glm_schematic.png/.svg.
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                      # noqa: E402

os.environ.setdefault('HDF5_USE_FILE_LOCKING', 'FALSE')

_V2 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _V2 not in sys.path:
    sys.path.insert(0, _V2)

from fef import config as C                              # noqa: E402
from fef.design.predictors import (FEFPredictorBuilder,  # noqa: E402
                                   _kernel_bank)
from fef.io import NHPSessionConverter                   # noqa: E402

# repo root for core (unused directly, kept for parity with demo fit)
SAC, PUR = '#EC008C', '#27AAE1'
GREY, DARK = '0.55', '0.15'
SESSION, PROBE = '0136a', 0


def _concat_trials(glm, keys, bin_ms):
    """Concatenate trials into one time base; returns per-signal arrays and
    per-trial (start_bin, trial) tuples."""
    sigs = {'eye_h': [], 'eye_v': [], 'eye_vx': [], 'eye_vy': []}
    marks = []
    row = 0
    for k in keys:
        tr = glm[k]
        nb = int(tr['events']['trial_length'])
        for s in sigs:
            sigs[s].append(np.asarray(tr['movement'][s], float))
        marks.append((row, nb, tr))
        row += nb
    return {s: np.concatenate(v) for s, v in sigs.items()}, marks, row


def _event_ticks(marks, name):
    out = []
    for row, nb, tr in marks:
        e = tr['events'].get(name)
        if e is not None and np.isfinite(e):
            out.append(row + float(e))
    return out


def _dir_pulses(marks, n_bins_total):
    """Signed direction pulse train: cos of target angle at target onset
    (the schematic stand-in for the 8-way direction basis)."""
    cospulse = np.zeros(n_bins_total)
    sinpulse = np.zeros(n_bins_total)
    for row, nb, tr in marks:
        e = tr['events'].get('target_on')
        if e is not None and np.isfinite(e):
            i = row + int(round(e))
            th = np.radians(tr['angle'])
            for off in range(3):
                if i + off < n_bins_total:
                    cospulse[i + off] = np.cos(th)
                    sinpulse[i + off] = np.sin(th)
    return cospulse, sinpulse


def _ctx_boxcar(marks, n_bins_total, ctx):
    out = np.zeros(n_bins_total)
    for row, nb, tr in marks:
        if tr['context'] == ctx:
            out[row:row + nb] = 1.0
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--unit', type=int, default=None,
                    help='unit id from the demo fit (default: best FDE sum)')
    ap.add_argument('--n-show', type=int, default=3,
                    help='held-out trials per task in the right panel')
    a = ap.parse_args()

    demo = os.path.join(C.RESULTS_DIR, 'WP4', f'demo_{SESSION}_lFEF',
                        'demo_traces.npz')
    D = np.load(demo)
    units = D['units']
    if a.unit is None:
        j = int(np.argmax(D['fde_sac'] + D['fde_pur']))
    else:
        j = int(np.where(units == a.unit)[0][0])
    unit = int(units[j])
    fde_s, fde_p = float(D['fde_sac'][j]), float(D['fde_pur'][j])
    bin_ms = float(D['bin_ms'])

    # ---- left panel data: a short real stretch (3 sac + 3 pur trials) ------
    path = os.path.join(C.SESSIONS_DIR,
                        f'kendra_scrappy_{SESSION}_g0-{C.EXPORT_HASH}.mat')
    cv = NHPSessionConverter(path, verbose=False)
    glm = cv.build(PROBE, skip_spikes=True)
    keys = sorted(glm)
    rng = np.random.default_rng(3)
    pick = []
    for ctx in (C.CTX_SACCADE, C.CTX_PURSUIT):
        ks = [k for k in keys if glm[k]['context'] == ctx
              and glm[k]['angle'] in (0.0, 90.0, 180.0)]
        pick += list(rng.choice(ks, 3, replace=False))
    sigs, marks, n_tot = _concat_trials(glm, pick, bin_ms)
    t_s = np.arange(n_tot) * bin_ms / 1000.0
    cospulse, _sinpulse = _dir_pulses(marks, n_tot)
    sac_box = _ctx_boxcar(marks, n_tot, C.CTX_SACCADE)
    pur_box = _ctx_boxcar(marks, n_tot, C.CTX_PURSUIT)

    # ---- figure grid --------------------------------------------------------
    fig = plt.figure(figsize=(13.6, 6.6))
    gs = fig.add_gridspec(1, 4, width_ratios=[3.4, 1.5, 1.7, 2.9],
                          left=0.055, right=0.985, top=0.86, bottom=0.07,
                          wspace=0.32)

    # ================= column 1: behavioral variables ======================
    rows = [
        ('Eye position\n(horiz, vert)', [(sigs['eye_h'], '0.35'),
                                         (sigs['eye_v'], '0.6')], 'line'),
        ('Eye velocity\n(vx, vy)', [(sigs['eye_vx'], '0.35'),
                                    (sigs['eye_vy'], '0.6')], 'line'),
        ('Saccade context', [(sac_box, SAC)], 'box'),
        ('Pursuit context', [(pur_box, PUR)], 'box'),
        ('Target direction\n(cos θ pulses)', [(cospulse, DARK)], 'line'),
        ('Go cue (saccade)', _event_ticks(marks, 'go_cue'), 'tick_sac'),
        ('Catch-up saccades', sum((list(np.asarray(
            tr['events']['catchup_saccades']) + row)
            for row, nb, tr in marks), []), 'tick'),
        ('Reward', _event_ticks(marks, 'reward'), 'tick_g'),
    ]
    gsL = gs[0].subgridspec(len(rows), 1, hspace=0.55)
    for r, (label, data, kind) in enumerate(rows):
        ax = fig.add_subplot(gsL[r])
        if kind == 'line':
            for sig, colr in data:
                ax.plot(t_s, sig, color=colr, lw=0.9)
        elif kind == 'box':
            sig, colr = data[0]
            ax.fill_between(t_s, 0, sig, step='mid', color=colr, alpha=0.85,
                            lw=0)
        else:
            colr = {'tick_sac': '#e8a020', 'tick': GREY,
                    'tick_g': '#2a9d5c'}[kind]
            for e in data:
                if np.isfinite(e):
                    ax.axvline(e * bin_ms / 1000.0, color=colr, lw=1.0)
            ax.set_ylim(0, 1)
        ax.set_ylabel(label, fontsize=8, rotation=0, ha='right', va='center',
                      labelpad=4)
        for sp_ in ('top', 'right', 'left', 'bottom'):
            ax.spines[sp_].set_visible(False)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlim(t_s[0], t_s[-1])
        # trial boundaries
        for row_b, nb, tr in marks[1:]:
            ax.axvline(row_b * bin_ms / 1000.0, color='0.88', lw=0.6, zorder=0)
    fig.text(0.19, 0.955, 'Behavioral variables', fontsize=13,
             fontweight='bold', ha='center')
    fig.text(0.055, -0.030,
             f'real data: 3 saccade + 3 pursuit trials, {SESSION} '
             f'({bin_ms:.0f} ms bins)', fontsize=7.5, style='italic')

    # ================= column 2: basis functions ===========================
    gsB = gs[1].subgridspec(3, 1, height_ratios=[1.2, 1, 1], hspace=0.7)
    axb = fig.add_subplot(gsB[0])
    lag = np.linspace(-50, 550, 200)
    centers, widths = _kernel_bank((0.0, 500.0), 6)
    from core.predictor_builder import create_cosine_bumps
    B = create_cosine_bumps(lag, centers, widths)
    for i in range(B.shape[1]):
        axb.plot(lag, B[:, i], color=plt.cm.Greys(0.35 + 0.1 * i), lw=1.1)
    axb.set_title('event-locked\n(⊛ event times)', fontsize=8.5)
    axb2 = fig.add_subplot(gsB[1])
    lag2 = np.linspace(-260, 260, 200)
    c2, w2 = _kernel_bank((-200.0, 200.0), 5)
    B2 = create_cosine_bumps(lag2, c2, w2)
    for i in range(B2.shape[1]):
        axb2.plot(lag2, B2[:, i], color=plt.cm.Greys(0.35 + 0.12 * i), lw=1.1)
    axb2.set_title('± lag bank\n(⊛ eye traces)', fontsize=8.5)
    axb3 = fig.add_subplot(gsB[2])
    th = np.linspace(0, 360, 200)
    for h, colr in ((1, '0.3'), (2, '0.6')):
        axb3.plot(th, np.cos(np.radians(h * th)), color=colr, lw=1.1)
    axb3.set_title('direction harmonics\n(cos θ, cos 2θ …)', fontsize=8.5)
    for ax in (axb, axb2, axb3):
        for sp_ in ax.spines.values():
            sp_.set_visible(False)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.text(0.475, 0.955, 'Basis functions', fontsize=13, fontweight='bold',
             ha='center')

    # ================= column 3: weights -> sum ============================
    axw = fig.add_subplot(gs[2])
    axw.axis('off')
    n_lines = 14
    y_top, y_bot = 0.95, 0.05
    ys = np.linspace(y_top, y_bot, n_lines)
    for i, y in enumerate(ys):
        axw.plot([0.02, 0.62], [y, 0.5 + (y - 0.5) * 0.12], color=DARK,
                 lw=0.8, alpha=0.85)
    axw.text(0.0, 0.985, '$b_1$', fontsize=10)
    axw.text(0.0, 0.0, '$b_N$', fontsize=10)
    circ = plt.Circle((0.7, 0.5), 0.07, fill=False, lw=1.4, color=DARK,
                      transform=axw.transAxes)
    axw.add_patch(circ)
    axw.text(0.7, 0.5, r'$\Sigma$', fontsize=15, ha='center', va='center')
    axw.annotate('', xy=(1.06, 0.5), xytext=(0.78, 0.5),
                 arrowprops=dict(arrowstyle='-|>', lw=2.2, color=DARK))
    axw.text(0.72, 0.30, r'$y = \exp(Xb)$', fontsize=10, ha='center')
    axw.text(0.72, 0.665, '3-fold CV;\ngroup lasso', fontsize=9, ha='center')
    axw.set_xlim(0, 1)
    axw.set_ylim(0, 1)
    fig.text(0.665, 0.955, 'Weights', fontsize=13, fontweight='bold',
             ha='center')

    # ================= column 4: observed vs model =========================
    trial_id, context = D['trial_id'], D['context']
    Y, pred = D['Y'], D['pred']
    gsR = gs[3].subgridspec(2, 1, hspace=0.5)
    rng2 = np.random.default_rng(0)
    for p_i, (ctx, colr, lab, fde) in enumerate(
            ((C.CTX_SACCADE, SAC, 'Saccade', fde_s),
             (C.CTX_PURSUIT, PUR, 'Pursuit', fde_p))):
        ax = fig.add_subplot(gsR[p_i])
        tids = D['test_trials_sac'] if ctx == C.CTX_SACCADE else D['test_trials_pur']
        show = rng2.choice(tids, size=min(a.n_show, len(tids)), replace=False)
        obs_all, prd_all, bounds = [], [], [0]
        for tid in show:
            m = trial_id == tid
            obs_all.append(Y[m, j])
            prd_all.append(pred[m, j])
            bounds.append(bounds[-1] + int(m.sum()))
        obs = np.concatenate(obs_all) / (bin_ms / 1000.0)
        prd = np.concatenate(prd_all) / (bin_ms / 1000.0)
        tt = np.arange(obs.size) * bin_ms / 1000.0
        ax.plot(tt, obs, color='k', lw=1.0, label='Observed')
        ax.plot(tt, prd, color=colr, lw=1.4, alpha=0.9, label='Model')
        for b in bounds[1:-1]:
            ax.axvline(b * bin_ms / 1000.0, color='0.88', lw=0.6, zorder=0)
        ax.set_title(f'{lab}   FDE = {fde:.2f}', fontsize=10, color=colr,
                     loc='left')
        ax.tick_params(labelsize=7)
        for sp_ in ('top', 'right'):
            ax.spines[sp_].set_visible(False)
        if p_i == 1:
            ax.set_xlabel('time (s, held-out trials concatenated)', fontsize=8)
            ax.legend(fontsize=7.5, frameon=False, loc='upper right')
        ax.set_ylabel('rate (Hz)', fontsize=8)
    fig.text(0.865, 0.955, 'Estimated neuronal activity', fontsize=13,
             fontweight='bold', ha='center')
    fig.text(0.865, -0.030,
             f'unit {unit}, {SESSION} lFEF — 12-unit illustration fit '
             f'(production balancing, correct-trial set; WP6 is the '
             f'production fit)', fontsize=7.5, style='italic', ha='center')

    out = os.path.join(_V2, 'figures', 'wp4', 'glm_schematic')
    os.makedirs(os.path.dirname(out), exist_ok=True)
    for ext in ('png', 'svg'):
        fig.savefig(f'{out}.{ext}', dpi=150, bbox_inches='tight')
    print(f'wrote {out}.png / .svg   (unit {unit}: FDE sac {fde_s:.3f} / '
          f'pur {fde_p:.3f})')
    cv.close()


if __name__ == '__main__':
    main()
