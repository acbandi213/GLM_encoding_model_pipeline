"""
Ablation: do the predictor additions from the variable inventory earn their
place?

Four groups came out of reading every variable in the session files
(see VARIABLES.md). Each is off by default and decided here, the same way every
other optional group in this design was decided:

  step_direction     target-locked direction harmonics use the direction the
                     target APPEARS at, not the direction it then moves in.
                     They differ only on backward-step pursuit trials, where the
                     Rashbass step puts the target at angle+180. Zero extra
                     columns — it re-signs existing ones.
  jump               step direction x target-onset kernels (pursuit-only)
  stim_offset        each task's stimulus-offset event: TARG_OFF (saccade),
                     PURSUIT_TARG_OFF (pursuit, ~1017 ms after onset, inside the
                     analysis window and previously unmodelled)
  catchup_direction  catch-up saccade kernels weighted by each saccade's own
                     executed direction (4.35/trial on pursuit, direction-blind
                     until now)
  magnitude          each task's own stimulus magnitude, z-scored within task:
                     eccentricity 10/20 deg (saccade), speed 10/20 deg/s
                     (pursuit) — the half of "target location" never read

Arms are cumulative from `base`, then an all-on arm and leave-one-out arms, so
both the marginal and the unique contribution of each group is visible. The
question is empirical and per-task: does FDE_pursuit rise without FDE_saccade
falling? Pursuit is the under-fit task, so a group that lifts only saccade makes
the CPI imbalance WORSE and should be rejected even if it lifts overall fit.

    cd NHP_FEF && python tests/ab_predictors.py [--units 60] [--trial-step 1]
                        [--bin-ms 40] [--probe 0] [--session 0136a]
"""

import argparse
import glob
import os
import sys
import time

import numpy as np

_NHP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _NHP)

from nhp import config as C                       # noqa: E402
from nhp import cpi                               # noqa: E402
from nhp.convert import NHPSessionConverter       # noqa: E402
from nhp.predictors import NHPPredictorBuilder    # noqa: E402
from nhp.train import use_nhp_results_dir         # noqa: E402
import core.session_pipeline as sp                # noqa: E402

GROUPS = ['step_direction', 'jump', 'stim_offset', 'catchup_direction',
          'magnitude']


def _kw(**on):
    """Builder kwargs with the named additions enabled, the rest off."""
    return {f'include_{g}': bool(on.get(g, False)) for g in GROUPS}


def build_arms():
    arms = [('base', _kw())]
    # cumulative, in the order the inventory ranked them for the pursuit fit
    cum = {}
    for g in ['jump', 'step_direction', 'stim_offset', 'catchup_direction',
              'magnitude']:
        cum[g] = True
        arms.append((f'+{g}', _kw(**cum)))
    # leave-one-out from all-on: isolates each group's UNIQUE contribution,
    # which the cumulative arms cannot show once groups overlap.
    for g in GROUPS:
        drop = {k: True for k in GROUPS if k != g}
        arms.append((f'all-{g}', _kw(**drop)))
    return arms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--units', type=int, default=60)
    ap.add_argument('--trial-step', type=int, default=1)
    ap.add_argument('--bin-ms', type=float, default=40.0)
    ap.add_argument('--probe', type=int, default=0)
    ap.add_argument('--session', default='0136a')
    ap.add_argument('--out', default=None, help='write per-unit CSV here')
    a = ap.parse_args()

    use_nhp_results_dir()
    hits = sorted(glob.glob(os.path.join(C.SESSIONS_DIR, f'*{a.session}*.mat')))
    if not hits:
        raise SystemExit(f'no session matching {a.session} in {C.SESSIONS_DIR}')
    cv = NHPSessionConverter(hits[0], bin_ms=a.bin_ms, verbose=False)
    full = cv.build(a.probe)
    keys = sorted(full)[::a.trial_step]
    glm = {i: full[k] for i, k in enumerate(keys)}
    ctx = np.array([t['context'] for t in glm.values()])
    print(f'{a.session} probe {a.probe} ({cv.probe_labels[a.probe]}), '
          f'{a.bin_ms:.0f} ms bins')
    print(f'subset: {len(glm)} trials '
          f'({(ctx == C.CTX_SACCADE).sum()} sac / {(ctx == C.CTX_PURSUIT).sum()} pur), '
          f'{a.units} units\n')

    arms = build_arms()

    # Rank units once, on the base design, so every arm scores the same units.
    dm0, _, p0 = NHPPredictorBuilder(bin_ms=a.bin_ms, verbose=False,
                                     **arms[0][1]).build(glm)
    _, Y0, _, _ = sp.stack_design_matrices(glm, dm0, p0, neural_metric='spikes')
    order = np.argsort(-Y0.sum(axis=0))[:a.units]

    out = {}
    for tag, kw in arms:
        t0 = time.time()
        dm, _, pinfo = NHPPredictorBuilder(bin_ms=a.bin_ms, verbose=False,
                                           **kw).build(glm)
        X, Y, meta, _ = sp.stack_design_matrices(glm, dm, pinfo,
                                                 neural_metric='spikes')
        ps, fgs = sp.prepare_features_for_glm(pinfo)
        _, res, _, _ = sp.fit_glm_single_session(
            X, Y[:, order], meta, fgs, ps,
            mouse_ID=cv.monkey, date=f'ABpred_{tag}',
            model_dir='ABpred_results', model_prefix=f'abpred_{tag}',
            contexts=[C.CTX_SACCADE, C.CTX_PURSUIT],
            balance_key='trial_type', balance_levels=None,
            context_names=C.CONTEXT_LABEL,
            # Match nhp/train.py's production setting. The trial set is identical
            # across arms here, so this does not bias the comparison — but the
            # arms should be scored under the balancing the real fits use.
            equalize_contexts=True)
        out[tag] = res
        print(f'  {tag:22s} {X.shape[1]:3d} cols  ({(time.time() - t0) / 60:.1f} min)')

    sac0, pur0, _ = cpi.cpi_from_results(out['base'])
    b_s, b_p = np.median(sac0), np.median(pur0)

    print('\n' + '=' * 78)
    print('ABLATION — pursuit is the under-fit task, so read dFDE_pur first')
    print('=' * 78)
    print(f'{"arm":22s} {"FDE_pur":>9} {"dFDE_pur":>10} {"FDE_sac":>9} '
          f'{"dFDE_sac":>10} {"sac/pur":>8}')
    for tag, _ in arms:
        s, p, _ = cpi.cpi_from_results(out[tag])
        ms, mp = np.median(s), np.median(p)
        ratio = ms / mp if mp > 0 else np.nan
        d_p = '' if tag == 'base' else f'{mp - b_p:+10.4f}'
        d_s = '' if tag == 'base' else f'{ms - b_s:+10.4f}'
        print(f'{tag:22s} {mp:9.4f} {d_p:>10} {ms:9.4f} {d_s:>10} {ratio:8.2f}')

    print('\nper-unit win rate vs base (pursuit FDE improved by >1e-4):')
    for tag, _ in arms[1:]:
        _, p, _ = cpi.cpi_from_results(out[tag])
        print(f'   {tag:22s} {int((p > pur0 + 1e-4).sum()):3d}/{len(pur0)} units')

    if a.out:
        import csv
        with open(a.out, 'w', newline='') as fh:
            w = csv.writer(fh)
            w.writerow(['arm', 'unit', 'fde_saccade', 'fde_pursuit'])
            for tag, _ in arms:
                s, p, _ = cpi.cpi_from_results(out[tag])
                for u in range(len(p)):
                    w.writerow([tag, int(order[u]), f'{s[u]:.6f}', f'{p[u]:.6f}'])
        print(f'\nwrote {a.out}')

    print('\nVERDICT RULE: enable a group only if it lifts median FDE_pursuit '
          'without lowering FDE_saccade;\n a group that lifts only saccade '
          'widens the sac/pur imbalance and should stay off.')
    cv.close()


if __name__ == '__main__':
    main()
