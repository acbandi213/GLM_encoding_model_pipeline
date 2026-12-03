"""
subpop_loo.py
=============
Leakage-free CI/CD subpopulation coupling for macaque FEF — the port of
`models/unisensory/GLM_subpop_coupling_loo.py`.

The question (mouse PPC Fig-4b): is there a **backbone/periphery** structure —
do context-INVARIANT neurons couple preferentially to each other, and context-
DEPENDENT neurons hang off them? The test is the 2x2 matrix of mean coupling
gain, source population x target class:

                     source CI      source CD
    target CI          [0,0]          [0,1]
    target CD          [1,0]          [1,1]

with a "double dissociation" being diag > off-diag in BOTH rows.

Why leave-one-out. The shared-design `add_subpop_coupling_predictors` puts every
neuron into its own class's coupling PCA, so a CI target's CI-source gain is
inflated by the neuron predicting ITSELF (~1/n_class of that PCA). Here each
target is excluded from its own class's PCA, via the shared, RNN-validated
`core.session_pipeline.subpop_coupling_gain_loo`.

FEF-specific decisions
----------------------
* **Class thresholds.** `config.CI_THRESH`/`CD_THRESH` (0.33/0.67), NOT the
  coupling-gap thresholds (0.10/0.40). Coupling must be measured within one
  simultaneously-recorded population, so class sizes are PER PROBE, and FEF is
  CD-heavy: at 0.10/0.40 the median probe has only 10 CI units (5 probes have
  <6), which cannot support a 5-PC source PCA. At 0.33/0.67 the median is 34 CI
  and ~30 CD, with 20/22 probes usable.
* **Balancing.** The LOO fits are passed the SAME balancing as the base fit
  (`trial_type`, `equalize_contexts=True`). Gain is a difference of two held-out
  FDEs; fitting them under different balancing would score different test sets.
* **Source-size control.** CI and CD populations differ in size and in mean
  firing rate, and a PCA from a larger/better-measured population is a better
  predictor for everyone — which would mimic a backbone effect in the row-wise
  contrast. `--match-source` subsamples the larger source to the smaller one's
  size (and optionally rate) so the two sources are matched.

Usage
-----
    cd NHP_FEF
    python -m nhp.subpop_loo --session 0136a --probe 0
    python -m nhp.subpop_loo --all --max-targets 60      # every viable probe
"""

from __future__ import annotations

import argparse
import glob
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd

_NHP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _NHP not in sys.path:
    sys.path.insert(0, _NHP)

from nhp import config as C                              # noqa: E402
from nhp.train import NHPGLMRunner, use_nhp_results_dir  # noqa: E402
import core.session_pipeline as sp                       # noqa: E402

MODEL_DIR = 'GLM_subpop_loo'


def _fit_kwargs():
    """Balancing that MUST match the base fit whose FDE we subtract."""
    return dict(balance_key='trial_type', balance_levels=None,
                context_names=C.CONTEXT_LABEL, equalize_contexts=True)


def _match_source(mask_big, mask_small, lograte, rng, by_rate=True):
    """
    Subsample the larger source population to the smaller one's size.

    Without this, the row-wise contrast (same target, CI source vs CD source)
    is confounded: the bigger, higher-rate population yields better PCs and so
    predicts everyone better, which looks exactly like a backbone.
    """
    big = np.where(mask_big)[0]
    n_keep = int(mask_small.sum())
    if len(big) <= n_keep:
        return mask_big.copy()
    if by_rate:
        # greedily match the rate distribution of the smaller population
        pool = list(big)
        targets = np.sort(lograte[mask_small])
        chosen = []
        for t in targets:
            j = min(pool, key=lambda i: abs(lograte[i] - t))
            chosen.append(j)
            pool.remove(j)
        keep = np.array(chosen)
    else:
        keep = rng.choice(big, size=n_keep, replace=False)
    out = np.zeros_like(mask_big)
    out[keep] = True
    return out


def run_probe(runner, probe, n_pcs=5, max_targets=None, match_source=False,
              skip_existing=True, seed=0, verbose=True):
    """LOO 2x2 block matrix for one probe. Returns a dict, or None if unusable."""
    prep = runner.prepare(probe)
    X, Y, metadata = prep['X'], prep['Y'], prep['metadata']
    # the RAW (unsplit) predictor_info — that is what add_coupling_predictor
    # expects inside subpop_coupling_gain_loo.
    pinfo = dict(prep['predictor_info'])
    date = C.probe_date_key(runner.conv.sess_number,
                            runner.conv.probe_labels[probe])

    # Base FDE from the production base fit. Valid to subtract because
    # nhp/train.py fits it with balance_key='trial_type',
    # equalize_contexts=True and the default seed=42 / split_random_state=0 —
    # exactly the regime `_fit_kwargs()` reproduces for the LOO fits.
    base_pkl = os.path.join(sp.BASE_DATA_PATH, runner.conv.monkey, date,
                            'GLM_cpi_v2', 'glm_cpi_v2_full.pkl')
    if not os.path.exists(base_pkl):
        raise FileNotFoundError(f'base fit missing: {base_pkl} — run the base stage first')
    with open(base_pkl, 'rb') as f:
        base = pickle.load(f)
    base_fde = np.asarray(base['test_frac_dev'], float).ravel()
    # `test_frac_dev_per_ctx` is a dict keyed by context CODE, not an array
    per_ctx = base['test_frac_dev_per_ctx']
    n_units = base_fde.size
    fde_sac = np.asarray(per_ctx.get(C.CTX_SACCADE, np.zeros(n_units)), float)
    fde_pur = np.asarray(per_ctx.get(C.CTX_PURSUIT, np.zeros(n_units)), float)

    denom = fde_sac + fde_pur
    cpi = np.where(denom > 0, (fde_sac - fde_pur) / np.where(denom > 0, denom, 1), 0.0)
    abs_cpi = np.abs(cpi)
    # 'either' gate, as everywhere else in this pipeline
    resp = (fde_sac > C.RESP_THRESHOLD) | (fde_pur > C.RESP_THRESHOLD)

    ci_mask = resp & (abs_cpi < C.CI_THRESH)
    cd_mask = resp & (abs_cpi >= C.CD_THRESH)
    n_ci, n_cd = int(ci_mask.sum()), int(cd_mask.sum())
    if verbose:
        print(f'  {date}: {resp.sum()} responsive | CI {n_ci} | CD {n_cd}')
    if n_ci < 6 or n_cd < 6:
        print(f'  {date}: SKIP (need >=6 per class)')
        return None

    lograte = np.log10(np.maximum(
        Y.mean(axis=0) / (runner.conv.bin_ms / 1000.0), 1e-3))
    rng = np.random.default_rng(seed)
    src_ci, src_cd = ci_mask.copy(), cd_mask.copy()
    if match_source:
        if n_cd > n_ci:
            src_cd = _match_source(cd_mask, ci_mask, lograte, rng)
        elif n_ci > n_cd:
            src_ci = _match_source(ci_mask, cd_mask, lograte, rng)
        if verbose:
            print(f'    source-matched: CI {int(src_ci.sum())} | CD {int(src_cd.sum())}')

    targets = np.where(ci_mask | cd_mask)[0]
    if max_targets is not None and len(targets) > max_targets:
        # keep the classes balanced in the subsample
        k = max_targets // 2
        t_ci = np.where(ci_mask)[0]
        t_cd = np.where(cd_mask)[0]
        targets = np.concatenate([rng.choice(t_ci, min(k, len(t_ci)), replace=False),
                                  rng.choice(t_cd, min(k, len(t_cd)), replace=False)])
        targets = np.sort(targets)
    if verbose:
        print(f'    {len(targets)} targets x 2 sources = {2*len(targets)} single-neuron fits')

    kw = dict(n_pcs=n_pcs, n_lag_bases=C.COUPLING_N_LAG_BASES,
              lag_frames=C.COUPLING_LAG_FRAMES,
              contexts=(C.CTX_SACCADE, C.CTX_PURSUIT),
              skip_existing=skip_existing, fit_kwargs=_fit_kwargs())
    tag = 'm' if match_source else 'f'
    t0 = time.time()
    gain_ci = sp.subpop_coupling_gain_loo(
        X, Y, metadata, pinfo, source_mask=src_ci, target_indices=targets,
        base_fde=base_fde, mouse_ID=runner.conv.monkey, date=date,
        model_dir=MODEL_DIR, model_prefix=f'loo{tag}_ci', **kw)
    gain_cd = sp.subpop_coupling_gain_loo(
        X, Y, metadata, pinfo, source_mask=src_cd, target_indices=targets,
        base_fde=base_fde, mouse_ID=runner.conv.monkey, date=date,
        model_dir=MODEL_DIR, model_prefix=f'loo{tag}_cd', **kw)

    tmask_ci = np.zeros(Y.shape[1], bool); tmask_ci[targets] = True; tmask_ci &= ci_mask
    tmask_cd = np.zeros(Y.shape[1], bool); tmask_cd[targets] = True; tmask_cd &= cd_mask

    def m(a, msk):
        v = a[msk]
        v = v[np.isfinite(v)]
        return float(v.mean()) if v.size else np.nan

    block = np.array([[m(gain_ci, tmask_ci), m(gain_cd, tmask_ci)],
                      [m(gain_ci, tmask_cd), m(gain_cd, tmask_cd)]])
    out = dict(session=runner.conv.sess_number,
               hemisphere=runner.conv.probe_labels[probe],
               date=date, n_ci=n_ci, n_cd=n_cd,
               n_src_ci=int(src_ci.sum()), n_src_cd=int(src_cd.sum()),
               n_targets=len(targets), match_source=match_source,
               block=block, gain_from_ci=gain_ci, gain_from_cd=gain_cd,
               ci_mask=ci_mask, cd_mask=cd_mask, targets=targets,
               abs_cpi=abs_cpi, lograte=lograte, base_fde=base_fde,
               minutes=(time.time() - t0) / 60)
    save = os.path.join(sp.BASE_DATA_PATH, runner.conv.monkey, date, MODEL_DIR)
    os.makedirs(save, exist_ok=True)
    with open(os.path.join(save, f'block_loo_{tag}.pkl'), 'wb') as f:
        pickle.dump(out, f)
    if verbose:
        print(f'    CI targets: from-CI {block[0,0]:+.4f}  from-CD {block[0,1]:+.4f}')
        print(f'    CD targets: from-CI {block[1,0]:+.4f}  from-CD {block[1,1]:+.4f}'
              f'   ({out["minutes"]:.1f} min)')
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--session', default='0136a')
    ap.add_argument('--probe', type=int, default=0)
    ap.add_argument('--all', action='store_true', help='every session/probe')
    ap.add_argument('--n-pcs', type=int, default=5)
    ap.add_argument('--max-targets', type=int, default=None)
    ap.add_argument('--match-source', action='store_true')
    ap.add_argument('--bin-ms', type=float, default=40.0)
    ap.add_argument('--no-skip', action='store_true')
    ap.add_argument('--out', default=None)
    a = ap.parse_args()

    use_nhp_results_dir()
    C.BIN_MS = a.bin_ms
    mats = (sorted(glob.glob(os.path.join(C.SESSIONS_DIR, C.SESSION_GLOB))) if a.all
            else sorted(glob.glob(os.path.join(C.SESSIONS_DIR, f'*{a.session}*.mat'))))
    rows = []
    for mat in mats:
        runner = NHPGLMRunner(mat, bin_ms=a.bin_ms, verbose=False)
        probes = range(len(runner.conv.probe_labels)) if a.all else [a.probe]
        for pr in probes:
            try:
                r = run_probe(runner, pr, n_pcs=a.n_pcs, max_targets=a.max_targets,
                              match_source=a.match_source,
                              skip_existing=not a.no_skip)
            except Exception as exc:                       # noqa: BLE001
                print(f'  probe {pr}: FAILED {type(exc).__name__}: {exc}')
                continue
            if r is None:
                continue
            b = r['block']
            rows.append(dict(session=r['session'], hemisphere=r['hemisphere'],
                             n_ci=r['n_ci'], n_cd=r['n_cd'], n_targets=r['n_targets'],
                             ci_from_ci=b[0, 0], ci_from_cd=b[0, 1],
                             cd_from_ci=b[1, 0], cd_from_cd=b[1, 1],
                             minutes=r['minutes']))
        runner.close()

    if rows:
        t = pd.DataFrame(rows)
        out = a.out or os.path.join(C.RESULTS_DIR, 'subpop_loo_blocks.csv')
        t.to_csv(out, index=False)
        print('\n' + '=' * 70)
        print('LOO 2x2 BLOCK MATRIX — mean coupling gain')
        print('=' * 70)
        print(t.to_string(index=False, float_format=lambda x: f'{x:.4f}'))
        print(f'\npooled  CI targets: from-CI {t.ci_from_ci.mean():+.4f}  '
              f'from-CD {t.ci_from_cd.mean():+.4f}')
        print(f'        CD targets: from-CI {t.cd_from_ci.mean():+.4f}  '
              f'from-CD {t.cd_from_cd.mean():+.4f}')
        print(f'\nwrote {out}')


if __name__ == '__main__':
    main()
