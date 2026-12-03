#!/usr/bin/env python
"""
GLM_ti_td_loo_coupling.py
=========================
Leave-one-out TI/TD subpopulation coupling for macaque FEF — the FEF arm of the mouse
`models/unisensory/GLM_ti_td_split_coupling.py`.  Are TI units coupled more to other TI
units than to TD units (and vice versa)?

Design (per probe = one hemisphere = one simultaneously recorded population)
----------------------------------------------------------------------------
Labels: the Updated_Figure_4 snCCGP quartile classes of the lesion 'Direction' class,
joined back to (probe, neuron_idx) in
    {ProcessedData}/analysis/_ti_td_snccgp_dial_cache/fef_probe_crosswalk_labels.csv
    TI : snCCGP >= pooled 75th percentile    TD : <= pooled 25th percentile    Int : rest

FEF has too few TI/TD units per hemisphere to split in half (median ~5), so the
no-self-prediction rule is applied per target (K-fold over neurons with K = n):
    for every target t and each source class S in (TI, TD):
        source = m units drawn from S without t,   m = min(n_TI, n_TD) - 1
        fit t ALONE on [base design | min(3, m) PCs of the source x 4 causal lags (12 frames)]
Both source blocks are therefore built from exactly m units for every target, and a
target is never inside its own source PCA.  Only the TI/TD (and, with --int-targets,
Int) units are fitted; no lesion fits.  PRODUCTION_FIT_KWARGS are asserted so every fit
is scored on the same held-out trials as GLM_base, whose FDE is the base.

Outputs  ({RESULTS_DIR}/fits/{probe}/GLM_ti_td_loo_results/)
    loo_{ti,td}_u{unit}_full.pkl     per-(target, source) fits (cache)
    ti_td_loo_probe.pkl              per-target table for the probe

Usage
-----
python models/GLM_ti_td_loo_coupling.py --probe-key 0144a_rFEF
python models/GLM_ti_td_loo_coupling.py --all --workers 6 --tf-threads 4
python models/GLM_ti_td_loo_coupling.py --all --min-per-class 3 --int-targets
"""
import argparse
import contextlib
import io
import os
import pickle
import subprocess
import sys
import time
import zlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
FEF_V2 = os.path.dirname(_HERE)
GLM_DIR = os.path.dirname(os.path.dirname(FEF_V2))
for p in (FEF_V2, GLM_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from fef import config as C                                            # noqa: E402
from fef.fit import stacking                                           # noqa: E402
from fef.fit.invariants import PRODUCTION_FIT_KWARGS, assert_production_balancing  # noqa: E402

def _cache_dir(name, base='/Volumes/Akhil Data/Akhil/ProcessedData'):
    """Analysis caches sit directly under ProcessedData (they were under ProcessedData/analysis until 2026-09-20)."""
    for d in (os.path.join(base, name), os.path.join(base, 'analysis', name)):
        if os.path.isdir(d):
            return d
    return os.path.join(base, name)


MODEL_NAME, MODEL_DIR = 'GLM_ti_td_loo_coupling', 'GLM_ti_td_loo_results'
BASE_DIR, BASE_PREFIX = 'GLM_base_results', 'glm_base'
LABELS = os.path.join(_cache_dir('_ti_td_snccgp_dial_cache'), 'fef_probe_crosswalk_labels.csv')
PROP_TI, PROP_TD = 0.25, 0.25
MAX_PCS = 3
CONTEXT_NAMES = {C.CTX_SACCADE: 'saccade', C.CTX_PURSUIT: 'pursuit'}


def fits_dir():
    return os.path.join(C.RESULTS_DIR, 'fits')


def load_labels():
    """snCCGP table joined to (probe, neuron_idx), pooled quartile classes recomputed here."""
    t = pd.read_csv(LABELS)
    hi, lo = float(t.snCCGP.quantile(1 - PROP_TI)), float(t.snCCGP.quantile(PROP_TD))
    t['cls'] = np.where(t.snCCGP >= hi, 'TI', np.where(t.snCCGP <= lo, 'TD', 'Int'))
    return t, (hi, lo)


def viable_probes(min_per_class):
    t, _ = load_labels()
    c = t.groupby(['probe', 'cls']).size().unstack(fill_value=0)
    return sorted(c.index[(c.get('TI', 0) >= min_per_class) & (c.get('TD', 0) >= min_per_class)])


def run_probe(key, min_per_class=3, int_targets=False, skip_existing=True, tf_threads=None):
    import core.session_pipeline as sp
    from core.session_pipeline import add_coupling_predictor, prepare_features_for_glm
    if tf_threads:
        try:
            import tensorflow as tf
            tf.config.threading.set_intra_op_parallelism_threads(tf_threads)
            tf.config.threading.set_inter_op_parallelism_threads(2)
        except (ImportError, RuntimeError):
            pass

    lab, cuts = load_labels()
    lab = lab[lab.probe == key]
    idx = {c: np.sort(lab.neuron_idx.values[lab.cls.values == c]) for c in ('TI', 'TD', 'Int')}
    n_ti, n_td = len(idx['TI']), len(idx['TD'])
    if min(n_ti, n_td) < min_per_class:
        print(f'[{MODEL_NAME}] {key}: EXCLUDE (TI={n_ti} TD={n_td} < {min_per_class})')
        return None
    m = min(n_ti, n_td) - 1                   # source size, identical for both blocks and every target
    k_pcs = min(MAX_PCS, m)

    stack = stacking.load_probe_stack(key)
    X, Y, meta = stack['X'], stack['Y'], stack['metadata']
    mask = np.isin(meta['context'], PRODUCTION_FIT_KWARGS['contexts'])
    X, Y = X[mask], Y[mask]
    meta = {k: v[mask] for k, v in meta.items()}
    pinfo = stack['predictor_info']

    with open(os.path.join(fits_dir(), key, BASE_DIR, f'{BASE_PREFIX}_full.pkl'), 'rb') as f:
        base = pickle.load(f)
    base_fde = np.asarray(base['test_frac_dev'], float).ravel()
    assert Y.shape[1] == len(base_fde), 'stacked Y and GLM_base disagree on the unit count'
    assert lab.neuron_idx.max() < Y.shape[1], 'label index exceeds the probe population'

    fit_kwargs = dict(PRODUCTION_FIT_KWARGS, context_names=CONTEXT_NAMES)
    assert_production_balancing(fit_kwargs, where=f'{MODEL_NAME}/{key}')
    sp.BASE_DATA_PATH = fits_dir()
    out_dir = os.path.join(fits_dir(), key, MODEL_DIR)
    os.makedirs(out_dir, exist_ok=True)

    targets = np.concatenate([idx['TI'], idx['TD']] + ([idx['Int']] if int_targets else []))
    target_cls = np.array(['TI'] * n_ti + ['TD'] * n_td + (['Int'] * len(idx['Int']) if int_targets else []))
    print(f'[{MODEL_NAME}] {key}: X {X.shape} | TI={n_ti} TD={n_td} Int={len(idx["Int"])} | source size {m}, '
          f'{k_pcs} PCs | {len(targets)} targets x 2 sources', flush=True)

    rows, t0 = [], time.time()
    for t, cls in zip(targets, target_cls):
        t = int(t)
        rng = np.random.default_rng((zlib.crc32(key.encode()) + t) % (2**32))
        row = dict(probe=key, neuron_idx=t, target_cls=cls, n_src=m, n_pcs=k_pcs)
        for name in ('TI', 'TD'):
            pool = idx[name][idx[name] != t]
            src = np.sort(rng.choice(pool, m, replace=False))
            assert t not in src, 'target inside its source block'
            pfx = f'loo_{name.lower()}_u{t}'
            pkl = os.path.join(out_dir, f'{pfx}_full.pkl')
            if skip_existing and os.path.exists(pkl):
                with open(pkl, 'rb') as f:
                    res = pickle.load(f)
            else:
                with contextlib.redirect_stdout(io.StringIO()):
                    X_aug, pinfo_aug, _ = add_coupling_predictor(
                        X, Y[:, src], dict(pinfo), n_pcs=k_pcs,
                        n_lag_bases=C.COUPLING_N_LAG_BASES, lag_frames=C.COUPLING_LAG_FRAMES)
                    pinfo_split, fgs = prepare_features_for_glm(pinfo_aug)
                    _, res, _, _ = sp.fit_glm_single_session(
                        X_aug, Y[:, [t]], meta, fgs, pinfo_split, key, MODEL_DIR,
                        model_dir='.', model_prefix=pfx, **fit_kwargs)
                del X_aug
            same = bool(np.array_equal(res['combined_test_mask'], base['combined_test_mask']))
            assert same, f'{key} u{t}: scored on different test trials than GLM_base'
            s = name.lower()
            row.update({f'fde_{s}': float(np.ravel(res['test_frac_dev'])[0]),
                        f'fde_{s}_sac': float(np.ravel(res['test_frac_dev_per_ctx'][C.CTX_SACCADE])[0]),
                        f'fde_{s}_pur': float(np.ravel(res['test_frac_dev_per_ctx'][C.CTX_PURSUIT])[0])})
        row.update(fde_base=base_fde[t],
                   fde_base_sac=float(np.asarray(base['test_frac_dev_per_ctx'][C.CTX_SACCADE])[t]),
                   fde_base_pur=float(np.asarray(base['test_frac_dev_per_ctx'][C.CTX_PURSUIT])[t]))
        rows.append(row)
        print(f'  u{t} [{cls}] base {row["fde_base"]:.3f} | +TI {row["fde_ti"] - row["fde_base"]:+.4f} '
              f'+TD {row["fde_td"] - row["fde_base"]:+.4f}  ({(time.time() - t0) / len(rows):.0f} s/target)', flush=True)

    tab = pd.DataFrame(rows).merge(lab[['neuron_idx', 'snCCGP', 'sn_within']], on='neuron_idx', how='left')
    tab['monkey'] = 'Y' if key.startswith('Ya_') else 'S'
    with open(os.path.join(out_dir, 'ti_td_loo_probe.pkl'), 'wb') as f:
        pickle.dump(dict(table=tab, cuts=cuts, n_src=m, n_pcs=k_pcs, min_per_class=min_per_class,
                         lag_frames=C.COUPLING_LAG_FRAMES, minutes=(time.time() - t0) / 60), f)
    for cls, own, oth in (('TI', 'fde_ti', 'fde_td'), ('TD', 'fde_td', 'fde_ti')):
        g = tab[tab.target_cls == cls]
        print(f'  {cls} targets (n={len(g)}): own − base {np.mean(g[own] - g.fde_base):+.4f}  '
              f'other − base {np.mean(g[oth] - g.fde_base):+.4f}')
    print(f'[{MODEL_NAME}] {key} done in {(time.time() - t0) / 60:.1f} min', flush=True)
    return tab


def _worker(key, args, log_dir):
    cmd = [sys.executable, os.path.abspath(__file__), '--probe-key', key,
           '--min-per-class', str(args.min_per_class), '--tf-threads', str(args.tf_threads)]
    cmd += ['--int-targets'] if args.int_targets else []
    cmd += ['--no-skip'] if args.no_skip else []
    env = dict(os.environ, OMP_NUM_THREADS=str(args.tf_threads), VECLIB_MAXIMUM_THREADS=str(args.tf_threads))
    with open(os.path.join(log_dir, f'{key}.log'), 'w') as f:
        r = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env)
    print(f'  {key}: rc={r.returncode}', flush=True)
    return key, r.returncode


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--probe-key', default=None)
    ap.add_argument('--all', action='store_true', help='every probe with enough TI and TD units')
    ap.add_argument('--min-per-class', type=int, default=3)
    ap.add_argument('--int-targets', action='store_true', help='also fit the Int units as targets')
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--tf-threads', type=int, default=4)
    ap.add_argument('--no-skip', action='store_true')
    a = ap.parse_args()

    if a.probe_key:
        run_probe(a.probe_key, a.min_per_class, a.int_targets, not a.no_skip, a.tf_threads)
        return
    if not a.all:
        ap.error('give --probe-key or --all')
    keys = viable_probes(a.min_per_class)
    log_dir = os.path.join(FEF_V2, 'logs', MODEL_NAME)
    os.makedirs(log_dir, exist_ok=True)
    print(f'{MODEL_NAME}: {len(keys)} probes (>= {a.min_per_class} TI and TD) | {a.workers} workers x '
          f'{a.tf_threads} threads | logs {log_dir}')
    with ThreadPoolExecutor(a.workers) as ex:
        done = list(ex.map(lambda k: _worker(k, a, log_dir), keys))
    print('FAILED:', [k for k, rc in done if rc] or 'none')


if __name__ == '__main__':
    main()
