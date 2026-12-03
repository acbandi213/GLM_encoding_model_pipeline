#!/usr/bin/env python
"""
GLM_single_neuron_coupling.py
=============================
Single-neuron coupling model for macaque FEF: which individual units help predict a unit, beyond the task?

Why not population PCs here.  A FEF probe holds ~5 TI and ~5 TD Direction-class units, half preferring each hemifield, so
a class-and-side-matched source population is 2–3 units: PCs of that are noise (GLM_ti_td_loo_coupling: per-probe null).
Here every labelled unit is its own predictor, so every unit is used and each source keeps its identity (class, preferred
side, depth).

Design (per probe = one hemisphere = one simultaneously recorded population)
----------------------------------------------------------------------------
Units   : the Direction-class group used for snCCGP (responsive FDE > 0.05, lesion class 'Direction', QC pass), all of
          TI / Int / TD — labels from fef_probe_crosswalk_labels.csv.
Target  : each of those units in turn, fitted ALONE (raw spike counts, Poisson, 40-ms bins).
Sources : every OTHER labelled unit on the probe, except units within 100 um of the target (neighbouring clusters can
          share mis-sorted spikes, which fakes zero-lag coupling).  A unit is never its own predictor.
Predictor: the source's spike train convolved with 4 causal raised-cosine lag bases over 12 bins (~480 ms), z-scored;
          one group-lasso group per source unit (the fit can drop a source entirely).
Fits per target (identical PRODUCTION_FIT_KWARGS, same held-out trials):
    base : [task design]                       refitted here, single-unit, so that both fits share one fitting regime
    full : [task design | all source units]
Readout : the fitted coupling weights, target x source (group norm and signed sum over the 4 lag weights), plus the
          total coupling gain FDE(full) − FDE(base).  No lesion fits.

Outputs  ({RESULTS_DIR}/fits/{probe}/GLM_single_neuron_coupling_results/)
    sn_{base,full}_u{unit}_full.pkl    raw fits (cache)
    target_u{unit}.pkl                 per-target result (sources, weights, FDEs)
    {RESULTS_DIR}/single_neuron_coupling/edges.pkl, targets.pkl     written by --collect

Usage
-----
python models/GLM_single_neuron_coupling.py --probe-key 0144a_rFEF --shard 0 4
python models/GLM_single_neuron_coupling.py --all --workers 12 --tf-threads 2
python models/GLM_single_neuron_coupling.py --collect
"""
import argparse
import contextlib
import io
import os
import pickle
import subprocess
import sys
import time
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


MODEL_NAME, MODEL_DIR = 'GLM_single_neuron_coupling', 'GLM_single_neuron_coupling_results'
LABELS = os.path.join(_cache_dir('_ti_td_snccgp_dial_cache'), 'fef_probe_crosswalk_labels.csv')
DEPTHS = os.path.join(_cache_dir('_ti_td_noise_corr_cache'), 'fef_depths')
PROP_TI, PROP_TD = 0.25, 0.25
MIN_DIST_UM = 100.0
SHARD_SIZE = 12
CONTEXT_NAMES = {C.CTX_SACCADE: 'saccade', C.CTX_PURSUIT: 'pursuit'}


def fits_dir():
    return os.path.join(C.RESULTS_DIR, 'fits')


def load_labels():
    t = pd.read_csv(LABELS)
    hi, lo = float(t.snCCGP.quantile(1 - PROP_TI)), float(t.snCCGP.quantile(PROP_TD))
    t['cls'] = np.where(t.snCCGP >= hi, 'TI', np.where(t.snCCGP <= lo, 'TD', 'Int'))
    return t


def lag_features(S):
    """Each column of S (frames x units) -> 4 causal raised-cosine lag features, z-scored.  Returns (frames, units, 4)."""
    from core.predictor_builder import create_cosine_bumps
    n_b, n_l = C.COUPLING_N_LAG_BASES, C.COUPLING_LAG_FRAMES
    centers = np.linspace(0, n_l - 1, n_b)
    bases = create_cosine_bumps(np.arange(n_l, dtype=float), centers, np.full(n_b, (centers[1] - centers[0]) * 2.0))
    out = np.zeros((S.shape[0], S.shape[1], n_b), np.float32)
    for u in range(S.shape[1]):
        for b in range(n_b):
            out[:, u, b] = np.convolve(S[:, u], bases[:, b], mode='full')[:S.shape[0]]
    sd = out.std(0, keepdims=True)
    sd[sd == 0] = 1.0
    return (out - out.mean(0, keepdims=True)) / sd


def run_shard(key, shard, n_shards, skip_existing=True, tf_threads=None):
    import core.session_pipeline as sp
    from core.session_pipeline import prepare_features_for_glm
    if tf_threads:
        try:
            import tensorflow as tf
            tf.config.threading.set_intra_op_parallelism_threads(tf_threads)
            tf.config.threading.set_inter_op_parallelism_threads(1)
        except (ImportError, RuntimeError):
            pass

    lab = load_labels()
    lab = lab[lab.probe == key].sort_values('neuron_idx')
    units = lab.neuron_idx.values.astype(int)
    targets = units[shard::n_shards]
    depth = np.load(os.path.join(DEPTHS, f'{key}.npy'))[units] if os.path.exists(os.path.join(DEPTHS, f'{key}.npy')) else None

    stack = stacking.load_probe_stack(key)
    X, Y, meta = stack['X'], stack['Y'], stack['metadata']
    mask = np.isin(meta['context'], PRODUCTION_FIT_KWARGS['contexts'])
    X, Y = X[mask], Y[mask]
    meta = {k: v[mask] for k, v in meta.items()}
    pinfo, n_base = stack['predictor_info'], X.shape[1]
    with open(os.path.join(fits_dir(), key, 'GLM_base_results', 'glm_base_full.pkl'), 'rb') as f:
        big = pickle.load(f)
    assert Y.shape[1] == len(big['test_frac_dev']) and units.max() < Y.shape[1], 'unit indexing mismatch'

    L = lag_features(Y[:, units].astype(np.float32))                      # frames x labelled units x 4
    n_b = L.shape[2]
    fit_kwargs = dict(PRODUCTION_FIT_KWARGS, context_names=CONTEXT_NAMES)
    assert_production_balancing(fit_kwargs, where=f'{MODEL_NAME}/{key}')
    sp.BASE_DATA_PATH = fits_dir()
    out_dir = os.path.join(fits_dir(), key, MODEL_DIR)
    os.makedirs(out_dir, exist_ok=True)
    print(f'[{MODEL_NAME}] {key} shard {shard}/{n_shards}: X {X.shape} | {len(units)} labelled units | {len(targets)} targets', flush=True)

    def fit(Xa, pi, t, prefix):
        with contextlib.redirect_stdout(io.StringIO()):
            ps, fgs = prepare_features_for_glm(pi)
            assert int(fgs.sum()) == Xa.shape[1], 'feature_group_size mismatch'
            _, res, _, _ = sp.fit_glm_single_session(Xa, Y[:, [t]], meta, fgs, ps, key, MODEL_DIR, model_dir='.',
                                                      model_prefix=prefix, **fit_kwargs)
        assert np.array_equal(res['combined_test_mask'], big['combined_test_mask']), 'scored on different test trials'
        return res

    t00 = time.time()
    for t in targets:
        t = int(t)
        f_out = os.path.join(out_dir, f'target_u{t}.pkl')
        if skip_existing and os.path.exists(f_out):
            continue
        t0 = time.time()
        pos = int(np.where(units == t)[0][0])
        keep = units != t
        if depth is not None:
            keep &= ~(np.abs(depth - depth[pos]) < MIN_DIST_UM)
        src = np.where(keep)[0]
        base = fit(X, dict(pinfo), t, f'sn_base_u{t}')
        r = dict(probe=key, neuron_idx=t, sources=units[src], n_excluded_near=int((units != t).sum() - len(src)),
                 fde_base=float(np.ravel(base['test_frac_dev'])[0]), fde_base_bigbatch=float(big['test_frac_dev'][t]),
                 fde_base_ctx={c: float(np.ravel(base['test_frac_dev_per_ctx'][c])[0]) for c in CONTEXT_NAMES})
        if len(src):
            pi = dict(pinfo)
            for k, s in enumerate(src):
                pi[f'cpl_u{units[s]}'] = {'start': n_base + k * n_b, 'end': n_base + (k + 1) * n_b,
                                          'names': [f'cpl_u{units[s]}_lag{b}' for b in range(n_b)]}
            full = fit(np.hstack([X, L[:, src, :].reshape(len(X), -1)]), pi, t, f'sn_full_u{t}')
            r.update(W=np.asarray(full['weights'])[n_base:, 0].reshape(len(src), n_b).astype(np.float32),
                     fde_full=float(np.ravel(full['test_frac_dev'])[0]),
                     fde_full_ctx={c: float(np.ravel(full['test_frac_dev_per_ctx'][c])[0]) for c in CONTEXT_NAMES})
        r['seconds'] = time.time() - t0
        with open(f_out, 'wb') as f:
            pickle.dump(r, f)
        print(f'  u{t}: {len(src)} sources | base {r["fde_base"]:.3f} (big batch {r["fde_base_bigbatch"]:.3f}) | '
              f'gain {r.get("fde_full", np.nan) - r["fde_base"]:+.4f} | sources kept by the lasso '
              f'{int((np.linalg.norm(r["W"], axis=1) > 1e-6).sum()) if "W" in r else 0}/{len(src)} | {r["seconds"]:.0f} s', flush=True)
    print(f'[{MODEL_NAME}] {key} shard {shard}/{n_shards} done in {(time.time() - t00) / 60:.1f} min', flush=True)


def collect():
    lab = load_labels().set_index(['probe', 'neuron_idx'])
    edges, targets = [], []
    for key in sorted(os.listdir(fits_dir())):
        d = os.path.join(fits_dir(), key, MODEL_DIR)
        if not os.path.isdir(d):
            continue
        dp = os.path.join(DEPTHS, f'{key}.npy')
        depth = np.load(dp) if os.path.exists(dp) else None
        for fn in sorted(f for f in os.listdir(d) if f.startswith('target_u')):
            with open(os.path.join(d, fn), 'rb') as f:
                r = pickle.load(f)
            t = r['neuron_idx']
            targets.append(dict(probe=key, target=t, cls=lab.cls[(key, t)], snCCGP=lab.snCCGP[(key, t)], n_src=len(r['sources']),
                                fde_base=r['fde_base'], fde_base_bigbatch=r['fde_base_bigbatch'], fde_full=r.get('fde_full', np.nan),
                                seconds=r['seconds']))
            if 'W' in r:
                for s, w in zip(r['sources'], r['W']):
                    edges.append(dict(probe=key, target=t, source=int(s), cls_t=lab.cls[(key, t)], cls_s=lab.cls[(key, int(s))],
                                      snCCGP_t=lab.snCCGP[(key, t)], snCCGP_s=lab.snCCGP[(key, int(s))],
                                      w_norm=float(np.linalg.norm(w)), w_sum=float(w.sum()),
                                      dist=np.nan if depth is None else float(abs(depth[t] - depth[int(s)]))))
    out = os.path.join(C.RESULTS_DIR, 'single_neuron_coupling')
    os.makedirs(out, exist_ok=True)
    E, T = pd.DataFrame(edges), pd.DataFrame(targets)
    for df in (E, T):
        df['monkey'] = np.where(df.probe.str.startswith('Ya_'), 'Y', 'S')
    E.to_pickle(os.path.join(out, 'edges.pkl'))
    T.to_pickle(os.path.join(out, 'targets.pkl'))
    print(f'collected {len(T)} targets, {len(E):,} target-source edges from {T.probe.nunique()} probes -> {out}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--probe-key', default=None)
    ap.add_argument('--shard', nargs=2, type=int, default=[0, 1], metavar=('K', 'N'))
    ap.add_argument('--all', action='store_true')
    ap.add_argument('--collect', action='store_true')
    ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--tf-threads', type=int, default=2)
    ap.add_argument('--no-skip', action='store_true')
    a = ap.parse_args()

    if a.collect:
        return collect()
    if a.probe_key:
        return run_shard(a.probe_key, a.shard[0], a.shard[1], not a.no_skip, a.tf_threads)
    if not a.all:
        ap.error('give --probe-key, --all or --collect')

    n = load_labels().groupby('probe').size()
    n = n[n >= 2].sort_values(ascending=False)                          # a target needs at least one other labelled unit
    jobs = [(k, s, int(np.ceil(v / SHARD_SIZE))) for k, v in n.items() for s in range(int(np.ceil(v / SHARD_SIZE)))]
    log_dir = os.path.join(FEF_V2, 'logs', MODEL_NAME)
    os.makedirs(log_dir, exist_ok=True)
    print(f'{MODEL_NAME}: {len(n)} probes, {int(n.sum())} targets, {len(jobs)} shards | {a.workers} workers x {a.tf_threads} threads | logs {log_dir}', flush=True)

    def work(job):
        key, s, ns = job
        cmd = [sys.executable, os.path.abspath(__file__), '--probe-key', key, '--shard', str(s), str(ns), '--tf-threads', str(a.tf_threads)]
        cmd += ['--no-skip'] if a.no_skip else []
        env = dict(os.environ, OMP_NUM_THREADS=str(a.tf_threads), VECLIB_MAXIMUM_THREADS=str(a.tf_threads))
        with open(os.path.join(log_dir, f'{key}_s{s}.log'), 'w') as f:
            rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env).returncode
        print(f'  {key} shard {s}/{ns}: rc={rc}', flush=True)
        return job, rc

    with ThreadPoolExecutor(a.workers) as ex:
        done = list(ex.map(work, jobs))
    print('FAILED:', [j for j, rc in done if rc] or 'none', flush=True)
    collect()


if __name__ == '__main__':
    main()
