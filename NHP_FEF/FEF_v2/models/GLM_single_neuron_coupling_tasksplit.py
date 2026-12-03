#!/usr/bin/env python
"""
GLM_single_neuron_coupling_tasksplit.py
=======================================
Task-specific single-neuron coupling for macaque FEF (successor of GLM_single_neuron_coupling.py).

Why.  FEF TD units reverse their preferred hemifield between saccades and pursuit, so in a model with ONE coupling weight per
pair "same-side TD" / "opposite-side TD" do not exist (every TI-TD pair is same-side in one task and opposite in the other).
Here every source unit gets TWO predictors — its lagged spike train masked to saccade frames and masked to pursuit frames —
so each pair has one coupling weight PER TASK, and side congruence is defined inside that task.  That gives the same five
source categories as the mouse figure: same-/opposite-side TI, same-/opposite-side TD, control.

Design (per probe = one hemisphere)
-----------------------------------
Targets : every labelled Direction-class unit (TI / Int / TD), fitted ALONE, raw spike counts, Poisson, 40-ms bins.
Sources : every OTHER labelled unit on the probe + CONTROL units (responsive FDE > 0.05, QC-passed, NOT in the Direction
          group, matched to the probe's TI units on base FDE); never the target itself; none within 100 um of it.
Predictor: source spike train x 4 causal raised-cosine lags (12 bins), then masked per task and z-scored inside the mask;
          one group-lasso group per (source, task).
Fits    : full = [task design | all (source, task) groups], PRODUCTION_FIT_KWARGS, same held-out trials as GLM_base
          (asserted).  The same-regime single-unit base fit is reused from GLM_single_neuron_coupling_results.
Readout : coupling weights target x source x task (signed sum and group norm of the 4 lag weights).  No lesion fits.

Outputs  ({RESULTS_DIR}/fits/{probe}/GLM_single_neuron_coupling_tasksplit_results/target_u{unit}.pkl;
          --collect -> {RESULTS_DIR}/single_neuron_coupling/edges_tasksplit.pkl, targets_tasksplit.pkl)

Usage
-----
python models/GLM_single_neuron_coupling_tasksplit.py --all --workers 12 --tf-threads 2
python models/GLM_single_neuron_coupling_tasksplit.py --collect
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
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
import GLM_single_neuron_coupling as SN                                   # noqa: E402  (labels, lag features, paths)
from GLM_single_neuron_coupling import C, stacking, PRODUCTION_FIT_KWARGS, assert_production_balancing, fits_dir  # noqa: E402

MODEL_NAME, MODEL_DIR = 'GLM_single_neuron_coupling_tasksplit', 'GLM_single_neuron_coupling_tasksplit_results'
OUT_DIR = os.path.join(C.RESULTS_DIR, 'single_neuron_coupling')
CONTROL_CSV = os.path.join(OUT_DIR, 'control_units.csv')
TASKS = [(C.CTX_SACCADE, 'sac'), (C.CTX_PURSUIT, 'pur')]
MAX_CONTROL = 30


def build_control_table():
    """Control units per probe: responsive, QC-passed, outside the Direction group, FDE-matched to the probe's TI units."""
    import analysis.glm_classes as GC
    lab = SN.load_labels()
    les = GC.load_fef_table(C.RESULTS_DIR, verbose=False)
    rows = []
    for key, g in les.groupby('unit_key'):
        L = lab[lab.probe == key]
        if len(L) < 2:
            continue
        fde = g.set_index('neuron_idx').test_frac_dev
        pool = list(np.setdiff1d(g.neuron_idx.values[(g.test_frac_dev.values > 0.05) & g.pass_qc.values.astype(bool)], L.neuron_idx.values))
        ref = L.neuron_idx.values[L.cls.values == 'TI'] if (L.cls == 'TI').any() else L.neuron_idx.values
        n = min(MAX_CONTROL, max((L.cls == 'TI').sum(), (L.cls == 'TD').sum()), len(pool))
        rng = np.random.default_rng(zlib.crc32(key.encode()))
        for v in np.sort(fde.loc[rng.choice(ref, size=min(n, len(ref)), replace=len(ref) < n)].values)[::-1][:n]:
            j = min(pool, key=lambda i: abs(fde.loc[i] - v))
            rows.append(dict(probe=key, neuron_idx=int(j), fde=float(fde.loc[j])))
            pool.remove(j)
    os.makedirs(OUT_DIR, exist_ok=True)
    t = pd.DataFrame(rows)
    t.to_csv(CONTROL_CSV, index=False)
    return t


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

    lab = SN.load_labels()
    lab = lab[lab.probe == key].sort_values('neuron_idx')
    labelled = lab.neuron_idx.values.astype(int)
    ctl = pd.read_csv(CONTROL_CSV)
    ctl = np.sort(ctl.neuron_idx.values[ctl.probe.values == key].astype(int))
    units = np.concatenate([labelled, ctl])
    is_ctl = np.r_[np.zeros(len(labelled), bool), np.ones(len(ctl), bool)]
    targets = labelled[shard::n_shards]
    dp = os.path.join(SN.DEPTHS, f'{key}.npy')
    depth = np.load(dp)[units] if os.path.exists(dp) else None

    stack = stacking.load_probe_stack(key)
    X, Y, meta = stack['X'], stack['Y'], stack['metadata']
    mask = np.isin(meta['context'], PRODUCTION_FIT_KWARGS['contexts'])
    X, Y = X[mask], Y[mask]
    meta = {k: v[mask] for k, v in meta.items()}
    pinfo, n_base = stack['predictor_info'], X.shape[1]
    with open(os.path.join(fits_dir(), key, 'GLM_base_results', 'glm_base_full.pkl'), 'rb') as f:
        big = pickle.load(f)
    assert Y.shape[1] == len(big['test_frac_dev']) and units.max() < Y.shape[1], 'unit indexing mismatch'

    L = SN.lag_features(Y[:, units].astype(np.float32))                    # frames x units x 4
    n_b = L.shape[2]
    LT = np.zeros((L.shape[0], L.shape[1], len(TASKS), n_b), np.float32)   # masked per task, z-scored inside the mask
    for ti, (code, _) in enumerate(TASKS):
        f = meta['context'] == code
        blk = L[f]
        sd = blk.std(0, keepdims=True)
        sd[sd == 0] = 1.0
        LT[f, :, ti, :] = (blk - blk.mean(0, keepdims=True)) / sd
    del L

    fit_kwargs = dict(PRODUCTION_FIT_KWARGS, context_names=SN.CONTEXT_NAMES)
    assert_production_balancing(fit_kwargs, where=f'{MODEL_NAME}/{key}')
    sp.BASE_DATA_PATH = fits_dir()
    out_dir = os.path.join(fits_dir(), key, MODEL_DIR)
    os.makedirs(out_dir, exist_ok=True)
    print(f'[{MODEL_NAME}] {key} shard {shard}/{n_shards}: X {X.shape} | {len(labelled)} labelled + {len(ctl)} control units | {len(targets)} targets', flush=True)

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
            keep &= ~(np.abs(depth - depth[pos]) < SN.MIN_DIST_UM)
        src = np.where(keep)[0]
        old = os.path.join(fits_dir(), key, SN.MODEL_DIR, f'target_u{t}.pkl')      # same-regime single-unit base from the first run
        if os.path.exists(old):
            with open(old, 'rb') as f:
                o = pickle.load(f)
            fde_base, fde_base_ctx = o['fde_base'], o['fde_base_ctx']
        else:
            b = fit(X, dict(pinfo), t, f'sn_base_u{t}')
            fde_base = float(np.ravel(b['test_frac_dev'])[0])
            fde_base_ctx = {c: float(np.ravel(b['test_frac_dev_per_ctx'][c])[0]) for c in SN.CONTEXT_NAMES}
        pi = dict(pinfo)
        for k, s in enumerate(src):
            for ti, (_, tag) in enumerate(TASKS):
                a = n_base + (k * len(TASKS) + ti) * n_b
                pi[f'cpl_u{units[s]}_{tag}'] = {'start': a, 'end': a + n_b, 'names': [f'cpl_u{units[s]}_{tag}_lag{q}' for q in range(n_b)]}
        full = fit(np.hstack([X, LT[:, src].reshape(len(X), -1)]), pi, t, f'sn_ts_u{t}')
        r = dict(probe=key, neuron_idx=t, sources=units[src], source_is_control=is_ctl[src], tasks=[tag for _, tag in TASKS],
                 W=np.asarray(full['weights'])[n_base:, 0].reshape(len(src), len(TASKS), n_b).astype(np.float32),
                 fde_base=fde_base, fde_base_ctx=fde_base_ctx, fde_full=float(np.ravel(full['test_frac_dev'])[0]),
                 fde_full_ctx={c: float(np.ravel(full['test_frac_dev_per_ctx'][c])[0]) for c in SN.CONTEXT_NAMES},
                 seconds=time.time() - t0)
        with open(f_out, 'wb') as f:
            pickle.dump(r, f)
        print(f'  u{t}: {len(src)} sources ({int(is_ctl[src].sum())} control) | base {fde_base:.3f} | gain {r["fde_full"] - fde_base:+.4f} | {r["seconds"]:.0f} s', flush=True)
    print(f'[{MODEL_NAME}] {key} shard {shard}/{n_shards} done in {(time.time() - t00) / 60:.1f} min', flush=True)


def collect():
    lab = SN.load_labels().set_index(['probe', 'neuron_idx'])
    edges, targets = [], []
    for key in sorted(os.listdir(fits_dir())):
        d = os.path.join(fits_dir(), key, MODEL_DIR)
        if not os.path.isdir(d):
            continue
        dp = os.path.join(SN.DEPTHS, f'{key}.npy')
        depth = np.load(dp) if os.path.exists(dp) else None
        for fn in sorted(f for f in os.listdir(d) if f.startswith('target_u')):
            with open(os.path.join(d, fn), 'rb') as f:
                r = pickle.load(f)
            t = r['neuron_idx']
            targets.append(dict(probe=key, target=t, cls=lab.cls[(key, t)], snCCGP=lab.snCCGP[(key, t)], n_src=len(r['sources']),
                                fde_base=r['fde_base'], fde_full=r['fde_full'], seconds=r['seconds']))
            for s, c, W in zip(r['sources'], r['source_is_control'], r['W']):
                for ti, tag in enumerate(r['tasks']):
                    edges.append(dict(probe=key, target=t, source=int(s), task=tag, cls_t=lab.cls[(key, t)],
                                      cls_s='CTL' if c else lab.cls[(key, int(s))], w_sum=float(W[ti].sum()), w_norm=float(np.linalg.norm(W[ti])),
                                      dist=np.nan if depth is None else float(abs(depth[t] - depth[int(s)]))))
    E, T = pd.DataFrame(edges), pd.DataFrame(targets)
    for df in (E, T):
        df['monkey'] = np.where(df.probe.str.startswith('Ya_'), 'Y', 'S')
    E.to_pickle(os.path.join(OUT_DIR, 'edges_tasksplit.pkl'))
    T.to_pickle(os.path.join(OUT_DIR, 'targets_tasksplit.pkl'))
    print(f'collected {len(T)} targets, {len(E):,} target-source-task weights from {T.probe.nunique()} probes -> {OUT_DIR}')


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

    ctl = build_control_table()
    n = SN.load_labels().groupby('probe').size()
    n = n[n >= 2].sort_values(ascending=False)
    jobs = [(k, s, int(np.ceil(v / SN.SHARD_SIZE))) for k, v in n.items() for s in range(int(np.ceil(v / SN.SHARD_SIZE)))]
    log_dir = os.path.join(SN.FEF_V2, 'logs', MODEL_NAME)
    os.makedirs(log_dir, exist_ok=True)
    print(f'{MODEL_NAME}: {len(n)} probes, {int(n.sum())} targets, {len(jobs)} shards | control units {len(ctl)} on {ctl.probe.nunique()} probes | '
          f'{a.workers} workers x {a.tf_threads} threads | logs {log_dir}', flush=True)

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
