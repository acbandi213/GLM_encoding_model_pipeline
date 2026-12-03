#!/usr/bin/env python
"""
fig6b_refit.py
==============
Stage 2 of plan analysis 0.4 — the *decisive* train-side trial-matched refit.

Stage 1 (already in the notebook, §2.4) held the fitted ICG model fixed and only
subsampled the EVALUATION frames to the paired priming session's test counts.
That controls the noise of the FDE estimate but not the thing that actually
drives the recruited/suppressed asymmetry: ICG models are fit on 2.3-18x more
training data than their paired priming models, so ICG weights are simply better
estimated and more neurons clear the responsiveness threshold.

Stage 2 removes that advantage at the source: refit glm_vacant_conflict_only on
ICG *training* trials subsampled to the paired priming session's per-context
TRAIN frame counts, then score on the ORIGINAL stored test masks. Test data,
neurons, hyperparameters and the context filter are all held identical to the
stored fit; only the amount of training data changes.

Under the data-starvation null the recruited (18%) vs suppressed (8%) asymmetry
should collapse toward symmetry. If recruitment survives, the asymmetry is a
property of the neurons, not of the trial budget.

Usage
-----
    python fig6b_refit.py --list                    # enumerate jobs
    python fig6b_refit.py --job 7                   # run one (pair, draw)
    python fig6b_refit.py --all --workers 12        # run everything in parallel

Each job writes fig6b_cache/refit/<mouse>_<vac_date>_draw<k>.pkl and is skipped
if that file already exists, so the sweep is resumable.
"""

import argparse
import os
import pickle
import sys
import time
import traceback

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import fig6b_helpers as fh
from core.session_pipeline import (
    open_glm_stacked_data,
    prepare_features_for_glm,
)
from core import glm_class
from core.glm_class import make_prediction, deviance

CONTEXTS = (1, 2)
N_DRAWS = 3
REFIT_DIR = os.path.join(fh.CACHE_DIR, 'refit')
os.makedirs(REFIT_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# Train-count targets
# ---------------------------------------------------------------------------

def priming_train_targets(mouse, prim_date):
    """Per-context TRAIN frame counts of the paired priming fit.

    Three priming sessions (KO-5-1L 2026-04-01, 2026-04-02, 2026-04-30) were fit
    on a single context — the pipeline skipped the other for insufficient
    balanced trials. ICG needs both contexts to have an RPI at all, so for those
    the missing context inherits the mean per-fitted-context budget. Flagged via
    the returned `partial` so the notebook can report with and without them.
    """
    pr = fh.load_full(mouse, prim_date, 'priming_uni')
    tm = pr.get('train_masks', {})
    have = {c: int(np.asarray(tm[c]).sum()) for c in CONTEXTS if c in tm}
    partial = len(have) < len(CONTEXTS)
    fill = int(np.mean(list(have.values()))) if have else 0
    return {c: have.get(c, fill) for c in CONTEXTS}, partial


def subsample_train_rows(trial_id, train_mask, target_frames, rng):
    """Whole trials drawn (without replacement) from the stored train mask
    until the frame budget is met. Returns row indices into the context-filtered
    frame array. Trial-level so within-trial temporal structure is preserved,
    matching how the pipeline splits data."""
    rows = np.flatnonzero(train_mask)
    if target_frames >= len(rows):
        return rows
    tids = trial_id[rows]
    uniq = np.unique(tids)
    uniq = uniq[rng.permutation(len(uniq))]
    take, count = [], 0
    for t in uniq:
        rt = rows[tids == t]
        take.append(rt)
        count += len(rt)
        if count >= target_frames:
            break
    return np.concatenate(take)


# ---------------------------------------------------------------------------
# The refit
# ---------------------------------------------------------------------------

def refit_session(mouse, prim_date, vac_date, draw=0, verbose=True):
    """Refit ICG on a train-count-matched subsample; score on the STORED test
    masks so the result is directly comparable to the stored full fit."""
    t0 = time.time()
    vc = fh.load_full(mouse, vac_date, 'vacant_co')
    targets, partial = priming_train_targets(mouse, prim_date)

    X, Y, metadata, _, pred_info, _ = open_glm_stacked_data(
        mouse, vac_date, print_summary=False)
    keep = np.isin(metadata['context'], CONTEXTS)
    X = np.asarray(X)[keep]
    Y = np.asarray(Y)[keep]
    metadata = {k: np.asarray(v)[keep] for k, v in metadata.items()}
    pred_info_split, feature_group_size = prepare_features_for_glm(pred_info)

    n_frames = X.shape[0]
    if len(np.asarray(vc['train_masks'][CONTEXTS[0]])) != n_frames:
        raise ValueError(f'{mouse}/{vac_date}: stored masks length '
                         f'{len(vc["train_masks"][CONTEXTS[0]])} != {n_frames} '
                         f'context-filtered frames')

    rng = np.random.default_rng(1000 * (draw + 1) + abs(hash((mouse, vac_date))) % 997)

    sub_rows, per_ctx = [], {}
    for c in CONTEXTS:
        tm = np.asarray(vc['train_masks'][c], bool)
        r = subsample_train_rows(metadata['trial_id'], tm, targets[c], rng)
        sub_rows.append(r)
        per_ctx[c] = dict(target=targets[c], used=len(r), full=int(tm.sum()))
    train_rows = np.sort(np.concatenate(sub_rows))

    if verbose:
        print(f'  train frames: ' + '  '.join(
            f'ctx{c} {per_ctx[c]["used"]}/{per_ctx[c]["full"]} (target {per_ctx[c]["target"]})'
            for c in CONTEXTS) + f'  | total {len(train_rows)}', flush=True)

    X_train = X[train_rows]
    Y_train = Y[train_rows]

    # Identical hyperparameters to core.session_pipeline.fit_glm_single_session.
    model_cv = glm_class.GLM_CV(
        n_folds=3,
        auto_split=True,
        split_by_group=True,
        skip_final_fold=True,
        activation='exp',
        loss_type='poisson',
        regularization='group_lasso',
        lambda_series=10.0 ** np.linspace(-1, -5, 5),
        l1_ratio=0.95,
        smooth_strength=0.1,
        optimizer='adam',
        learning_rate=1e-3,
        max_iter_per_lambda=5000,
        convergence_tol=1e-5,
    )
    model_cv.fit(X_train, Y_train,
                 feature_group_size=feature_group_size,
                 group_idx=metadata['trial_id'][train_rows],
                 verbose=False)
    model_cv.select_model(se_fraction=0., make_fig=False)

    w = model_cv.selected_w
    w0 = model_cv.selected_w0.flatten()

    # ── Score on the ORIGINAL stored test masks (pipeline conventions) ──────
    def _score(mask):
        Xt, Yt = X[mask], Y[mask]
        fd, _, _ = deviance(make_prediction(Xt, w, w0, activation='exp'), Yt)
        return np.maximum(fd, 0.0)

    combined_test = np.asarray(vc['combined_test_mask'], bool)
    out = dict(
        mouse=mouse, prim_date=prim_date, vac_date=vac_date, draw=draw,
        partial_priming=partial, per_ctx_train=per_ctx,
        n_train_frames=int(len(train_rows)),
        n_train_frames_full=int(np.asarray(vc['combined_train_mask']).sum()),
        test_frac_dev=_score(combined_test),
        test_frac_dev_per_ctx={c: _score(np.asarray(vc['test_masks'][c], bool))
                               for c in CONTEXTS},
        cv_frac_dev=np.maximum(model_cv.selected_frac_dev_expl_cv, 0.0),
        stored_test_frac_dev=np.asarray(vc['test_frac_dev'], float),
        stored_test_frac_dev_per_ctx={c: np.asarray(vc['test_frac_dev_per_ctx'][c], float)
                                      for c in CONTEXTS},
        weights=np.asarray(w), w0=np.asarray(w0),
        elapsed_min=(time.time() - t0) / 60.0,
    )
    if verbose:
        print(f'  refit FDE median {np.median(out["test_frac_dev"]):.4f} '
              f'(stored {np.median(out["stored_test_frac_dev"]):.4f}) | '
              f'responsive {int((out["test_frac_dev"] > fh.RESP_THRESHOLD).sum())}/'
              f'{len(out["test_frac_dev"])} '
              f'(stored {int((out["stored_test_frac_dev"] > fh.RESP_THRESHOLD).sum())}) | '
              f'{out["elapsed_min"]:.1f} min', flush=True)
    return out


# ---------------------------------------------------------------------------
# Job runner
# ---------------------------------------------------------------------------

def jobs():
    return [(m, p, v, d) for (m, p, v) in fh.paired_sessions()
            for d in range(N_DRAWS)]


def job_path(mouse, vac_date, draw):
    return os.path.join(REFIT_DIR, f'{mouse}_{vac_date}_draw{draw}.pkl')


def run_job(i, force=False):
    m, p, v, d = jobs()[i]
    path = job_path(m, v, d)
    if os.path.exists(path) and not force:
        print(f'[{i:2d}] SKIP {m}/{v} draw{d} (exists)', flush=True)
        return path
    print(f'[{i:2d}] START {m}/{v} draw{d}', flush=True)
    try:
        res = refit_session(m, p, v, draw=d)
        with open(path, 'wb') as f:
            pickle.dump(res, f)
        print(f'[{i:2d}] DONE  {m}/{v} draw{d}', flush=True)
        return path
    except Exception as e:
        print(f'[{i:2d}] FAIL  {m}/{v} draw{d}: {e}', flush=True)
        traceback.print_exc()
        return None


def load_refits():
    """Every completed refit as a list of dicts."""
    out = []
    for m, p, v, d in jobs():
        path = job_path(m, v, d)
        if os.path.exists(path):
            with open(path, 'rb') as f:
                out.append(pickle.load(f))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--list', action='store_true')
    ap.add_argument('--job', type=int, default=None)
    ap.add_argument('--all', action='store_true')
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--force', action='store_true')
    args = ap.parse_args()

    J = jobs()
    if args.list:
        for i, (m, p, v, d) in enumerate(J):
            done = 'done' if os.path.exists(job_path(m, v, d)) else '    '
            print(f'{i:3d} [{done}] {m}  {p} -> {v}  draw{d}')
        return
    if args.job is not None:
        run_job(args.job, force=args.force)
        return
    if args.all:
        # One process per job: numpy/BLAS is pinned to a single thread by the
        # caller so the parallelism is across jobs, not inside them.
        from concurrent.futures import ProcessPoolExecutor
        todo = [i for i in range(len(J))
                if args.force or not os.path.exists(job_path(J[i][0], J[i][2], J[i][3]))]
        print(f'{len(todo)} jobs to run on {args.workers} workers', flush=True)
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            list(ex.map(run_job, todo))
        print('ALL REFITS COMPLETE', flush=True)


if __name__ == '__main__':
    main()


# ---------------------------------------------------------------------------
# Taxonomy under the train-matched refit
# ---------------------------------------------------------------------------

def taxonomy_table():
    """Per-(pair, draw) recruited / suppressed / both fractions under the
    train-matched refit, alongside the stored full-train values on the same
    neurons. Priming responsiveness is untouched — only the ICG side is refit —
    so any change in the asymmetry is attributable to the ICG trial budget."""
    import pandas as pd
    uni = fh.neuron_table('priming_uni')
    rows = []
    for r in load_refits():
        m, p, v = r['mouse'], r['prim_date'], r['vac_date']
        u = uni[(uni.mouse == m) & (uni.date == p)].set_index('neuron_idx')
        n = min(len(u), len(r['test_frac_dev']))
        resp_uni = (u['fde'].to_numpy()[:n] > fh.RESP_THRESHOLD)
        resp_icg_full = (r['stored_test_frac_dev'][:n] > fh.RESP_THRESHOLD)
        resp_icg_mtch = (r['test_frac_dev'][:n] > fh.RESP_THRESHOLD)

        def tax(resp_icg):
            return dict(recruited=float((~resp_uni & resp_icg).mean()),
                        suppressed=float((resp_uni & ~resp_icg).mean()),
                        both=float((resp_uni & resp_icg).mean()),
                        n_resp_icg=int(resp_icg.sum()))

        f, mt = tax(resp_icg_full), tax(resp_icg_mtch)

        # rule-dependent fraction among ICG-responsive neurons, both fits
        def cd_frac(fde_ctx, resp_icg):
            a = fde_ctx[1][:n]; b = fde_ctx[2][:n]
            rpi = (a - b) / (a + b + 1e-8)
            return (float(np.mean(np.abs(rpi[resp_icg]) >= fh.CD_THRESH))
                    if resp_icg.sum() else np.nan)

        rows.append(dict(
            mouse=m, prim_date=p, vac_date=v, draw=r['draw'],
            partial_priming=r['partial_priming'], n_neurons=n,
            n_train_matched=r['n_train_frames'], n_train_full=r['n_train_frames_full'],
            train_ratio=r['n_train_frames_full'] / max(r['n_train_frames'], 1),
            resp_uni=float(resp_uni.mean()),
            recruited_full=f['recruited'], suppressed_full=f['suppressed'],
            both_full=f['both'], n_resp_icg_full=f['n_resp_icg'],
            recruited_matched=mt['recruited'], suppressed_matched=mt['suppressed'],
            both_matched=mt['both'], n_resp_icg_matched=mt['n_resp_icg'],
            cd_frac_full=cd_frac(r['stored_test_frac_dev_per_ctx'], resp_icg_full),
            cd_frac_matched=cd_frac(r['test_frac_dev_per_ctx'], resp_icg_mtch),
            fde_median_full=float(np.median(r['stored_test_frac_dev'][:n])),
            fde_median_matched=float(np.median(r['test_frac_dev'][:n])),
            elapsed_min=r['elapsed_min'],
        ))
    df = pd.DataFrame(rows)
    for tag in ('full', 'matched'):
        df[f'asym_{tag}'] = df[f'recruited_{tag}'] - df[f'suppressed_{tag}']
    return df
