"""
WP3c — time-resolved cross-task generalization ("WHEN is the code shared?").

Approved plan (Akhil, 2026-08-11). Per probe, from the verified binned counts
(-400..+400 ms, 25 ms bins):

  1. TIME-RESOLVED DECODING (hemifield + 8-way): linear SVM at each bin
     (fixed C=1e-3, the plateau found in WP3's grid diagnosis). Within-task
     numbers come from a stratified 50/50 split (train half / test half —
     never the training trials); cross-task tests use ALL other-task trials.
     One fit per train bin serves every test bin, giving both the accuracy
     curves (diagonal) and the CROSS-TEMPORAL matrices (train t x test t').
  2. CD-AXIS ALIGNMENT THROUGH TIME: hemifield axis per bin per task;
     cross-task cosine matrix cos(w_s(t), w_p(t')); corrected diagonal via
     the DGI construction (half-split axes both sides, Fisher-z, 25 splits,
     floor 0.2).
  3. CI vs CD SUBPOPULATIONS over time: corrected alignment diagonal on
     unit-count-matched class subsets (secondary arm, >=6 each).
  4. PURSUIT STEADY-STATE CHECK (the owed WP2/WP3 robustness item): the
     pursuit direction-label window is 100-400 ms after onset while the spike
     window was +/-50 ms; here we decode train-sac(+/-50) -> test-pur
     STEADY-STATE (100-400 ms average) and compute a steady-state-window DGI,
     so the window asymmetry is answered with numbers, not assumption.

Empirical nulls: 20 label shuffles at the movement-onset bin per direction
(chance is flat in time; the null band is reused across bins).

Parallelized over probes (multiprocessing). Outputs:
  results/WP3c_timeresolved.npz    per-probe arrays (curves, matrices,
                                   alignment, subpop diagonals) + metadata
  results/WP3c_summary.json        aggregates + steady-state numbers + S8

    python scripts/wp3c_timeresolved.py
"""
from __future__ import annotations

import csv
import glob
import json
import os
import sys
from multiprocessing import Pool

import numpy as np
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from fef import config as C                      # noqa: E402
from fef.readout import tuning as T              # noqa: E402

BINDIR = os.path.join(C.RESULTS_DIR, 'epochs_binned')
EPOCHDIR = os.path.join(C.RESULTS_DIR, 'epochs')
REL_CSV = os.path.join(C.RESULTS_DIR, 'WP1', 'task_relevance.csv')
CLS_CSV = os.path.join(C.RESULTS_DIR, 'WP2', 'dgi_classes.csv')
OUT_NPZ = os.path.join(ROOT, 'results', 'WP3c_timeresolved.npz')
OUT_JSON = os.path.join(ROOT, 'results', 'WP3c_summary.json')

RIGHT, LEFT = {7, 0, 1}, {3, 4, 5}
N_BINS = 32
ONSET_BIN = 16               # [0, 25) ms
WIN_BINS = (14, 18)          # [-50, +50) ms
STEADY_BINS = (20, 32)       # [100, 400) ms after pursuit onset
SVC_C = 1e-3
N_SPLITS_ALIGN = 25
ALIGN_FLOOR = 0.2
N_PERM = 20
SEED = 0
N_WORKERS = 12


def hemi_labels(dirs8):
    lab = np.full(dirs8.size, -1)
    lab[np.isin(dirs8, list(RIGHT))] = 1
    lab[np.isin(dirs8, list(LEFT))] = 0
    return lab


def axes_per_bin(X, lab):
    """Hemifield CD axis at every bin: (bins, units), L2-normalized rows."""
    W = (X[lab == 1].mean(0) - X[lab == 0].mean(0)).T        # bins x units
    n = np.linalg.norm(W, axis=1, keepdims=True)
    return W / np.where(n > 1e-12, n, 1.0)


def fisher_mean_arr(v, axis=0):
    v = np.clip(np.asarray(v, float), -0.999999, 0.999999)
    with np.errstate(invalid='ignore'):
        return np.tanh(np.nanmean(np.arctanh(v), axis=axis))


def balanced_halves(lab, rng):
    i1, i0 = np.flatnonzero(lab == 1), np.flatnonzero(lab == 0)
    h1, h0 = rng.permutation(i1), rng.permutation(i0)
    a = np.concatenate([h1[:len(h1) // 2], h0[:len(h0) // 2]])
    b = np.concatenate([h1[len(h1) // 2:], h0[len(h0) // 2:]])
    return a, b


def align_through_time(Xs, ls, Xp, lp, rng, n_splits=N_SPLITS_ALIGN):
    """Raw cross matrix + corrected diagonal, DGI construction per bin."""
    rel_s, rel_p, cross_diag, cross_mat = [], [], [], []
    for _ in range(n_splits):
        aS, bS = balanced_halves(ls, rng)
        aP, bP = balanced_halves(lp, rng)
        Ws = [axes_per_bin(Xs[aS], ls[aS]), axes_per_bin(Xs[bS], ls[bS])]
        Wp = [axes_per_bin(Xp[aP], lp[aP]), axes_per_bin(Xp[bP], lp[bP])]
        rel_s.append(np.sum(Ws[0] * Ws[1], axis=1))
        rel_p.append(np.sum(Wp[0] * Wp[1], axis=1))
        cd = [np.sum(Ws[i] * Wp[j], axis=1) for i in (0, 1) for j in (0, 1)]
        cross_diag.append(fisher_mean_arr(np.stack(cd), axis=0))
        cross_mat.append(fisher_mean_arr(np.stack(
            [Ws[i] @ Wp[j].T for i in (0, 1) for j in (0, 1)]), axis=0))
    rs = fisher_mean_arr(np.stack(rel_s), axis=0)
    rp = fisher_mean_arr(np.stack(rel_p), axis=0)
    cd = fisher_mean_arr(np.stack(cross_diag), axis=0)
    cm = fisher_mean_arr(np.stack(cross_mat), axis=0)
    usable = (rs >= ALIGN_FLOOR) & (rp >= ALIGN_FLOOR)
    with np.errstate(invalid='ignore'):
        corr = np.where(usable, cd / np.sqrt(rs * rp), np.nan)
    return dict(rel_s=rs, rel_p=rp, cross_diag=cd, cross_mat=cm,
                corrected_diag=corr, usable=usable)


def worker(fname):
    from sklearn.svm import LinearSVC
    try:
        b = np.load(os.path.join(BINDIR, fname), allow_pickle=True)
        ep = np.load(os.path.join(EPOCHDIR, fname), allow_pickle=True)
        sess, probe, mk = str(b['sess_name']), str(b['probe']), str(b['monkey'])
        rng = np.random.default_rng(SEED)
        ctx = ep['trial_context']
        kept = ~ep['trial_truncated'].astype(bool)
        ang = ep['trial_movement_direction']
        ok = kept & np.isfinite(ang)
        with np.errstate(invalid='ignore'):
            dirs = np.where(np.isfinite(ang),
                            np.round(ang / 45.0) % 8, -1).astype(int)
        binned = b['counts_move_binned']
        # read-time alignment re-check (window sums == single-window counts)
        w = binned[:, :, WIN_BINS[0]:WIN_BINS[1]].astype(np.int64).sum(2)
        w = np.where(binned[:, :, 0] < 0, -1, w)
        for cval, key in ((C.CTX_SACCADE, 'counts_saccade'),
                          (C.CTX_PURSUIT, 'counts_pursuit')):
            m = ctx == cval
            ref = ep[key][m].astype(np.int64)
            val = ref >= 0
            if not np.array_equal(w[m][val], ref[val]):
                return dict(skip=dict(session=sess, probe=probe, monkey=mk,
                                      reason='alignment check failed'))
        valid = binned[:, 0, 0] >= 0
        rel = worker.rel
        cls = worker.cls
        n_units = int(b['n_units'])
        qc_idx = np.array([j for j in range(n_units)
                           if rel.get((sess, probe, j), False)])
        lab_all = hemi_labels(dirs)

        masks = {}
        for tname, cval in (('s', C.CTX_SACCADE), ('p', C.CTX_PURSUIT)):
            masks[tname] = ok & valid & (ctx == cval)
        gate = dict(n_units=int(qc_idx.size),
                    n_sac=int(masks['s'].sum()), n_pur=int(masks['p'].sum()))
        hemi_ok = all(min((lab_all[masks[t]] == 1).sum(),
                          (lab_all[masks[t]] == 0).sum()) >= 20
                      for t in ('s', 'p'))
        dir_ok = all(min(np.bincount(dirs[masks[t]], minlength=8)[:8]) >= 10
                     for t in ('s', 'p'))
        if qc_idx.size < 5 or not hemi_ok:
            return dict(skip=dict(session=sess, probe=probe, monkey=mk,
                                  reason='gate', **gate))

        X, lab, d8 = {}, {}, {}
        for tname in ('s', 'p'):
            m = masks[tname]
            Tn = binned[m][:, qc_idx, :].astype(float) / 0.025
            mu = Tn.mean(axis=(0, 2), keepdims=True)
            sd = Tn.std(axis=(0, 2), keepdims=True)
            Tn = (Tn - mu) / np.where(sd > 1e-9, sd, 1.0)
            # label-free per-bin recentring (WP3b bug-fix analogue, per bin)
            X[tname] = Tn - Tn.mean(0, keepdims=True)
            lab[tname] = lab_all[m]
            d8[tname] = dirs[m]

        out = dict(session=sess, probe=probe, monkey=mk, **gate)

        # ---- decoding: curves + cross-temporal matrices ---------------------
        def run_decode(labels, kind):
            """kind: 'hemi' (binary, balanced L/R) or 'dir8'."""
            acc = {}
            for tr_t, te_t in (('s', 's'), ('s', 'p'), ('p', 'p'), ('p', 's')):
                acc[f'{tr_t}{te_t}'] = np.full((N_BINS, N_BINS), np.nan)
            for tr_t in ('s', 'p'):
                y = labels[tr_t]
                use = y >= 0
                idx = np.flatnonzero(use)
                # stratified 50/50 split for unbiased within-task testing
                rs = np.random.default_rng(SEED + (0 if tr_t == 's' else 1))
                tr_idx, te_idx = [], []
                for v in np.unique(y[idx]):
                    vi = rs.permutation(idx[y[idx] == v])
                    tr_idx += list(vi[:len(vi) // 2])
                    te_idx += list(vi[len(vi) // 2:])
                tr_idx, te_idx = np.array(tr_idx), np.array(te_idx)
                ot = 'p' if tr_t == 's' else 's'
                yo = labels[ot]
                ouse = np.flatnonzero(yo >= 0)
                for t in range(N_BINS):
                    svc = LinearSVC(dual='auto', max_iter=5000, C=SVC_C)
                    svc.fit(X[tr_t][tr_idx][:, :, t], y[tr_idx])
                    for t2 in range(N_BINS):
                        pw = svc.predict(X[tr_t][te_idx][:, :, t2])
                        acc[f'{tr_t}{tr_t}'][t, t2] = (pw == y[te_idx]).mean()
                        po = svc.predict(X[ot][ouse][:, :, t2])
                        acc[f'{tr_t}{ot}'][t, t2] = (po == yo[ouse]).mean()
            return acc

        hemi = run_decode(lab, 'hemi')
        for k, v in hemi.items():
            out[f'hemi_{k}'] = v.astype(np.float32)
        if dir_ok:
            d8acc = run_decode(d8, 'dir8')
            for k, v in d8acc.items():
                out[f'dir8_{k}'] = v.astype(np.float32)
        out['dir_ok'] = dir_ok

        # nulls at the onset bin (chance is flat in time)
        from sklearn.svm import LinearSVC as _SVC
        null_acc = []
        yo = lab['p'][lab['p'] >= 0]
        Xo = X['p'][lab['p'] >= 0][:, :, ONSET_BIN]
        ys = lab['s'][lab['s'] >= 0]
        Xs_on = X['s'][lab['s'] >= 0][:, :, ONSET_BIN]
        for _ in range(N_PERM):
            svc = _SVC(dual='auto', max_iter=5000, C=SVC_C)
            svc.fit(Xs_on, rng.permutation(ys))
            null_acc.append((svc.predict(Xo) == yo).mean())
        out['hemi_null95'] = float(np.percentile(null_acc, 95))

        # ---- axis alignment through time ------------------------------------
        al = align_through_time(X['s'][lab['s'] >= 0], lab['s'][lab['s'] >= 0],
                                X['p'][lab['p'] >= 0], lab['p'][lab['p'] >= 0],
                                rng)
        for k in ('rel_s', 'rel_p', 'cross_diag', 'cross_mat',
                  'corrected_diag'):
            out[f'align_{k}'] = al[k].astype(np.float32)

        # ---- CI/CD subpop alignment diagonal --------------------------------
        classes = np.array([cls.get((sess, probe, int(j)), '')
                            for j in qc_idx])
        n_ci = int((classes == 'CI').sum())
        n_cd = int((classes == 'CD').sum())
        out['sub_n'] = 0
        if n_ci >= 6 and n_cd >= 6:
            mn = min(n_ci, n_cd)
            res = {}
            for cname in ('CI', 'CD'):
                cols_all = np.flatnonzero(classes == cname)
                diags = []
                for _ in range(5):
                    pick = rng.permutation(cols_all)[:mn]
                    a = align_through_time(
                        X['s'][lab['s'] >= 0][:, pick],
                        lab['s'][lab['s'] >= 0],
                        X['p'][lab['p'] >= 0][:, pick],
                        lab['p'][lab['p'] >= 0], rng, n_splits=10)
                    diags.append(a['corrected_diag'])
                res[cname] = np.nanmean(np.stack(diags), axis=0)
            out['sub_align_ci'] = res['CI'].astype(np.float32)
            out['sub_align_cd'] = res['CD'].astype(np.float32)
            out['sub_n'] = mn

        # ---- pursuit steady-state check -------------------------------------
        Xs_win = X['s'][:, :, WIN_BINS[0]:WIN_BINS[1]].mean(2)
        Xp_std = X['p'][:, :, STEADY_BINS[0]:STEADY_BINS[1]].mean(2)
        ys_all = lab['s']; yp_all = lab['p']
        svc = LinearSVC(dual='auto', max_iter=5000, C=SVC_C)
        svc.fit(Xs_win[ys_all >= 0], ys_all[ys_all >= 0])
        out['steady_hemi_acc'] = float(
            (svc.predict(Xp_std[yp_all >= 0]) == yp_all[yp_all >= 0]).mean())
        # steady-state DGI: raw counts, sac +/-50 window vs pur 100-400 ms
        cnt_s = ep['counts_saccade'][masks['s']][:, qc_idx]
        cnt_p_std = binned[masks['p']][:, qc_idx,
                                       STEADY_BINS[0]:STEADY_BINS[1]].sum(2)
        counts = np.zeros((len(ctx), qc_idx.size))
        counts[masks['s']] = cnt_s
        counts[masks['p']] = cnt_p_std
        res_dgi = T.dgi_with_noise_ceiling(
            counts, dirs, masks['s'], masks['p'], n_splits=50,
            reliability_floor=0.2, rng=np.random.default_rng(0))
        v = res_dgi['dgi_corrected'][res_dgi['usable']]
        out['steady_dgi_median'] = (float(np.nanmedian(v)) if v.size else
                                    np.nan)
        out['steady_dgi_n'] = int(v.size)
        return out
    except Exception as exc:                                  # noqa: BLE001
        return dict(skip=dict(session=fname, probe='', monkey='',
                              reason=f'{type(exc).__name__}: {exc}'))


def _init(rel, cls):
    worker.rel = rel
    worker.cls = cls


def main():
    rel, cls = {}, {}
    for r in csv.DictReader(open(REL_CSV)):
        rel[(r['session'], r['probe'], int(r['unit']))] = r['pass_qc'] == 'True'
    for r in csv.DictReader(open(CLS_CSV)):
        cls[(r['session'], r['probe'], int(r['unit']))] = r['class_secondary']

    files = sorted(os.path.basename(f)
                   for f in glob.glob(os.path.join(BINDIR, '*.npz')))
    with Pool(N_WORKERS, initializer=_init, initargs=(rel, cls)) as pool:
        results = pool.map(worker, files)

    probes = [r for r in results if 'skip' not in r]
    skipped = [r['skip'] for r in results if 'skip' in r]
    for r in probes:
        print(f"{r['session']:22s} {r['probe']:5s} "
              f"hemi x-peak {np.nanmax(np.diag(r['hemi_sp'])):.2f} "
              f"align peak {np.nanmax(r['align_corrected_diag']):+.2f} "
              f"steady acc {r['steady_hemi_acc']:.2f}")

    # ---- save arrays ---------------------------------------------------------
    meta = dict(session=[r['session'] for r in probes],
                probe=[r['probe'] for r in probes],
                monkey=[r['monkey'] for r in probes],
                sub_n=[r['sub_n'] for r in probes],
                dir_ok=[r['dir_ok'] for r in probes],
                hemi_null95=[r['hemi_null95'] for r in probes],
                steady_hemi_acc=[r['steady_hemi_acc'] for r in probes],
                steady_dgi_median=[r['steady_dgi_median'] for r in probes],
                steady_dgi_n=[r['steady_dgi_n'] for r in probes])
    # union of array keys across ALL probes (probe 0 may lack dir8_*/sub_*)
    ref = {}
    for r in probes:
        for k, v in r.items():
            if isinstance(v, np.ndarray) and k not in ref:
                ref[k] = v
    arrays = {}
    for k, rv in ref.items():
        arrays[k] = np.stack([r[k] if k in r
                              else np.full_like(rv, np.nan) for r in probes])
    np.savez_compressed(
        OUT_NPZ, bin_centers_ms=np.arange(-400, 400, 25) + 12.5,
        **arrays, **{f'meta_{k}': np.array(v) for k, v in meta.items()})

    # ---- summary -------------------------------------------------------------
    def agg(mk):
        sel = [i for i, r in enumerate(probes) if r['monkey'] == mk]
        if not sel:
            return None
        def probe_mean(key, diag=False):
            A = arrays[key][sel]
            if diag:
                A = np.stack([np.diag(a) for a in A])
            return [float(np.nanmean(np.nanmax(A, axis=1))),
                    float(np.nanmean(A[:, ONSET_BIN]))]
        out = {
            'n_probes': len(sel),
            'hemi_cross_sp_diag_peak_and_onset': probe_mean('hemi_sp', True),
            'hemi_cross_ps_diag_peak_and_onset': probe_mean('hemi_ps', True),
            'align_corrected_diag_peak_and_onset':
                probe_mean('align_corrected_diag'),
            'null95_mean': float(np.mean([probes[i]['hemi_null95']
                                          for i in sel])),
            'steady_hemi_acc_mean': float(np.mean(
                [probes[i]['steady_hemi_acc'] for i in sel])),
            'steady_hemi_acc_sem': float(stats.sem(
                [probes[i]['steady_hemi_acc'] for i in sel])),
            'steady_dgi_median_of_medians': float(np.nanmedian(
                [probes[i]['steady_dgi_median'] for i in sel])),
        }
        return out

    summary = {
        'files_seen': len(files), 'n_analyzed': len(probes),
        'n_skipped': len(skipped), 'skipped': skipped,
        'probes_scalar': [{k: r[k] for k in
                           ('session', 'probe', 'monkey', 'sub_n', 'dir_ok',
                            'hemi_null95', 'steady_hemi_acc',
                            'steady_dgi_median', 'steady_dgi_n')}
                          for r in probes],
        'S': agg('S'), 'Y': agg('Y'),
        'design': {'svc_C': SVC_C, 'bins': N_BINS, 'onset_bin': ONSET_BIN,
                   'steady_bins_ms': [100, 400], 'n_perm': N_PERM,
                   'align_splits': N_SPLITS_ALIGN, 'align_floor': ALIGN_FLOOR,
                   'within_task': 'stratified 50/50 split, tested on the '
                                  'held-out half only',
                   'gates': '>=5 QC units; >=20 trials per hemifield per '
                            'task; 8-way requires >=10 per direction'},
    }
    with open(OUT_JSON, 'w') as fh:
        json.dump(summary, fh, indent=2)
    print(f'\nwrote {OUT_NPZ}\nwrote {OUT_JSON} '
          f'({len(probes)} analyzed, {len(skipped)} skipped)')
    for mk in ('S', 'Y'):
        s = summary[mk]
        if s:
            print(f"{mk}: cross s->p diag peak {s['hemi_cross_sp_diag_peak_and_onset'][0]:.3f} "
                  f"(onset {s['hemi_cross_sp_diag_peak_and_onset'][1]:.3f}); "
                  f"align diag peak {s['align_corrected_diag_peak_and_onset'][0]:+.3f}; "
                  f"steady-state acc {s['steady_hemi_acc_mean']:.3f}; "
                  f"steady DGI median {s['steady_dgi_median_of_medians']:+.3f}")


if __name__ == '__main__':
    main()
