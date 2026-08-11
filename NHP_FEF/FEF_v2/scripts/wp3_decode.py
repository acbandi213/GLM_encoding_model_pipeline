"""
WP3 — population cross-task direction decoding (PLAN WP3, steps 1-4).

THE QUESTION (Akhil, 2026-08-10): if we train a decoder to read movement
direction from population activity on SACCADE trials and test it on PURSUIT
trials, do we get the partial generalization mouse PPC shows?

Design, per PLAN WP3:
  * per probe, trial x unit matrix of movement-locked epoch counts
    (saccade epoch on saccade trials, pursuit epoch on pursuit trials),
    pass-QC units only -- NO tuning gate (gating on both-tuned would bias
    toward generalization; the decoder finds the signal itself)
  * directions balanced within task by subsampling to the per-direction min
  * linear SVM (one-vs-rest, C grid-searched 5-fold within task)
  * WITHIN task: 5-fold stratified CV. ACROSS task: train on all balanced
    trials of one task, test on all of the other (disjoint by construction)
  * empirical null: 30 label permutations per decode (retrain, fixed C=1)
  * 8-way accuracy + a binary left-vs-right hemifield contrast comparable to
    the mouse's 0.93 within / 0.73 across
  * normalization: each task z-scored by its OWN per-unit stats ('ztask',
    headline -- removes the task rate/baseline shift, so the test is whether
    the direction PATTERN generalizes), plus a 'train-stats' variant where
    pursuit is normalized with saccade means ('ztrain', reported -- includes
    the rate shift, the rawest form of transfer)
  * step 4: per-probe across-task accuracy vs CI fraction; CI-only vs CD-only
    matched-count subpopulation decode on probes with >=6 of each
    (secondary arm)

    python scripts/wp3_decode.py
"""
from __future__ import annotations

import csv
import glob
import json
import os
import sys

import numpy as np
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score
from sklearn.svm import LinearSVC

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from fef import config as C  # noqa: E402

EPOCHDIR = os.path.join(C.RESULTS_DIR, 'epochs')
REL_CSV = os.path.join(C.RESULTS_DIR, 'WP1', 'task_relevance.csv')
CLS_CSV = os.path.join(C.RESULTS_DIR, 'WP2', 'dgi_classes.csv')
OUT_CSV = os.path.join(C.RESULTS_DIR, 'WP3', 'decoding.csv')
OUT_JSON = os.path.join(ROOT, 'results', 'WP3_decoding_summary.json')
OUT_CONF = os.path.join(ROOT, 'results', 'WP3_confusions.npz')

N_PERM = 30
MIN_PER_DIR = 5
C_GRID = [0.01, 0.1, 1.0, 10.0]
RIGHT = {7, 0, 1}   # 315, 0, 45 deg
LEFT = {3, 4, 5}    # 135, 180, 225 deg
SEED = 0


def balanced_idx(dirs, mask, rng):
    """Per-direction subsample to the min count; returns trial indices."""
    counts = [np.flatnonzero(mask & (dirs == k)) for k in range(8)]
    m = min(len(c) for c in counts)
    if m < MIN_PER_DIR:
        return None
    return np.sort(np.concatenate([rng.permutation(c)[:m] for c in counts]))


def zscore(X, mu=None, sd=None):
    if mu is None:
        mu, sd = X.mean(0), X.std(0)
    sd = np.where(sd > 1e-9, sd, 1.0)
    return (X - mu) / sd, mu, sd


def fit_eval(Xtr, ytr, Xte, yte, grid=True, rng=None):
    """Train linear SVM, return accuracy on (Xte, yte) and the predictions."""
    if grid:
        svc = GridSearchCV(LinearSVC(dual='auto', max_iter=5000),
                           {'C': C_GRID}, cv=3, n_jobs=-1)
    else:
        svc = LinearSVC(dual='auto', max_iter=5000, C=1.0)
    svc.fit(Xtr, ytr)
    pred = svc.predict(Xte)
    return float((pred == yte).mean()), pred


def within_cv(X, y, rng):
    svc = GridSearchCV(LinearSVC(dual='auto', max_iter=5000),
                       {'C': C_GRID}, cv=3, n_jobs=-1)
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    return float(cross_val_score(svc, X, y, cv=cv, n_jobs=1).mean())


def perm_null(Xtr, ytr, Xte, yte, rng, n=N_PERM):
    accs = []
    for _ in range(n):
        yp = rng.permutation(ytr)
        a, _ = fit_eval(Xtr, yp, Xte, yte, grid=False)
        accs.append(a)
    return float(np.mean(accs)), float(np.percentile(accs, 95))


def binary_labels(y):
    """Hemifield contrast: right {315,0,45} vs left {135,180,225}; None = drop."""
    lab = np.full(y.size, -1)
    lab[np.isin(y, list(RIGHT))] = 0
    lab[np.isin(y, list(LEFT))] = 1
    return lab


def main():
    rel = {}
    for r in csv.DictReader(open(REL_CSV)):
        rel[(r['session'], r['probe'], int(r['unit']))] = r
    cls = {}
    for r in csv.DictReader(open(CLS_CSV)):
        cls[(r['session'], r['probe'], int(r['unit']))] = r['class_secondary']

    files = sorted(glob.glob(os.path.join(EPOCHDIR, '*.npz')))
    only = [a.split('=', 1)[1] for a in sys.argv[1:] if a.startswith('--only=')]
    if only:
        files = [f for f in files if only[0] in os.path.basename(f)]
        print(f'--only={only[0]}: {len(files)} probe(s)')
    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    fields = ['session', 'monkey', 'probe', 'n_units', 'n_sac_bal', 'n_pur_bal',
              'within_sac', 'within_pur', 'cross_sp', 'cross_ps',
              'cross_sp_null', 'cross_sp_null95', 'cross_ps_null',
              'cross_ps_null95', 'within_sac_null95', 'within_pur_null95',
              'cross_sp_ztrain', 'bin_within_sac', 'bin_within_pur',
              'bin_cross_sp', 'bin_cross_ps',
              'ci_frac_secondary', 'cd_frac_secondary', 'n_both_tuned',
              'sub_ci_cross', 'sub_cd_cross', 'sub_n_units']
    rows_out, confusions = [], {}

    for fi, f in enumerate(files, 1):
        d = np.load(f, allow_pickle=True)
        sess, probe, mk = str(d['sess_name']), str(d['probe']), str(d['monkey'])
        rng = np.random.default_rng(SEED)
        ctx = d['trial_context']
        kept = ~d['trial_truncated'].astype(bool)
        ang = d['trial_movement_direction']
        ok = kept & np.isfinite(ang)
        with np.errstate(invalid='ignore'):
            dirs = np.where(np.isfinite(ang),
                            np.round(ang / 45.0) % 8, -1).astype(int)
        sac = ok & (ctx == C.CTX_SACCADE)
        pur = ok & (ctx == C.CTX_PURSUIT)

        n_units = int(d['n_units'])
        qc_idx = np.array([j for j in range(n_units)
                           if rel.get((sess, probe, j), {}).get('pass_qc') == 'True'])
        if qc_idx.size < 5:
            print(f'[{fi:2d}/{len(files)}] {sess} {probe}: <5 QC units, skipped')
            continue

        idx_s = balanced_idx(dirs, sac, rng)
        idx_p = balanced_idx(dirs, pur, rng)
        if idx_s is None or idx_p is None:
            print(f'[{fi:2d}/{len(files)}] {sess} {probe}: <{MIN_PER_DIR} '
                  f'trials/direction, skipped')
            continue

        Xs_raw = d['counts_saccade'][idx_s][:, qc_idx].astype(float)
        Xp_raw = d['counts_pursuit'][idx_p][:, qc_idx].astype(float)
        ys, yp = dirs[idx_s], dirs[idx_p]

        # headline normalization: per-task z-scoring
        Xs, mu_s, sd_s = zscore(Xs_raw)
        Xp, _, _ = zscore(Xp_raw)
        # ztrain variant: pursuit normalized with SACCADE stats (rawest transfer)
        Xp_train_stats, _, _ = zscore(Xp_raw, mu_s, sd_s)

        w_sac = within_cv(Xs, ys, rng)
        w_pur = within_cv(Xp, yp, rng)
        c_sp, pred_sp = fit_eval(Xs, ys, Xp, yp, grid=True)
        c_ps, _ = fit_eval(Xp, yp, Xs, ys, grid=True)
        c_sp_zt, _ = fit_eval(Xs, ys, Xp_train_stats, yp, grid=True)

        n_sp, n_sp95 = perm_null(Xs, ys, Xp, yp, rng)
        n_ps, n_ps95 = perm_null(Xp, yp, Xs, ys, rng)
        # within-task nulls: permute, 5-fold CV once with fixed C
        accs_ws, accs_wp = [], []
        cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
        for _ in range(N_PERM):
            accs_ws.append(cross_val_score(
                LinearSVC(dual='auto', max_iter=5000, C=1.0),
                Xs, rng.permutation(ys), cv=cv, n_jobs=1).mean())
            accs_wp.append(cross_val_score(
                LinearSVC(dual='auto', max_iter=5000, C=1.0),
                Xp, rng.permutation(yp), cv=cv, n_jobs=1).mean())
        w_sac95 = float(np.percentile(accs_ws, 95))
        w_pur95 = float(np.percentile(accs_wp, 95))

        # confusion matrix for the sac->pur decode
        cm = np.zeros((8, 8), int)
        for t, p in zip(yp, pred_sp):
            cm[t, p] += 1
        confusions[f'{sess}|{probe}'] = cm

        # binary hemifield contrast
        def bin_pair(Xa, ya, Xb, yb):
            la, lb = binary_labels(ya), binary_labels(yb)
            ma, mb = la >= 0, lb >= 0
            a, _ = fit_eval(Xa[ma], la[ma], Xb[mb], lb[mb], grid=True)
            return a
        bl_s = binary_labels(ys); bl_p = binary_labels(yp)
        b_ws = within_cv(Xs[bl_s >= 0], bl_s[bl_s >= 0], rng)
        b_wp = within_cv(Xp[bl_p >= 0], bl_p[bl_p >= 0], rng)
        b_sp = bin_pair(Xs, ys, Xp, yp)
        b_ps = bin_pair(Xp, yp, Xs, ys)

        # CI/CD composition (secondary arm; both-tuned denominators)
        classes = [cls.get((sess, probe, int(j)), '') for j in qc_idx]
        n_ci = classes.count('CI'); n_cd = classes.count('CD')
        n_bt = n_ci + n_cd + classes.count('Int')
        ci_frac = n_ci / n_bt if n_bt else np.nan
        cd_frac = n_cd / n_bt if n_bt else np.nan

        # step 4: CI-only vs CD-only matched decode (secondary arm, >=6 each)
        sub_ci = sub_cd = sub_n = np.nan
        if n_ci >= 6 and n_cd >= 6:
            m = min(n_ci, n_cd)
            ci_cols = np.flatnonzero(np.array(classes) == 'CI')
            cd_cols = np.flatnonzero(np.array(classes) == 'CD')
            a_ci, a_cd = [], []
            for _ in range(10):
                ci_pick = rng.permutation(ci_cols)[:m]
                cd_pick = rng.permutation(cd_cols)[:m]
                a, _ = fit_eval(Xs[:, ci_pick], ys, Xp[:, ci_pick], yp, grid=False)
                a_ci.append(a)
                a, _ = fit_eval(Xs[:, cd_pick], ys, Xp[:, cd_pick], yp, grid=False)
                a_cd.append(a)
            sub_ci, sub_cd, sub_n = float(np.mean(a_ci)), float(np.mean(a_cd)), m

        row = dict(session=sess, monkey=mk, probe=probe, n_units=len(qc_idx),
                   n_sac_bal=len(idx_s), n_pur_bal=len(idx_p),
                   within_sac=round(w_sac, 4), within_pur=round(w_pur, 4),
                   cross_sp=round(c_sp, 4), cross_ps=round(c_ps, 4),
                   cross_sp_null=round(n_sp, 4), cross_sp_null95=round(n_sp95, 4),
                   cross_ps_null=round(n_ps, 4), cross_ps_null95=round(n_ps95, 4),
                   within_sac_null95=round(w_sac95, 4),
                   within_pur_null95=round(w_pur95, 4),
                   cross_sp_ztrain=round(c_sp_zt, 4),
                   bin_within_sac=round(b_ws, 4), bin_within_pur=round(b_wp, 4),
                   bin_cross_sp=round(b_sp, 4), bin_cross_ps=round(b_ps, 4),
                   ci_frac_secondary=round(ci_frac, 4) if np.isfinite(ci_frac) else '',
                   cd_frac_secondary=round(cd_frac, 4) if np.isfinite(cd_frac) else '',
                   n_both_tuned=n_bt,
                   sub_ci_cross=round(sub_ci, 4) if np.isfinite(sub_ci) else '',
                   sub_cd_cross=round(sub_cd, 4) if np.isfinite(sub_cd) else '',
                   sub_n_units=int(sub_n) if np.isfinite(sub_n) else '')
        rows_out.append(row)
        print(f"[{fi:2d}/{len(files)}] {sess:22s} {probe:5s} "
              f"within {w_sac:.2f}/{w_pur:.2f}  cross {c_sp:.2f}/{c_ps:.2f} "
              f"(null {n_sp:.2f})  bin within {b_ws:.2f}/{b_wp:.2f} "
              f"cross {b_sp:.2f}/{b_ps:.2f}")

    with open(OUT_CSV, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader(); w.writerows(rows_out)
    np.savez(OUT_CONF, **{k: v for k, v in confusions.items()})
    print(f'\nwrote {OUT_CSV}\nwrote {OUT_CONF}')

    # ---- summary -------------------------------------------------------------
    from scipy import stats as st

    def agg(rows, mk=None):
        sub = [r for r in rows if mk is None or r['monkey'] == mk]
        if not sub:
            return None
        def col(k):
            return np.array([float(r[k]) for r in sub if r[k] != ''])
        within = 0.5 * (col('within_sac') + col('within_pur'))
        cross = 0.5 * (col('cross_sp') + col('cross_ps'))
        out = {
            'n_probes': len(sub),
            'within_sac': [float(col('within_sac').mean()),
                           float(st.sem(col('within_sac')))],
            'within_pur': [float(col('within_pur').mean()),
                           float(st.sem(col('within_pur')))],
            'cross_sp': [float(col('cross_sp').mean()), float(st.sem(col('cross_sp')))],
            'cross_ps': [float(col('cross_ps').mean()), float(st.sem(col('cross_ps')))],
            'cross_null': float(col('cross_sp_null').mean()),
            'cross_sp_ztrain': [float(col('cross_sp_ztrain').mean()),
                                float(st.sem(col('cross_sp_ztrain')))],
            'bin_within': [float((0.5 * (col('bin_within_sac')
                                         + col('bin_within_pur'))).mean()),
                           float(st.sem(0.5 * (col('bin_within_sac')
                                               + col('bin_within_pur'))))],
            'bin_cross': [float((0.5 * (col('bin_cross_sp')
                                        + col('bin_cross_ps'))).mean()),
                          float(st.sem(0.5 * (col('bin_cross_sp')
                                              + col('bin_cross_ps'))))],
            'n_probes_cross_above_null95': int(sum(
                1 for r in sub
                if float(r['cross_sp']) > float(r['cross_sp_null95'])
                and float(r['cross_ps']) > float(r['cross_ps_null95']))),
            'n_probes_within_above_null95': int(sum(
                1 for r in sub
                if float(r['within_sac']) > float(r['within_sac_null95'])
                and float(r['within_pur']) > float(r['within_pur_null95']))),
            'transfer_ratio_cross_over_within': float(np.mean(cross / within)),
        }
        ci = col('ci_frac_secondary')
        cr = np.array([0.5 * (float(r['cross_sp']) + float(r['cross_ps']))
                       for r in sub if r['ci_frac_secondary'] != ''])
        if len(ci) >= 5:
            rr, pp = st.pearsonr(ci, cr)
            rho, prho = st.spearmanr(ci, cr)
            out['ci_frac_vs_cross'] = {'pearson_r': float(rr), 'p': float(pp),
                                       'spearman_rho': float(rho),
                                       'p_rho': float(prho), 'n': len(ci)}
        subq = [r for r in sub if r['sub_ci_cross'] != '']
        if subq:
            a_ci = np.array([float(r['sub_ci_cross']) for r in subq])
            a_cd = np.array([float(r['sub_cd_cross']) for r in subq])
            wt = st.wilcoxon(a_ci, a_cd) if len(subq) >= 6 else None
            out['subpop_matched'] = {
                'n_probes': len(subq),
                'ci_cross_mean': float(a_ci.mean()),
                'cd_cross_mean': float(a_cd.mean()),
                'wilcoxon_p': float(wt.pvalue) if wt else None}
        return out

    summary = {'pooled': agg(rows_out), 'S': agg(rows_out, 'S'),
               'Y': agg(rows_out, 'Y'),
               'design': {'normalization': 'per-task z-score (headline); '
                          'ztrain variant = pursuit normalized with saccade '
                          'stats', 'n_perm': N_PERM, 'chance_8way': 0.125,
                          'chance_binary': 0.5,
                          'units': 'all pass-QC units per probe (no tuning gate)'}}
    with open(OUT_JSON, 'w') as fh:
        json.dump(summary, fh, indent=2)
    print(f'wrote {OUT_JSON}')
    for mk in ('S', 'Y'):
        s = summary[mk]
        if s:
            print(f"{mk}: within {s['within_sac'][0]:.3f}/{s['within_pur'][0]:.3f} "
                  f"cross {s['cross_sp'][0]:.3f}/{s['cross_ps'][0]:.3f} "
                  f"(null {s['cross_null']:.3f}) "
                  f"binary within {s['bin_within'][0]:.3f} cross {s['bin_cross'][0]:.3f}")


if __name__ == '__main__':
    main()
