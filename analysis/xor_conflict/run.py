"""Do TD neurons labelled in the unisensory (priming) recording carry XOR in the conflict task?

    python -m analysis.xor_conflict.run

Decoder: the paper's coding-direction rule on balanced condition tensors (analysis/reuse_separation/lib/decoders.py), as
in analysis/xor_removal. Responses are z-scored over the trials of the recording (pooled, not per rule).

Balanced designs on the incongruent trials of a session, each redrawn N_DRAWS times (5-fold unless stated):
  RC    rule x choice (9 pairs)        within   choice inside a rule            across  choice across rules (train one, test other)
                                       rule     the rule (blocked in time)      rcx     rule x choice XOR. Choice and rule are balanced;
                                                                                        the stimulus is not (rcx = stimulus on correct trials)
  VC    stimulus x choice (9 pairs)    stim     stimulus configuration, choice balanced           followvis  chose the visually cued side
  XV    stimulus x outcome (9 pairs)   stim_ob  stimulus configuration, outcome balanced          outcome    correct vs error
  cube  rule x stimulus x choice, every corner >= 5 trials (4 pairs): c_rcx, c_stim, c_choice, c_rule, c_target (rule x stimulus,
        the rewarded side), c_followvis (stimulus x choice), c_outcome (the triple product). Every variable balanced against the others.

Outputs (results/):
  neurons.csv            per neuron: class, priming snCCGP, tuning in the priming and the conflict recording (T0)
  sessions.csv           per pair, group and neuron set: the quantities above (T1 removals, T4 terciles, subsets)
  frozen.csv             decoders fitted in one recording and applied unchanged to the other (T2)
  matched.csv            priming vs conflict with labels from one half of the priming trials, decoding on the other half
                         and the conflict trials subsampled to the same number per cell (T5)
  pooled.csv             all 9 pairs pooled into one pseudo-population (support)
"""
from __future__ import annotations

from analysis.xor_conflict import lib as L                                  # first: threads

import time

import numpy as np
import pandas as pd

from analysis.reuse_separation.lib import decoders as D

XOR_POS = D.DICH['xor'] > 0                                                # conditions {T1-R, T2-L}


CUBE = {'c_rule': (1, 0, 0), 'c_stim': (0, 1, 0), 'c_choice': (0, 0, 1), 'c_rcx': (1, 0, 1), 'c_target': (1, 1, 0), 'c_followvis': (0, 1, 1), 'c_outcome': (1, 1, 1)}
_BITS = np.array([[(k >> 2) & 1, (k >> 1) & 1, k & 1] for k in range(8)])     # corner k = 4 * rule + 2 * stimulus + choice


def designs(c):
    """Condition (0..3, or 0..7 for the cube) of every incongruent trial in each balanced design."""
    return dict(rc=D.conditions(c['y'], c['rule']), vc=2 * c['vis'] + c['y'], xv=2 * c['vis'] + c['rcx'], cube=4 * (c['rule'] - 1) + 2 * c['vis'] + c['y'])


def _balanced(cond, m, rng, n_draws, k):
    pools = [np.flatnonzero(cond == j) for j in range(k)]
    return np.stack([np.stack([rng.permutation(p)[:m] for p in pools]) for _ in range(n_draws)])


def cube_dichotomies(Xb, n_folds):
    """5-fold accuracy of the seven dichotomies of the balanced rule x stimulus x choice cube. Xb (D, 8, m, n)."""
    m = Xb.shape[-2]; fold = np.arange(m) % n_folds; out = {k: [] for k in CUBE}
    for f in range(n_folds):
        te = fold == f; mu = Xb[..., ~te, :].mean(-2); Xte = Xb[..., te, :]
        for k, use in CUBE.items():
            pos = (_BITS[:, np.array(use, bool)].sum(1) % 2) == 1
            w, thr, ok = D.cd_rule(mu[..., pos, :].mean(-2), mu[..., ~pos, :].mean(-2))
            out[k].append(D._acc(Xte[..., ~pos, :, :], Xte[..., pos, :, :], w, thr, ok))
    with np.errstate(invalid='ignore'):
        return {k: np.nanmean(v, axis=0) for k, v in out.items()}


def conflict_quantities(Z, c, cols, rng, n_draws, m=None, n_folds=D.N_FOLDS, cube=True):
    """Quantities of one neuron set (cols: (n,) or (n_draws, n) columns of Z). m: trials per cell (default: all the
    smallest cell allows, per design)."""
    cond = designs(c); X = {}
    for k in ('rc', 'vc', 'xv'):
        mm = int(np.bincount(cond[k], minlength=4).min()) if m is None else min(m, int(np.bincount(cond[k], minlength=4).min()))
        X[k] = D.gather(Z, D.balanced_index(cond[k], mm, rng, n_draws), cols)
    nf = lambda x: min(n_folds, x.shape[-2])
    wr, wv, wx = (D.within_dichotomies(X[k], n_folds=nf(X[k])) for k in ('rc', 'vc', 'xv'))
    q = dict(within=D.within_task_choice(X['rc'], n_folds=nf(X['rc'])), across=D.ccgp(X['rc'], ('choice',))['choice'],
             rule=wr['task'], rcx=wr['xor'], stim=wv['task'], followvis=wv['xor'], stim_ob=wx['task'], outcome=wx['xor'])
    q = {k: float(np.nanmean(v)) for k, v in q.items()}
    mc = int(np.bincount(cond['cube'], minlength=8).min())
    if cube and m is None and mc >= L.MIN_PER:
        cl = np.asarray(cols, int); idx = _balanced(cond['cube'], mc, rng, n_draws, 8)
        Xc = Z[:, cl][idx] if cl.ndim == 1 else Z[idx[..., None], cl[:, None, None, :]]
        q.update({k: float(np.nanmean(v)) for k, v in cube_dichotomies(Xc, min(n_folds, mc)).items()})
    return q


def session_rows(sid, e, g, rng):
    c = e['conf']; G = e['G'][g]
    Z = L.zscore(c['X'][:, G['cols']])
    rem, k_of = L.removal_sets(rng, G['cls'], G['idx'])
    sub = L.subset_sets(rng, G['cls'])
    rows = []
    for kind, sets in (('removal', rem), ('subset', sub)):
        for name, cols in sets.items():
            q = conflict_quantities(Z, c, cols, rng, L.N_DRAWS)
            rows.append(dict(pair=sid, mouse=e['mouse'], group=g, kind=kind, set=name, n_units=int(np.shape(cols)[-1]), n_removed=k_of.get(name, np.nan),
                             n_group=len(G['cls']), n_TI=int((G['cls'] == 'TI').sum()), n_TD=int((G['cls'] == 'TD').sum()), n_Int=int((G['cls'] == 'Int').sum()), **q))
    return rows


# ── T2: frozen decoders ───────────────────────────────────────────────────────────────────────────
def _rule(mu, pos):
    """mu (..., 4, n) condition means -> rule of the dichotomy with positive cells `pos` (bool, 4)."""
    return D.cd_rule(mu[..., pos, :].mean(-2), mu[..., ~pos, :].mean(-2))


def _cell_means(Z, cond):
    return np.stack([Z[cond == k].mean(0) for k in range(4)])               # (4, N)


def _rate(Z, cond, w, thr, n_cells=4):
    """P(projection > threshold) in each cell, for one neuron set: Z (trials, n)."""
    p = (Z @ w) > thr
    return np.array([p[cond == k].mean() if (cond == k).any() else np.nan for k in range(n_cells)])


def frozen_rows(sid, e, g, rng):
    """Rules fitted on every trial of one recording (cell means weighted equally), applied to the other recording.
    Each recording is z-scored on its own trials (conflict: incongruent and congruent trials together)."""
    G = e['G'][g]; p, c, cg = e['prim'], e['conf'], e['cong']
    Zp = L.zscore(p['X'][:, G['cols']])
    Zall = L.zscore(np.vstack([c['X'][:, G['cols']], cg['X'][:, G['cols']]])); Zc, Zg = Zall[:len(c['y'])], Zall[len(c['y']):]
    pc = D.conditions(p['y'], p['ctx']); rc = D.conditions(c['y'], c['rule']); xv = 2 * c['vis'] + c['rcx']; vc = 2 * c['vis'] + c['y']
    MUp, MUrc, MUvc = _cell_means(Zp, pc), _cell_means(Zc, rc), _cell_means(Zc, vc)
    CH = D.DICH['choice'] > 0; VIS = np.array([False, False, True, True])
    rem, _ = L.removal_sets(rng, G['cls'], G['idx']); sub = L.subset_sets(rng, G['cls'])
    rows = []
    for kind, sets in (('removal', rem), ('subset', sub)):
        for name, cols in sets.items():
            if kind == 'removal' and name not in ('full', '-TI', '-TD', '-rTI', '-rTD', '-IntTD'):
                continue
            acc = []
            for cl in np.atleast_2d(cols):
                w, thr, _ = _rule(MUp[:, cl], XOR_POS)                       # unisensory XOR -> conflict
                r = _rate(Zc[:, cl], vc, w, thr); q = dict(uni_xor_to_stim=.25 * ((1 - r[0]) + (1 - r[1]) + r[2] + r[3]))      # cells stimulus x choice
                r = _rate(Zc[:, cl], rc, w, thr); q['uni_xor_to_rcx'] = .25 * ((1 - r[0]) + r[1] + r[2] + (1 - r[3]))           # cells rule x choice
                r = _rate(Zc[:, cl], xv, w, thr); q.update(uni_xor_to_stim_correct=.5 * ((1 - r[0]) + r[3]), uni_xor_to_stim_error=.5 * ((1 - r[1]) + r[2]))
                rg = _rate(Zg[:, cl], cg['side'], w, thr, 2); q['uni_xor_to_congruent_side'] = .5 * ((1 - rg[0]) + rg[1])
                w, thr, _ = _rule(MUp[:, cl], CH)                            # unisensory choice -> conflict choice (control)
                r = _rate(Zc[:, cl], rc, w, thr); q['uni_choice_to_choice'] = .25 * ((1 - r[0]) + r[1] + (1 - r[2]) + r[3])
                for nm, MU, pos in (('stim', MUvc, VIS), ('rcx', MUrc, XOR_POS)):   # conflict -> unisensory XOR
                    w, thr, _ = _rule(MU[:, cl], pos)
                    r = _rate(Zp[:, cl], pc, w, thr); q[f'conf_{nm}_to_uni_xor'] = .25 * ((1 - r[0]) + r[1] + r[2] + (1 - r[3]))
                w, thr, _ = _rule(MUrc[:, cl], CH)
                r = _rate(Zp[:, cl], pc, w, thr); q['conf_choice_to_uni_choice'] = .25 * ((1 - r[0]) + r[1] + (1 - r[2]) + r[3])
                acc.append(q)
            rows.append(dict(pair=sid, mouse=e['mouse'], group=g, kind=kind, set=name, n_units=int(np.shape(cols)[-1]), **pd.DataFrame(acc).mean().to_dict()))
    return rows


# ── T5: priming vs conflict, same labels, same number of trials ───────────────────────────────────
N_SPLITS, MATCH_DRAWS, MATCH_MIN = 20, 20, 3


def matched_rows(sid, e, g, rng):
    """Labels from one half of the priming trials (stratified by modality x choice). Unisensory XOR on the other half
    (m trials per cell, leave-one-trial-per-cell-out); conflict quantities on m incongruent trials per cell, same folds."""
    G = e['G'][g]; p, c = e['prim'], e['conf']
    cut_ti, cut_td = L.cuts()
    Xp = p['X'][:, G['cols']]; Zc = L.zscore(c['X'][:, G['cols']]); pc = D.conditions(p['y'], p['ctx'])
    rows = []
    for s in range(N_SPLITS):
        A = np.zeros(len(pc), bool)
        for k in range(4):
            i = rng.permutation(np.flatnonzero(pc == k)); A[i[:len(i) // 2]] = True
        for di, (lh, dh) in enumerate(((A, ~A), (~A, A))):
            m = int(np.bincount(pc[dh], minlength=4).min())
            if m < MATCH_MIN or np.bincount(pc[lh], minlength=4).min() < 2:
                continue
            idx = L.snccgp(Xp[lh], p['y'][lh], p['ctx'][lh]); cls = L.classify(idx, cut_ti, cut_td)
            sets, k_of = L.removal_sets(rng, cls, idx, MATCH_DRAWS)
            Zd = L.zscore(Xp[dh]); pcd = pc[dh]
            for name in ('full', '-TI', '-TD', '-rTI', '-rTD'):
                if name not in sets:
                    continue
                cols = sets[name]
                Xb = D.gather(Zd, D.balanced_index(pcd, m, rng, MATCH_DRAWS), cols)
                wu = D.within_dichotomies(Xb, n_folds=m)
                q = dict(uni_xor=float(np.nanmean(wu['xor'])), uni_across=float(np.nanmean(D.ccgp(Xb, ('choice',))['choice'])), uni_within=float(np.nanmean(D.within_task_choice(Xb, n_folds=m))))
                q.update({'conf_' + k: v for k, v in conflict_quantities(Zc, c, cols, rng, MATCH_DRAWS, m=m, n_folds=m, cube=False).items()})
                rows.append(dict(pair=sid, mouse=e['mouse'], group=g, split=s, dir=di, set=name, m=m, n_removed=k_of[name], n_TI=int((cls == 'TI').sum()), n_TD=int((cls == 'TD').sum()), **q))
    return rows


# ── support: one pseudo-population of all pairs ───────────────────────────────────────────────────
def pooled_rows(E, g, rng, n_draws=L.N_DRAWS):
    cls = np.concatenate([e['G'][g]['cls'] for e in E.values()]); n = len(cls); allg = np.arange(n)
    Zs = [L.zscore(e['conf']['X'][:, e['G'][g]['cols']]) for e in E.values()]
    conds = {k: [designs(e['conf'])[k] for e in E.values()] for k in ('rc', 'vc')}
    m = {k: min(int(np.bincount(c, minlength=4).min()) for c in v) for k, v in conds.items()}
    ti, td, it = (np.flatnonzero(cls == k) for k in ('TI', 'TD', 'Int'))
    draws = {k: [] for k in ('full', '-TI', '-TD', '-rTI', '-rTD', '-IntTD')}
    for _ in range(n_draws):
        Xb = {k: np.concatenate([Z[D.balanced_index(c, m[k], rng, 1)[0]] for Z, c in zip(Zs, conds[k])], axis=-1) for k in conds}   # (4, m, n): trials paired at random across pairs
        sets = {'full': allg, '-TI': np.setdiff1d(allg, ti), '-TD': np.setdiff1d(allg, td), '-rTI': np.setdiff1d(allg, rng.choice(allg, len(ti), replace=False)),
                '-rTD': np.setdiff1d(allg, rng.choice(allg, len(td), replace=False)), '-IntTD': np.setdiff1d(allg, rng.choice(it, len(td), replace=False))}
        for name, cols in sets.items():
            Xr, Xv = Xb['rc'][..., cols], Xb['vc'][..., cols]
            wr, wv = D.within_dichotomies(Xr), D.within_dichotomies(Xv)
            draws[name].append(dict(within=float(D.within_task_choice(Xr)), across=float(D.ccgp(Xr, ('choice',))['choice']), rcx=float(wr['xor']), stim=float(wv['task']), followvis=float(wv['xor'])))
    rows = []
    for name, d in draws.items():
        T = pd.DataFrame(d); F = pd.DataFrame(draws['full'])
        for q in T.columns:
            rows.append(dict(group=g, set=name, quantity=q, n_units=n - {'full': 0, '-TI': len(ti), '-rTI': len(ti)}.get(name, len(td)), m_rc=m['rc'], m_vc=m['vc'],
                             mean=T[q].mean(), sd_draws=T[q].std(), change_from_full=(T[q] - F[q]).mean(), sd_change=(T[q] - F[q]).std()))
    return rows


# ── T0: per-neuron tuning ─────────────────────────────────────────────────────────────────────────
def _dprime(X, cond, contrast):
    """Signed effect of a contrast of the four cell means in units of the pooled within-cell SD, per neuron."""
    mu = np.stack([X[cond == k].mean(0) for k in range(4)]); n = np.bincount(cond, minlength=4)
    var = sum((n[k] - 1) * X[cond == k].var(0, ddof=1) for k in range(4)) / (n.sum() - 4)
    sd = np.sqrt(var); sd[sd == 0] = np.nan
    return (contrast[:, None] * mu).sum(0) / 2 / sd


def _cv_abs(X, cond, contrast, rng, n_splits=20):
    """Cross-validated magnitude: sign of the effect in one half of the trials x the effect in the other half (mean over
    splits and directions). Unbiased for the size of a consistent effect; 0 in expectation for an untuned neuron."""
    acc = []
    for _ in range(n_splits):
        A = np.zeros(len(cond), bool)
        for k in range(4):
            i = rng.permutation(np.flatnonzero(cond == k)); A[i[:len(i) // 2]] = True
        a, b = _dprime(X[A], cond[A], contrast), _dprime(X[~A], cond[~A], contrast)
        acc.append(.5 * (np.sign(a) * b + np.sign(b) * a))
    return np.nanmean(acc, 0)


def neuron_rows(sid, e, g, rng):
    G = e['G'][g]; p, c = e['prim'], e['conf']
    Xp, Xc = p['X'][:, G['cols']].astype(float), c['X'][:, G['cols']].astype(float)
    pc = D.conditions(p['y'], p['ctx']); rc = D.conditions(c['y'], c['rule']); xv = 2 * c['vis'] + c['rcx']
    vc = 2 * c['vis'] + c['y']
    V1, V2 = np.array([-1, 1, 0, 0]) * 2, np.array([0, 0, -1, 1]) * 2        # choice inside condition 1 / 2 (x2: _dprime halves)
    MAIN_A, XOR = np.array([-1, -1, 1, 1]), D.DICH['xor']
    d = dict(pair=sid, mouse=e['mouse'], group=g, col=G['cols'], cls=G['cls'], prim_snCCGP=G['idx'],
             prim_d_vis=_dprime(Xp, pc, V1), prim_d_aud=_dprime(Xp, pc, V2), prim_d_xor=_dprime(Xp, pc, XOR),
             conf_d_choice_visrule=_dprime(Xc, rc, V1), conf_d_choice_audrule=_dprime(Xc, rc, V2),
             conf_d_rcx=_dprime(Xc, rc, XOR), conf_d_stim=_dprime(Xc, vc, MAIN_A),
             conf_cv_choice=_cv_abs(Xc, rc, D.DICH['choice'], rng), conf_cv_rcx=_cv_abs(Xc, rc, XOR, rng),
             conf_cv_stim=_cv_abs(Xc, vc, MAIN_A, rng), conf_cv_followvis=_cv_abs(Xc, vc, XOR, rng), prim_cv_xor=_cv_abs(Xp, pc, XOR, rng), prim_cv_choice=_cv_abs(Xp, pc, D.DICH['choice'], rng))
    return pd.DataFrame(d)


def trial_table(E):
    rows = []
    for sid, e in E.items():
        c, p = e['conf'], e['prim']
        rc = np.bincount(D.conditions(c['y'], c['rule']), minlength=4); xv = np.bincount(2 * c['vis'] + c['rcx'], minlength=4); pc = np.bincount(D.conditions(p['y'], p['ctx']), minlength=4)
        cube = np.bincount(4 * (c['rule'] - 1) + 2 * c['vis'] + c['y'], minlength=8)
        rows.append(dict(pair=sid, mouse=e['mouse'], incongruent=len(c['y']), congruent=len(e['cong']['y']), accuracy=c['oc'].mean(), accuracy_visrule=c['oc'][c['rule'] == 1].mean(), accuracy_audrule=c['oc'][c['rule'] == 2].mean(),
                         phi_rcx_stim=float(np.corrcoef(c['rcx'], c['vis'])[0, 1]), min_rule_x_choice=rc.min(), min_stim_x_choice=np.bincount(2 * c['vis'] + c['y'], minlength=4).min(), min_stim_x_outcome=xv.min(), min_cube=cube.min(),
                         priming_trials=len(p['y']), priming_accuracy=p['oc'].mean(), min_priming_cell=pc.min(),
                         **{f'n_{g}': len(e['G'][g]['cls']) for g in L.GROUPS}, **{f'{k}_{g}': int((e['G'][g]['cls'] == k).sum()) for g in L.GROUPS for k in ('TI', 'Int', 'TD')}))
    return pd.DataFrame(rows)


if __name__ == '__main__':
    t0 = time.time()
    E = L.load(); print('gate (Fig. 6 counts):', L.gate(E), flush=True)
    TT = trial_table(E); TT.to_csv(L.results('trials.csv'), index=False)
    S, F, M, N, PO = [], [], [], [], []
    for gi, g in enumerate(L.GROUPS):
        for si, (sid, e) in enumerate(E.items()):
            S += session_rows(sid, e, g, np.random.default_rng([L.SEED, gi, si, 0]))
            F += frozen_rows(sid, e, g, np.random.default_rng([L.SEED, gi, si, 1]))
            M += matched_rows(sid, e, g, np.random.default_rng([L.SEED, gi, si, 2]))
            N.append(neuron_rows(sid, e, g, np.random.default_rng([L.SEED, gi, si, 3])))
            print(f'  {g} {sid}  {time.time() - t0:.0f} s', flush=True)
        PO += pooled_rows(E, g, np.random.default_rng([L.SEED, gi, 99, 4]))
    pd.DataFrame(S).to_csv(L.results('sessions.csv'), index=False); pd.DataFrame(F).to_csv(L.results('frozen.csv'), index=False)
    Mm = pd.DataFrame(M); Mm.to_csv(L.results('matched_rows.csv'), index=False)
    num = [c for c in Mm.columns if c.startswith(('uni_', 'conf_'))] + ['m', 'n_removed', 'n_TI', 'n_TD']
    Mm.groupby(['pair', 'mouse', 'group', 'set'], as_index=False).agg(n_rows=('split', 'size'), **{c: (c, 'mean') for c in num}).to_csv(L.results('matched.csv'), index=False)
    pd.concat(N, ignore_index=True).to_csv(L.results('neurons.csv'), index=False); pd.DataFrame(PO).to_csv(L.results('pooled.csv'), index=False)
    print(f'done, {time.time() - t0:.0f} s')
