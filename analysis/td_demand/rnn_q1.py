"""TD-demand Q1: does task demand change the TI / TD mix of the multitask RNNs once the task relationship is held fixed?

Networks: multitask_ti_td run q1_relu_shared (10 ReLU networks, all pass 0.90 on every DM-family task). Definitions are the main
RNN figure's and are imported, never changed: 'pre' window (last 300 ms before go), choice = hemifield of the network's own
response (errors included), index = analysis/sn_ccgp.py fast estimator, choice units = q1 `group` of the pair on the standard
analysis trials, TI / TD = the pooled main-figure cuts (ed_compute.unit_table: snCCGP >= 0.634 / <= 0.481).

Steps (`python -m analysis.td_demand.rnn_q1 <step> [...]`; results -> multitask_ti_td/ed_cache/td_demand/<step>.pkl):
    sims    re-simulated test trials (trained weights, noise on, fixed timing, grid directions) with chosen coherences:
              base     DM 1 / DM 2 / Ctx DM 1 / Ctx DM 2 at the training coherences, 1920 trials each
              off      Ctx DM 1 / Ctx DM 2 with the irrelevant modality switched off, 960 trials each
              sweep    the four tasks at fixed |relevant coherence| levels (COH_LEVELS), 480 trials each; Ctx DM irrelevant
                       modality keeps its training distribution
            -> sims_<name>.npz (pre-window rates float16, choice, truth, Yang performance, cue sides, coherences)
              family   all 10 DM-family tasks at the training coherences, 1920 trials each
    pairs   step 1 (pilot reproduction): % TI / % TD per DM-family pair and network from the stored q1 units (480 trials per task,
            choices not balanced) with its label-shuffle floor
    family  step 1 done properly: every DM-family pair on the 'family' trials, balanced, one matched count, shuffle floor
    congr   step 2: Ctx DM 1 vs Ctx DM 2 within congruent / incongruent trials, mixed trials, distractor off; and DM 1 vs DM 2 on
            fresh trials; all at one matched count per (task x choice) cell, N_DRAWS subsamples; cue-side vs choice-side coding
    sweep   step 3: the index per coherence level for DM 1 vs DM 2 and Ctx DM 1 vs Ctx DM 2, matched counts across levels,
            within-accuracy reweighting
    hard    step 3b: Ctx DM pair, coherence x congruency x coder class (step 2), one matched count, label-shuffle floor
    geom    step 3c: step 3 on trials with left / right choices balanced inside every stimulus-axis orientation (near chance the
            network's choice follows the axis orientation with a task-specific mapping, which makes position coders look TD)
"""
from __future__ import annotations

import os
import pickle
import sys
import time

import torch                                                              # noqa: F401  before sklearn: the other order segfaults (OpenMP)
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from analysis import sn_ccgp as sn                                        # noqa: E402
from multitask_ti_td import q1 as Q, ed_compute as E                      # noqa: E402
from multitask_ti_td.tasks import GRACE, hemifield, popvec, ring_slice, performance   # noqa: E402
from multitask_ti_td.train import RUNS, load_nets, run_trials              # noqa: E402

RUN = 'q1_relu_shared'
CACHE = os.path.join(ROOT, 'multitask_ti_td', 'ed_cache', 'td_demand')
WIN = Q.WINDOWS['pre']
DM4 = ['DM 1', 'DM 2', 'Ctx DM 1', 'Ctx DM 2']
REL = {'DM 1': 0, 'DM 2': 1, 'Ctx DM 1': 0, 'Ctx DM 2': 1}               # relevant modality (input ring)
COH_LEVELS = [0.0025, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.4, 0.8]       # training (easy_dm): 0.1, 0.2, 0.4, 0.8
N_DRAWS = 20
SEED = 2026


def save(name, obj):
    os.makedirs(CACHE, exist_ok=True)
    with open(os.path.join(CACHE, f'{name}.pkl'), 'wb') as f:
        pickle.dump(obj, f)
    print(f'  -> {os.path.relpath(os.path.join(CACHE, name + ".pkl"), ROOT)}', flush=True)


def load(name):
    with open(os.path.join(CACHE, f'{name}.pkl'), 'rb') as f:
        return pickle.load(f)


# ═══ simulation ═════════════════════════════════════════════════════════════════════════════════════════════════════════
def trial_params(bat, rng, task, n, coh=None, distractor='on'):
    """Test-trial parameters of a DM task with optional overrides. coh: |coherence| of the relevant modality (sign kept random);
    distractor 'off' zeroes the irrelevant modality of Ctx DM. Returns params plus the coherence and cue side of each modality
    (side = hemifield of the stimulus that modality favours; NaN where the modality is absent)."""
    P = bat.sample(rng, n, task=task, test=True)
    s0, ring = P['ev_s0'], P['ev_ring']
    d1, d2 = P['meta']['stim1_dir'], P['meta']['stim2_dir']
    axis = np.round(np.rad2deg(d1)).astype(int) % 180                     # stimulus axis orientation (d2 = d1 + 180 deg)
    if task not in REL:                                                    # other DM-family tasks: as generated, no overrides
        assert coh is None and distractor == 'on'
        nan = np.full(n, np.nan)
        return P, dict(coh1=nan, coh2=nan, side1=nan, side2=nan, axis=axis)
    cm = {}
    for m in (0, 1):
        ev = [e for e in range(4) if (ring[0, e] == m) and e < P['n_ev'][0]]
        if not ev:
            cm[m] = np.full(n, np.nan); continue
        assert len(ev) == 2 and (ring[:, ev] == m).all()
        g = 0.5 * (s0[:, ev[0]] + s0[:, ev[1]]); c = 0.5 * (s0[:, ev[0]] - s0[:, ev[1]])     # stimulus 1 event first
        if coh is not None and m == REL[task]:
            c = coh * np.sign(c)
        s0[:, ev[0]], s0[:, ev[1]] = g + c, g - c
        if distractor == 'off' and m != REL[task]:
            s0[:, ev] = 0.0; c = np.full(n, np.nan)
        cm[m] = c
    c_rel = cm[REL[task]]
    P['resp_dir'] = np.where(c_rel > 0, d1, d2) % (2 * np.pi)
    side = {m: np.where(np.isnan(cm[m]), np.nan, hemifield(np.where(cm[m] > 0, d1, d2))) for m in (0, 1)}
    return P, dict(coh1=cm[0], coh2=cm[1], side1=side[0], side2=side[1], axis=axis)


def simulate(net, bat, cfg, task, n, rng, device, coh=None, distractor='on', chunk=160):
    P, info = trial_params(bat, rng, task, n, coh, distractor)
    assert len(np.unique(P['resp_on'])) == 1 and len(np.unique(P['T'])) == 1
    r0, T = int(P['resp_on'][0]), int(P['T'][0])
    X, Y, OK = [], [], []
    for s in range(0, n, chunk):
        sub = {k: (v[s:s + chunk] if k != 'meta' else None) for k, v in P.items()}
        Z, R = run_trials(net, bat, sub, device, noise=True, keep_rates=True, sigma_in=cfg['sigma_in'], chunk=chunk)
        X.append(R[:, :, r0 + WIN[0]:r0 + WIN[1]].mean(2).astype(np.float16)); del R
        Y.append(hemifield(popvec(Z[:, :, r0 + GRACE:T, ring_slice(0)].mean(2))))
        OK.append(np.stack([performance(Z[k, :, T - 1], sub['respond'], sub['resp_dir'], sub['resp_ring']) for k in range(Z.shape[0])]))
    return dict(X=np.concatenate(X, 1), y=np.concatenate(Y, 1).astype(np.int8), ok=np.concatenate(OK, 1),
                truth=hemifield(P['resp_dir']).astype(np.int8), **info)


def run_sims(names=('base', 'off', 'sweep'), device='mps'):
    import torch
    net, bat, cfg, _ = load_nets(os.path.join(RUNS, RUN), device=device)
    plan = {'base': [(t, None, 'on', 1920) for t in DM4],
            'off': [(t, None, 'off', 960) for t in ('Ctx DM 1', 'Ctx DM 2')],
            'sweep': [(t, c, 'on', 480) for c in COH_LEVELS for t in DM4],
            'family': [(t, None, 'on', 1920) for t in DM_FAM]}
    for name in names:
        out = {}; t0 = time.time()
        for i, (t, c, dis, n) in enumerate(plan[name]):
            rng = np.random.default_rng([SEED, len(name), i]); torch.manual_seed(SEED * 100 + 10 * len(name) + i)
            with torch.no_grad():
                r = simulate(net, bat, cfg, t, n, rng, device, coh=c, distractor=dis)
            key = t if c is None else f'{t}|{c}'
            for k, v in r.items():
                out[f'{key}|{k}'] = v
            print(f'  {name} {key}: choice acc {np.mean(r["y"] == r["truth"][None]):.3f}, Yang perf {r["ok"].mean():.3f}', flush=True)
            if device == 'mps':
                torch.mps.empty_cache()
        os.makedirs(CACHE, exist_ok=True)
        np.savez(os.path.join(CACHE, f'sims_{name}.npz'), seeds=np.array(net.seeds), **out)
        print(f'sims_{name}: {time.time() - t0:.0f}s', flush=True)


def load_sims(name):
    z = np.load(os.path.join(CACHE, f'sims_{name}.npz'))
    return {k: z[k] for k in z.files}


# ═══ shared helpers ═════════════════════════════════════════════════════════════════════════════════════════════════════
def units_of_pair(a, b):
    """{seed: group-unit indices} and the pooled cuts, from the main-figure unit table (0.90 exclusion)."""
    U, _, cuts = E.unit_table(RUN)
    u = U[(U.task_a == a) & (U.task_b == b)]
    return {int(s): g.unit.to_numpy() for s, g in u.groupby('seed')}, cuts


def index(X, y, ctx):
    r = sn._summarise(sn._decode_matrix(X.astype(float), y.astype(int), ctx.astype(int), method='fast'))
    return np.asarray(r['snCCGP']), np.asarray(r['sn_within_1']), np.asarray(r['sn_within_2'])


def cell_counts(y, ctx):
    return [int(((ctx == c) & (y == v)).sum()) for c in (1, 2) for v in (0, 1)]


def subsample(y, ctx, n_cell, rng):
    idx = [rng.choice(np.flatnonzero((ctx == c) & (y == v)), n_cell, replace=False) for c in (1, 2) for v in (0, 1)]
    return np.sort(np.concatenate(idx))


def dprime(X, y):
    m1, m0 = X[y == 1].mean(0), X[y == 0].mean(0)
    s = np.sqrt(0.5 * (X[y == 1].var(0) + X[y == 0].var(0)))
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(s > 0, (m1 - m0) / s, 0.0)


def auc_sel(X, lab):
    return E._auc_sel(X, lab.astype(int))


def classify(v, cuts):
    lo, hi = cuts
    return np.where(v >= hi, 'TI', np.where(v <= lo, 'TD', 'Int'))


def wilcox(a, b):
    from scipy.stats import wilcoxon
    a, b = np.asarray(a, float), np.asarray(b, float); ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 2 or np.allclose(a[ok], b[ok]):
        return np.nan
    exact = not np.any(a[ok] == b[ok])                                   # exact p unless there are zero differences
    return float(wilcoxon(a[ok], b[ok], method='exact' if exact else 'approx').pvalue)


# ═══ step 1 · DM-family pair table ══════════════════════════════════════════════════════════════════════════════════════
DM_FAM = ['DM 1', 'DM 2', 'Ctx DM 1', 'Ctx DM 2', 'MultSen DM', 'Dly DM 1', 'Dly DM 2', 'Ctx Dly DM 1', 'Ctx Dly DM 2', 'MultSen Dly DM']


def task_props(t):
    rel = 'both' if 'MultSen' in t else ('1' if t.endswith('1') else '2')
    return dict(rel=rel, distractor=t.startswith('Ctx'), delay='Dly' in t, inputs={'1': {1}, '2': {2}, 'both': {1, 2}}[rel] | ({1, 2} if t.startswith('Ctx') else set()))


def pair_props(a, b):
    pa, pb = task_props(a), task_props(b)
    if 'both' in (pa['rel'], pb['rel']):
        relm = 'one integrates both'
    else:
        relm = 'same' if pa['rel'] == pb['rel'] else 'different'
    return dict(rel_modality=relm, n_distractor=int(pa['distractor']) + int(pb['distractor']),
                delay={0: 'no delay', 1: 'one delayed', 2: 'both delayed'}[int(pa['delay']) + int(pb['delay'])],
                input_shared=len(pa['inputs'] & pb['inputs']) / len(pa['inputs'] | pb['inputs']))


def step_pairs():
    U, P, cuts = E.unit_table(RUN)
    u = U[U.task_a.isin(DM_FAM) & U.task_b.isin(DM_FAM)]
    g = (u.groupby(['task_a', 'task_b', 'seed']).agg(n=('unit', 'size'), TI=('cls_ti', lambda c: np.mean(c == 'TI')),
                                                      TD=('cls_ti', lambda c: np.mean(c == 'TD')), median=('snCCGP', 'median'))
         .reset_index())
    props = pd.DataFrame([dict(task_a=a, task_b=b, **pair_props(a, b)) for a, b in g[['task_a', 'task_b']].drop_duplicates().itertuples(index=False)])
    g = g.merge(props, on=['task_a', 'task_b'])
    # label-shuffle floor at the stored count (q1 features, choice shuffled within task, 3 draws)
    F = Q.load_features(RUN); seeds = [int(s) for s in F['seeds']]; null = []
    for (a, b, s), gu in u.groupby(['task_a', 'task_b', 'seed']):
        X, y, ctx = Q.session(F, a, b, Q.primary_window(a, b), seeds.index(int(s)))
        rng = np.random.default_rng([SEED, 1, int(s)]); v = []
        for _ in range(3):
            yy = y.copy()
            for c in (1, 2):
                m = ctx == c; yy[m] = rng.permutation(yy[m])
            v.append(np.mean(classify(index(X[:, gu.unit.to_numpy()], yy, ctx)[0], cuts) == 'TD'))
        null.append(dict(task_a=a, task_b=b, seed=s, null_TD=float(np.mean(v))))
    g = g.merge(pd.DataFrame(null), on=['task_a', 'task_b', 'seed'])
    save('pairs', dict(table=g, cuts=cuts))
    return g


def _family_job(S, a, b, k, s, u, n_cell, cuts, n_draws):
    X, y, ctx, _ = _session(S, a, b, k)
    rng = np.random.default_rng([SEED, 6, s, DM_FAM.index(a), DM_FAM.index(b)])
    r = _draws(X, y, ctx, u, n_cell, cuts, rng, n_draws); nul = _draws(X, y, ctx, u, n_cell, cuts, rng, 2, shuffle=True)
    return dict(task_a=a, task_b=b, seed=s, n_cell=n_cell, n_units=len(u), TI=r['TI'], TD=r['TD'], median=float(np.nanmedian(r['idx'])),
                null_TD=nul['TD'], null_TI=nul['TI'])


def step_family(n_draws=5):
    """Step 1 done properly: every DM-family pair on fresh trials (1920 per task), choice-balanced, ONE matched count per
    (task x choice) cell for all pairs of a network, label-shuffle floor per pair. Units = the pair's main-figure choice units."""
    from joblib import Parallel, delayed
    S = load_sims('family'); seeds = [int(s) for s in S['seeds']]
    U, _, cuts = E.unit_table(RUN)
    U = U[U.task_a.isin(DM_FAM) & U.task_b.isin(DM_FAM)]
    n_cell = {s: min(min(int((S[f'{t}|y'][k] == v).sum()) for v in (0, 1)) for t in DM_FAM) for k, s in enumerate(seeds)}
    jobs = [(a, b, seeds.index(int(s)), int(s), g.unit.to_numpy()) for (a, b, s), g in U.groupby(['task_a', 'task_b', 'seed'])]
    sub = lambda a, b: {key: v for key, v in S.items() if key.split('|')[0] in (a, b)}
    rows = Parallel(n_jobs=8)(delayed(_family_job)(sub(a, b), a, b, k, s, u, n_cell[s], cuts, n_draws) for a, b, k, s, u in jobs)
    g = pd.DataFrame(rows)
    props = pd.DataFrame([dict(task_a=a, task_b=b, **pair_props(a, b)) for a, b in g[['task_a', 'task_b']].drop_duplicates().itertuples(index=False)])
    g = g.merge(props, on=['task_a', 'task_b'])
    save('family', dict(table=g, cuts=cuts, n_cell=n_cell))
    return g


# ═══ step 2 · congruent vs incongruent inside Ctx DM 1 vs Ctx DM 2; distractor off ═════════════════════════════════════
def _session(S, a, b, k, sel_a=None, sel_b=None):
    """Concatenate tasks a (ctx 1) and b (ctx 2) of network k from a sims dict, optionally restricted to trial masks."""
    ia = np.arange(len(S[f'{a}|truth'])) if sel_a is None else np.flatnonzero(sel_a)
    ib = np.arange(len(S[f'{b}|truth'])) if sel_b is None else np.flatnonzero(sel_b)
    X = np.vstack([S[f'{a}|X'][k][ia], S[f'{b}|X'][k][ib]]).astype(float)
    y = np.concatenate([S[f'{a}|y'][k][ia], S[f'{b}|y'][k][ib]]).astype(int)
    ctx = np.concatenate([np.ones(len(ia), int), np.full(len(ib), 2)])
    extra = {key: np.concatenate([S[f'{a}|{key}'][ia], S[f'{b}|{key}'][ib]]) for key in ('side1', 'side2', 'coh1', 'coh2', 'truth', 'axis')}
    return X, y, ctx, extra


def _draws(X, y, ctx, units, n_cell, cuts, rng, n_draws, shuffle=False):
    """Mean over draws of the per-unit index (matched n_cell per task x choice cell) -> per-unit index, within, % TI / % TD."""
    ix, w1, w2, ti, td = [], [], [], [], []
    for _ in range(n_draws):
        s = subsample(y, ctx, n_cell, rng); yy = y[s].copy()
        if shuffle:
            for c in (1, 2):
                m = ctx[s] == c; yy[m] = rng.permutation(yy[m])
        v, a, b = index(X[s][:, units], yy, ctx[s])
        ix.append(v); w1.append(a); w2.append(b)
        cl = classify(v, cuts); ti.append(np.mean(cl == 'TI')); td.append(np.mean(cl == 'TD'))
    return dict(idx=np.nanmean(ix, 0), w1=np.nanmean(w1, 0), w2=np.nanmean(w2, 0), TI=float(np.mean(ti)), TD=float(np.mean(td)),
                idx_draws=np.array(ix))


def step_congr(n_draws=N_DRAWS):
    S, O = load_sims('base'), load_sims('off'); seeds = [int(s) for s in S['seeds']]
    units_ctx, cuts = units_of_pair('Ctx DM 1', 'Ctx DM 2'); units_dm, _ = units_of_pair('DM 1', 'DM 2')
    nets, unit_rows = [], []
    for k, s in enumerate(seeds):
        rng = np.random.default_rng([SEED, 2, s])
        cong = {t: np.sign(S[f'{t}|coh1']) == np.sign(S[f'{t}|coh2']) for t in ('Ctx DM 1', 'Ctx DM 2')}
        sess = {'congruent': _session(S, 'Ctx DM 1', 'Ctx DM 2', k, cong['Ctx DM 1'], cong['Ctx DM 2']),
                'incongruent': _session(S, 'Ctx DM 1', 'Ctx DM 2', k, ~cong['Ctx DM 1'], ~cong['Ctx DM 2']),
                'mixed': _session(S, 'Ctx DM 1', 'Ctx DM 2', k),
                'distractor off': _session(O, 'Ctx DM 1', 'Ctx DM 2', k),
                'DM 1 vs DM 2': _session(S, 'DM 1', 'DM 2', k)}
        n_cell = min(min(cell_counts(v[1], v[2])) for v in sess.values())
        res = {}
        for cond, (X, y, ctx, ex) in sess.items():
            u = units_dm[s] if cond == 'DM 1 vs DM 2' else units_ctx[s]
            r = _draws(X, y, ctx, u, n_cell, cuts, rng, n_draws)
            nul = _draws(X, y, ctx, u, n_cell, cuts, rng, 5, shuffle=True)
            res[cond] = r
            d1, d2 = dprime(X[ctx == 1][:, u], y[ctx == 1]), dprime(X[ctx == 2][:, u], y[ctx == 2])
            acc = [float(np.mean(y[ctx == c] == ex['truth'][ctx == c])) for c in (1, 2)]
            nets.append(dict(seed=s, cond=cond, n_cell=n_cell, n_units=len(u), TI=r['TI'], TD=r['TD'], median=float(np.nanmedian(r['idx'])),
                             within=float(np.nanmean(0.5 * (r['w1'] + r['w2']))), null_TD=nul['TD'], null_TI=nul['TI'],
                             acc_1=acc[0], acc_2=acc[1], frac_reversed=float(np.mean(d1 * d2 < 0))))
            if cond != 'DM 1 vs DM 2':
                unit_rows.append(pd.DataFrame(dict(seed=s, cond=cond, unit=u, idx=r['idx'], w1=r['w1'], w2=r['w2'], d1=d1, d2=d2)))
        # cue-side vs choice-side coding on incongruent trials pooled over the two rules (all incongruent trials)
        X, y, ctx, ex = sess['incongruent']; u = units_ctx[s]
        sel = pd.DataFrame(dict(seed=s, unit=u, sel_m1=auc_sel(X[:, u], ex['side1']), sel_m2=auc_sel(X[:, u], ex['side2']),
                                sel_choice=auc_sel(X[:, u], y)))
        unit_rows.append(sel.assign(cond='coding'))
    N = pd.DataFrame(nets)
    Uall = pd.concat(unit_rows, ignore_index=True)
    coding = Uall[Uall.cond == 'coding'][['seed', 'unit', 'sel_m1', 'sel_m2', 'sel_choice']]
    Uidx = Uall[Uall.cond != 'coding'].drop(columns=['sel_m1', 'sel_m2', 'sel_choice']).merge(coding, on=['seed', 'unit'])
    Uidx['cls'] = classify(Uidx.idx.to_numpy(), cuts)
    Uidx['coder'] = np.where(np.fmax(Uidx.sel_m1, Uidx.sel_m2) > Uidx.sel_choice, 'cue side', 'choice side')
    save('congr', dict(nets=N, units=Uidx, cuts=cuts))
    return N, Uidx


# ═══ step 3 · coherence sweep ═══════════════════════════════════════════════════════════════════════════════════════════
SWEEP_PAIRS = [('DM 1', 'DM 2'), ('Ctx DM 1', 'Ctx DM 2')]
W_BINS = np.array([0.55, 0.6, 0.65, 0.7, 0.8, 0.9, 1.0001])


def step_sweep(n_draws=10):
    S = load_sims('sweep'); seeds = [int(s) for s in S['seeds']]
    nets, unit_rows = [], []
    for a, b in SWEEP_PAIRS:
        units, cuts = units_of_pair(a, b)
        for k, s in enumerate(seeds):
            rng = np.random.default_rng([SEED, 3, s, len(a)])
            sess = {c: _session(S, f'{a}|{c}', f'{b}|{c}', k) for c in COH_LEVELS}
            n_cell = min(min(cell_counts(v[1], v[2])) for v in sess.values())
            u = units[s]
            for c, (X, y, ctx, ex) in sess.items():
                r = _draws(X, y, ctx, u, n_cell, cuts, rng, n_draws)
                nul = _draws(X, y, ctx, u, n_cell, cuts, rng, 3, shuffle=True)
                acc = [float(np.mean(y[ctx == cc] == ex['truth'][ctx == cc])) for cc in (1, 2)]
                d1, d2 = dprime(X[ctx == 1][:, u], y[ctx == 1]), dprime(X[ctx == 2][:, u], y[ctx == 2])
                unit_rows.append(pd.DataFrame(dict(pair=f'{a} vs {b}', seed=s, coh=c, unit=u, idx=r['idx'], w1=r['w1'], w2=r['w2'],
                                                   d1=d1, d2=d2)))
                wi = 0.5 * (r['w1'] + r['w2'])
                nets.append(dict(pair=f'{a} vs {b}', seed=s, coh=c, n_cell=n_cell, acc=float(np.mean(acc)), TI=r['TI'], TD=r['TD'], null_TD=nul['TD'],
                                 median=float(np.nanmedian(r['idx'])), within=float(np.nanmean(wi)),
                                 norm_transfer=float((np.nanmean(r['idx']) - .5) / (np.nanmean(wi) - .5))))
    N = pd.DataFrame(nets); Uu = pd.concat(unit_rows, ignore_index=True)
    Uu['cls'] = classify(Uu.idx.to_numpy(), cuts)
    Uu['within'] = 0.5 * (Uu.w1 + Uu.w2); Uu['gate'] = np.fmax(Uu.w1, Uu.w2) >= Q.GROUP_MIN
    # within-accuracy matched % TD / % TI: units still choice-selective at the level, reweighted (per network and pair) to the
    # within-accuracy histogram pooled over levels; bins empty at a level are dropped and the weights renormalised
    rows = []
    for (p, s), g in Uu[Uu.gate].groupby(['pair', 'seed']):
        bins = np.digitize(g.within, W_BINS) - 1
        ref = np.bincount(bins[(bins >= 0) & (bins < len(W_BINS) - 1)], minlength=len(W_BINS) - 1).astype(float)
        for c, gc in g.groupby('coh'):
            bc = np.digitize(gc.within, W_BINS) - 1
            vals = {cl: [] for cl in ('TI', 'TD')}; ws = []
            for j in range(len(W_BINS) - 1):
                m = bc == j
                if m.sum() == 0 or ref[j] == 0:
                    continue
                ws.append(ref[j])
                for cl in vals:
                    vals[cl].append(np.mean(gc.cls.to_numpy()[m] == cl))
            ws = np.array(ws) / np.sum(ws) if ws else np.array([])
            rows.append(dict(pair=p, seed=s, coh=c, n_gated=len(gc), TI_matched=float(np.dot(ws, vals['TI'])) if len(ws) else np.nan,
                             TD_matched=float(np.dot(ws, vals['TD'])) if len(ws) else np.nan,
                             TD_gated=float(np.mean(gc.cls == 'TD')), TI_gated=float(np.mean(gc.cls == 'TI'))))
    N = N.merge(pd.DataFrame(rows), on=['pair', 'seed', 'coh'], how='left')
    save('sweep', dict(nets=N, units=Uu, cuts=cuts, levels=COH_LEVELS))
    return N, Uu


# ═══ step 3b · who changes with difficulty: cue-side vs choice-side coders, congruent vs incongruent, per coherence ═════
HARD_LEVELS = [0.01, 0.02, 0.05, 0.2, 0.8]


def step_hard(n_draws=10):
    """Ctx DM 1 vs Ctx DM 2 sweep trials split by congruency, at ONE matched count per network over every (level, trial type)
    cell; per coder class (step 2, defined on training-coherence incongruent trials) the mean index, within and % TD, plus the
    label-shuffle % TD at the same count. Diagnostic: the same with each task's mean rate removed (threshold-offset check)."""
    S = load_sims('sweep'); C = load('congr'); cuts = C['cuts']
    cod = C['units'][C['units'].cond == 'incongruent']
    units, _ = units_of_pair('Ctx DM 1', 'Ctx DM 2'); seeds = [int(s) for s in S['seeds']]
    rows = []
    for k, s in enumerate(seeds):
        u = units[s]; co = cod[cod.seed == s].set_index('unit').loc[u].coder.to_numpy()
        sess = {}
        for c in HARD_LEVELS:
            cg = {t: np.sign(S[f'{t}|{c}|coh1']) == np.sign(S[f'{t}|{c}|coh2']) for t in ('Ctx DM 1', 'Ctx DM 2')}
            sess[(c, 'congruent')] = _session(S, f'Ctx DM 1|{c}', f'Ctx DM 2|{c}', k, cg['Ctx DM 1'], cg['Ctx DM 2'])
            sess[(c, 'incongruent')] = _session(S, f'Ctx DM 1|{c}', f'Ctx DM 2|{c}', k, ~cg['Ctx DM 1'], ~cg['Ctx DM 2'])
        n = min(min(cell_counts(v[1], v[2])) for v in sess.values())
        rng = np.random.default_rng([SEED, 4, s])
        for (c, typ), (X, y, ctx, ex) in sess.items():
            for centred in (False, True):
                Xc = X.copy()
                if centred:
                    for t in (1, 2):
                        Xc[ctx == t] -= Xc[ctx == t].mean(0)
                r = _draws(Xc, y, ctx, u, n, cuts, rng, n_draws)
                nul = _draws(Xc, y, ctx, u, n, cuts, rng, 3, shuffle=True)
                cl = classify(r['idx'], cuts); wi = 0.5 * (r['w1'] + r['w2'])
                for cd in ('choice side', 'cue side'):
                    m = co == cd
                    rows.append(dict(seed=s, coh=c, typ=typ, centred=centred, coder=cd, n_cell=n, n_units=int(m.sum()),
                                     acc=float(np.mean(y == ex['truth'])), TD=float(np.mean(cl[m] == 'TD')), idx=float(np.nanmean(r['idx'][m])),
                                     within=float(np.nanmean(wi[m])), null_TD=nul['TD']))
    D = pd.DataFrame(rows)
    save('hard', dict(table=D, cuts=cuts, levels=HARD_LEVELS))
    return D


# ═══ step 3c · choice balanced within stimulus axis orientation ═════════════════════════════════════════════════════════
def axis_balanced(y, ctx, axis, rng):
    """Trial indices with equal left / right choices inside every (task, axis orientation) cell, so the stimulus geometry
    carries no information about the choice."""
    keep = []
    for c in (1, 2):
        for o in np.unique(axis):
            m = (ctx == c) & (axis == o)
            l, r = np.flatnonzero(m & (y == 0)), np.flatnonzero(m & (y == 1))
            k = min(len(l), len(r))
            if k:
                keep += [rng.choice(l, k, replace=False), rng.choice(r, k, replace=False)]
    return np.sort(np.concatenate(keep)) if keep else np.array([], int)


def step_geom(n_draws=10, levels=(0.02, 0.05, 0.1, 0.2, 0.8), min_cell=20):
    """Step 3 again on axis-balanced trials (one balanced set per network and level, then the matched-count draws).
    A network enters a level only if its balanced set keeps >= min_cell trials per (task x choice) cell."""
    S = load_sims('sweep'); seeds = [int(s) for s in S['seeds']]; rows = []
    C = load('congr'); cod = C['units'][C['units'].cond == 'incongruent']
    for a, b in SWEEP_PAIRS:
        units, cuts = units_of_pair(a, b)
        for k, s in enumerate(seeds):
            rng = np.random.default_rng([SEED, 5, s, len(a)]); u = units[s]
            sess = {}
            for c in levels:
                X, y, ctx, ex = _session(S, f'{a}|{c}', f'{b}|{c}', k)
                keep = axis_balanced(y, ctx, ex['axis'], rng)
                sess[c] = (X[keep], y[keep], ctx[keep], {kk: v[keep] for kk, v in ex.items()})
            cnt = {c: min(cell_counts(v[1], v[2])) for c, v in sess.items()}
            ok = [c for c in levels if cnt[c] >= min_cell]
            if not ok:
                continue
            n = min(cnt[c] for c in ok)
            co = cod[cod.seed == s].set_index('unit').loc[u].coder.to_numpy() if a.startswith('Ctx') else None
            for c in ok:
                X, y, ctx, ex = sess[c]
                r = _draws(X, y, ctx, u, n, cuts, rng, n_draws); nul = _draws(X, y, ctx, u, n, cuts, rng, 3, shuffle=True)
                cl = classify(r['idx'], cuts); wi = 0.5 * (r['w1'] + r['w2'])
                row = dict(pair=f'{a} vs {b}', seed=s, coh=c, n_cell=n, acc=float(np.mean(y == ex['truth'])), TD=float(np.mean(cl == 'TD')),
                           TI=float(np.mean(cl == 'TI')), null_TD=nul['TD'], median=float(np.nanmedian(r['idx'])), mean_idx=float(np.nanmean(r['idx'])),
                           within=float(np.nanmean(wi)))
                if co is not None:
                    for cd in ('choice side', 'cue side'):
                        m = co == cd; row[f'idx_{cd}'] = float(np.nanmean(r['idx'][m])); row[f'TD_{cd}'] = float(np.mean(cl[m] == 'TD'))
                rows.append(row)
    D = pd.DataFrame(rows)
    save('geom', dict(table=D, levels=list(levels), min_cell=min_cell))
    return D


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser(); p.add_argument('steps', nargs='+', choices=['sims', 'pairs', 'family', 'congr', 'sweep', 'hard', 'geom', 'all'])
    p.add_argument('--device', default='mps'); p.add_argument('--sims', nargs='*', default=['base', 'off', 'sweep', 'family'])
    a = p.parse_args()
    st = ['sims', 'pairs', 'family', 'congr', 'sweep', 'hard', 'geom'] if 'all' in a.steps else a.steps
    for step in st:
        t0 = time.time()
        if step == 'sims':
            run_sims(a.sims, a.device)
        else:
            {'pairs': step_pairs, 'family': step_family, 'congr': step_congr, 'sweep': step_sweep, 'hard': step_hard, 'geom': step_geom}[step]()
        print(f'{step}: {time.time() - t0:.0f}s', flush=True)
