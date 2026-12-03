"""Read a trained network with the data pipeline: session generation, per-unit snCCGP, TI / TD labels, within / across /
XOR / task decoding, removal, behavioural silencing and robustness.

Every decoding definition is the paper's own code, imported:
    analysis.nulls_labelfree.reuse.function_namespace()   make_halves, zctx, cd_decode, _mean_res, PROP_TI/TD, MIN_UNITS,
                                                          MIN_PER, N_DRAWS_CLS, N_DRAWS_FIXED  (setup_population.py + Fig4 nb)
    analysis.sn_ccgp._decode_matrix / _summarise          per-unit snCCGP (nearest-centroid threshold, 5-fold within, signed)
    analysis.reuse_separation.lib.decoders                balanced four-condition XOR / task / choice decoder (pooled z)
The source hashes of the extracted paper functions are written into every result table.

A "session" = one network run on a balanced set of trials with private noise, features = decision-window mean rates,
labels = the network's own choice (errors included), task = context 1 / 2. The group (the analogue of the data's GLM
choice / direction class) = units with sn_within >= GROUP_MIN_WITHIN on the whole session and non-zero activity.
Labels: snCCGP on the label half of each interleaved split, pooled quartile cuts over the seeds of one condition (the
analogue of pooling over the sessions of one species), decoding on the other half, both directions.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from analysis.nulls_labelfree import reuse                                   # noqa: E402
from analysis import sn_ccgp as sn                                           # noqa: E402
from analysis.reuse_separation.lib import decoders as D                      # noqa: E402

NS = reuse.function_namespace()
make_halves, zctx, cd_decode, _mean_res = NS['make_halves'], NS['zctx'], NS['cd_decode'], NS['_mean_res']
PROP_TI, PROP_TD, MIN_UNITS, MIN_PER = NS['PROP_TI'], NS['PROP_TD'], NS['MIN_UNITS'], NS['MIN_PER']
N_DRAWS_CLS, N_DRAWS_FIXED = NS['N_DRAWS_CLS'], NS['N_DRAWS_FIXED']
SOURCE_HASH = dict(NS['_SOURCE_HASH'])
SPLITS = [('interleaved', s) for s in range(10)]        # the paper's 10 interleaved splits (its blocked split tests drift; a network has none)
DIRS = (('A', 'B'), ('B', 'A'))                        # (label half, decode half)
GROUP_MIN_WITHIN = 0.55
N_DRAWS_XOR = 50
POOL_NAME = {1: 'TI', 0: 'TD', -1: 'none'}
TD_MAX = 0.40                 # manipulation check: TD-pool median snCCGP must be <= this (v2; v1 used 0.52)


# ═══ session ════════════════════════════════════════════════════════════════════════════════════════════════════════
@torch.no_grad()
def generate_session(model, task, n_per_cell=200, seed=0, context_on=True, masked_loss=False, noise_scale=1.0, silence=None):
    """Balanced trials (n_per_cell per task x side), private noise on. Returns decision-window features and labels plus
    condition-mean traces for the schematic."""
    rng = np.random.default_rng([seed, 777])
    d = task.balanced(n_per_cell, rng, context_on=context_on, masked_loss=masked_loss, noise_scale=noise_scale)
    R, Y = model(torch.as_tensor(d['inputs']), noise=True, silence=silence)
    R, Y = R.numpy(), Y.numpy()
    y = task.choice(Y, d['task'])
    cond = 2 * d['task'] + d['side']
    traces = dict(rates=np.stack([R[cond == c].mean(0) for c in range(4)]),           # (4, T, N) condition means
                  outputs=np.stack([Y[cond == c].mean(0) for c in range(4)]),
                  inputs=np.stack([d['inputs'][cond == c].mean(0) for c in range(4)]))
    return dict(X=R[:, task.decision_window].mean(1), y=y.astype(int), ctx=(d['task'] + 1).astype(int),
                side=d['side'].astype(int), correct=(y == d['side']), offhead=task.offhead(Y, d['task']), traces=traces,
                mean_rate=R.mean((0, 1)), step_forward=d.get('step_forward', np.zeros(len(y), int)))


# ═══ per-unit index ═════════════════════════════════════════════════════════════════════════════════════════════════
def _dprime(X, y, m):
    """Signed d' per unit on trials m: (mean R - mean L) / pooled SD."""
    a, b = X[m & (y == 1)], X[m & (y == 0)]
    sd = np.sqrt(0.5 * (a.var(0) + b.var(0))); sd[sd == 0] = np.nan
    return (a.mean(0) - b.mean(0)) / sd


def unit_index(sess, pool, splits=SPLITS, pref=None, gmul=None):
    """One row per (split, half, unit): snCCGP, sn_within (both tasks), cross accuracies, signed d' per task, pool,
    group membership (from the whole session: half = 'all')."""
    X, y, ctx = sess['X'], sess['y'], sess['ctx']
    N = X.shape[1]
    rows = []

    def block(mask, mode, seed, half):
        M = sn._decode_matrix(X[mask], y[mask], ctx[mask], method='fast'); r = sn._summarise(M)
        d1, d2 = _dprime(X, y, mask & (ctx == 1)), _dprime(X, y, mask & (ctx == 2))
        return pd.DataFrame(dict(mode=mode, split=seed, half=half, unit=np.arange(N), snCCGP=r['snCCGP'], sn_within=r['sn_within'],
                                 sn_within_1=r['sn_within_1'], sn_within_2=r['sn_within_2'], acc_1_2=M['1_2'], acc_2_1=M['2_1'],
                                 d1=d1, d2=d2, pool=pool, pref=(np.zeros(N, int) if pref is None else pref), gmul=(np.ones(N) if gmul is None else gmul), mean_rate=sess['mean_rate']))

    allrows = block(np.ones(len(y), bool), 'all', -1, 'all')
    active = sess['mean_rate'] > 1e-4
    group = active & np.isfinite(allrows.snCCGP.to_numpy()) & (allrows.sn_within.to_numpy() >= GROUP_MIN_WITHIN)
    rows.append(allrows)
    for mode, seed in splits:
        A, B = make_halves(y, ctx, seed=seed, mode=mode)
        rows.append(block(A, mode, seed, 'A')); rows.append(block(B, mode, seed, 'B'))
    T = pd.concat(rows, ignore_index=True)
    T['group'] = group[T.unit.to_numpy()]
    T['active'] = active[T.unit.to_numpy()]
    return T


def pooled_cuts(index_tables, prop_ti=None, prop_td=None):
    """Tail cuts per (mode, split, half) pooled over the networks of one condition, group units with finite snCCGP only
    (comp_labels' rule). Default = the setup's PROP_TI / PROP_TD (quartiles); the paper figures use 0.20 / 0.20.
    Returns a DataFrame with hi / lo cuts and n."""
    prop_ti = PROP_TI if prop_ti is None else prop_ti
    prop_td = PROP_TD if prop_td is None else prop_td
    I = pd.concat(index_tables, ignore_index=True)
    I = I[I.group & np.isfinite(I.snCCGP)]
    C = I.groupby(['mode', 'split', 'half']).snCCGP.agg(hi=lambda s: s.quantile(1 - prop_ti), lo=lambda s: s.quantile(prop_td), n='size')
    return C.reset_index()


def apply_cuts(I, cuts):
    """Add cls (TI / TD / Int / none) to one network's index table from the condition's pooled cuts."""
    I = I.drop(columns=[c for c in ('hi', 'lo', 'cls') if c in I.columns])
    I = I.merge(cuts[['mode', 'split', 'half', 'hi', 'lo']], on=['mode', 'split', 'half'], how='left')
    ok = I.group & np.isfinite(I.snCCGP)
    I['cls'] = np.where(~ok, 'none', np.where(I.snCCGP >= I.hi, 'TI', np.where(I.snCCGP <= I.lo, 'TD', 'Int')))
    return I


def manipulation_check(I, composition):
    """Group units of the whole session (half = 'all'): median snCCGP of TI-pool units >= 0.60, TD-pool units <= TD_MAX
    (0.52 in v1, 0.40 in v2 where TD is defined as reversal), each pool with >= 10 group units; only the pools the network has are
    tested. Returns a dict with pass / fail."""
    a = I[(I.half == 'all') & I.group & np.isfinite(I.snCCGP)]
    out = dict(n_group=int(len(a)), n_units=int(I.unit.nunique()))
    tests = []
    for p, name, thr, side in ((1, 'TI', 0.60, 'ge'), (0, 'TD', TD_MAX, 'le')):
        v = a[a.pool == p].snCCGP.to_numpy()
        out[f'n_{name}_pool_group'] = int(len(v)); out[f'median_{name}_pool'] = float(np.median(v)) if len(v) else np.nan
        out[f'mean_{name}_pool'] = float(np.mean(v)) if len(v) else np.nan
        if (I.pool == p).any():
            ok = len(v) >= 10 and (np.median(v) >= thr if side == 'ge' else np.median(v) <= thr)
            tests.append(bool(ok)); out[f'pass_{name}'] = bool(ok)
    out['passed'] = bool(all(tests)) if composition not in ('unconstrained', 'graded') else None
    return out


# ═══ decoding on the decode half ═══════════════════════════════════════════════════════════════════════════════════
def _sets(rng, g, ti, td, pool_ti, pool_td):
    """{set: (n,) or (draws, n) unit indices}. Three-point subsets, class removals, pool removals, random controls."""
    sets = {}
    allg = np.arange(len(g))
    n = min(len(ti), len(td))
    # 2-D sets carry N_DRAWS_XOR unit draws (one per balanced trial draw of the XOR decoder); cd_decode uses the first
    # N_DRAWS_CLS (subsets) / N_DRAWS_FIXED (random removals) of them, the paper's counts.
    if n >= MIN_UNITS:
        sets['TI'] = np.stack([ti if len(ti) == n else rng.choice(ti, n, replace=False) for _ in range(N_DRAWS_XOR)])
        sets['TD'] = np.stack([td if len(td) == n else rng.choice(td, n, replace=False) for _ in range(N_DRAWS_XOR)])
        sets['random'] = np.stack([rng.choice(g, n, replace=False) for _ in range(N_DRAWS_XOR)])
    if len(g) >= 2 * MIN_UNITS:
        sets['full'] = g
        for cls, rem in (('TI', ti), ('TD', td), ('poolTI', pool_ti), ('poolTD', pool_td)):
            k = len(rem)
            if k < 1 or len(g) - k < MIN_UNITS:
                continue
            sets[f'-{cls}'] = np.setdiff1d(g, rem)
            sets[f'-r{cls}'] = np.stack([np.setdiff1d(g, rng.choice(g, k, replace=False)) for _ in range(N_DRAWS_XOR)])
    return sets


def decode_job(sess, I, net_seed, splits=SPLITS):
    """All decoding rows of one network: for every split and direction, every unit set, the paper's cd_decode
    (within / across / cosine, per-task z) and the balanced four-condition decoder (choice / task / XOR / CCGP, pooled z)."""
    X, y, ctx = sess['X'], sess['y'], sess['ctx']
    pool = I[I.half == 'all'].set_index('unit').pool
    group = np.flatnonzero(I[I.half == 'all'].set_index('unit').group.to_numpy())
    g = group
    pool_ti = g[pool.loc[g].to_numpy() == 1]; pool_td = g[pool.loc[g].to_numpy() == 0]
    rows = []
    for mode, seed in splits:
        A, B = make_halves(y, ctx, seed=seed, mode=mode)
        for di, (lh, dh) in enumerate(DIRS):
            lab = I[(I['mode'] == mode) & (I.split == seed) & (I.half == lh)].set_index('unit').cls
            ti = np.array([u for u in g if lab.get(u) == 'TI'], int); td = np.array([u for u in g if lab.get(u) == 'TD'], int)
            m = A if dh == 'A' else B
            Xd, yd, cd = X[m], y[m], ctx[m]
            cond = D.conditions(yd, cd); mmin = int(np.bincount(cond, minlength=4).min())
            if mmin < MIN_PER or len(g) < 2 * MIN_UNITS:
                continue
            Zc, Zp = zctx(Xd, cd), D.zpool(Xd)
            rng = np.random.default_rng([20261007, net_seed, seed, di])
            sets = _sets(rng, g, ti, td, pool_ti, pool_td)
            for name, cols in sets.items():
                cl = np.atleast_2d(cols)
                k = 1 if cl.shape[0] == 1 else (N_DRAWS_FIXED if name.startswith('-r') else N_DRAWS_CLS)
                r = _mean_res([cd_decode(Zc[:, cl[i]], yd, cd, seed=42 + i) for i in range(k)]) or {}
                idx = D.balanced_index(cond, mmin, rng, N_DRAWS_XOR)
                q = {k: float(np.nanmean(v)) for k, v in D.geometry(D.gather(Zp, idx, cols)).items()}
                rows.append(dict(mode=mode, split=seed, dir=f'{lh}>{dh}', set=name, n_units=int(cl.shape[1]), n_group=len(g),
                                 n_ti=len(ti), n_td=len(td), m_trials=mmin, within_cd=r.get('within_cd', np.nan),
                                 across_cd=r.get('across_cd', np.nan), cos_cd=r.get('cos_cd', np.nan), **q))
    return pd.DataFrame(rows)


# ═══ behaviour: robustness and silencing ═══════════════════════════════════════════════════════════════════════════
@torch.no_grad()
def _acc(model, task, n_per_cell, seed, noise_scale=1.0, silence=None, context_on=True, masked_loss=False):
    rng = np.random.default_rng([seed, 999])
    d = task.balanced(n_per_cell, rng, context_on=context_on, masked_loss=masked_loss, noise_scale=noise_scale)
    _, Y = model(torch.as_tensor(d['inputs']), noise=True, silence=silence)
    Y = Y.numpy(); ok = task.choice(Y, d['task']) == d['side']
    return dict(acc=float(ok.mean()), acc_t1=float(ok[d['task'] == 0].mean()), acc_t2=float(ok[d['task'] == 1].mean()),
                offhead=float(task.offhead(Y, d['task']).mean()))


def behavior_job(model, task, I, cfg, n_per_cell=128, noise_scales=(0.5, 1.0, 1.5, 2.0, 3.0),
                 silence_fracs=(0.1, 0.2, 0.3, 0.4, 0.5), n_draws=5):
    """Accuracy vs input noise, vs random silencing, and with TI / TD (label and pool) units silenced vs matched random."""
    kw = dict(context_on=cfg['context_on'], masked_loss=cfg['masked_loss'])
    N = model.N; rows = []
    for s in noise_scales:
        rows.append(dict(test='noise', level=str(s), draw=0, **_acc(model, task, n_per_cell, 1, noise_scale=s, **kw)))
    rng = np.random.default_rng([cfg['seed'], 31])
    for f in silence_fracs:
        for k in range(n_draws):
            msk = np.ones(N, np.float32); msk[rng.choice(N, int(round(f * N)), replace=False)] = 0
            rows.append(dict(test='silence_random', level=str(f), draw=k, **_acc(model, task, n_per_cell, 1, silence=msk, **kw)))
    a = I[I.half == 'all'].set_index('unit')
    groups = {'label_TI': np.flatnonzero(a.cls.to_numpy() == 'TI'), 'label_TD': np.flatnonzero(a.cls.to_numpy() == 'TD'),
              'pool_TI': np.flatnonzero((a.pool.to_numpy() == 1) & a.group.to_numpy()),
              'pool_TD': np.flatnonzero((a.pool.to_numpy() == 0) & a.group.to_numpy())}
    grp = np.flatnonzero(a.group.to_numpy())
    rows.append(dict(test='silence_group', level='none', draw=0, n=0, **_acc(model, task, n_per_cell, 1, **kw)))
    for name, units in groups.items():
        if len(units) == 0:
            continue
        msk = np.ones(N, np.float32); msk[units] = 0
        rows.append(dict(test='silence_group', level=name, draw=0, n=len(units), **_acc(model, task, n_per_cell, 1, silence=msk, **kw)))
        for k in range(n_draws):                       # the same number of random group units
            msk = np.ones(N, np.float32); msk[rng.choice(grp, min(len(units), len(grp)), replace=False)] = 0
            rows.append(dict(test='silence_group', level=f'random_{name}', draw=k, n=len(units), **_acc(model, task, n_per_cell, 1, silence=msk, **kw)))
    return pd.DataFrame(rows)


# ═══ one network, end to end ═══════════════════════════════════════════════════════════════════════════════════════
def index_network(net_dir, n_per_cell=200):
    """Stage 1: session + per-unit index. Writes session.npz and index.parquet."""
    from .train import load_checkpoint
    model, task, ck = load_checkpoint(os.path.join(net_dir, 'model.pt'))
    cfg = ck['cfg']
    sess = generate_session(model, task, n_per_cell=n_per_cell, seed=cfg['seed'], context_on=cfg['context_on'], masked_loss=cfg['masked_loss'])
    np.savez(os.path.join(net_dir, 'session.npz'), **{k: v for k, v in sess.items() if k != 'traces'},
             **{f'trace_{k}': v for k, v in sess['traces'].items()})
    I = unit_index(sess, ck['pool'], pref=ck.get('pref'), gmul=ck.get('gmul'))
    I['seed'] = cfg['seed']
    I.to_parquet(os.path.join(net_dir, 'index.parquet'))
    return I


def load_session(net_dir):
    z = np.load(os.path.join(net_dir, 'session.npz'))
    return {k: z[k] for k in z.files}


def decode_network(net_dir, cuts):
    """Stage 3 (after the condition's pooled cuts exist): labels, decoding, behaviour, manipulation check."""
    from .train import load_checkpoint
    model, task, ck = load_checkpoint(os.path.join(net_dir, 'model.pt'))
    cfg = ck['cfg']
    I = apply_cuts(pd.read_parquet(os.path.join(net_dir, 'index.parquet')), cuts)
    I.to_parquet(os.path.join(net_dir, 'index.parquet'))
    sess = load_session(net_dir)
    Dd = decode_job(sess, I, cfg['seed'])
    Dd['seed'] = cfg['seed']
    for k, v in SOURCE_HASH.items():
        Dd[f'hash_{k}'] = v
    Dd.to_parquet(os.path.join(net_dir, 'decode.parquet'))
    Bh = behavior_job(model, task, I, cfg); Bh['seed'] = cfg['seed']
    Bh.to_parquet(os.path.join(net_dir, 'behavior.parquet'))
    mc = manipulation_check(I, cfg['composition'])
    mc.update(seed=cfg['seed'], acc=float(sess['correct'].mean()), acc_t1=float(sess['correct'][sess['ctx'] == 1].mean()),
              acc_t2=float(sess['correct'][sess['ctx'] == 2].mean()), offhead=float(sess['offhead'].mean()))
    mc.update(step_transfer(sess, np.flatnonzero(I[I.half == 'all'].set_index('unit').group.to_numpy())))
    pd.DataFrame([mc]).to_parquet(os.path.join(net_dir, 'check.parquet'))
    return Dd, Bh, mc


# ═══ species equality (v2 acceptance criterion 1) ═══════════════════════════════════════════════════════════════════
def species_equality(I, pairs=('mouse_like', 'monkey_like'), max_dmedian=0.03, max_ks=0.10):
    """For every condition present in both pairs: pooled snCCGP of group units (half = 'all'), all units and per pool, two-sample KS
    statistic and |Δ median| between the two pairs, with the pre-registered pass flags. I = aggregated index table (half == 'all')."""
    from scipy.stats import ks_2samp
    I = I[(I.half == 'all') & I.group & np.isfinite(I.snCCGP)]
    rows = []
    for cond in sorted(set(I[I.pair == pairs[0]].condition) & set(I[I.pair == pairs[1]].condition)):
        for p, nm in ((None, 'all'), (1, 'TI pool'), (0, 'TD pool')):
            a = I[(I.pair == pairs[0]) & (I.condition == cond)]; b = I[(I.pair == pairs[1]) & (I.condition == cond)]
            if p is not None:
                a, b = a[a.pool == p], b[b.pool == p]
            if len(a) < 20 or len(b) < 20:
                continue
            ks = ks_2samp(a.snCCGP, b.snCCGP)
            dm = float(np.median(a.snCCGP) - np.median(b.snCCGP))
            rows.append(dict(condition=cond, units=nm, n_a=len(a), n_b=len(b), median_a=float(np.median(a.snCCGP)), median_b=float(np.median(b.snCCGP)),
                             d_median=dm, ks=float(ks.statistic), ks_p=float(ks.pvalue), frac_below_05_a=float((a.snCCGP < 0.5).mean()),
                             frac_below_05_b=float((b.snCCGP < 0.5).mean()), passed=bool(abs(dm) <= max_dmedian and ks.statistic <= max_ks)))
    return pd.DataFrame(rows)


# ═══ forward / backward step transfer (monkey-like, v2.2) ═══════════════════════════════════════════════════════════
def step_transfer(sess, group):
    """The paper's forward-step check: fit the coding-direction decoder (difference of class means, unit norm, midpoint threshold;
    per-task z-score) on all saccade trials of the whole session and score it on the pursuit trials split by step direction.
    Returns dict(transfer_forward, transfer_backward, n_forward, n_backward); NaN where a split has < 10 trials per side."""
    X, y, ctx, fwd = sess['X'][:, group], sess['y'], sess['ctx'], sess.get('step_forward')
    if fwd is None or (ctx == 2).sum() == 0 or len(np.unique(fwd[ctx == 2])) < 2:
        return dict(transfer_forward=np.nan, transfer_backward=np.nan, n_forward=0, n_backward=0)
    Z = zctx(X, ctx)
    tr = ctx == 1
    cd = Z[tr & (y == 1)].mean(0) - Z[tr & (y == 0)].mean(0); nrm = np.linalg.norm(cd)
    if nrm == 0:
        return dict(transfer_forward=np.nan, transfer_backward=np.nan, n_forward=0, n_backward=0)
    cd /= nrm; pr = Z[tr] @ cd; thr = 0.5 * (pr[y[tr] == 1].mean() + pr[y[tr] == 0].mean())
    out = {}
    for name, m in (('forward', (ctx == 2) & (fwd == 1)), ('backward', (ctx == 2) & (fwd == 0))):
        out[f'n_{name}'] = int(m.sum())
        out[f'transfer_{name}'] = float(((Z[m] @ cd > thr).astype(int) == y[m]).mean()) if min(np.bincount(y[m], minlength=2)) >= 10 else np.nan
    return out
