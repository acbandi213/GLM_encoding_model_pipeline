"""Data, labels and neuron sets for the conflict-task XOR analysis.

Sessions: the 9 usable priming + conflict pairs of Fig. 6 (same day, same ROIs). Everything is read from the cache
written for Fig. 6, {BASE_DATA_PATH}/_ti_td_snccgp_conflict_cache/pairs_epochs.pkl (fig3f-window responses, all ROIs,
both recordings); the selection and the labels repeat analysis/paper/setup_switch.py line for line:

    group 'both'   Choice-class neurons of BOTH recordings (the Fig. 6 set, 698 neurons)            primary
    group 'prim'   Choice-class neurons of the priming (unisensory) recording (1,361 neurons)       robustness
    labels         snCCGP of every group neuron on the priming trials (visual-only vs audio-only), all trials,
                   with the Figure-4 cuts of the 39 unisensory sessions: TI >= 0.6435, TD <= 0.5001, else Int

Conflict trial variables (incongruent trials; the audio cue is on the side opposite to the visual cue):
    rule 1 = visual, 2 = audio;  y = choice (0 left, 1 right);  vis = side of the visual cue;  oc = outcome
    rcx  = rule x choice XOR, 1 for {visual rule-R, audio rule-L}   (the unisensory XOR class {visual-R, audio-L})
    On every incongruent trial   oc == (rcx == vis):   rule x choice equals the stimulus on correct trials and its
    opposite on error trials.
"""
from __future__ import annotations

import os
import pickle
import sys

for _v in ('OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '1')

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from core.session_pipeline import BASE_DATA_PATH                           # noqa: E402
import analysis.sn_ccgp as sn                                               # noqa: E402

RESULTS, FIGURES = os.path.join(HERE, 'results'), os.path.join(HERE, 'figures')
CONF_CACHE = os.path.join(BASE_DATA_PATH, '_ti_td_snccgp_conflict_cache')
DIAL_CACHE = os.path.join(BASE_DATA_PATH, '_ti_td_snccgp_dial_cache')
FIG5_CACHE = os.path.join(BASE_DATA_PATH, '_updated_figure5_v2_cache')
MIN_TRIALS_CTX, MIN_UNITS = 12, 6                                           # setup_switch.py
MIN_PER = 5                                                                 # trials per cell of a balanced design (Conflict CCGP rule)
N_DRAWS = 50
SEED = 20261008
GROUPS = ('both', 'prim')
AUDITED = dict(neurons=698, TI=323, Int=241, TD=134, pairs=9)               # Fig6_rule_switch.ipynb, cell 1
COL = {'TI': '#2186B5', 'TD': '#121313', 'Int': '#8C8C8C', 'rand': '#D9B449', 'all': '#777777'}
MOUSE_MARK = {'IS-2-1L': 'o', 'KO-5-1L': 's', 'KO-6-00': '^'}


def results(name):
    os.makedirs(RESULTS, exist_ok=True)
    return os.path.join(RESULTS, name)


def snccgp(X, y, ctx):
    M = sn._decode_matrix(np.asarray(X, float), np.asarray(y, int), np.asarray(ctx, int), method='fast')
    return sn._summarise(M)['snCCGP']


def cuts():
    I = pd.read_csv(os.path.join(DIAL_CACHE, 'mouse_raw_index.csv'), dtype={'half': str})
    v = I[(I.half == 'all') & np.isfinite(I.snCCGP)]
    return float(v.snCCGP.quantile(.75)), float(v.snCCGP.quantile(.25))


def classify(idx, cut_ti, cut_td):
    cls = np.where(idx >= cut_ti, 'TI', np.where(idx <= cut_td, 'TD', 'Int')).astype('<U3')
    cls[~np.isfinite(idx)] = 'Int'
    return cls


_E = None


def load():
    """{pair: dict(mouse, prim, conf, cong, G = {'both' / 'prim': dict(cols, idx, cls)})}, the 9 usable pairs in cache order.
    prim: X, y, ctx (1 visual-only, 2 audio-only), oc.   conf (incongruent): X, y, rule, vis, rcx, oc, blk.
    cong (congruent trials of the conflict recording): X, y, side, rule.   X has ALL ROIs as columns."""
    global _E
    if _E is not None:
        return _E
    with open(os.path.join(CONF_CACHE, 'pairs_epochs.pkl'), 'rb') as fh:
        PAIRS = pickle.load(fh)
    cut_ti, cut_td = cuts()
    E = {}
    for sid, e in PAIRS.items():
        p, c = e['prim'], e['conf']
        mp = np.isin(p['context'], [1, 2])
        both = np.flatnonzero(e['choice_prim'] & e['choice_conf'])
        if min(int((p['context'] == 1).sum()), int((p['context'] == 2).sum())) < MIN_TRIALS_CTX or len(both) < MIN_UNITS:
            continue
        Xp, yp, cp = p['X'][mp].astype(np.float32), p['choice'][mp].astype(int), p['context'][mp].astype(int)
        icg = c['is_conflict'].astype(bool)
        rule, y, vis = c['rule'][icg].astype(int), c['choice'][icg].astype(int), c['vis_side'][icg].astype(int)
        rcx = ((rule == 1) & (y == 1)) | ((rule == 2) & (y == 0))
        oc = c['outcome'][icg].astype(int)
        assert np.array_equal(oc == 1, rcx == (vis == 1)), f'{sid}: outcome is not (rule x choice == stimulus)'
        assert np.array_equal(c['aud_side'][icg].astype(int), 1 - vis), f'{sid}: an incongruent trial has both cues on one side'
        d = dict(mouse=e['mouse'], n_all=int(e['n']), G={},
                 prim=dict(X=Xp, y=yp, ctx=cp, oc=p['outcome'][mp].astype(int)),
                 conf=dict(X=c['X'][icg].astype(np.float32), y=y, rule=rule, vis=vis, rcx=rcx.astype(int), oc=oc, blk=c['block_id'][icg].astype(int)),
                 cong=dict(X=c['X'][~icg].astype(np.float32), y=c['choice'][~icg].astype(int), side=c['vis_side'][~icg].astype(int), rule=c['rule'][~icg].astype(int)))
        for g, cols in (('both', both), ('prim', np.flatnonzero(e['choice_prim']))):
            idx = snccgp(Xp[:, cols], yp, cp)
            d['G'][g] = dict(cols=cols, idx=idx, cls=classify(idx, cut_ti, cut_td))
        E[sid] = d
    _E = E
    return E


def gate(E):
    """The neuron and class counts of Fig. 6 (must be exact)."""
    n = {k: int(sum((e['G']['both']['cls'] == k).sum() for e in E.values())) for k in ('TI', 'Int', 'TD')}
    got = dict(neurons=int(sum(len(e['G']['both']['cols']) for e in E.values())), pairs=len(E), **n)
    assert got == AUDITED, f'labels do not reproduce Fig. 6: {got} vs {AUDITED}'
    return got


def zscore(X):
    Z = np.array(X, float, copy=True)
    mu = Z.mean(0); sd = Z.std(0); sd[sd == 0] = 1.0
    return (Z - mu) / sd


def removal_sets(rng, cls, idx, n_draws=N_DRAWS):
    """{set: positions kept, (n,) or (n_draws, n)} and {set: number removed}, for one group of len(cls) neurons.
    full; -TI, -TD (every neuron of the class); -rTI, -rTD (the same number of random neurons);
    -IntTI, -IntTD (the same number of random Int neurons; only if there are enough);
    -T1, -T2, -T3 (every neuron of the lowest / middle / highest tercile of the session's priming snCCGP) and -rT1..3."""
    n = len(cls); allg = np.arange(n)
    sets, k_of = {'full': allg}, {'full': 0}
    if n < 2 * MIN_UNITS:
        return {}, {}

    def rand_out(pool, k):
        return np.stack([np.setdiff1d(allg, rng.choice(pool, k, replace=False)) for _ in range(n_draws)])

    it = np.flatnonzero(cls == 'Int')
    for c in ('TI', 'TD'):
        pool = np.flatnonzero(cls == c); k = len(pool)
        if k < 1 or n - k < MIN_UNITS:
            continue
        sets[f'-{c}'] = np.setdiff1d(allg, pool); sets[f'-r{c}'] = rand_out(allg, k); k_of[f'-{c}'] = k_of[f'-r{c}'] = k
        if len(it) >= k:
            sets[f'-Int{c}'] = rand_out(it, k); k_of[f'-Int{c}'] = k
    fin = np.flatnonzero(np.isfinite(idx))
    order = fin[np.argsort(idx[fin], kind='stable')]
    for j, pool in enumerate(np.array_split(order, 3), 1):
        k = len(pool)
        if k < 1 or n - k < MIN_UNITS:
            continue
        sets[f'-T{j}'] = np.setdiff1d(allg, pool); sets[f'-rT{j}'] = rand_out(allg, k); k_of[f'-T{j}'] = k_of[f'-rT{j}'] = k
    return sets, k_of


def subset_sets(rng, cls, n_draws=N_DRAWS):
    """Size-matched subsets (n = min(n_TI, n_TD) >= 6): TI, TD, Int (if enough) and random."""
    ti, td, it = (np.flatnonzero(cls == c) for c in ('TI', 'TD', 'Int'))
    n = min(len(ti), len(td))
    if n < MIN_UNITS:
        return {}
    draw = lambda pool: np.stack([pool if len(pool) == n else rng.choice(pool, n, replace=False) for _ in range(n_draws)])
    s = {'TI': draw(ti), 'TD': draw(td), 'random': draw(np.arange(len(cls)))}
    if len(it) >= n:
        s['Int'] = draw(it)
    return s
