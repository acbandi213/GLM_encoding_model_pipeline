"""TD-demand Q3: demand within the conflict block (early vs late after a covert rule switch) — trial-count check, and the
behaviour link across session pairs (correlational).

The early-vs-late test was stopped by the power rule pre-registered in PREDICTIONS.md (D5); this module records why:
    switch windows   per ICG block: early = first EARLY_N trials of a block that follows a switch, late = last EARLY_N trials of a
                     block that ends in a switch; when a block has both, each window is capped at half the block so they never
                     share trials. The across-rule index needs both rules in both windows.
    accuracy split   the fallback: ICG trials split at the session's median running accuracy (previous 10 ICG trials of the block).
    behaviour link   per session pair, ICG accuracy and strategy switch (Q2 behaviour) against Q2's matched-count % TD per pair
                     and per coder class (Q2 cache q2_main).

    python -m analysis.td_demand.mouse_q3        -> {BASE_DATA_PATH}/_td_demand_cache/q3_feasibility.pkl
"""
from __future__ import annotations

import contextlib
import io

import numpy as np
import pandas as pd

from . import mouse_q2 as M

EARLY_N = 25              # setup_switch.EARLY_N
RUN_WIN = 10
POWER_N = 15              # pre-registered: matched n per rule x choice cell needed to run the test


def _cells(c, m):
    return [int(((c['rule'] == t) & (c['y'] == v) & m).sum()) for t in (1, 2) for v in (0, 1)]


def switch_windows(c, n=EARLY_N):
    W = np.full(len(c['y']), '', dtype=object)
    for b in np.unique(c['blk']):
        ii = np.flatnonzero(c['blk'] == b); hp, hn = c['has_prev'][ii[0]], c['has_next'][ii[0]]
        k = min(n, len(ii) // 2 if (hp and hn) else len(ii))
        if hp:
            W[ii[:k]] = 'early'
        if hn:
            W[ii[-k:]] = 'late'
    return W


def accuracy_states(c):
    oc = c['oc'].astype(float); run = np.full(len(oc), np.nan)
    for b in np.unique(c['blk']):
        ii = np.flatnonzero(c['blk'] == b)
        run[ii] = pd.Series(oc[ii]).shift(1).rolling(RUN_WIN, min_periods=5).mean().to_numpy()
    med = np.nanmedian(run); ok = np.isfinite(run)
    return np.where(ok & (run < med), 'low', np.where(ok & (run >= med), 'high', '')), med


def run():
    with contextlib.redirect_stdout(io.StringIO()):
        G, cuts = M.setup()
    rows = []
    for sid, e in G['E'].items():
        c = e['conf']; r = dict(pair=sid, mouse=e['mouse'], n_blocks=int(c['blk'].max() + 1))
        W = switch_windows(c)
        for w in ('early', 'late'):
            m = W == w; r[f'{w}_cells'] = _cells(c, m); r[f'{w}_acc'] = float(c['oc'][m].mean()) if m.any() else np.nan
            pv = [np.mean(c['y'][m & (c['rule'] == t)] == c['vis'][m & (c['rule'] == t)]) if (m & (c['rule'] == t)).any() else np.nan for t in (1, 2)]
            r[f'{w}_switch'] = pv[0] - pv[1]
        r['switch_n'] = min(min(r['early_cells']), min(r['late_cells']))
        A, med = accuracy_states(c)
        for s in ('low', 'high'):
            m = A == s; r[f'{s}_cells'] = _cells(c, m); r[f'{s}_acc'] = float(c['oc'][m].mean()) if m.any() else np.nan
        r['acc_n'] = min(min(r['low_cells']), min(r['high_cells'])); r['run_median'] = float(med)
        rows.append(r)
    F = pd.DataFrame(rows)
    Q2 = M.load('q2_main'); S = Q2['sessions'].set_index('pair'); U = Q2['units']
    for cd in ('cue side', 'choice side'):
        S[f'TD_icg_{cd.split()[0]}'] = U[U.coder == cd].groupby('pair').pTD_icg.mean()
    M.save('q3_feasibility', dict(windows=F, behaviour=S.reset_index(), power_n=POWER_N, early_n=EARLY_N))
    return F, S


if __name__ == '__main__':
    F, S = run()
    print(F[['pair', 'early_cells', 'late_cells', 'switch_n', 'low_cells', 'high_cells', 'acc_n']].to_string(index=False))
