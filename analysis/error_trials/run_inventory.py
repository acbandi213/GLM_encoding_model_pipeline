"""Phase 0: error / correct trial counts per session and task.   python -m analysis.error_trials.run_inventory"""
from __future__ import annotations

import os

from analysis.error_trials.lib import paths as P, trials as TR

if __name__ == '__main__':
    os.makedirs(P.RESULTS, exist_ok=True)
    R = TR.inventory(); R.to_csv(os.path.join(P.RESULTS, 'inventory_trials.csv'), index=False)
    print(R.groupby('task')[['n_trials', 'n_correct', 'n_error', 'error_turn_L', 'error_turn_R', 'frac_correct']].describe().loc[:, (slice(None), ['min', '50%', 'max'])].round(2).to_string())
    for t, d in R.groupby('task'):
        print(f'{t}: {len(d)} sessions; < 20 errors (all trials) {int(d.flag_lt20_errors.sum())}; < 20 in a decode half {int(d.flag_lt20_errors_decode_half.sum())}; '
              f'enter (>= {P.MIN_ERR_SIDE} errors per turn side) {int(d.enters.sum())}')
    W = R.pivot(index='sid', columns='task', values='enters')
    print(f'sessions entering: both tasks {int((W.visual & W.audio).sum())}, visual only {int((W.visual & ~W.audio).sum())}, audio only {int((~W.visual & W.audio).sum())}, none {int((~W.visual & ~W.audio).sum())}')
    print('animals entering (>= 1 task):', R[R.enters].groupby('animal').sid.nunique().to_dict())
