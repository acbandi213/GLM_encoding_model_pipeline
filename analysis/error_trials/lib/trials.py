"""Per-trial labels from the session store: task, turn, cue side, correct, trials since the last task switch.

In this task outcome = (turn == cue side) on every pipeline trial (no timeouts or aborts among them: outcome is +-1), so
cue side = turn on correct trials and the other side on error trials."""
from __future__ import annotations

import numpy as np
import pandas as pd

from analysis.error_trials.lib import paths as P
from analysis.reuse_separation.lib import data as RSD


def table(e):
    y = np.asarray(e['y'], int); oc = np.asarray(e['oc'], int)
    assert set(np.unique(oc)) <= {-1, 1}
    correct = oc > 0
    blk = np.asarray(e['block'], int)
    since = np.zeros(len(y), int)                       # position in the current task block (pipeline trials, time order)
    for b in np.unique(blk):
        i = np.flatnonzero(blk == b); since[i[np.argsort(e['trial_row'][i])]] = np.arange(len(i))
    return pd.DataFrame(dict(trial=np.arange(len(y)), task=np.asarray(e['ctx'], int), turn=y, cue=np.where(correct, y, 1 - y),
                             correct=correct, since_switch=since, block=blk))


def inventory():
    """One row per session x task: correct / error counts by turn and by cue side, over all pipeline trials."""
    rows = []
    for sid in RSD.sessions('mouse'):
        e = RSD.load('mouse', sid, cache=False); T = table(e)
        for c in (1, 2):
            t = T[T.task == c]; er = t[~t.correct]; co = t[t.correct]
            rows.append(dict(sid=sid, animal=e['animal'], task=P.TASK[c], n_trials=len(t), n_correct=len(co), n_error=len(er),
                             correct_turn_L=int((co.turn == 0).sum()), correct_turn_R=int((co.turn == 1).sum()),
                             error_turn_L=int((er.turn == 0).sum()), error_turn_R=int((er.turn == 1).sum()),
                             error_cue_L=int((er.cue == 0).sum()), error_cue_R=int((er.cue == 1).sum()),
                             frac_correct=float(t.correct.mean())))
    R = pd.DataFrame(rows)
    R['flag_lt20_errors'] = R.n_error < P.FLAG_ERR
    R['flag_lt20_errors_decode_half'] = R.n_error / 2 < P.FLAG_ERR
    R['enters'] = (R[['error_turn_L', 'error_turn_R']].min(1) >= P.MIN_ERR_SIDE) & (R[['correct_turn_L', 'correct_turn_R']].min(1) // 2 >= P.MIN_CORRECT)
    return R
