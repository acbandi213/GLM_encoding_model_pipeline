"""Control 3: running speed in the decode window, error vs correct trials; if they differ, Phase 2 with speed-matched correct trials.

    python -m analysis.error_trials.run_speed

Speed per trial = mean over the decode-window frames (trial frames 0-60 and 75-120, the `fig3f` window) of
sqrt(y_velocity^2 + x_velocity^2), from each session's movement_windows.npz on the server (a few MB; one session at a time).
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from analysis.error_trials.lib import paths as P, engine as E, trials as TR
from analysis.error_trials import run_main as RM
from analysis.ti_td_profile.lib import stats as ST
from analysis.reuse_separation.lib import data as RSD

DATA = '/Volumes/Akhil Data/Akhil/ProcessedData'


def build():
    rows = []
    for sid in RSD.sessions('mouse'):
        f = P.scratch('speed', f'{sid}.npy')
        e = RSD.load('mouse', sid, cache=False)
        if not os.path.exists(f):
            mouse, date = sid.split('_', 1)
            z = np.load(os.path.join(DATA, mouse, date, 'movement_windows.npz'))
            M = np.concatenate([z[k] for k in ('baseline', 'stimulus', 'choice', 'iti')], axis=2)      # (trials, 5 channels, 179 frames)
            assert M.shape[1] == 5 and M.shape[2] == 179, M.shape
            sp = np.sqrt(M[:, 2] ** 2 + M[:, 3] ** 2)                                                   # y_velocity, x_velocity
            sp = np.nanmean(np.concatenate([sp[:, 0:60], sp[:, 75:120]], 1), 1)[e['trial_row']]
            np.save(f, sp.astype(np.float32)); del z, M
        sp = np.load(f); T = TR.table(e)
        for c in (1, 2):
            k = (T.task == c).to_numpy()
            rows.append(dict(sid=sid, animal=e['animal'], task=P.TASK[c], speed_correct=float(np.nanmean(sp[k & T.correct.to_numpy()])),
                             speed_error=float(np.nanmean(sp[k & ~T.correct.to_numpy()])) if (k & ~T.correct.to_numpy()).sum() >= 5 else np.nan))
    return pd.DataFrame(rows)


if __name__ == '__main__':
    pd.set_option('display.width', 250)
    S = build(); S.to_csv(os.path.join(P.RESULTS, 'speed_sessions.csv'), index=False)
    W = S.groupby(['sid', 'animal'], as_index=False)[['speed_correct', 'speed_error']].mean().set_index('sid').dropna()
    t = ST.paired(W, 'speed_error', 'speed_correct', 'running speed: error vs correct trials')
    pd.DataFrame([t]).to_csv(os.path.join(P.RESULTS, 'speed_test.csv'), index=False)
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in t.items()})
    if t['p'] < .05:
        G, N, info = RM.run_variant('speed')
        A = RM.with_mean(E.accuracies(G)); A.to_csv(os.path.join(P.RESULTS, 'accuracies_speed.csv'), index=False)
        T, I = RM.tests(A, 'within'); T.to_csv(os.path.join(P.RESULTS, 'tests_within_speed.csv'), index=False); I.to_csv(os.path.join(P.RESULTS, 'index_within_speed.csv'), index=False)
        print(info); print(I.round(3).to_string(index=False))
        print(T[T.test.str.startswith(('TI', 'TD'))][['task', 'test', 'n', 'mean_a', 'mean_b', 'effect', 'ci_lo', 'ci_hi', 'p']].round(4).to_string(index=False))
    else:
        print('speed does not differ (p >= 0.05): no speed-matched repeat')
