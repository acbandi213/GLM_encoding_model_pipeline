"""
Local copy of the light per-session mouse behaviour files (supplementary behaviour figure).

For each of the 39 imaging sessions in the TI/TD tables, copies
  task_df_pruned.csv      one row per analysed trial (context, choice, outcome, frames)
  stim_locked_trials.csv  same trials with block / previous-trial columns
  movement_windows.npz    (trials, 5, frames) kinematics in imaging time, 15 Hz:
                          [y_position, x_position, y_velocity, x_velocity, view_angle]
                          windows baseline / stimulus / choice (45 frames up to ITI start) / iti
into cache/mouse/<sid>/, so the notebook never touches the network drive.

    python analysis/behavior_supp/extract_mouse.py
"""

from __future__ import annotations

import os
import shutil
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, ROOT)
from core.session_pipeline import BASE_DATA_PATH               # noqa: E402

OUT_DIR = os.path.join(HERE, 'cache', 'mouse')
FILES = ('task_df_pruned.csv', 'stim_locked_trials.csv', 'movement_windows.npz')


def main():
    sids = sorted(pd.read_csv(os.path.join(ROOT, 'analysis', 'ti_td_profile', 'results',
                                           'item1_neurons_mouse.csv')).sid.unique())
    for sid in sids:
        animal, date = sid.split('_', 1)
        src, dst = os.path.join(BASE_DATA_PATH, animal, date), os.path.join(OUT_DIR, sid)
        os.makedirs(dst, exist_ok=True)
        for f in FILES:
            if os.path.exists(os.path.join(dst, f)):
                continue
            if os.path.exists(os.path.join(src, f)):
                shutil.copy2(os.path.join(src, f), os.path.join(dst, f))
            else:
                print(f'{sid}: missing {f}')
        print(sid, 'ok', flush=True)


if __name__ == '__main__':
    main()
