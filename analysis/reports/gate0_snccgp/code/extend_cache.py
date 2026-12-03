"""Gate 0: extend the geometry epoch cache with the windows Fig 3f actually used.

The existing cache (geometry_epoch_cache.pkl) has only `fig3f` = raw[0:60]+raw[75:120],
which is the CONTEXT-INVARIANT arm's window (frame_range=(0,105) on the concatenated
epochs [(0,60),(75,105),(105,150)]).

The CONTEXT-DEPENDENT arm of the published Fig 3f used frame_range=(0,75), i.e.
raw[0:60] + raw[75:90] -- a 75-frame window, not 105. To reproduce the published
panel and then to test a MATCHED-window version, we need both.

Writes to the scratchpad, not to BASE_DATA_PATH; the original cache is untouched.
"""
import os, sys, pickle, time
import numpy as np, pandas as pd

REPO = '/Users/akhilbandi/Documents/Portfolio/code_projects/Context Paper Code/GLM_encoding_model'
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, 'analysis/notebooks'))
from data_loading import DataLoader

SCRATCH = os.path.dirname(os.path.abspath(__file__))
SRC = '/Volumes/Akhil Data/Akhil/ProcessedData/geometry_epoch_cache.pkl'
OUT = '/Volumes/Akhil Data/Akhil/ProcessedData/gate0_epoch_cache.pkl'

# concat space = [raw[0:60], raw[75:105], raw[105:150]]  (135 frames)
#   frame_range (0,105) -> raw[0:60] + raw[75:120]   <- CI arm (published)
#   frame_range (0, 75) -> raw[0:60] + raw[75: 90]   <- CD arm (published)
# Fig 2 call sites (Figure_2_analysis_plots.ipynb):
#   choice  frame_range (0, 75)    -> raw[0:60] + raw[75:90]   == fig3f_cd
#   outcome frame_range (105,150)  -> concat[105:135]          == raw[120:150]
EXTRA_SLICES = {
    'fig3f_cd': [slice(0, 60), slice(75, 90)],    # CD arm of Fig 3f; also Fig 2g choice
    'fig2_out': [slice(120, 150)],                 # Fig 2h outcome window
    'iti':      [slice(105, 150)],                 # full ITI epoch, for completeness
}


def main():
    print('loading existing cache...')
    cache = pickle.load(open(SRC, 'rb'))
    print(f'  {len(cache)} sessions')

    dl = DataLoader()
    t_start = time.time()
    for i, (sid, entry) in enumerate(cache.items()):
        mouse, date = sid.split('/')
        t0 = time.time()
        dff = dl.load_data_dff_only(mouse, date).astype(np.float32)
        na = dl.normalize_activity_previous_trial(dff)
        del dff
        rows = entry['trials']['trial_row'].to_numpy()
        for name, slices in EXTRA_SLICES.items():
            f = np.concatenate([na[:, s, :] for s in slices], axis=1).mean(axis=1).astype(np.float32)
            entry['epochs'][name] = f[rows]
        del na
        print(f'  [{i+1:2d}/39] {sid}: {entry["epochs"]["fig3f_cd"].shape}  ({time.time()-t0:.1f}s)', flush=True)

    with open(OUT, 'wb') as f:
        pickle.dump(cache, f, protocol=4)
    print(f'\nwrote {OUT} ({os.path.getsize(OUT)/1e6:.0f} MB) in {(time.time()-t_start)/60:.1f} min')


if __name__ == '__main__':
    main()
