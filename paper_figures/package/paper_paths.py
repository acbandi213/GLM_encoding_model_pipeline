"""The one module that knows where the paper data is.

By default the data folder is the parent of this file's folder (paper_data/code/paper_paths.py -> paper_data/).
Set PAPER_DATA to the paper_data folder if the code lives somewhere else. Set PAPER_CACHE to an empty folder before
changing any analysis setting, so a changed analysis never reads or overwrites a shipped cache (the prepared
inputs listed in PREPARED are copied into it).
"""
import os

CODE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.abspath(os.environ['PAPER_DATA']) if os.environ.get('PAPER_DATA') else os.path.dirname(CODE)
if not os.path.exists(os.path.join(DATA, 'VERSION.txt')):
    raise RuntimeError(f'paper data not found at {DATA}. Run the code from paper_data/code on the drive, '
                       'or set PAPER_DATA to the paper_data folder.')
CACHE = os.path.abspath(os.environ['PAPER_CACHE']) if os.environ.get('PAPER_CACHE') else os.path.join(DATA, 'cache')
os.makedirs(CACHE, exist_ok=True)

# Intermediates that are made by separate preparation steps, not by the figure notebooks. A scratch cache starts with a
# copy of these; everything else in the cache is recomputed by the notebooks when it is missing.
PREPARED = ['behavior_supp', os.path.join('processed', '_ti_td_snccgp_conflict_cache'),
            os.path.join('processed', '_ti_td_snccgp_dial_cache', 'fef_probe_crosswalk_labels.csv')]

def _seed(shipped, cache):
    import shutil
    for rel in PREPARED:
        src, dst = os.path.join(shipped, rel), os.path.join(cache, rel)
        if os.path.exists(dst) or not os.path.exists(src):
            continue
        tmp = dst + '.seeding'
        if os.path.isfile(src):
            os.makedirs(os.path.dirname(dst), exist_ok=True); shutil.copyfile(src, tmp); os.replace(tmp, dst)
            continue
        for d, _, files in os.walk(src):
            out = os.path.join(tmp, os.path.relpath(d, src)); os.makedirs(out, exist_ok=True)
            for f in files:
                if not f.startswith('._') and f != '.DS_Store':
                    shutil.copyfile(os.path.join(d, f), os.path.join(out, f))
        try:
            os.rename(tmp, dst)
        except OSError:                     # another process of the same run finished the copy first
            shutil.rmtree(tmp, ignore_errors=True)

if CACHE != os.path.join(DATA, 'cache'):
    _seed(os.path.join(DATA, 'cache'), CACHE)

# inputs (never written to)
MOUSE_PKL = os.path.join(DATA, 'mouse', 'AVC_data_normalized.pkl')
MOUSE_PROCESSED = os.path.join(DATA, 'mouse', 'processed')
MONKEY_RESULTS = os.path.join(DATA, 'monkey', 'results')
MONKEY_SESSIONS = os.path.join(DATA, 'monkey', 'sessions')
RNN_RESULTS = os.path.join(DATA, 'rnn', 'results')
RNN_ED_CACHE = os.path.join(DATA, 'rnn', 'ed_cache')

# recomputable intermediates
CACHE_PROCESSED = os.path.join(CACHE, 'processed')
SANDBOX_CACHE = os.path.join(CACHE, 'sandbox')
EXAMPLE_NEURONS_CACHE = os.path.join(CACHE, 'example_neurons_cache')
BEHAVIOR_CACHE = os.path.join(CACHE, 'behavior_supp')
CACHE_REPO = os.path.join(CACHE, 'repo')
