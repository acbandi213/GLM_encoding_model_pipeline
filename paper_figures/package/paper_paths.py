"""The one module that knows where the paper data is.

By default the data folder is the parent of this file's folder (paper_data/code/paper_paths.py -> paper_data/).
Set PAPER_DATA to the paper_data folder if the code lives somewhere else. Set PAPER_CACHE to an empty folder before
changing any analysis setting, so a changed analysis never reads or overwrites a shipped cache.
"""
import os

CODE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.abspath(os.environ['PAPER_DATA']) if os.environ.get('PAPER_DATA') else os.path.dirname(CODE)
if not os.path.exists(os.path.join(DATA, 'VERSION.txt')):
    raise RuntimeError(f'paper data not found at {DATA}. Run the code from paper_data/code on the drive, '
                       'or set PAPER_DATA to the paper_data folder.')
CACHE = os.path.abspath(os.environ['PAPER_CACHE']) if os.environ.get('PAPER_CACHE') else os.path.join(DATA, 'cache')
os.makedirs(CACHE, exist_ok=True)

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
