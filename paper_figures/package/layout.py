"""Where each source file goes on the drive. drive_path(src) is the path relative to paper_data/, or None."""
import functools, os, subprocess

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
SERVER_PROCESSED = '/Volumes/Akhil Data/Akhil/ProcessedData'
SERVER_FEF_RESULTS = '/Volumes/Akhil Data/Akhil/FEF_Data/model_results_v2'
SERVER_FEF_SESSIONS = '/Volumes/Akhil Data/Akhil/FEF_Data/data'
ICLOUD_PKL = ('/Users/akhilbandi/Library/Mobile Documents/com~apple~CloudDocs/Documents/Portfolio/'
              'code_projects/Context Paper Code/data/AVC_data_normalized.pkl')

# (source root, drive root), first match wins
_REPO_ROOTS = [('multitask_ti_td/results', 'rnn/results'), ('multitask_ti_td/ed_cache', 'rnn/ed_cache'),
               ('analysis/sandbox/cache', 'cache/sandbox'), ('analysis/notebooks/example_neurons_cache', 'cache/example_neurons_cache'),
               ('analysis/behavior_supp/cache', 'cache/behavior_supp')]
_NOT_DATA = ('paper_figures/figures/', 'paper_figures/tables/', 'paper_figures/package/', '.git/', '.superpowers/')
_NOISE_PARTS = {'__pycache__', '.ipynb_checkpoints', '.pytest_cache'}

@functools.lru_cache(maxsize=None)
def tracked():
    """Repo-relative paths of every git-tracked file."""
    out = subprocess.run(['git', '-c', 'core.quotepath=off', 'ls-files', '-z'], cwd=REPO, capture_output=True, check=True).stdout
    return frozenset(out.decode().split('\0')) - {''}

def _under(path, root):
    return path[len(root) + 1:] if path.startswith(root + '/') else None

def repo_rel(src):
    """Path relative to the working repo, or None if src is outside it."""
    return _under(src, REPO)

def drive_path(src):
    if src in (ICLOUD_PKL, os.path.realpath(ICLOUD_PKL)):      # the iCloud folder is a link to ~/Documents on this machine
        return 'mouse/AVC_data_normalized.pkl'
    rest = _under(src, SERVER_PROCESSED)
    if rest is not None:
        return ('cache/processed/' if rest.startswith('_') else 'mouse/processed/') + rest
    for root, dst in ((SERVER_FEF_RESULTS, 'monkey/results/'), (SERVER_FEF_SESSIONS, 'monkey/sessions/')):
        rest = _under(src, root)
        if rest is not None:
            return dst + rest
    rel = repo_rel(src)
    if rel is None:
        return None
    for root, dst in _REPO_ROOTS:
        rest = _under(rel, root)
        if rest is not None:
            return f'{dst}/{rest}'
    parts = rel.split('/')
    if rel.startswith(_NOT_DATA) or _NOISE_PARTS & set(parts) or parts[-1] in ('.DS_Store',) or rel.endswith(('.pyc', '.ipynb')):
        return None
    return None if rel in tracked() else 'cache/repo/' + rel
