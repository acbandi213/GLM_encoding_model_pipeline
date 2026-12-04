import os, shutil, subprocess, sys, json
SRC = os.path.join(os.path.dirname(__file__), '..', 'paper_paths.py')

def _load(tmp, env=None, version=True):
    root = tmp / 'paper data'; code = root / 'code'; code.mkdir(parents=True)
    shutil.copy(SRC, code / 'paper_paths.py')
    if version: (root / 'VERSION.txt').write_text('v')
    e = {k: v for k, v in os.environ.items() if k not in ('PAPER_DATA', 'PAPER_CACHE')}; e.update(env or {})
    r = subprocess.run([sys.executable, '-c', 'import json, paper_paths as p; print(json.dumps({k: getattr(p, k) for k in dir(p) if k.isupper()}))'],
                       cwd=code, env=e, capture_output=True, text=True)
    return root, r

def test_default_is_position_on_drive(tmp_path):
    root, r = _load(tmp_path); p = json.loads(r.stdout)
    assert os.path.realpath(p['DATA']) == os.path.realpath(root)
    assert p['MOUSE_PKL'].endswith('paper data/mouse/AVC_data_normalized.pkl')
    assert p['CACHE_PROCESSED'].endswith('paper data/cache/processed') and os.path.isdir(p['CACHE'])

def test_env_overrides(tmp_path):
    other = tmp_path / 'elsewhere'; other.mkdir(); (other / 'VERSION.txt').write_text('v'); scratch = tmp_path / 'scratch'
    _, r = _load(tmp_path, env={'PAPER_DATA': str(other), 'PAPER_CACHE': str(scratch)}); p = json.loads(r.stdout)
    assert p['MONKEY_RESULTS'] == str(other / 'monkey' / 'results') and p['SANDBOX_CACHE'] == str(scratch / 'sandbox')

def test_missing_data_fails_with_message(tmp_path):
    _, r = _load(tmp_path, version=False)
    assert r.returncode != 0 and 'paper data not found at' in r.stderr and 'set PAPER_DATA' in r.stderr

def test_scratch_cache_is_seeded_with_prepared_inputs_only(tmp_path):
    cache = tmp_path / 'paper data' / 'cache'
    for rel in ['behavior_supp/monkey/a.csv', 'processed/_ti_td_snccgp_conflict_cache/pairs_epochs.pkl', 'processed/_paper_data_store/x.pkl',
                'processed/_ti_td_snccgp_dial_cache/fef_probe_crosswalk_labels.csv', 'processed/_ti_td_snccgp_dial_cache/mouse_index.csv']:
        (cache / rel).parent.mkdir(parents=True, exist_ok=True); (cache / rel).write_text('d')
    scratch = tmp_path / 'scratch'
    _, r = _load(tmp_path, env={'PAPER_CACHE': str(scratch)}); assert r.returncode == 0, r.stderr
    assert (scratch / 'behavior_supp' / 'monkey' / 'a.csv').read_text() == 'd'
    assert (scratch / 'processed' / '_ti_td_snccgp_conflict_cache' / 'pairs_epochs.pkl').exists()
    assert not (scratch / 'processed' / '_paper_data_store').exists()
    dial = scratch / 'processed' / '_ti_td_snccgp_dial_cache'
    assert (dial / 'fef_probe_crosswalk_labels.csv').read_text() == 'd' and not (dial / 'mouse_index.csv').exists()
    (scratch / 'behavior_supp' / 'monkey' / 'a.csv').write_text('mine')
    _load_again = subprocess.run([sys.executable, '-c', 'import paper_paths'], cwd=tmp_path / 'paper data' / 'code',
                                 env=dict(os.environ, PAPER_CACHE=str(scratch)), capture_output=True, text=True)
    assert _load_again.returncode == 0 and (scratch / 'behavior_supp' / 'monkey' / 'a.csv').read_text() == 'mine'
