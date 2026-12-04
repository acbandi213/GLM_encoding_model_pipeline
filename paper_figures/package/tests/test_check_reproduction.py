import os, shutil, subprocess, sys, nbformat
PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HEADER = 'Panel,Dataset,Measure,Group / comparison,n,Unit of n,Mean,s.e.m.,Test,Statistic,P,Notebook location\n'

def _tree(tmp, ref_mean='0.5'):
    """A miniature paper_data/ whose figure_2 notebook writes a one-row table (Mean = 0.5) and logs where its cache is."""
    root = tmp / 'paper data'; code = root / 'code'; (code / 'paper_figures' / 'tables').mkdir(parents=True)
    shutil.copytree(PKG, code / 'package', ignore=shutil.ignore_patterns('tests', 'traces', 'baseline', 'lists', '__pycache__'))
    shutil.copy(os.path.join(PKG, 'paper_paths.py'), code / 'paper_paths.py')
    (root / 'VERSION.txt').write_text('v'); (root / 'reference' / 'tables').mkdir(parents=True)
    (root / 'reference' / 'tables' / 'fig2.csv').write_text(HEADER + f'c,mouse,acc,TI,39,sessions,{ref_mean},,,,,x\n')
    src = ("import os, sys; sys.path.insert(0, os.environ['PAPER_CODE']); import paper_paths\n"
           f"open('tables/fig2.csv', 'w').write({HEADER!r} + 'c,mouse,acc,TI,39,sessions,0.5,,,,,y\\n')\n"
           "open(os.path.join(paper_paths.CODE, 'cache_used.txt'), 'w').write(paper_paths.CACHE)")
    nbformat.write(nbformat.v4.new_notebook(cells=[nbformat.v4.new_code_cell(src)]), str(code / 'paper_figures' / 'figure_2.ipynb'))
    return root, code

def _check(code, *args):
    env = {k: v for k, v in os.environ.items() if k not in ('PAPER_DATA', 'PAPER_CACHE', 'PAPER_CODE')}
    return subprocess.run([sys.executable, '-m', 'package.check_reproduction', *args], cwd=code, env=env, capture_output=True, text=True)

def test_match_exits_zero_and_uses_shipped_cache(tmp_path):
    root, code = _tree(tmp_path); r = _check(code, 'figure_2')
    assert r.returncode == 0, r.stdout + r.stderr
    assert 'figure_2' in r.stdout and 'MATCH' in r.stdout
    assert (code / 'cache_used.txt').read_text() == str(root / 'cache')

def test_difference_exits_nonzero_and_writes_diff(tmp_path):
    root, code = _tree(tmp_path, ref_mean='0.6'); r = _check(code, 'figure_2')
    assert r.returncode == 1 and 'DIFFERS' in r.stdout
    assert 'Mean' in (code / '_check' / 'figure_2_diff.csv').read_text()

def test_no_cache_uses_a_fresh_scratch_cache(tmp_path):
    root, code = _tree(tmp_path); r = _check(code, 'figure_2', '--no-cache')
    assert r.returncode == 0, r.stdout + r.stderr
    used = (code / 'cache_used.txt').read_text()
    assert used.startswith(str(code / '_check' / 'cache_')) and used != str(root / 'cache')

def test_failed_notebook_is_reported(tmp_path):
    root, code = _tree(tmp_path)
    nbformat.write(nbformat.v4.new_notebook(cells=[nbformat.v4.new_code_cell('raise SystemExit(3)')]), str(code / 'paper_figures' / 'figure_2.ipynb'))
    r = _check(code, 'figure_2'); assert r.returncode == 1 and 'FAILED' in r.stdout

def test_verify_drive_reports_a_missing_file(tmp_path):
    root, code = _tree(tmp_path)
    (root / 'MANIFEST.csv').write_text('path,bytes,sha256,source,figures\nmouse/a.bin,3,x,/s,\n')
    r = _check(code, '--verify-drive'); assert r.returncode == 1 and 'missing: mouse/a.bin' in r.stdout

def test_cache_dir_reuses_a_named_scratch_cache(tmp_path):
    root, code = _tree(tmp_path); mine = tmp_path / 'my cache'
    r = _check(code, 'figure_2', '--cache-dir', str(mine))
    assert r.returncode == 0, r.stdout + r.stderr
    assert (code / 'cache_used.txt').read_text() == str(mine) and 'tolerance: 0.0001' in r.stdout
