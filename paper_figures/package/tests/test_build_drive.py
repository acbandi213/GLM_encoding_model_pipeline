import os, pytest
from paper_figures.package import build_drive as B, copyfiles as C

def _setup(tmp_path):
    repo = tmp_path / 'repo'; (repo / 'pkg').mkdir(parents=True); (repo / 'pkg' / 'a.py').write_text('X = 1\n')
    src = tmp_path / 'server'; src.mkdir(); (src / 'd.bin').write_bytes(b'data'); (src / 'e.bin').write_bytes(b'more')
    ref = tmp_path / 'baseline'; (ref / 'tables').mkdir(parents=True)
    (ref / 'tables' / 'fig2.csv').write_text('Panel,Dataset,Measure,Group / comparison,Mean\nc,mouse,acc,TI,1\n')
    env = tmp_path / 'env'; env.mkdir(); (env / 'environment.yml').write_text('name: paper-figures\n'); (env / 'requirements.lock.txt').write_text('numpy==1.24.3\n')
    return repo, src, ref, env, tmp_path / 'My Drive' / 'paper_data'

def test_build_small_tree(tmp_path):
    repo, src, ref, env, dest = _setup(tmp_path)
    data = [(str(src / 'd.bin'), 'mouse/d.bin', 'figure_2'), (str(src / 'e.bin'), 'cache/e.bin', '')]
    assert B.build(str(dest), data, ['pkg/a.py'], [], str(ref), repo=str(repo), env_dir=str(env)) == 0
    for p in ['mouse/d.bin', 'cache/e.bin', 'code/pkg/a.py', 'code/paper_paths.py', 'code/package/check_reproduction.py', 'code/package/tracehook/sitecustomize.py',
              'code/environment.yml', 'code/requirements.lock.txt', 'code/README.md', 'code/.gitignore', 'reference/tables/fig2.csv',
              'MANIFEST.csv', 'VERSION.txt', 'README.md']:
        assert (dest / p).exists(), p
    assert not (dest / 'code' / 'package' / 'tests').exists() and not (dest / 'code' / 'package' / 'baseline.py').exists()
    rows = {r['path']: r for r in C.read_manifest(str(dest))}
    assert rows['mouse/d.bin']['figures'] == 'figure_2' and rows['mouse/d.bin']['source'] == str(src / 'd.bin') and 'reference/tables/fig2.csv' in rows
    assert C.verify(str(dest)) == [] and (src / 'd.bin').read_bytes() == b'data'

def test_rebuild_keeps_git_folder_and_resumes(tmp_path):
    repo, src, ref, env, dest = _setup(tmp_path); data = [(str(src / 'd.bin'), 'mouse/d.bin', '')]
    B.build(str(dest), data, ['pkg/a.py'], [], str(ref), repo=str(repo), env_dir=str(env))
    (dest / 'code' / '.git').mkdir(); (dest / 'code' / '.git' / 'HEAD').write_text('ref'); (repo / 'pkg' / 'a.py').write_text('X = 2\n')
    assert B.build(str(dest), data, ['pkg/a.py'], [], str(ref), repo=str(repo), env_dir=str(env)) == 0
    assert (dest / 'code' / '.git' / 'HEAD').read_text() == 'ref' and (dest / 'code' / 'pkg' / 'a.py').read_text() == 'X = 2\n'

def test_unreadable_source_is_logged_and_build_reports_failure(tmp_path):
    repo, src, ref, env, dest = _setup(tmp_path)
    data = [(str(src / 'd.bin'), 'mouse/d.bin', ''), (str(src / 'gone.bin'), 'mouse/gone.bin', '')]
    assert B.build(str(dest), data, ['pkg/a.py'], [], str(ref), repo=str(repo), env_dir=str(env)) != 0
    assert 'gone.bin' in (dest / 'BUILD_ERRORS.txt').read_text() and (dest / 'mouse' / 'd.bin').exists()

def test_refuses_wrong_folder_name(tmp_path):
    with pytest.raises(SystemExit):
        B.build(str(tmp_path / 'other'), [], [], [], str(tmp_path), repo=str(tmp_path), env_dir=str(tmp_path))

def test_stops_when_drive_is_too_small(tmp_path, monkeypatch):
    repo, src, ref, env, dest = _setup(tmp_path)
    monkeypatch.setattr(B, '_free_bytes', lambda p: 2)
    with pytest.raises(SystemExit, match='space'):
        B.build(str(dest), [(str(src / 'd.bin'), 'mouse/d.bin', '')], ['pkg/a.py'], [], str(ref), repo=str(repo), env_dir=str(env))

def test_source_changed_at_same_size_is_recopied(tmp_path):
    repo, src, ref, env, dest = _setup(tmp_path); data = [(str(src / 'd.bin'), 'mouse/d.bin', '')]
    B.build(str(dest), data, ['pkg/a.py'], [], str(ref), repo=str(repo), env_dir=str(env))
    (src / 'd.bin').write_bytes(b'DATA'); os.utime(src / 'd.bin', ns=(1, 1))
    assert B.build(str(dest), data, ['pkg/a.py'], [], str(ref), repo=str(repo), env_dir=str(env)) == 0
    assert (dest / 'mouse' / 'd.bin').read_bytes() == b'DATA'

def test_recheck_repairs_a_corrupted_copy(tmp_path):
    repo, src, ref, env, dest = _setup(tmp_path); data = [(str(src / 'd.bin'), 'mouse/d.bin', '')]
    B.build(str(dest), data, ['pkg/a.py'], [], str(ref), repo=str(repo), env_dir=str(env))
    (dest / 'mouse' / 'd.bin').write_bytes(b'dXta')
    assert B.build(str(dest), data, ['pkg/a.py'], [], str(ref), repo=str(repo), env_dir=str(env), recheck=True) == 0
    assert (dest / 'mouse' / 'd.bin').read_bytes() == b'data'

def test_cut_off_journal_line_does_not_stop_a_resume(tmp_path):
    repo, src, ref, env, dest = _setup(tmp_path); data = [(str(src / 'd.bin'), 'mouse/d.bin', ''), (str(src / 'e.bin'), 'mouse/e.bin', '')]
    dest.mkdir(parents=True); (dest / 'MANIFEST.progress.csv').write_text('path,bytes,sha256,source,figures\nmouse/d.bin,4mouse/e.bin,4,abc,/s,\nmouse/e.bin,4')
    assert B.build(str(dest), data, ['pkg/a.py'], [], str(ref), repo=str(repo), env_dir=str(env)) == 0
    assert C.verify(str(dest)) == []

def test_rmtree_tolerates_entries_that_vanish(tmp_path, monkeypatch):
    d = tmp_path / 'x'; d.mkdir(); (d / 'a.py').write_text('1'); (d / '._a.py').write_text('1')
    real = os.unlink
    def unlink(p, *a, **k):
        real(p, *a, **k)
        if os.path.basename(p) == 'a.py':
            real('._a.py', *a, **k)                    # what macOS does on exFAT
    monkeypatch.setattr(os, 'unlink', unlink)
    B._rmtree(str(d)); assert not d.exists()
