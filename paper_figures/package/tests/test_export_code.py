import os, nbformat, pytest
from paper_figures.package import export_code as E

def _repo(tmp):
    r = tmp / 'my repo'; (r / 'pkg').mkdir(parents=True)
    (r / 'pkg' / 'a.py').write_text("P = '/Volumes/Akhil Data/Akhil/ProcessedData'\nX = 1\n")
    nb = nbformat.v4.new_notebook(cells=[nbformat.v4.new_code_cell("ROOT = '/Users/akhilbandi/x'\nprint(ROOT)")])
    nb.cells[0]['outputs'] = [nbformat.v4.new_output('stream', text='hi from /Users/akhilbandi')]; nb.cells[0]['execution_count'] = 4
    nbformat.write(nb, str(r / 'n.ipynb'))
    return r
REPL = [{'file': 'pkg/a.py', 'old': "P = '/Volumes/Akhil Data/Akhil/ProcessedData'", 'new': "import paper_paths; P = paper_paths.MOUSE_PROCESSED", 'why': 't'},
        {'file': 'n.ipynb', 'old': "ROOT = '/Users/akhilbandi/x'", 'new': "ROOT = 'derived'", 'why': 't'}]

def test_export_applies_and_keeps_layout(tmp_path):
    r = _repo(tmp_path); d = tmp_path / 'out dir'
    E.export(str(d), ['pkg/a.py', 'n.ipynb'], REPL, repo=str(r))
    assert (d / 'pkg' / 'a.py').read_text() == "import paper_paths; P = paper_paths.MOUSE_PROCESSED\nX = 1\n"
    nb = nbformat.read(str(d / 'n.ipynb'), 4)
    assert nb.cells[0].source == "ROOT = 'derived'\nprint(ROOT)" and nb.cells[0].outputs == [] and nb.cells[0].execution_count is None
    assert (d / 'paper_paths.py').exists()
    assert "Akhil Data" in (r / 'pkg' / 'a.py').read_text()          # the source is untouched

def test_replacement_must_match_exactly_once(tmp_path):
    r = _repo(tmp_path)
    with pytest.raises(ValueError, match='pkg/a.py'):
        E.export(str(tmp_path / 'o'), ['pkg/a.py'], [dict(REPL[0], old='not there')], repo=str(r))

def test_leftover_absolute_path_fails(tmp_path):
    r = _repo(tmp_path)
    with pytest.raises(ValueError, match='n.ipynb'):
        E.export(str(tmp_path / 'o'), ['pkg/a.py', 'n.ipynb'], REPL[:1], repo=str(r))

def test_replacement_for_a_file_not_exported_fails(tmp_path):
    r = _repo(tmp_path)
    with pytest.raises(ValueError, match='n.ipynb'):
        E.export(str(tmp_path / 'o'), ['pkg/a.py'], REPL, repo=str(r))

def test_refuses_a_non_empty_destination(tmp_path):
    r = _repo(tmp_path); d = tmp_path / 'o'; d.mkdir(); (d / 'keep.txt').write_text('x')
    with pytest.raises(ValueError, match='not empty'):
        E.export(str(d), ['pkg/a.py', 'n.ipynb'], REPL, repo=str(r))
    assert (d / 'keep.txt').read_text() == 'x'
