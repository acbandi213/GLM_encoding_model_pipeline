import importlib.metadata as md, nbformat
from paper_figures.package import make_env as M

def test_imports_found_in_scripts_and_notebooks(tmp_path):
    (tmp_path / 'a.py').write_text("import numpy as np\nfrom scipy.stats import wilcoxon\nimport os, mylocal\nfrom . import x\n")
    nb = nbformat.v4.new_notebook(cells=[nbformat.v4.new_code_cell("%run -i setup.py\nimport pandas as pd\n!ls\nfrom sklearn.svm import SVC")])
    nbformat.write(nb, str(tmp_path / 'n.ipynb'))
    assert M.imported_modules([str(tmp_path / 'a.py'), str(tmp_path / 'n.ipynb')]) == {'numpy', 'scipy', 'os', 'mylocal', 'pandas', 'sklearn'}

def test_pins_installed_distributions_only():
    pins = M.pins({'numpy', 'sklearn', 'os', 'mylocal'})
    assert pins['numpy'] == md.version('numpy') and pins['scikit-learn'] == md.version('scikit-learn')
    assert 'os' not in pins and 'mylocal' not in pins

def test_missing_required_package_fails(tmp_path):
    import pytest
    with pytest.raises(SystemExit, match='torch'):
        M.write(str(tmp_path), {'numpy': '1.0'}, required=('numpy', 'torch'))

def test_write_files(tmp_path):
    M.write(str(tmp_path), {'numpy': '1.24.3', 'pandas': '2.0.3'}, required=('numpy',))
    assert (tmp_path / 'requirements.lock.txt').read_text() == 'numpy==1.24.3\npandas==2.0.3\n'
    y = (tmp_path / 'environment.yml').read_text()
    assert 'name: paper-figures' in y and 'python=3.11' in y and '-r requirements.lock.txt' in y
