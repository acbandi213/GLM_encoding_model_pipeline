from paper_figures.package import closure, layout as L

def test_split_code_and_data():
    ev = [{'path': f'{L.REPO}/core/paths.py', 'mode': 'r'},
          {'path': L.ICLOUD_PKL, 'mode': 'r'},
          {'path': f'{L.SERVER_PROCESSED}/_x_cache/new.csv', 'mode': 'w'},
          {'path': f'{L.SERVER_FEF_RESULTS}/WP1/task_relevance.csv', 'mode': 'w'},
          {'path': '/usr/lib/x.py', 'mode': 'r'}]
    assert 'core/paths.py' in closure.code_files(ev)
    assert 'paper_figures/figure_2.ipynb' in closure.code_files(ev)
    assert closure.data_files(ev) == [(L.ICLOUD_PKL, 'mouse/AVC_data_normalized.pkl')]
    assert closure.unmapped_writes(ev) == [f'{L.SERVER_FEF_RESULTS}/WP1/task_relevance.csv']

def test_compiled_module_counts_as_its_source():
    ev = [{'path': f'{L.REPO}/core/__pycache__/paths.cpython-311.pyc', 'mode': 'r'}]
    assert 'core/paths.py' in closure.code_files(ev)

def test_write_to_tracked_source_is_flagged_but_figure_output_is_not():
    ev = [{'path': f'{L.REPO}/core/paths.py', 'mode': 'w'}, {'path': f'{L.REPO}/paper_figures/figures/figure_2/a.svg', 'mode': 'w'},
          {'path': f'{L.REPO}/paper_figures/tables/fig2.csv', 'mode': 'w'}]
    assert closure.unmapped_writes(ev) == [f'{L.REPO}/core/paths.py']

def test_package_scripts_are_not_part_of_the_exported_code():
    ev = [{'path': f'{L.REPO}/paper_figures/package/tracehook/sitecustomize.py', 'mode': 'r'}]
    assert not [f for f in closure.code_files(ev) if f.startswith('paper_figures/package/')]

def test_fixed_extras_are_always_exported():
    files = closure.code_files([])
    for f in ['analysis/notebooks/data_loading.py', 'paper_figures/README.md', 'paper_figures/check_figures.py', 'paper_figures/00_data_build.ipynb']:
        assert f in files
