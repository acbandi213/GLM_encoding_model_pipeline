import json, os, subprocess, sys, nbformat
from paper_figures.package import trace, figures

HOOK = os.path.join(os.path.dirname(trace.__file__), 'tracehook')

def _run(code, tmp_path):
    out = str(tmp_path / 'log dir' / 't'); os.makedirs(os.path.dirname(out))
    env = dict(os.environ, PAPER_TRACE_OUT=out, PYTHONPATH=HOOK)
    subprocess.run([sys.executable, '-c', code], env=env, check=True)
    return trace.read_events(os.path.dirname(out), 't')

def test_hook_records_reads_and_writes(tmp_path):
    a = tmp_path / 'in file.txt'; a.write_text('x'); b = tmp_path / 'out.txt'
    ev = _run(f"open({str(a)!r}).read(); open({str(b)!r}, 'w').write('y')", tmp_path)
    assert {'path': os.path.realpath(a), 'mode': 'r'} in ev
    assert {'path': os.path.realpath(b), 'mode': 'w'} in ev

def test_hook_covers_child_processes(tmp_path):
    a = tmp_path / 'child.txt'; a.write_text('x')
    code = ("import multiprocessing as mp\n"
            f"def f(): open({str(a)!r}).read()\n"
            "if __name__ == '__main__':\n"
            "    mp.set_start_method('spawn'); p = mp.Process(target=f); p.start(); p.join()")
    script = tmp_path / 's.py'; script.write_text(code)
    out = str(tmp_path / 't'); env = dict(os.environ, PAPER_TRACE_OUT=out, PYTHONPATH=HOOK)
    subprocess.run([sys.executable, str(script)], env=env, check=True)
    assert {'path': os.path.realpath(a), 'mode': 'r'} in trace.read_events(str(tmp_path), 't')

def test_hook_inactive_without_env(tmp_path):
    env = {k: v for k, v in os.environ.items() if k != 'PAPER_TRACE_OUT'}; env['PYTHONPATH'] = HOOK
    subprocess.run([sys.executable, '-c', 'open("/dev/null").close()'], env=env, check=True, cwd=tmp_path)
    assert not list(tmp_path.iterdir())

def test_run_notebook_traces_kernel(tmp_path):
    a = tmp_path / 'data.txt'; a.write_text('x')
    nb = nbformat.v4.new_notebook(cells=[nbformat.v4.new_code_cell(f"open({str(a)!r}).read()")])
    p = tmp_path / 'nb dir'; p.mkdir(); nbformat.write(nb, str(p / 'demo.ipynb'))
    rc = trace.run_notebook(str(p / 'demo.ipynb'), str(tmp_path / 'out'), trace_dir=str(tmp_path / 'tr'))
    assert rc == 0 and os.path.exists(tmp_path / 'out' / 'demo.ipynb')
    assert {'path': os.path.realpath(a), 'mode': 'r'} in trace.read_events(str(tmp_path / 'tr'), 'demo')

def test_figure_list_and_tables():
    assert figures.NOTEBOOKS[0] == '00_data_build' and len(figures.NOTEBOOKS) == 18
    assert figures.NOTEBOOKS.index('figure_4') < figures.NOTEBOOKS.index('figure_s4')
    assert figures.NOTEBOOKS.index('figure_s7') < figures.NOTEBOOKS.index('figure_s8')
    assert figures.table_file('figure_2') == 'fig2.csv' and figures.table_file('figure_s3') == 'ed_fig3.csv'
    assert figures.table_file('extra_pursuit_step') == 'extra_pursuit_step.csv' and figures.table_file('00_data_build') is None
