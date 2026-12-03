"""Run a notebook headless, optionally under the file-access trace hook, and read the trace back."""
import glob, json, os, subprocess, sys

HOOK_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'tracehook')

def run_notebook(nb_path, out_dir, trace_dir=None, env=None, timeout_s=14400):
    """Execute nb_path (cwd = its folder); the executed copy goes to out_dir/<name>.ipynb. Returns the return code."""
    nb_path, out_dir = os.path.abspath(nb_path), os.path.abspath(out_dir)
    name = os.path.splitext(os.path.basename(nb_path))[0]
    os.makedirs(out_dir, exist_ok=True)
    e = dict(os.environ if env is None else env)
    if trace_dir is not None:
        trace_dir = os.path.abspath(trace_dir); os.makedirs(trace_dir, exist_ok=True)
        e['PAPER_TRACE_OUT'] = os.path.join(trace_dir, name)
        e['PYTHONPATH'] = HOOK_DIR + (os.pathsep + e['PYTHONPATH'] if e.get('PYTHONPATH') else '')
    cmd = [sys.executable, '-m', 'jupyter', 'nbconvert', '--to', 'notebook', '--execute', nb_path,
           '--output', name + '.ipynb', '--output-dir', out_dir, f'--ExecutePreprocessor.timeout={timeout_s}']
    return subprocess.run(cmd, cwd=os.path.dirname(nb_path), env=e).returncode

def read_events(trace_dir, name):
    """[{'path': real absolute path, 'mode': 'r' | 'w'}], deduplicated over every process of the run."""
    seen, out = set(), []
    for f in sorted(glob.glob(os.path.join(glob.escape(os.path.abspath(trace_dir)), glob.escape(name) + '.*.jsonl'))):
        with open(f) as fh:
            for line in fh:
                try:
                    d = json.loads(line)
                except ValueError:
                    continue                      # a line cut short by a killed process
                key = (os.path.realpath(d['path']), d['mode'])
                if key not in seen:
                    seen.add(key); out.append({'path': key[0], 'mode': key[1]})
    return out
