# Paper Data Package Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build `paper_data/` on an external drive (mouse, monkey, RNN data, caches, reference outputs and a slim runnable copy of the paper code) so a collaborator on an Apple-silicon Mac can regenerate every paper figure and get the same numbers.

**Architecture:** Packaging scripts live in a new `paper_figures/package/` folder of the working repo and only read from it. A file-access trace of each figure notebook yields the list of code files and data files the figures use. An export script copies the code closure into `paper_data/code/` and applies a recorded list of path-line replacements so the copy finds data through one module, `paper_paths.py`. A build script copies data into a designed layout with a checksummed manifest, and a check script reruns the notebooks from the drive and compares their stats tables with the reference tables.

**Tech Stack:** Python 3.11.5 (conda `base`, the environment that produced the reference outputs), stdlib only for the package scripts plus pandas / numpy for table comparison, `jupyter nbconvert` for headless runs, pytest for tests.

**Spec:** `docs/superpowers/specs/2026-12-03-paper-data-package-design.md`

## Global Constraints

- Copy only. No source file on the laptop, the lab server (`/Volumes/Akhil Data`) or iCloud is moved, renamed, deleted or edited. Sources are opened read-only.
- The only additions to the working repo are files under `paper_figures/package/` and `docs/superpowers/`. No existing file in the working repo changes content. Where a step reruns notebooks in the working repo, the outputs they overwrite are backed up first and restored afterwards (Task 2).
- In `code/`, the only differences from the working repo are the replacements recorded in `paper_figures/package/replacements.json` plus the new files `paper_paths.py`, `README.md`, `environment.yml`, `requirements.lock.txt`, `.gitignore`. No analysis or plotting line changes.
- Folder and module names inside `code/` equal those in the working repo; no import is rewritten. Cache folder names and settings hashes do not change.
- Base folder name: `paper_data`. Drive format: exFAT.
- Commits: no `Co-Authored-By` or "Generated with" lines. Commit only the new package files. Never push; pushing and creating the GitHub repo are Akhil's steps.
- American spelling in READMEs. "Monkey", not "macaque", in text; the dataset key `Macaque FEF — hemifield` is left as it is.
- Runs expected to exceed 2 minutes go in the background.
- Scope: `00_data_build`, `figure_1`–`figure_5`, `figure_s1`–`figure_s8`, and the four `extra_*` notebooks in `paper_figures/`.

## Review Focus

1. **A copy is interrupted (drive unplugged, server share drops).** A half-written file must never look complete: copies go to `<name>.part` and are renamed after the checksum matches; a rerun resumes. Test in Task 7.
2. **macOS writes `._*` AppleDouble and `.DS_Store` files onto exFAT.** They must not enter the manifest and must not fail `--verify-drive`. Test in Task 7.
3. **Paths with spaces** (`/Volumes/Akhil Data`, `Context Paper Code`, a drive named with a space). Every script handles them; tests use a temp folder whose name contains a space. Tests in Tasks 1, 4, 5, 7.
4. **joblib worker processes.** Workers must resolve the same data root and be covered by the trace. `paper_paths` reads only the environment and its own file location; the trace hook loads through `sitecustomize` in every child process. Tests in Tasks 1 and 4.
5. **Stats tables that differ in shape, not just value** (a row missing, an extra row, rows reordered, NaN on both sides). Reordered rows and matching NaNs pass; missing and extra rows are reported by key. Test in Task 6.

---

## File Structure

All new, under `paper_figures/package/`:

| file | responsibility |
|---|---|
| `tracehook/sitecustomize.py` | installs the audit hook in any Python process when `PAPER_TRACE_OUT` is set |
| `trace.py` | runs one notebook headless under the hook; reads trace logs back |
| `figures.py` | the ordered list of notebooks and the notebook → table-file map |
| `layout.py` | maps a source path to its place on the drive |
| `closure.py` | turns trace logs into the code file list and the data file list |
| `extra_inputs.py` | data the trace cannot see (deep inputs for every session) |
| `paper_paths.py` | copied to `code/paper_paths.py`: the one module that knows where data is |
| `replacements.json` | the recorded path-line edits applied to the copy |
| `export_code.py` | builds `code/` |
| `copyfiles.py` | checksummed, resumable copy and manifest read / write / verify |
| `build_drive.py` | builds the whole `paper_data/` folder |
| `compare_tables.py` | compares two stats-table CSVs |
| `check_reproduction.py` | copied to `code/`: the collaborator's check |
| `templates/README_drive.md`, `templates/README_code.md`, `templates/gitignore` | hand-over documents |
| `tests/test_*.py` | pytest tests, run with `python -m pytest paper_figures/package/tests -q` |

Generated, git-ignored via `paper_figures/package/.gitignore`: `traces/`, `baseline/`, `lists/`.

---

### Task 1: Trace harness

**Files:**
- Create: `paper_figures/package/__init__.py`, `paper_figures/package/.gitignore` (`traces/`, `baseline/`, `lists/`, `__pycache__/`), `paper_figures/package/tracehook/sitecustomize.py`, `paper_figures/package/trace.py`, `paper_figures/package/figures.py`
- Test: `paper_figures/package/tests/test_trace.py`

**Interfaces:**
- Produces:
  - `figures.NOTEBOOKS: list[str]`, in run order: `00_data_build, figure_1, figure_2, figure_3, figure_4, figure_s4, figure_s5, extra_cross_species_index, figure_5, figure_s1, figure_s2, figure_s3, figure_s6, figure_s7, figure_s8, extra_noise_correlations, extra_analysis_windows, extra_pursuit_step`
  - `figures.table_file(notebook: str) -> str | None`: `figure_N` → `figN.csv`, `figure_sN` → `ed_figN.csv`, `extra_x` → `extra_x.csv`, `00_data_build` → `None`
  - `trace.run_notebook(nb_path: str, out_dir: str, trace_dir: str | None = None, env: dict | None = None, timeout_s: int = 14400) -> int`: executes with `jupyter nbconvert --to notebook --execute`, cwd = the notebook's folder, executed copy written to `out_dir/<name>.ipynb`; when `trace_dir` is given, sets `PAPER_TRACE_OUT=<trace_dir>/<name>` and prepends `tracehook/` to `PYTHONPATH`. Returns the process return code.
  - `trace.read_events(trace_dir: str, name: str) -> list[dict]`: each `{"path": absolute real path, "mode": "r" | "w"}`, deduplicated, merged over all per-process log files.
- Trace log format: one JSON object per line, in files `<PAPER_TRACE_OUT>.<pid>.jsonl`. The hook records `open` audit events whose first argument is a `str` or path-like (not an int file descriptor); mode is `"w"` if the open mode contains `w`, `a`, `x` or `+`, else `"r"`. It also records `os.listdir` / `os.scandir` events as mode `"r"` on the directory. The hook must never raise.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_trace.py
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
    subprocess.run([sys.executable, '-c', 'open(__file__ if False else "/dev/null").close()'], env=env, check=True)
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
```

- [ ] **Step 2: Run to verify they fail**

Run: `python -m pytest paper_figures/package/tests/test_trace.py -q` — Expected: import errors.

- [ ] **Step 3: Implement `tracehook/sitecustomize.py`, `trace.py`, `figures.py`** to the interfaces above. The hook uses `sys.addaudithook`, appends to a per-pid file opened once in line-buffered mode, and skips its own log file.

- [ ] **Step 4: Run to verify they pass**

Run: `python -m pytest paper_figures/package/tests/test_trace.py -q` — Expected: 5 passed.

- [ ] **Step 5: Commit** — `git add paper_figures/package && git commit -m "package: file-access trace harness for the figure notebooks"`

---

### Task 2: Baseline run of every notebook in the working repo

This is the one step that executes code in the working repo. The notebooks overwrite their own panel files and stats tables when they run, so those are backed up and put back.

**Files:**
- Create: `paper_figures/package/baseline.py`
- Output (git-ignored): `paper_figures/package/traces/<notebook>.<pid>.jsonl`, `paper_figures/package/baseline/executed/<notebook>.ipynb`, `paper_figures/package/baseline/tables/*.csv`, `paper_figures/package/baseline/figures/`, `paper_figures/package/baseline/REPORT.md`

**Interfaces:**
- Consumes: `trace.run_notebook`, `figures.NOTEBOOKS`
- Produces: `baseline.py [notebook ...]` (default: all). For the run as a whole it:
  1. copies `paper_figures/figures/` and `paper_figures/tables/` to `baseline/_backup/` (skips if the backup already exists, so a rerun never backs up regenerated files);
  2. runs each notebook with `trace_dir=traces/`, stopping at the first failure;
  3. copies the regenerated `paper_figures/tables/*.csv` to `baseline/tables/` and the regenerated `paper_figures/figures/` to `baseline/figures/`;
  4. restores `paper_figures/figures/` and `paper_figures/tables/` from `baseline/_backup/` so that `git status --short paper_figures/figures paper_figures/tables` prints the same as before the run (the script captures that output before and after and fails loudly if they differ);
  5. writes `baseline/REPORT.md`: per notebook, run time, return code, and the result of comparing `baseline/tables/<file>` with the backed-up table (filled in by Task 6's `compare_tables`; until then, a byte-equality flag).

- [ ] **Step 1: Implement `baseline.py`** as above. The restore in item 4 runs in a `finally` block.

- [ ] **Step 2: Dry run on the fastest notebook**

Run: `python paper_figures/package/baseline.py figure_5` — Expected: return code 0 in under a minute, `traces/figure_5.*.jsonl` exist, `git status --short paper_figures/figures paper_figures/tables` unchanged from before.

- [ ] **Step 3: Full run, in the background** (expect 2–4 hours; the lab server must be mounted)

Run: `python paper_figures/package/baseline.py > paper_figures/package/baseline/run.log 2>&1`

- [ ] **Step 4: Read `baseline/REPORT.md`.** Every notebook must have return code 0. List for Akhil every table that is not byte-identical to its committed version: that is where the committed outputs and the current code disagree, before any packaging. Do not fix anything; report it. The reference outputs that ship are the regenerated ones in `baseline/` (they are what the current code produces).

- [ ] **Step 5: Commit** — `git add paper_figures/package/baseline.py && git commit -m "package: baseline run of the figure notebooks with output backup and restore"`

---

### Task 3: Drive layout and file lists

**Files:**
- Create: `paper_figures/package/layout.py`, `paper_figures/package/closure.py`, `paper_figures/package/extra_inputs.py`
- Test: `paper_figures/package/tests/test_layout.py`, `paper_figures/package/tests/test_closure.py`

**Interfaces:**
- Consumes: `trace.read_events`
- Produces:
  - constants in `layout.py`: `REPO` (working repo root, derived from the file's location), `SERVER_PROCESSED = '/Volumes/Akhil Data/Akhil/ProcessedData'`, `SERVER_FEF_RESULTS = '/Volumes/Akhil Data/Akhil/FEF_Data/model_results_v2'`, `SERVER_FEF_SESSIONS = '/Volumes/Akhil Data/Akhil/FEF_Data/data'`, `ICLOUD_PKL = '/Users/akhilbandi/Library/Mobile Documents/com~apple~CloudDocs/Documents/Portfolio/code_projects/Context Paper Code/data/AVC_data_normalized.pkl'`
  - `layout.drive_path(src: str) -> str | None`: the path relative to `paper_data/`, or `None` if the file is not data to ship. Rules, first match wins:

    | source | drive path |
    |---|---|
    | `ICLOUD_PKL` | `mouse/AVC_data_normalized.pkl` |
    | `SERVER_PROCESSED/_<name>/...` (top-level folder starting with `_`) | `cache/processed/_<name>/...` |
    | `SERVER_PROCESSED/<rest>` | `mouse/processed/<rest>` |
    | `SERVER_FEF_RESULTS/<rest>` | `monkey/results/<rest>` |
    | `SERVER_FEF_SESSIONS/<rest>` | `monkey/sessions/<rest>` |
    | `REPO/multitask_ti_td/results/<rest>` | `rnn/results/<rest>` |
    | `REPO/multitask_ti_td/ed_cache/<rest>` | `rnn/ed_cache/<rest>` |
    | `REPO/analysis/sandbox/cache/<rest>` | `cache/sandbox/<rest>` |
    | `REPO/analysis/notebooks/example_neurons_cache/<rest>` | `cache/example_neurons_cache/<rest>` |
    | `REPO/analysis/behavior_supp/cache/<rest>` | `cache/behavior_supp/<rest>` |
    | any other path under `REPO` that git ignores or does not track, and that is not under `paper_figures/figures/`, `paper_figures/tables/` or `paper_figures/package/` | `cache/repo/<path relative to REPO>` |
    | anything else | `None` |

  - `closure.code_files(events: list[dict]) -> list[str]`: repo-relative paths of git-tracked files read (mode `r`) by the notebooks, plus the 18 notebooks themselves, sorted.
  - `closure.data_files(events: list[dict]) -> list[tuple[str, str]]`: `(source, drive_path)` for every read file with a non-`None` `drive_path`, sorted. A traced directory listing contributes nothing by itself.
  - `closure.unmapped_writes(events) -> list[str]`: files written outside `REPO/paper_figures/figures`, `REPO/paper_figures/tables`, and outside any source that maps under `cache/` or `rnn/`. Each one is a place the copy would write into read-only data and needs a replacement entry in Task 5.
  - `closure.main()`: reads all traces, writes `lists/code_files.txt`, `lists/data_files.csv` (`source,drive_path,bytes`), `lists/unmapped_writes.txt`, `lists/cache_repo.txt` (the `cache/repo/` fallbacks), and prints totals per top-level drive folder.
  - `extra_inputs.extra_files() -> list[tuple[str, str]]`: `(source, drive_path)` for data the cached trace does not open:
    - for every mouse session folder `<mouse>/<date>` that appears in `lists/data_files.csv` or as a key of the `_paper_data_store/mouse_uni_*.pkl` and `mouse_pairs_*.pkl` stores: `neural_activity_windows_dff.npz`, `movement_windows.npz`, `task_df_pruned.csv`, `glm_data_stacked.pkl`, and every file under each `GLM_*_results/` folder the trace touched for that session. Missing files are listed in `lists/extra_missing.txt`, not raised;
    - every file under `SERVER_FEF_RESULTS` (the whole 9.3 GB tree) and every `*.mat` under `SERVER_FEF_SESSIONS`;
    - every file under `REPO/analysis/behavior_supp/cache/` and under `SERVER_PROCESSED/_paper_data_store/`, `_paper_step_cache/`, `_paper_step_checks_cache/`.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_layout.py
from paper_figures.package import layout as L
import os

def test_rules():
    P, R = L.SERVER_PROCESSED, L.REPO
    assert L.drive_path(L.ICLOUD_PKL) == 'mouse/AVC_data_normalized.pkl'
    assert L.drive_path(f'{P}/_ti_td_snccgp_dial_cache/mouse_raw_index.csv') == 'cache/processed/_ti_td_snccgp_dial_cache/mouse_raw_index.csv'
    assert L.drive_path(f'{P}/_paper_data_store/mouse_uni_pre_2_1.pkl') == 'cache/processed/_paper_data_store/mouse_uni_pre_2_1.pkl'
    assert L.drive_path(f'{P}/KO-5-1L/2023-01-01/GLM_uni_results/glm_uni_full.pkl') == 'mouse/processed/KO-5-1L/2023-01-01/GLM_uni_results/glm_uni_full.pkl'
    assert L.drive_path(f'{P}/gate0_epoch_cache.pkl') == 'mouse/processed/gate0_epoch_cache.pkl'
    assert L.drive_path(f'{L.SERVER_FEF_RESULTS}/fits/x/GLM_base_results/glm_base_full.pkl') == 'monkey/results/fits/x/GLM_base_results/glm_base_full.pkl'
    assert L.drive_path(f'{L.SERVER_FEF_SESSIONS}/Ya_250429_s385_g0-044e61186379fd29.mat') == 'monkey/sessions/Ya_250429_s385_g0-044e61186379fd29.mat'
    assert L.drive_path(f'{R}/multitask_ti_td/results/q1/q1_relu_shared/features.npz') == 'rnn/results/q1/q1_relu_shared/features.npz'
    assert L.drive_path(f'{R}/multitask_ti_td/ed_cache/traj_feat_5000.npz') == 'rnn/ed_cache/traj_feat_5000.npz'
    assert L.drive_path(f'{R}/analysis/sandbox/cache/447cc4c5/x.csv') == 'cache/sandbox/447cc4c5/x.csv'
    assert L.drive_path('/usr/lib/python3.11/os.py') is None
    assert L.drive_path(f'{R}/paper_figures/figures/figure_2/a.svg') is None
    assert L.drive_path(f'{R}/core/paths.py') is None            # tracked source file
```

```python
# tests/test_closure.py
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
```

- [ ] **Step 2: Run to verify they fail** — `python -m pytest paper_figures/package/tests/test_layout.py paper_figures/package/tests/test_closure.py -q`
- [ ] **Step 3: Implement `layout.py`, `closure.py`, `extra_inputs.py`.** Git-tracked status comes from one `git ls-files` call cached in a set.
- [ ] **Step 4: Run to verify they pass**
- [ ] **Step 5: Build the real lists** — Run: `python -m paper_figures.package.closure`. Expected: `lists/code_files.txt` has a few hundred entries including `analysis/paper/setup_fig2.py`, `core/glm_class.py`, `NHP_FEF/FEF_v2/fef/config.py`, `multitask_ti_td/ed_compute.py`; totals print per drive folder. Read `lists/unmapped_writes.txt` and `lists/cache_repo.txt` and carry both into Task 5.
- [ ] **Step 6: Commit** — `git add paper_figures/package && git commit -m "package: drive layout rules and traced file lists"`

---

### Task 4: `paper_paths.py`

**Files:**
- Create: `paper_figures/package/paper_paths.py` (shipped as `code/paper_paths.py`)
- Test: `paper_figures/package/tests/test_paper_paths.py`

**Interfaces:**
- Produces module attributes, all absolute `str`:
  - `CODE`: folder containing `paper_paths.py`
  - `DATA`: `os.environ['PAPER_DATA']` if set, else the parent of `CODE`
  - `CACHE`: `os.environ['PAPER_CACHE']` if set, else `DATA/cache`
  - `MOUSE_PKL = DATA/mouse/AVC_data_normalized.pkl`, `MOUSE_PROCESSED = DATA/mouse/processed`, `MONKEY_RESULTS = DATA/monkey/results`, `MONKEY_SESSIONS = DATA/monkey/sessions`, `RNN_RESULTS = DATA/rnn/results`, `RNN_ED_CACHE = DATA/rnn/ed_cache`
  - `CACHE_PROCESSED = CACHE/processed`, `SANDBOX_CACHE = CACHE/sandbox`, `EXAMPLE_NEURONS_CACHE = CACHE/example_neurons_cache`, `BEHAVIOR_CACHE = CACHE/behavior_supp`, `CACHE_REPO = CACHE/repo`
- At import: if `DATA/VERSION.txt` does not exist, raise `RuntimeError` with exactly this message: `paper data not found at <DATA>. Run the code from paper_data/code on the drive, or set PAPER_DATA to the paper_data folder.` `CACHE` is created if missing. Nothing else touches the disk.
- The module imports only `os`.

- [ ] **Step 1: Write the failing tests** (each loads the module from a copy placed in a temp tree, in a subprocess so the environment is clean)

```python
# tests/test_paper_paths.py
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
    assert p['DATA'] == os.path.realpath(root) or p['DATA'] == str(root)
    assert p['MOUSE_PKL'].endswith('paper data/mouse/AVC_data_normalized.pkl')
    assert p['CACHE_PROCESSED'].endswith('paper data/cache/processed') and os.path.isdir(p['CACHE'])

def test_env_overrides(tmp_path):
    other = tmp_path / 'elsewhere'; other.mkdir(); (other / 'VERSION.txt').write_text('v'); scratch = tmp_path / 'scratch'
    _, r = _load(tmp_path, env={'PAPER_DATA': str(other), 'PAPER_CACHE': str(scratch)}); p = json.loads(r.stdout)
    assert p['MONKEY_RESULTS'] == str(other / 'monkey' / 'results') and p['SANDBOX_CACHE'] == str(scratch / 'sandbox')

def test_missing_data_fails_with_message(tmp_path):
    _, r = _load(tmp_path, version=False)
    assert r.returncode != 0 and 'paper data not found at' in r.stderr and 'set PAPER_DATA' in r.stderr
```

- [ ] **Step 2: Run to verify they fail**
- [ ] **Step 3: Implement `paper_paths.py`**
- [ ] **Step 4: Run to verify they pass** — `python -m pytest paper_figures/package/tests/test_paper_paths.py -q`, 3 passed
- [ ] **Step 5: Commit** — `git commit -m "package: paper_paths, the one module that locates the data"`

---

### Task 5: Code export with recorded path replacements

**Files:**
- Create: `paper_figures/package/export_code.py`, `paper_figures/package/replacements.json`, `paper_figures/package/templates/gitignore`
- Test: `paper_figures/package/tests/test_export_code.py`

**Interfaces:**
- Consumes: `lists/code_files.txt`, `lists/unmapped_writes.txt`, `lists/cache_repo.txt`, `paper_paths.py`
- Produces:
  - `replacements.json`: a list of `{"file": repo-relative path, "old": exact text, "new": exact text, "why": one line}`. For `.ipynb` files `old` / `new` are matched against cell source text (the notebook is loaded as JSON, the replacement applied inside one cell's joined source, and written back with outputs stripped and `execution_count` cleared); for other files against the file text.
  - `export_code.apply_replacements(root: str, replacements: list[dict]) -> None`: raises `ValueError` naming the entry if `old` does not occur exactly once in its file.
  - `export_code.export(dest: str, files: list[str], replacements: list[dict], repo: str = layout.REPO) -> None`: copies each file to `dest/<same relative path>`, copies `paper_paths.py` to `dest/paper_paths.py`, applies the replacements, then scans every text file in `dest` and raises `ValueError` listing file and line for any occurrence of `/Users/akhilbandi`, `/Volumes/Akhil Data` or `Mobile Documents`. `dest` must not exist or must be empty.
  - CLI: `python -m paper_figures.package.export_code <dest>`.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_export_code.py
import json, os, nbformat, pytest
from paper_figures.package import export_code as E

def _repo(tmp):
    r = tmp / 'my repo'; (r / 'pkg').mkdir(parents=True)
    (r / 'pkg' / 'a.py').write_text("P = '/Volumes/Akhil Data/Akhil/ProcessedData'\nX = 1\n")
    nb = nbformat.v4.new_notebook(cells=[nbformat.v4.new_code_cell("ROOT = '/Users/akhilbandi/x'\nprint(ROOT)")])
    nb.cells[0]['outputs'] = [nbformat.v4.new_output('stream', text='hi')]; nbformat.write(nb, str(r / 'n.ipynb'))
    return r
REPL = [{'file': 'pkg/a.py', 'old': "P = '/Volumes/Akhil Data/Akhil/ProcessedData'", 'new': "import paper_paths; P = paper_paths.MOUSE_PROCESSED", 'why': 't'},
        {'file': 'n.ipynb', 'old': "ROOT = '/Users/akhilbandi/x'", 'new': "ROOT = 'derived'", 'why': 't'}]

def test_export_applies_and_keeps_layout(tmp_path):
    r = _repo(tmp_path); d = tmp_path / 'out dir'
    E.export(str(d), ['pkg/a.py', 'n.ipynb'], REPL, repo=str(r))
    assert (d / 'pkg' / 'a.py').read_text() == "import paper_paths; P = paper_paths.MOUSE_PROCESSED\nX = 1\n"
    nb = nbformat.read(str(d / 'n.ipynb'), 4)
    assert nb.cells[0].source == "ROOT = 'derived'\nprint(ROOT)" and nb.cells[0].outputs == []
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
```

- [ ] **Step 2: Run to verify they fail**
- [ ] **Step 3: Implement `export_code.py`**
- [ ] **Step 4: Run to verify they pass** — 3 passed
- [ ] **Step 5: Write the real `replacements.json`.** Find every candidate with: `grep -nE "/Users/akhilbandi|/Volumes/Akhil Data|Mobile Documents" $(cat paper_figures/package/lists/code_files.txt | grep -v '\.ipynb$')` and the notebook equivalent over cell sources. The entries, by kind:

  | where | new text |
  |---|---|
  | the `ROOT = '/Users/akhilbandi/Documents/Portfolio/code_projects/Context Paper Code/GLM_encoding_model'` line in each of the 18 notebooks | `ROOT = __import__('os').environ.get('PAPER_CODE') or __import__('os').path.dirname(__import__('os').getcwd())` |
  | `core/paths.py:20` `_DEFAULT_BASE_DATA_PATH = '...ProcessedData'` | `import paper_paths; _DEFAULT_BASE_DATA_PATH = paper_paths.MOUSE_PROCESSED` |
  | `paper_figures/windows.py:65` `BASE_DATA_PATH = '...'` | `import paper_paths; BASE_DATA_PATH = paper_paths.MOUSE_PROCESSED` |
  | `NHP_FEF/FEF_v2/fef/config.py:17,19` the two env defaults | defaults become `paper_paths.MONKEY_SESSIONS` and `paper_paths.MONKEY_RESULTS` (add `import paper_paths` on the same line as the first) |
  | `analysis/paper/setup_fig2.py:32-33`, `setup_glm.py:40-41` `MOUSE_PKL = (...)` | `MOUSE_PKL = __import__('paper_paths').MOUSE_PKL` |
  | `analysis/paper/setup_coupling.py:33` `FEF_RES = ...` | `FEF_RES = __import__('os').path.join(__import__('paper_paths').MONKEY_RESULTS, 'single_neuron_coupling')` |
  | `analysis/behavior_supp/ti_td_trial.py:74,90` | `MONKEY_RESULTS/epochs` and `MOUSE_PROCESSED` |
  | `analysis/ti_td_noise_corr.py:43` default `base=` of `_cache_dir` | `base=__import__('paper_paths').CACHE_PROCESSED` |
  | every `os.path.join(BASE_DATA_PATH, '_<name>...')` in the closure (`setup_population.py:49`, `setup_switch.py:37-38`, `setup_step.py:34`, `setup_step_checks.py`, `windows.py` `STORE`) | same call with `__import__('paper_paths').CACHE_PROCESSED` in place of `BASE_DATA_PATH` / `WIN.BASE_DATA_PATH` |
  | `analysis/sandbox/sandbox.py:47` `CACHE_ROOT = os.path.join(ROOT, 'analysis', 'sandbox', 'cache')` | `CACHE_ROOT = __import__('paper_paths').SANDBOX_CACHE` |
  | in-repo data roots: `multitask_ti_td/results`, `multitask_ti_td/ed_cache`, `analysis/notebooks/example_neurons_cache`, `analysis/behavior_supp/cache` wherever the closure builds them | `RNN_RESULTS`, `RNN_ED_CACHE`, `EXAMPLE_NEURONS_CACHE`, `BEHAVIOR_CACHE` |
  | each entry of `lists/cache_repo.txt` and `lists/unmapped_writes.txt` | the line that builds that path, pointed at `CACHE_REPO/<same relative path>` or the matching `paper_paths` root |

  Line numbers are from commit `9bcb563`; match on text. `gate0_epoch_cache.pkl` is read through `BASE_DATA_PATH` and stays under `MOUSE_PROCESSED`; do not redirect it. Any path built from `BASE_DATA_PATH` that the trace shows is written but that is not a `_`-prefixed folder goes in `lists/unmapped_writes.txt` handling above.

- [ ] **Step 6: Trial export** — Run: `python -m paper_figures.package.export_code /private/tmp/claude-501/s/440103378630/scratchpad/code_trial`. Expected: exits 0 (every replacement matched once, no leftover absolute path). Then `python -c "import ast,sys,pathlib; [ast.parse(p.read_text()) for p in pathlib.Path(sys.argv[1]).rglob('*.py')]" <that folder>` exits 0, and `git status --short` in the working repo shows only `paper_figures/package/` changes.
- [ ] **Step 7: Commit** — `git commit -m "package: code export with recorded path replacements"`

---

### Task 6: Table comparison and the check script

**Files:**
- Create: `paper_figures/package/compare_tables.py`, `paper_figures/package/check_reproduction.py`
- Modify: `paper_figures/package/baseline.py` (REPORT uses `compare_tables.compare`)
- Test: `paper_figures/package/tests/test_compare_tables.py`

**Interfaces:**
- Consumes: `figures.NOTEBOOKS`, `figures.table_file`, `trace.run_notebook`, `copyfiles.verify` (Task 7; imported lazily inside `--verify-drive`)
- Produces:
  - `compare_tables.KEYS = ['panel', 'dataset', 'measure', 'group']`
  - `compare_tables.compare(ref_csv: str, new_csv: str, rtol: float = 1e-6, atol: float = 1e-9) -> dict` with keys `match: bool`, `missing: list[tuple]` (keys in ref only), `extra: list[tuple]` (keys in new only), `diffs: list[dict]` (`key`, `column`, `ref`, `new`, `rel`), `max_rel: float`. Rows are matched on `KEYS` (order-independent). Numeric columns compare with `numpy.isclose(rtol, atol, equal_nan=True)`; integer-valued columns and string columns compare exactly. If the key columns do not identify rows uniquely, rows with equal keys are matched in file order.
  - `check_reproduction.py [notebook ...] [--no-cache] [--verify-drive] [--rtol X]`, run from `code/`:
    - `--verify-drive` alone: verifies `DATA/MANIFEST.csv` and exits;
    - default: runs the named notebooks (all except `00_data_build` if none named) in `figures.NOTEBOOKS` order through `trace.run_notebook` into `code/_check/executed/`, then compares `code/paper_figures/tables/<table>` with `DATA/reference/tables/<table>` and prints one line per notebook: `figure_2  MATCH (412 rows, max rel diff 0.0e+00)` or `figure_2  DIFFERS (3 values, 0 missing, 0 extra)  see _check/figure_2_diff.csv`;
    - `--no-cache`: sets `PAPER_CACHE` to a new empty folder `code/_check/cache_<timestamp>`, includes `00_data_build`, and uses `rtol=1e-4` unless `--rtol` is given;
    - `--trace <dir>`: passes `trace_dir=<dir>` to `run_notebook` (used by the acceptance test in Task 9);
    - exit code 0 only if every notebook ran and matched.
  - `figures.py`, `trace.py`, `tracehook/`, `compare_tables.py`, `copyfiles.py` and `check_reproduction.py` ship in `code/package/` (Task 8 copies them); inside the copy they import each other as `package.x`. Write the imports as `from . import x` so they work in both places.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_compare_tables.py
import numpy as np, pandas as pd
from paper_figures.package.compare_tables import compare

def _w(tmp, name, rows):
    p = tmp / name; pd.DataFrame(rows, columns=['panel', 'dataset', 'measure', 'group', 'n', 'value', 'p', 'test']).to_csv(p, index=False); return str(p)
A = [['c', 'mouse', 'acc', 'TI', 39, 0.9012345678, 1e-9, 'wilcoxon'], ['c', 'mouse', 'acc', 'TD', 39, np.nan, np.nan, 'wilcoxon']]

def test_identical_and_reordered_match(tmp_path):
    r = compare(_w(tmp_path, 'a.csv', A), _w(tmp_path, 'b.csv', A[::-1]))
    assert r['match'] and r['max_rel'] == 0 and not r['missing'] and not r['extra']

def test_value_beyond_tolerance_is_reported(tmp_path):
    B = [list(A[0]), list(A[1])]; B[0][5] = 0.9013
    r = compare(_w(tmp_path, 'a.csv', A), _w(tmp_path, 'b.csv', B))
    assert not r['match'] and r['diffs'][0]['column'] == 'value' and r['diffs'][0]['key'] == ('c', 'mouse', 'acc', 'TI')

def test_within_tolerance_matches(tmp_path):
    B = [list(A[0]), list(A[1])]; B[0][5] = A[0][5] * (1 + 1e-8)
    assert compare(_w(tmp_path, 'a.csv', A), _w(tmp_path, 'b.csv', B))['match']

def test_count_change_and_string_change_fail(tmp_path):
    B = [list(A[0]), list(A[1])]; B[0][4] = 38
    assert not compare(_w(tmp_path, 'a.csv', A), _w(tmp_path, 'b.csv', B))['match']
    C = [list(A[0]), list(A[1])]; C[0][7] = 'ttest'
    assert not compare(_w(tmp_path, 'a.csv', A), _w(tmp_path, 'c.csv', C))['match']

def test_missing_and_extra_rows(tmp_path):
    r = compare(_w(tmp_path, 'a.csv', A), _w(tmp_path, 'b.csv', A[:1] + [['d', 'monkey', 'acc', 'TI', 18, 0.5, 0.5, 'wilcoxon']]))
    assert not r['match'] and r['missing'] == [('c', 'mouse', 'acc', 'TD')] and r['extra'] == [('d', 'monkey', 'acc', 'TI')]
```

  Before writing the implementation, read the header of `paper_figures/tables/fig2.csv`; if its key columns are named differently from `KEYS`, change `KEYS` and the test's column names to the real ones.

- [ ] **Step 2: Run to verify they fail**
- [ ] **Step 3: Implement `compare_tables.py` and `check_reproduction.py`; switch `baseline.py`'s report to `compare`**
- [ ] **Step 4: Run to verify they pass** — 5 passed
- [ ] **Step 5: Regenerate the baseline report without rerunning notebooks** — Run: `python paper_figures/package/baseline.py --report-only` (add this flag: it redoes item 5 of Task 2 from the files already in `baseline/`). Read the report; tables that differ from the committed ones only below `rtol=1e-6` are fine, larger differences go to Akhil as in Task 2 Step 4.
- [ ] **Step 6: Commit** — `git commit -m "package: stats-table comparison and the reproduction check"`

---

### Task 7: Checksummed copy and manifest

**Files:**
- Create: `paper_figures/package/copyfiles.py`
- Test: `paper_figures/package/tests/test_copyfiles.py`

**Interfaces:**
- Produces:
  - `copyfiles.sha256(path: str) -> str` (reads in 8 MB blocks)
  - `copyfiles.copy_one(src: str, dst: str) -> tuple[int, str]`: returns `(bytes, sha256 of the source)`. Skips the copy if `dst` exists with the same size and the same sha256. Otherwise writes `dst + '.part'`, hashes the written file, compares with the source hash, then renames. Opens `src` with mode `'rb'` only. A leftover `.part` is overwritten.
  - `copyfiles.write_manifest(root: str, rows: list[dict]) -> None` and `read_manifest(root) -> list[dict]`: `MANIFEST.csv` columns `path,bytes,sha256,source,figures` (`figures` is a `;`-joined list of notebooks whose trace read the file, empty for files added by `extra_inputs`).
  - `copyfiles.verify(root: str, quick: bool = False) -> list[str]`: problems as strings: `missing: <path>`, `size: <path>`, `checksum: <path>` (`quick=True` skips checksums), and `unlisted: <path>` for files under `mouse/`, `monkey/`, `rnn/`, `reference/` that are not in the manifest. Files named `.DS_Store` or starting with `._`, and folders `.Spotlight-V100`, `.fseventsd`, `.Trashes`, are ignored everywhere. `cache/` and `code/` are checked for missing / size / checksum only for manifest rows, never for unlisted files (they are written to during use).

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_copyfiles.py
import os
from paper_figures.package import copyfiles as C

def test_copy_skip_and_resume(tmp_path):
    s = tmp_path / 'src dir' / 'a.bin'; s.parent.mkdir(); s.write_bytes(b'x' * 1000); d = tmp_path / 'dst dir' / 'm' / 'a.bin'
    n, h = C.copy_one(str(s), str(d)); assert n == 1000 and d.read_bytes() == s.read_bytes() and h == C.sha256(str(s))
    t = os.path.getmtime(d); C.copy_one(str(s), str(d)); assert os.path.getmtime(d) == t            # skipped
    d.write_bytes(b'x' * 10); (d.parent / 'a.bin.part').write_bytes(b'junk')                          # truncated + stale part
    C.copy_one(str(s), str(d)); assert d.read_bytes() == s.read_bytes() and not (d.parent / 'a.bin.part').exists()
    assert s.read_bytes() == b'x' * 1000                                                              # source untouched

def test_verify(tmp_path):
    r = tmp_path / 'paper_data'; (r / 'mouse').mkdir(parents=True); (r / 'cache').mkdir()
    (r / 'mouse' / 'a.bin').write_bytes(b'abc'); (r / 'mouse' / '._a.bin').write_bytes(b'z'); (r / '.DS_Store').write_bytes(b'z')
    (r / 'cache' / 'new_from_a_run.csv').write_text('1')
    C.write_manifest(str(r), [{'path': 'mouse/a.bin', 'bytes': 3, 'sha256': C.sha256(str(r / 'mouse' / 'a.bin')), 'source': '/s/a.bin', 'figures': 'figure_2'},
                              {'path': 'mouse/b.bin', 'bytes': 1, 'sha256': 'x', 'source': '/s/b.bin', 'figures': ''}])
    assert C.verify(str(r)) == ['missing: mouse/b.bin']
    (r / 'mouse' / 'b.bin').write_bytes(b'q'); (r / 'mouse' / 'stray.bin').write_bytes(b'q')
    assert sorted(C.verify(str(r))) == ['checksum: mouse/b.bin', 'unlisted: mouse/stray.bin']
    (r / 'mouse' / 'a.bin').write_bytes(b'abcd'); assert 'size: mouse/a.bin' in C.verify(str(r), quick=True)
```

- [ ] **Step 2: Run to verify they fail**
- [ ] **Step 3: Implement `copyfiles.py`**
- [ ] **Step 4: Run to verify they pass** — 2 passed
- [ ] **Step 5: Commit** — `git commit -m "package: checksummed resumable copy and manifest verification"`

---

### Task 8: Environment files, READMEs and the drive build script

**Files:**
- Create: `paper_figures/package/build_drive.py`, `paper_figures/package/make_env.py`, `paper_figures/package/templates/README_drive.md`, `paper_figures/package/templates/README_code.md`
- Test: `paper_figures/package/tests/test_build_drive.py`

**Interfaces:**
- Consumes: everything above.
- Produces:
  - `make_env.py`: writes `paper_figures/package/lists/requirements.lock.txt` (`name==version` from `importlib.metadata` for every distribution that provides a module found in the executed notebooks' process, obtained by running `python -c` with the union of top-level module names imported by files in `lists/code_files.txt`, plus `jupyter`, `nbconvert`, `nbformat`, `ipykernel`, `pytest`) and `lists/environment.yml` (`name: paper-figures`, `python=3.11.5`, `pip`, then `pip: -r requirements.lock.txt`). Must include `numpy`, `pandas`, `scipy`, `scikit-learn`, `matplotlib`, `tensorflow`, `torch`, `joblib`, `h5py`, `pyarrow`; fail if any of these is absent from the result.
  - `build_drive.build(dest: str, data: list[tuple[str, str]], code_files: list[str], replacements: list[dict], reference_dir: str, repo: str) -> None` and CLI `python -m paper_figures.package.build_drive <dest> [--only code|data|reference] [--limit-gb N]`:
    1. refuses if `dest`'s basename is not `paper_data`; creates it if missing;
    2. prints the total bytes to copy and the free space at `dest`, and stops if free space is smaller;
    3. `data`: `copy_one` for the union of `lists/data_files.csv` and `extra_inputs.extra_files()`, largest folders last, with a progress line every 100 files; a source that fails to read is logged to `dest/BUILD_ERRORS.txt` and the build continues;
    4. `code`: `export_code.export` into a fresh temp folder beside `dest/code`, plus `package/` (`figures.py`, `trace.py`, `tracehook/`, `compare_tables.py`, `copyfiles.py`, `check_reproduction.py`, `__init__.py`), `README.md` from the template, `environment.yml`, `requirements.lock.txt`, `.gitignore` (ignores `_check/`, `paper_figures/figures/`, `__pycache__/`, `.ipynb_checkpoints/`); then swaps it in as `dest/code`, keeping an existing `dest/code/.git` folder;
    5. `reference`: `baseline/tables/` → `reference/tables/`, `baseline/figures/` → `reference/figures/`, `baseline/executed/` → `reference/notebooks/`, and `paper_figures/tables/Supplementary_Table_1.xlsx`;
    6. writes `MANIFEST.csv` (every copied data, cache and reference file), `VERSION.txt` (working-repo commit hash, branch, `dirty: yes/no` with the list of uncommitted files inside the exported closure, build date, total bytes), `README.md`;
    7. runs `copyfiles.verify(dest)` and exits non-zero if it reports anything.
  - `README_drive.md` covers: what each folder holds, sizes, that `mouse/`, `monkey/`, `rnn/`, `reference/` are never written to, setup (`conda env create -f code/environment.yml`, `conda activate paper-figures`), `cd code && python -m package.check_reproduction --verify-drive`, then `python -m package.check_reproduction`, expected run times per figure (table from `paper_figures/README.md`), peak memory per figure as measured in Task 9, and copying `code/` elsewhere with `PAPER_DATA`.
  - `README_code.md` covers the same setup, the figure → notebook table, and "Changing an analysis": where settings live (`analysis/sandbox/sandbox.py` settings dict, `paper_figures/windows.py` `PAPER_WINDOW`, the config blocks at the top of `analysis/paper/setup_*.py`), and the rule: set `PAPER_CACHE` to an empty folder before changing any setting, because only the sandbox cache is keyed by settings.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_build_drive.py
import os, nbformat
from paper_figures.package import build_drive as B, copyfiles as C

def test_build_small_tree(tmp_path):
    repo = tmp_path / 'repo'; (repo / 'pkg').mkdir(parents=True); (repo / 'pkg' / 'a.py').write_text('X = 1\n')
    src = tmp_path / 'server'; src.mkdir(); (src / 'd.bin').write_bytes(b'data'); ref = tmp_path / 'baseline'; (ref / 'tables').mkdir(parents=True)
    (ref / 'tables' / 'fig2.csv').write_text('panel,dataset,measure,group,value\nc,mouse,acc,TI,1\n')
    dest = tmp_path / 'My Drive' / 'paper_data'
    B.build(str(dest), [(str(src / 'd.bin'), 'mouse/d.bin')], ['pkg/a.py'], [], str(ref), repo=str(repo))
    for p in ['mouse/d.bin', 'code/pkg/a.py', 'code/paper_paths.py', 'code/package/check_reproduction.py', 'code/environment.yml',
              'reference/tables/fig2.csv', 'MANIFEST.csv', 'VERSION.txt', 'README.md']:
        assert (dest / p).exists(), p
    assert C.verify(str(dest)) == [] and (src / 'd.bin').read_bytes() == b'data'
    (dest / 'code' / '.git').mkdir(); (dest / 'code' / '.git' / 'HEAD').write_text('ref')
    B.build(str(dest), [(str(src / 'd.bin'), 'mouse/d.bin')], ['pkg/a.py'], [], str(ref), repo=str(repo))   # rebuild keeps .git
    assert (dest / 'code' / '.git' / 'HEAD').read_text() == 'ref'

def test_refuses_wrong_folder_name(tmp_path):
    import pytest
    with pytest.raises(SystemExit): B.build(str(tmp_path / 'other'), [], [], [], str(tmp_path), repo=str(tmp_path))
```

- [ ] **Step 2: Run to verify it fails**
- [ ] **Step 3: Implement `make_env.py`, `build_drive.py` and the two README templates**
- [ ] **Step 4: Run all package tests** — `python -m pytest paper_figures/package/tests -q`, all pass
- [ ] **Step 5: Run `python paper_figures/package/make_env.py`** and read `lists/requirements.lock.txt`: the ten required packages are present with the versions of conda `base`.
- [ ] **Step 6: Commit** — `git commit -m "package: drive build script, environment files and hand-over READMEs"`

---

### Task 9: Build the drive and run the acceptance test

Needs the external drive connected and the lab server mounted. If the drive is not exFAT, stop and tell Akhil: reformatting erases it and is his decision.

**Files:** none created in the repo; outputs on the drive.

- [ ] **Step 1: Find the drive and check its format** — `diskutil info /Volumes/<drive>` → `File System Personality: ExFAT`, free space ≥ the total printed by the build. Ask Akhil for the volume name if more than one new volume is mounted.
- [ ] **Step 2: Build code and reference first** — `python -m paper_figures.package.build_drive "/Volumes/<drive>/paper_data" --only code` and `--only reference`. Expected: exit 0.
- [ ] **Step 3: Copy the data, in the background** — `python -m paper_figures.package.build_drive "/Volumes/<drive>/paper_data" > paper_figures/package/baseline/build.log 2>&1`. About 200 GB from a network share: expect many hours; it is resumable, rerun the same command after any interruption. Expected at the end: `verify: 0 problems`, empty or absent `BUILD_ERRORS.txt`. Read `lists/extra_missing.txt` and report its contents.
- [ ] **Step 4: Create the fresh environment** — `conda env create -f "/Volumes/<drive>/paper_data/code/environment.yml"`. Expected: installs without a resolver error. If a pinned package has no Apple-silicon wheel on PyPI (it came from conda), move that one pin into the `dependencies:` conda section of `make_env.py`'s output and rebuild `--only code`.
- [ ] **Step 5: Cached check from the drive, traced** — in the new environment, from `paper_data/code`: run `python -m package.check_reproduction --trace _check/traces`. Expected: every notebook prints `MATCH`.
- [ ] **Step 6: Prove nothing was read from the original locations** — `python - <<'EOF'` over `_check/traces`: assert no event path starts with `/Volumes/Akhil Data`, `/Users/akhilbandi/Library/Mobile Documents`, or the working repo root; and no `w` event falls under `paper_data/mouse`, `paper_data/monkey`, `paper_data/rnn` or `paper_data/reference`. Expected: both lists empty. Any hit is a missed replacement: add it to `replacements.json`, rebuild `--only code`, rerun the affected notebook.
- [ ] **Step 7: No-cache check, in the background** — `python -m package.check_reproduction --no-cache --trace _check/traces_nocache > _check/nocache.log 2>&1`. Expect several hours. Expected: every notebook runs; `MATCH` at `rtol=1e-4`. A `FileNotFoundError` names an input behind a cache that is not on the drive: add its pattern to `extra_inputs.py`, rerun the build (it copies only what is new), rerun that notebook. A notebook that runs but differs beyond `1e-4` is reported to Akhil with the diff file, not tuned away. Repeat Step 6 on `_check/traces_nocache`.
- [ ] **Step 8: Record peak memory** — rerun `figure_2` and `figure_3` under `/usr/bin/time -l` and put the two "maximum resident set size" figures into the READMEs' memory line; rebuild `--only code`.
- [ ] **Step 9: Confirm the working repo and sources are untouched** — `git status --short` in the working repo shows only `paper_figures/package/` and `docs/superpowers/` entries beyond those present at commit `9bcb563`; `git diff 9bcb563 --stat -- . ':!paper_figures/package' ':!docs/superpowers'` is empty.
- [ ] **Step 10: Final verify** — `python -m package.check_reproduction --verify-drive` → `0 problems`.

---

### Task 10: Make `code/` a repo and hand over

- [ ] **Step 1: Initialize** — in `paper_data/code`: `git init -b main && git add -A && git commit -m "Paper figure code, exported from GLM_encoding_model_pipeline <commit hash from VERSION.txt>"`. No attribution lines. Check `git status --short` is empty and `git ls-files | xargs du -ch | tail -1` is in the tens of MB (no data committed).
- [ ] **Step 2: Commit the package scripts in the working repo** if any step since Task 8 changed them — `git add paper_figures/package && git commit -m "package: fixes from the drive acceptance run"`.
- [ ] **Step 3: Report to Akhil:** drive contents and size per folder, the check results (cached and no-cache), anything in `BUILD_ERRORS.txt` / `extra_missing.txt`, tables where the baseline differed from the committed outputs, peak memory, and the two steps that are his: confirm the monkey data may be passed on, and create the GitHub repo (name, visibility) and push `code/`.

---

## Self-review notes

- Spec sections → tasks: drive layout (3, 8), code copy and path edits (4, 5), trace (1, 2, 3), build script (7, 8), check script (6), environment (8, 9), hand-over documents (8, 10), acceptance (9), copy-only rule (Global Constraints, 2, 9 Step 9).
- The spec's "caches moved aside" trace is replaced by the no-cache run from the drive under the trace (Task 9 Step 7), because moving local caches would break the copy-only rule. The deep inputs it would have found are listed explicitly in `extra_inputs.py`.
- The spec's acceptance step "server unmounted" is replaced by a trace of the acceptance run that proves no original location was read (Task 9 Step 6); it needs no action from Akhil and is a stronger check.
