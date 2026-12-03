# Paper data package and reproducible figure repo: design

Date: 2026-12-03. Status: draft for Akhil's approval (revision 3, after his answers on 2026-12-03).

## Intent

A collaborator receives an external drive and access to this repo. With no access to Akhil's laptop, the lab server
(`/Volumes/Akhil Data`) or his iCloud, they can:

1. regenerate every panel of the paper figures and get the same numbers (check the numbers);
2. change an analysis choice and rerun from the processed data (extend the analyses).

They do not refit the GLMs or retrain the RNNs. Those outputs ship as data.

## Goals

- One drive folder, `paper_data/`, holding everything the figure notebooks read, in a layout that was designed, with a
  manifest of every file.
- A `code/` folder next to the data: a slim copy of the paper's code (figure notebooks plus every module they use) that
  finds the data by its position on the drive, with one environment variable to override. It is its own git repo and can
  be pushed to GitHub as the paper-figure repo.
- Akhil's working repo and local data are not touched: everything is copied, nothing is moved, deleted or edited in place.
  His local figure notebooks stay exactly as they are.
- A build script that fills the drive from the current sources, so the drive can be rebuilt after any change.
- A check script the collaborator runs that says, per figure, whether their numbers match Akhil's.
- A pinned environment so the pickles load.

## Non-goals

- Raw data (imaging movies, suite2p output, raw spike files), full GLM fitting runs and RNN training. The exported monkey
  session `.mat` files and the mouse design matrices do ship, so single refits are possible.
- Restructuring or cleaning the code beyond what is needed to run from the drive. Module names and folder names inside
  `code/` stay as they are in the working repo.
- Converting pickles to another format.
- Public release (DANDI / Zenodo). The drive is a private hand-over.
- Anything outside the paper figures: `RNN_modeling/`, `external_datasets/`, `Human_MFC/`, `holo_predictions/`,
  `ti_td_network_model/`.

## Anti-goals

- A number in the paper changes because of the refactor.
- The collaborator has to edit a path inside a notebook or script.
- A file is missing from the drive and the first sign is a `FileNotFoundError` deep inside a 30-minute run.
- The package depends on work that only exists uncommitted on Akhil's laptop.

## Scope of "all the figures"

Figures 1–5 and S1–S8 (`paper_figures/figure_*.ipynb`, plus `00_data_build.ipynb`). The four `extra_*` notebooks are
included as well (builder's call: they read almost the same data, so the extra cost is small). Figure 1 has no code panels.

## What exists today

Figure code: `paper_figures/` (one notebook per figure, `windows.py`, `paper_style.py`, `figure_layout.py`,
`check_figures.py`, `tables/`). Each notebook runs setup scripts in `analysis/paper/` and imports from `analysis/sandbox/`,
`analysis/behavior_supp/`, `analysis/` top-level modules, `core/`, `NHP_FEF/FEF_v2/fef/` and `multitask_ti_td/`.

Data, in four kinds of place:

| source | what | how the code finds it today |
|---|---|---|
| lab server `ProcessedData/` | per-session mouse folders (stored GLM fits such as `GLM_uni_results/`), `gate0_epoch_cache.pkl`, `_paper_data_store/` (0.4 GB), and about 20 `_*_cache/` folders of which the paper uses a handful | `core/paths.py` (`GLM_BASE_DATA_PATH` env var exists already), but `paper_figures/windows.py`, `analysis/ti_td_noise_corr.py` and `analysis/behavior_supp/ti_td_trial.py` hard-code the same path again |
| lab server `FEF_Data/model_results_v2/` (9.3 GB) | `fits/` 2.5 GB, `epochs/`, `epochs_binned/`, `GLM_FIG2/`, `WP1/`, `WP2/`, `single_neuron_coupling/`; `stacked/` 6.6 GB is probably not read by any figure | `fef/config.py` (`NHP_RESULTS` env var exists already); `setup_coupling.py` and `ti_td_trial.py` hard-code it again |
| iCloud | `AVC_data_normalized.pkl` (mouse) | hard-coded in `setup_fig2.py` and `setup_glm.py` |
| inside the repo, git-ignored | `analysis/sandbox/cache/`, `analysis/notebooks/example_neurons_cache/`, `multitask_ti_td/results/q1/q1_relu_shared/`, `multitask_ti_td/ed_cache/`, behaviour-supp tables | paths relative to the repo root |

Also: each notebook sets an absolute `fig_dir` string (Akhil's standing convention), about 88 absolute repo paths in all.

The working tree has about 770 changed files, 494 of them untracked. Much of the paper code has never been committed.
A clone of the current remote would not reproduce the figures.

Environment today: Python 3.11.5; `requirements.txt` pins tensorflow 2.17.1, numpy 1.24.3, scipy 1.11.1, pandas 2.0.3,
scikit-learn 1.3.0, matplotlib 3.7.2. The RNN figures also need PyTorch (version to be read from Akhil's environment).

## Approaches considered

1. **Mirror what exists, add one switch.** Copy the server tree, the iCloud pickle and the in-repo caches in their
   current shapes; one `DATA_ROOT` variable. Least work, lowest risk, but the drive layout stays a historical accident and
   the collaborator has to put cache folders back into the repo by hand.
2. **Designed drive, same repo (Akhil's first choice).** Clean drive layout with a manifest, one path module in the existing
   repo, a build script and a check script. Nothing forks; the collaborator clones a tagged commit. Cost: they see the
   whole repo, and the working repo's figure code gets path edits.
3. **Standalone paper repo.** Cleanest to hand over, but a copy: fixes must be ported by hand, and untangling imports is
   where numbers can move unnoticed.

**Chosen (Akhil, revised): the designed drive of approach 2 with a slim code copy in the spirit of approach 3.** Akhil then
asked that local files not be modified, that the shared code have its own directory structure with edited paths, that
`code/` sit on the drive beside the data, and that it can go to GitHub as its own repo. The risk named under approach 3 is
contained by copying files with their relative paths unchanged (no import is rewritten) and by limiting edits in the copy to
path lines. The cost that remains: a later fix in the working repo must be re-exported, which the export script makes a
one-command step.

## Design

### 1. The drive

Formatted exFAT (reads on Mac, Windows and Linux; no 4 GB file limit). The drive has 300 GB free (Akhil). Expected size
about 200 GB: mouse about 100 GB, monkey about 95 GB, RNN about 4 GB, caches and reference about 3 GB.

Akhil's decision: ship the deeper inputs for both species, so the collaborator can define new analysis windows, rerun
`00_data_build` and refit the Figure 3 example neurons.

```
paper_data/
  README.md              what this is, how to set up the environment, how to run the check
  code/                  the paper-figure repo (section 2)
  MANIFEST.csv           one row per file: relative path, bytes, sha256, original source path, figures that read it
  VERSION.txt            repo tag + commit the drive was built from, build date
  mouse/
    AVC_data_normalized.pkl
    processed/           the part of ProcessedData the figures read. Per session: neural_activity_windows_dff.npz,
                         movement_windows.npz, task_df_pruned.csv, glm_data_stacked.pkl and the GLM_*_results/ folders
                         (39 unisensory sessions + both recordings of the 12 conflict pairs); gate0_epoch_cache.pkl
  monkey/
    results/             the part of model_results_v2 the figures read: fits/, epochs/, epochs_binned/, GLM_FIG2/, WP1/, WP2/,
                         single_neuron_coupling/ (stacked/ only if the trace shows a figure path reads it)
    sessions/            the 26 exported session .mat files (86 GB): lets the behavior tables and the pursuit-step
                         check tables be rebuilt. Builder's call to include; drop first if copy time or space is a problem.
  rnn/
    results/             multitask_ti_td/results/q1/q1_relu_shared/
    ed_cache/
  cache/                 every recomputable intermediate: _paper_data_store/ (written by 00_data_build), sandbox cache, example-neuron refits, dial / conflict / switch /
                         step / noise-correlation caches. Deleting this folder forces a true recompute from mouse/, monkey/, rnn/.
  reference/
    figures/             Akhil's panel SVGs and full-page SVGs
    tables/              Akhil's stats tables (paper_figures/tables/*.csv, per-neuron CSVs, Supplementary Table 1)
    notebooks/           the executed notebooks, outputs kept
```

The split that matters is `cache/` versus the rest: inputs the collaborator cannot regenerate (activity, trial tables,
fitted models, trained-network results) are outside `cache/`; everything a notebook can rebuild is inside it. Which stored
file falls on which side is the builder's call, following that rule. Inside `mouse/processed/` and `monkey/results/` the
existing sub-layout is kept as it is, because many loaders build paths from session names.

### 2. The code copy

`paper_data/code/` is produced by an export script from the working repo at a named commit. Nothing in the working repo
is edited apart from adding the package scripts themselves under `paper_figures/package/`.

- **What is copied:** `paper_figures/` (notebooks, `windows.py`, `paper_style.py`, `figure_layout.py`, `check_figures.py`,
  `layouts/`, `tables/`, not `old/`, `poster/`, or generated `figures/`) and the import closure found by the trace in
  section 3: the used parts of `analysis/paper/`, `analysis/sandbox/`, `analysis/behavior_supp/`, top-level `analysis/`
  modules, `core/`, `models/`, `NHP_FEF/FEF_v2/fef/`, `multitask_ti_td/`, `ti_td_network_model/` and
  `analysis/reuse_separation/lib/`. Files keep their relative paths, so every `import` and `%run` works unchanged.
- **Path edits, made by the export script as a recorded list of exact replacements** (file, old line, new line), so the
  export is repeatable and the full set of differences from the working repo can be read in one file:
  - a new `paths.py` at the top of `code/` is the only place that knows where data lives. By default it derives the data
    root from its own location (`code/..`), so on the drive nothing needs setting. `PAPER_DATA` overrides it (for a
    collaborator who copies `code/` to their internal disk or clones it from GitHub). `PAPER_CACHE` optionally redirects
    cache writes to a scratch folder;
  - the hand-typed `ROOT = '/Users/akhilbandi/...'` line in each notebook's setup cell becomes a root derived from the
    notebook's location;
  - each hard-coded data path listed under "Facts from the repo" becomes an import from `paths.py`; `core/paths.py` and
    `fef/config.py` defaults point at it;
  - in-repo cache locations (`analysis/sandbox/cache/`, `analysis/notebooks/example_neurons_cache/`,
    `multitask_ti_td/results/`, `multitask_ti_td/ed_cache/`, `analysis/behavior_supp/cache/`) resolve to the drive's
    `cache/` and `rnn/` folders, with folder names unchanged so settings hashes and cache keys still match.
- The export script fails if any replacement does not match exactly once, and if a search of `code/` afterwards still
  finds `/Users/akhilbandi`, `/Volumes/Akhil Data` or `Mobile Documents`.
- Figure output goes to `code/paper_figures/figures/<figure>/`. Data folders are only read; writes go to `cache/`
  (or `PAPER_CACHE`).
- `code/` is initialized as a git repo with one commit whose message names the working-repo commit it came from. Akhil
  creates the GitHub repo and pushes it; data files are git-ignored there.

### 3. Finding what to copy: trace, do not guess

The list of files is built by observation. Each notebook is executed on Akhil's machine with a Python audit hook that
records every file opened for reading outside the repo's tracked files (and every in-repo read of a git-ignored file).
The union, per figure, becomes `MANIFEST.csv`. Each notebook is traced twice: once with caches present (records the caches)
and once with the paper caches moved aside (records the inputs behind them). Tracing also yields the "figures that read it"
column for free.

Files that a notebook lists but does not open (for example `os.listdir` over session folders to discover sessions) are
handled by copying the whole `GLM_*_results/` subfolder the trace touches, plus named files. Never the session directory
itself: a mouse session folder is 18–60 GB (`suite2p/`, `spikes/`, imaging files).

Two folders that are named like caches are built from session-level files: `analysis/behavior_supp/cache/` (394 MB,
Figure S1) and `_paper_step_checks_cache` (from the monkey `.mat` files). They ship under `cache/`; the monkey side can be
rebuilt from `monkey/sessions/`, the mouse side of the behavior cache only as far as the shipped mouse files allow (the
builder checks what `extract_mouse.py` reads and ships it as an input if those files are not on the drive). The default
`--no-cache` run leaves these two in place; rebuilding them is a separate, documented step.

### 4. Build script

`paper_figures/package/build_drive.py <destination>`:

- reads the traced file list, copies each file from its source into the drive layout, skipping files already present with
  a matching checksum. Copy only: sources are opened read-only and never moved, renamed or deleted;
- runs the code export of section 2 into `code/`;
- writes `MANIFEST.csv`, `VERSION.txt` and the drive `README.md`;
- copies the reference figures, tables and executed notebooks;
- warns and records in `VERSION.txt` if the working tree has uncommitted changes in the exported closure, so it is known
  exactly which code state the drive carries;
- ends with a full checksum pass over the destination.

### 5. Check script

`paper_figures/package/check_reproduction.py [figure ...]`, run by the collaborator:

- step 0, `--verify-drive`: checks every file on the drive against `MANIFEST.csv` (catches a bad copy before any analysis);
- executes the chosen notebooks headless, in dependency order (`00_data_build`, then Figure 4 before S4 / S5 /
  extra_cross_species_index, S7 before S8);
- compares every regenerated stats table against `reference/tables/` and prints one line per figure: match, or which rows
  differ and by how much. Numeric tolerance: exact for counts, 1e-6 relative for floats when caches are used. With
  `--no-cache` (true recompute) the tolerance is looser and set per table from the run-to-run spread Akhil measures on his
  machine, because BLAS and platform differences move floating-point results slightly;
- does not compare SVGs byte by byte. The reference SVGs are for looking at side by side.

The comparison uses the tables the notebooks already write. Where a figure has panel statistics that reach no table today,
the builder adds them to that figure's table rather than parsing notebook output.

### 6. Environment

The collaborator uses a Mac with Apple silicon, the same platform the reference numbers came from. One lock file with
exact versions of everything imported in the closure (Python 3.11, numpy, pandas, scipy, scikit-learn, matplotlib,
tensorflow, torch, joblib, h5py, pyarrow, jupyter / nbconvert), exported from the environment that produced the reference
outputs, plus a short `environment.yml` that installs it. Pickle loading depends on the numpy and pandas versions, so
these are exact pins. The README states the memory need: Figures 2, 3, S2 and S3 unpickle the 26.4 GB mouse file whole
(builder measures peak memory on Akhil's machine and prints it in the README). Arial is needed for the figures to look the
same and is present on macOS.

TensorFlow is needed at figure time as the code stands: `core/glm_class.py` imports it at module top and `setup_glm.py`,
`core/session_pipeline.py` and `figure_3` import that module. PyTorch is needed for the RNN figures (`device='mps'`).

### 7. Hand-over documents

- `code/README.md` (also the GitHub front page) and the drive `README.md`: install the environment, run the check, a
  table of figure → notebook → runtime (from the existing `paper_figures/README.md`), and what each drive folder holds.
- A short "how to extend" section: where the analysis settings live (the sandbox settings dict, `windows.PAPER_WINDOW`,
  the setup-script config blocks). Stale-cache rule (builder's call): the README tells the collaborator to set
  `PAPER_CACHE` to an empty folder before changing any setting, so a changed analysis can never read Akhil's cached result
  or overwrite the shipped one. No cache keys are added to paper code. Sandbox-driven figures (4, S4, S5, extras) are safe
  either way because their cache is hash-keyed.

### 8. Acceptance test

Run on Akhil's Mac from the drive, with the lab server unmounted, so nothing can fall back to the original locations
(the exported code contains no path to them, which the export script has already verified).

1. `check_reproduction.py --verify-drive` passes.
2. `check_reproduction.py` (caches used) reports a match for every figure against the reference tables, which were
   produced by the untouched working repo. This is the proof that the path edits changed no number.
3. `check_reproduction.py --no-cache figure_4` completes and matches within the looser tolerance, proving the inputs
   behind the caches are on the drive.
4. `git status` in the working repo shows no change to any file that existed before, and no source file on the server,
   in iCloud or in the repo has been moved or deleted.

## Facts from the repo the builder should know

- The notebooks already set `fig_dir = figure_dir('<figure>')` from `paper_style.py`. The hand-typed absolute path is the
  `ROOT = '/Users/akhilbandi/...'` line in each setup cell (used for `sys.path` and `%run -i "{ROOT}/analysis/paper/..."`).
  That is the line to derive from the notebook's location.
- Hard-coded data paths in the closure: `setup_coupling.py:33`, `ti_td_trial.py:74` and `:90`, `ti_td_noise_corr.py:43`
  (default argument of `_cache_dir`), `windows.py:65`, `setup_fig2.py:32`, `setup_glm.py:40`. `setup_step.py` and
  `setup_step_checks.py` build cache roots from `windows.BASE_DATA_PATH`, not `core.paths`. `fef/config.py` also has
  `NHP_SESSIONS` (the session `.mat` files): with `PAPER_DATA` set it points at `monkey/sessions/`.
- `multitask_ti_td/q1.py` and `ed_compute.py` import code from `ti_td_network_model/` (`analysis`, `ftv`, `trialmatch`) and
  `analysis.reuse_separation.lib.decoders`. The non-goal covers that folder's data and notebooks; these modules are in the
  closure and must be committed.
- The RNN figures also read `multitask_ti_td/results/phase0/<run>/perf.csv` and
  `results/paper_link/<run>__monkey_like/decode.parquet`, so `rnn/results/` keeps the `results/` sub-layout.
- Every notebook writes a stats table (`StatsTable`, `ST.save()` → `paper_figures/tables/{fig1..5, ed_fig1..8, extra_*}.csv`,
  full float precision, keyed on panel / dataset / measure / group). A check run overwrites these tracked CSVs in place, so
  the reference copy is taken first and the check writes to a scratch folder.
- `setup_fig2.py` has no cache: Figures 2 and S2 recompute their decoders on every run (S3 partly). On a different platform
  or BLAS these need the looser per-table tolerance even in the cached run.
- Only the sandbox cache is keyed by a settings hash. `setup_population.py`, `setup_step.py`, `setup_switch.py` and
  `ti_td_noise_corr.py` use fixed-name, read-if-exists files keyed at most by window name.
- HEAD (`ti-td-network-model`) is 71 commits ahead of `origin/main`. `setup_coupling.py` and `setup_step_checks.py` are
  untracked. `*.pkl` / `*.npy` are git-ignored, but the sandbox cache CSVs are untracked and not ignored, so the closure
  commit must exclude them explicitly.

## Constraints

- No AI co-author or "generated with" lines in commits (standing rule for this repo).
- American spelling in README / docs.
- "Monkey", not "macaque", in paper-facing text; the dataset key `Macaque FEF — hemifield` stays (it is part of a cache hash).
- Cache folder names and settings hashes must not change.
- Jobs run through joblib must stay self-contained; the path module must resolve the same way inside worker processes
  (it reads the environment variable, which workers inherit).
- Long runs (Figure S5 first run ~30 min, extra_analysis_windows ~1 h) go in the background.

## Left to the builder

- Exact names inside the path module, the name of the base folder (`paper_data` unless Akhil prefers another) and the
  lock-file tool (pip-tools, conda-lock or `pip freeze`).
- How the audit-hook trace is wired into notebook execution.
- Which stored tables count as `cache/` versus inputs, following the rule in section 1.
- Order of work. A sensible order: package scripts and trace first, a trial export to a local folder with a small data
  subset, then the full copy to the drive.

## Decisions Akhil made (2026-12-03)

- Designed drive, with the paper code as a slim copy in `code/` on the drive, which can also go to GitHub as its own repo.
- Copy only: nothing local is deleted, moved or modified.
- The collaborator uses a Mac with Apple silicon.
- The current code was committed first (`9bcb563`, local, branch `ti-td-network-model`); the package work builds on it.
- File paths in the notebooks and setup scripts may be edited, because the shared code and data will have a different
  directory structure. Analysis and plotting code is not changed: every figure must come out as it is now.
- 300 GB is available, so the deeper inputs ship. Mouse and monkey data and analyses both go on the drive.
- The RNN results stay in (builder's call: Figures 5, S7 and S8 are paper figures and the data is about 4 GB).

## Still open for Akhil (none blocks the build)

1. **Monkey data.** If the monkey recordings came from another lab under terms that limit passing them on, confirm the
   collaborator is covered before the drive leaves.
2. **GitHub.** Creating the paper-figure repo on GitHub and pushing `code/` to it is Akhil's step, or done on his word
   with the repo name and visibility he chooses.
