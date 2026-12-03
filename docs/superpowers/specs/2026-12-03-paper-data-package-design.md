# Paper data package and reproducible figure repo: design

Date: 2026-12-03. Status: draft for Akhil's approval.

## Intent

A collaborator receives an external drive and access to this repo. With no access to Akhil's laptop, the lab server
(`/Volumes/Akhil Data`) or his iCloud, they can:

1. regenerate every panel of the paper figures and get the same numbers (check the numbers);
2. change an analysis choice and rerun from the processed data (extend the analyses).

They do not refit the GLMs or retrain the RNNs. Those outputs ship as data.

## Goals

- One drive folder, `paper_data/`, holding everything the figure notebooks read, in a layout that was designed, with a
  manifest of every file.
- One place in the repo that decides where data lives. Setting one environment variable points the whole repo at the drive.
- With nothing set, the repo behaves exactly as it does today on Akhil's machine (same paths, same cache names, same numbers).
- A build script that fills the drive from the current sources, so the drive can be rebuilt after any change.
- A check script the collaborator runs that says, per figure, whether their numbers match Akhil's.
- A pinned environment so the pickles load.

## Non-goals

- Raw data (imaging movies, raw spike files, monkey `.mat` session files), GLM fitting and RNN training.
- A separate clean paper repo. That is for the public release at publication.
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
2. **Designed drive, same repo (chosen by Akhil).** Clean drive layout with a manifest, one path module in the existing
   repo, a build script and a check script. Nothing forks; the collaborator clones a tagged commit. Cost: they see the
   whole repo, handled by a README map.
3. **Standalone paper repo.** Cleanest to hand over, but a copy: fixes must be ported by hand, and untangling imports is
   where numbers can move unnoticed. Deferred to the public release.

## Design

### 1. The drive

Formatted exFAT (reads on Mac, Windows and Linux; no 4 GB file limit). Expected size: about 35–40 GB at minimum
(`AVC_data_normalized.pkl` alone is 26.4 GB), and 70–100 GB if the per-session dF/F windows and stacked GLM design
matrices ship too (open decision 4).

```
paper_data/
  README.md              what this is, how to point the repo at it, how to run the check
  MANIFEST.csv           one row per file: relative path, bytes, sha256, original source path, figures that read it
  VERSION.txt            repo tag + commit the drive was built from, build date
  mouse/
    AVC_data_normalized.pkl
    processed/           the part of ProcessedData the figures read: per-session folders (stored GLM fits, trial tables),
                         gate0_epoch_cache.pkl, _paper_data_store/
  monkey/
    results/             the part of model_results_v2 the figures read: fits/, epochs/, epochs_binned/, GLM_FIG2/, WP1/, WP2/,
                         single_neuron_coupling/
  rnn/
    results/             multitask_ti_td/results/q1/q1_relu_shared/
    ed_cache/
  cache/                 every recomputable intermediate: sandbox cache, example-neuron refits, dial / conflict / switch /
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

### 2. One path module

A single module, `core/paths.py` extended, is the only place that knows where data lives.

- One variable, `PAPER_DATA`, pointing at the `paper_data/` folder. When set, every root is derived from it
  (mouse processed data, mouse pickle, monkey results, RNN results, each cache root).
- When it is not set, every root keeps today's default (server, iCloud, in-repo), so Akhil's machine behaves as now.
  The existing `GLM_BASE_DATA_PATH` and `NHP_RESULTS` variables keep working and win if set.
- Every hard-coded copy of these paths in the paper's dependency closure is replaced by an import from this module:
  `paper_figures/windows.py`, `setup_fig2.py`, `setup_glm.py`, `setup_coupling.py`, `analysis/ti_td_noise_corr.py`,
  `analysis/behavior_supp/ti_td_trial.py`, `fef/config.py`, `analysis/sandbox/sandbox.py` (`CACHE_ROOT`),
  `multitask_ti_td/ed_compute.py` and whatever else the trace in section 3 turns up. Files outside the closure are left alone.
- Caches under `ProcessedData/_*_cache/` are redirected to `cache/` on the drive by this module, with the folder names
  unchanged so settings hashes and cache keys still match.
- Figure output: each notebook's `fig_dir` becomes a path derived from the repo location
  (`<repo>/paper_figures/figures/<figure>/`), still one plain string variable at the top of the notebook and still
  `plt.savefig(fig_dir + 'name.svg', ...)` in each cell. This is a small bend of Akhil's "absolute string" convention:
  the value is still absolute at run time, it just is not typed by hand. Outputs go to the repo, never to the drive, so the
  drive can be mounted read-only apart from `cache/`.
- If `PAPER_DATA` is set but the folder or `VERSION.txt` is missing, the module fails at import with a message saying what
  to set.

### 3. Finding what to copy: trace, do not guess

The list of files is built by observation. Each notebook is executed on Akhil's machine with a Python audit hook that
records every file opened for reading outside the repo's tracked files (and every in-repo read of a git-ignored file).
The union, per figure, becomes `MANIFEST.csv`. Each notebook is traced twice: once with caches present (records the caches)
and once with the paper caches moved aside (records the inputs behind them). Tracing also yields the "figures that read it"
column for free.

Files that a notebook lists but does not open (for example `os.listdir` over session folders to discover sessions) are
handled by copying the whole `GLM_*_results/` subfolder the trace touches, plus named files. Never the session directory
itself: a mouse session folder is 18–60 GB (`suite2p/`, `spikes/`, imaging files).

Two folders that are named like caches are built from raw data and ship as inputs, outside `cache/`: 
`analysis/behavior_supp/cache/` (394 MB, Figure S1, built from the raw session files) and `_paper_step_checks_cache`
(built from the raw monkey `.mat` files). The caches-moved-aside trace leaves them in place and `--no-cache` does not go
below them.

### 4. Build script

`paper_figures/package/build_drive.py <destination>`:

- reads the traced file list, copies each file from its source into the drive layout, skipping files already present with
  a matching checksum;
- writes `MANIFEST.csv`, `VERSION.txt` and the drive `README.md`;
- copies the reference figures, tables and executed notebooks;
- refuses to run if the working tree has uncommitted changes in the paper's dependency closure, so `VERSION.txt` names a
  commit that really produced the data;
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

A lock file with exact versions of everything imported in the closure (Python 3.11, numpy, pandas, scipy, scikit-learn,
matplotlib, tensorflow, torch, joblib, h5py, jupyter / nbconvert), exported from the environment that produced the reference
outputs, plus a short `environment.yml` that installs it. Pickle loading depends on the numpy and pandas versions, so these
are exact pins, not floors. Arial is needed for the figures to look the same; the README says so and the style falls back
to a sans-serif font if it is missing (numbers are unaffected).

TensorFlow is needed at figure time as the code stands: `core/glm_class.py` imports it at module top and `setup_glm.py`,
`core/session_pipeline.py` and `figure_3` import that module. It stays in the lock file. PyTorch is needed for the RNN
figures; the RNN recompute path defaults to `device='mps'` and must fall back to CPU where that is missing.

### 7. Repo hand-over

- The paper's dependency closure is committed (see open decisions) and the commit is tagged, e.g. `paper-package-v1`.
  The drive's `VERSION.txt` records the tag.
- A top-level `REPRODUCE.md`: install the environment, set `PAPER_DATA`, run the check, then a map of the repo saying
  which folders the paper uses and which to ignore, and a table of figure → notebook → runtime (from the existing
  `paper_figures/README.md`).
- A short "how to extend" section: where the analysis settings live (the sandbox settings dict, `windows.PAPER_WINDOW`,
  the setup-script config blocks). Stale-cache rule (builder's call): the path module takes an optional second variable,
  `PAPER_CACHE`, a scratch cache root. The README tells the collaborator to set it to an empty folder before changing any
  setting, so a changed analysis can never read Akhil's cached result or overwrite the shipped one. No cache keys are
  added to paper code. Sandbox-driven figures (4, S4, S5, extras) are safe either way because their cache is hash-keyed.

### 8. Acceptance test

On Akhil's Mac, as a second user account or with the server unmounted, iCloud path renamed and the in-repo caches moved
aside: fresh clone of the tag, new environment from the lock file, `PAPER_DATA` set to the drive.

1. `check_reproduction.py --verify-drive` passes.
2. `check_reproduction.py` (caches used) reports a match for every figure.
3. `check_reproduction.py --no-cache figure_4` completes and matches within the looser tolerance, proving the inputs
   behind the caches are on the drive.
4. A search of the closure for `/Users/akhilbandi`, `/Volumes/Akhil Data` and `Mobile Documents` returns only the defaults
   in the path module.

Before any of this, the same check is run on Akhil's normal setup with `PAPER_DATA` unset, to confirm the refactor
changed no number.

## Facts from the repo the builder should know

- The notebooks already set `fig_dir = figure_dir('<figure>')` from `paper_style.py`. The hand-typed absolute path is the
  `ROOT = '/Users/akhilbandi/...'` line in each setup cell (used for `sys.path` and `%run -i "{ROOT}/analysis/paper/..."`).
  That is the line to derive from the notebook's location.
- Hard-coded data paths in the closure: `setup_coupling.py:33`, `ti_td_trial.py:74` and `:90`, `ti_td_noise_corr.py:43`
  (default argument of `_cache_dir`), `windows.py:65`, `setup_fig2.py:32`, `setup_glm.py:40`. `setup_step.py` and
  `setup_step_checks.py` build cache roots from `windows.BASE_DATA_PATH`, not `core.paths`. `fef/config.py` also has
  `NHP_SESSIONS` (raw data): with `PAPER_DATA` set it must fail with a clear message, not point at the drive.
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

- Exact names inside the path module and the lock-file tool (pip-tools, conda-lock or `pip freeze`).
- How the audit-hook trace is wired into notebook execution.
- Which stored tables count as `cache/` versus inputs, following the rule in section 1.
- Order of work, as long as "no number changes with `PAPER_DATA` unset" is verified before the drive is built.

## Open decisions for Akhil

1. **Committing.** The package needs the paper's dependency closure committed and tagged. Proposal: one commit (or a few)
   on a new branch off the current one containing only files in the traced closure plus the package scripts, reviewed by
   Akhil before it is made; everything else in the working tree is left as it is.
2. **Monkey data.** The drive carries the monkey epochs and GLM fits. If that data came from another lab under terms that
   limit passing it on, Akhil should confirm the collaborator is covered.
3. **Repo access.** The remote is a private GitHub repo. Either the collaborator is added to it, or a `git bundle` of the
   tag is put on the drive next to `paper_data/`.
4. **How deep the inputs go.** `00_data_build` and Figure 3 d, f read per-session `neural_activity_windows_dff.npz`
   (25.8 GB for the 39 sessions, plus the 12 conflict pairs); a Figure 3 example-neuron refit reads `glm_data_stacked.pkl`
   (33.8 GB). Either these ship (drive 70–100 GB, collaborator can define new analysis windows and rerun `00_data_build`),
   or `_paper_data_store/` ships as a fixed input with the seven prebuilt windows and the check script skips `00_data_build`.
5. **The collaborator's machine.** OS, CPU type, RAM and GPU decide the lock-file approach, the numeric tolerance and
   whether the 26.4 GB mouse pickle (unpickled whole for Figures 2, 3, S2, S3) can be loaded at all.
