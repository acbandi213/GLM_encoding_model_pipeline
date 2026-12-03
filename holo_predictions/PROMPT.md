# Prompt: model predictions for the holographic stimulation experiment (multitask RNNs)

*(written 2026-10-29 for a fresh Claude Code or Codex session; paste this file's path as the first message)*

You are joining a neuroscience project (Akhil Bandi, Runyan lab, CMU). A paper on task-independent (TI) and task-dependent (TD) choice neurons is finished at the figure level and must not change. Your job is a new, separate analysis that uses the paper's already trained multitask recurrent networks to make dated predictions for a holographic optogenetic experiment that is running now. Read this whole file before doing anything.

---

## 0. The rule above all others: touch nothing that exists

The paper's figures, statistics tables, caches and networks are final. **Not one existing file may be created, modified, moved, renamed, deleted, re-saved, re-executed in place or re-cached.** That holds even where a change looks harmless (a notebook re-run, a refreshed cache, a "fixed" typo, a new `__pycache__` file).

**Where you may write:** only inside one new folder at the repo root:

```
GLM_encoding_model/holo_predictions/
```

This file may already be there as `holo_predictions/PROMPT.md`. Everything you make (code, results, figures, notebooks, reports, logs, scratch) goes under `holo_predictions/`.

**Never write to these, by any route:**
- `multitask_ti_td/`, including:
  - `runs/` (the trained networks)
  - `results/`
  - `ed_cache/`
  - `figures/`
  - `notebooks/`
  - `PREDICTIONS.md` and `REPORT.md`
- `paper_figures/`, including its notebooks, `tables/`, `figures/`, `legend_dumps/` and `poster/`
- `analysis/`, `ti_td_network_model/`, `RNN_modeling/`, `NHP_FEF/`, `Human_MFC/`, `core/`, `config/`, and every other existing path
- `.git/`, `.gitignore`, `.gitattributes`, and any `__pycache__/` outside `holo_predictions/`

**Python must not write bytecode into existing folders.** Run every Python process with:
- `export PYTHONDONTWRITEBYTECODE=1`, or `python -B`
- `MPLCONFIGDIR` set to a folder inside `holo_predictions/_tmp/`

For Jupyter, set both in the kernel environment, or put them in the first cell before any import.

**Importing is allowed. Calling a function that writes is not.** Several existing functions save to caches when called. Known writers include:
- `multitask_ti_td.dynamics.save`
- every `dynamics.stage_*`
- `ed_compute.save` and every `ed_compute.panel_*` / `gpu_*`
- `q1.features`, `q1.run_pairs`, `q1.run_measured`
- `pair_heldout`'s main
- `paper_link`'s main
- anything in `train.py` that trains or saves (`train`, `save_checkpoints`)

Before you call any existing function, read its source and confirm it writes nothing to disk. If it writes, or if you are unsure, **copy the logic you need into a module in `holo_predictions/`** with a comment naming the source file and function.

**Git.** The repository has many uncommitted changes that belong to Akhil. Do not run any git command that changes state: no `add`, `commit`, `stash`, `checkout`, `restore`, `reset`, `clean`, `switch`, `merge`, `rebase` or `pull`. You may run only `git status --porcelain` and `git diff --stat`, to verify. Commit nothing. Do not add `holo_predictions/` to `.gitignore`.

**No retraining of existing networks.** The analyses use the stored checkpoints read-only. Stimulation is applied to an **in-memory copy** of a network. A modified network must never be saved anywhere outside `holo_predictions/`. Saving one at all should be unnecessary.

**iCloud.** The repo lives in iCloud Drive. A read can fail with "Resource deadlock avoided" while a file downloads. Wait and retry the read. Never "fix" this by copying, moving or touching the original.

### 0.1 The guard (build this first, run it at every gate)

Write `holo_predictions/guard.py` with two commands.

- **`python -B -m holo_predictions.guard snapshot`** writes `holo_predictions/_guard/manifest_<timestamp>.json`, recording:
  - every file under the repo root except `holo_predictions/` and `.git/objects/`: relative path, size and `mtime_ns`;
  - sha256 for every file under 50 MB with extension `.py`, `.ipynb`, `.md`, `.json`, `.csv`, `.parquet`, `.pkl`, `.svg`, `.pdf`, `.txt`, `.yaml`, `.npz` or `.pt`;
  - the full output of `git status --porcelain`.
- **`python -B -m holo_predictions.guard check`** compares the current state with the first manifest. It must report no added, removed or changed file outside `holo_predictions/`, and an unchanged `git status --porcelain` apart from the new untracked `holo_predictions/` line.

Take the snapshot **before your first import of any project module**. Run `check` at the end of every phase and before every gate message. If `check` finds any difference, stop all work, report exactly which files differ and how, and do not try to repair anything yourself. Akhil will decide.

---

## 1. Background you need

### 1.1 The paper (final, do not change)

- **Data.**
  - Mouse posterior parietal cortex: 2-photon imaging during a virtual T-maze; visual task (grating orientation) vs auditory task (sound location); the same left/right turn.
  - Monkey frontal eye field (FEF): Neuropixels recordings; memory-guided saccade vs step-ramp pursuit to the same directions.
- **Per-neuron index.** For each choice neuron, a one-neuron readout (a threshold) is fit in one task and applied unchanged in the other. The accuracy, averaged over both directions, is the cross-task generalization index.
  - The top 20% are **TI** (they keep their choice preference across tasks).
  - The bottom 20% are **TD** (they lose or reverse it).
  - The rest are **intermediate** (Int).
  - These are tails of one continuum. They are not cell types or classes. Never call them that, and never say "reuse".
- **Readouts.** TI readouts transfer across tasks. TD readouts transfer at chance (mice) or below chance (monkeys) and carry a choice × task (XOR) interaction.
- **Networks (paper Fig. 5, Extended Data Figs. 7–8).**
  - Yang et al. 2019-style leaky rate RNNs: 256 units, ReLU (main) and Softplus (replication), 10 seeds each, trained interleaved on 27 tasks.
  - The same index, applied to all 351 task pairs, gives the same continuum.
  - Task relation sets the TI/TD balance:
    - same family and different family pairs lean TI;
    - spatial vs abstract response and reversed stimulus–response mapping pairs lean TD.
  - Mechanism results:
    - TI units are response-side selective;
    - recurrent weights between TI units of **opposite** choice preference are strongly negative (opponent inhibition);
    - TD units get rule inputs that differ more between tasks and carry task identity;
    - silencing TI units hurts many tasks.
- **Dynamics (S9 mock-up, `multitask_ti_td/dynamics.py`).**
  - "State transplant": moving TI units into the other task's state at go carries the answer, and TD units do not.
  - At the fixed points, TI choice axes align across tasks (cos ≈ 0.64–0.92) and TD axes do not (≈ 0).

### 1.2 The experiment these predictions are for

A holographic optogenetic experiment in mouse posterior parietal cortex targets TI-like ("context-invariant") neurons. Earlier work in the lab found that these neurons form a tightly coupled backbone in noise correlations. **The exact protocol is not in this file.** Section 3 lists the parameters, and Gate 0 asks Akhil to confirm them. Until he does, run the default grid, which spans the plausible protocols.

### 1.3 Why model predictions matter here (literature to cite in the report)

- **Kuan et al. 2024, Nature 627:367.** Electron-microscopy connectomics in mouse PPC found E→I synapses favor co-selective pairs and I→E synapses favor anti-selective pairs, a "competitive opponent inhibition motif". The networks' TI opponent weights match this.
- **Chettih & Harvey 2019, Nature 567:334.** Single-neuron photostimulation in V1 causes "like suppresses like". **Daie, Svoboda & Druckmann 2021, Nat Neurosci 24:259.** In ALM, coupling favors similarly selective neurons, and stimulation biases behavior in the direction of the stimulated neurons' selectivity. Together these make the sign of the effect on same-preference TI units an open, testable question.
- **Bounds & Adesnik 2025, Neuron 113:2358.** In V1, an ensemble's influence on the local network, not its tuning, predicted its behavioral effect. This is the main alternative a reviewer will raise, so every behavioral prediction needs an ensemble control matched for network influence.
- **Oldenburg et al. 2024, Nat Neurosci.** Lists the dependence of influence on network state and context as open.
- **Zhang & Engel, Cosyne 2025.** Twin RNNs that match activity can disagree under perturbation. **Sourmpis et al. 2026, eLife.** Dale's law matters for predicting perturbations. Both mean that only predictions holding across seeds and activations should be called predictions.
- **Langdon & Engel 2025, Nat Neurosci 28:665.** Stimulating along a decoder axis is not the same as stimulating along the latent circuit.

---

## 2. What to read first (read-only)

All paths are relative to the repo root `GLM_encoding_model/`.

| file | what you need from it |
|---|---|
| `multitask_ti_td/README.md`, `REPORT.md` | run names, definitions, what each read-out means |
| `multitask_ti_td/model.py` | `BatchedYangRNN.forward(u, noise, silence, keep_rates, r0, w_rec_mask)`, `extract(k)`, `stack(nets)`. Rate dynamics: `r ← (1−α) r + α f(W_rec r + W_in u + b + noise)`, α = 0.2 |
| `multitask_ti_td/train.py` | `load_nets(run_dir)` (read-only), `run_trials`, `perf_by_task`, `provenance_check` (read-only; it regenerates in memory) |
| `multitask_ti_td/tasks.py` | `Battery`, `render`, `performance`, `popvec`, `resp_ring_rates`, `hemifield`, `GRACE` |
| `multitask_ti_td/q1.py` | choice label = hemifield of the network's own response; `primary_window`, `WINDOWS` (`pre` = last 300 ms before go, `resp` = 100–400 ms after go), `GROUP_MIN` = 0.55, `MAPPING`, `FAMILY`, `relation()` |
| `multitask_ti_td/ed_compute.py` (docstring and `unit_table`, `heldout_labels`, `heldout_cuts`, `ok_fn`, `_weights`, `panel_m`, `panel_silence`) | the Fig. 5 definitions: 0.90 per network-task exclusion, TI/TD = 20% tails pooled over pairs and networks, held-out labels; the opponent-weight analysis; the existing silencing protocol. **Read only. These functions write to `ed_cache/` when run as panels. Copy what you need.** |
| `multitask_ti_td/dynamics.py` (`trials`, `to_go`, `respond_from`, `find_fp`, `max_eig`, `const_input`) | trial generation, running to go, continuing from a given state (`r0`), fixed points. **Copy; do not call `save` or `stage_*`.** |
| `multitask_ti_td/pair_heldout.py` | the held-out labelling the paper used |
| `multitask_ti_td/results/q1/q1_relu_shared/units.parquet`, `heldout_pairs_p90.parquet`, `measured.parquet` (and the same for `q1_softplus_shared`) | stored per-unit indices and the calibrated measurement-noise level `k` per anchor pair (read with pandas; do not rewrite) |
| `multitask_ti_td/results/phase0/<run>/perf.csv` | stored performance per network and task (the reference for check 3, and for the 0.90 exclusion) |
| `multitask_ti_td/results/paper_link/tm_relu_partial_g100__mouse_tmaze/` | the stored T-maze-pair index. There is **no** `results/q1/tm_relu_partial_g100/` units table. If the stored T-maze labels are not usable per unit, compute TI/TD labels for the T-maze pair inside `holo_predictions/` with copied index logic (`analysis/sn_ccgp.py` fast estimator, `q1` group rule, 20% tails pooled over the 10 networks) on their own trial set, separate from every test trial |
| `paper_figures/paper_style.py`, `paper_figures/figure_5.ipynb` | plot style and the Fig. 5 panel look (read only; copy helpers into your cells) |

**Networks to use.** All read-only, under `multitask_ti_td/runs/`:
- `q1_relu_shared`: the main Fig. 5 networks, 10 seeds.
- `q1_softplus_shared`: replication.
- `tm_relu_partial_g100`: the 29-task networks that include the faithful mouse pair **T-maze Vis / T-maze Aud**. The visual cue is a grating orientation mapped arbitrarily to a side. The auditory cue is a sound side. The two tasks share one rule unit, so only the cue says which task is running. **This is the closest model of the real experiment.**

Run `provenance_check` on each run in memory before use, and record the result in your report.

---

## 3. Experiment parameters (Gate 0: confirm with Akhil, otherwise use the defaults)

At Gate 0, ask Akhil these questions in plain language. Run the default grid regardless; his answers decide which cells of the grid become the headline.

| # | question | default grid if unanswered |
|---|---|---|
| P1 | Excitation or inhibition (opsin)? | both: positive current (excitation), and negative current or silencing (inhibition) |
| P2 | In which task(s) is stimulation delivered: visual only, auditory only, or both? | both, analyzed separately |
| P3 | When in the trial? (cue period, the decision window 2–1 s before the turn, the whole maze run?) | three epochs: stimulus/cue period; the decision window (the `pre` window, last 300 ms before go); the whole trial from cue onset to go |
| P4 | How many neurons per ensemble, out of how many imaged choice neurons per field of view? | ensemble sizes 5, 10, 20 and 40 units (2–16% of 256) |
| P5 | Which neurons are targeted: TI of one choice preference, TI of both preferences, TI by index only? What control ensembles: random, TD, non-choice? | all ensemble kinds in section 4.2 |
| P6 | Stimulation on what fraction of trials? Trials per condition per session? | power analysis over 50–400 trials per task × condition |
| P7 | What will be measured: behavior (choice bias), non-targeted neuron responses, or both? | both |
| P8 | Mouse accuracy is about 70% (visual 72.2%, auditory 68.8% correct), so effects must be predicted off ceiling. Is an accuracy of about 70% the right target? | yes: the "matched-difficulty" setting in 4.1 |

---

## 4. The analyses

General rules for all of section 4:
- Fresh trials for every simulation. Labels (TI/TD/Int, choice preference) come from the stored analysis trials or the held-out halves, so labels and tests never share trials.
- The network is the unit of replication (n = 10 per condition).
- A result is called a **robust prediction** only if its sign is the same in at least 9 of 10 ReLU networks **and** in the Softplus networks **and** in the T-maze networks where the pair exists. Otherwise it is called model-dependent, and the report says so.

### 4.1 Phase 1: the stimulation tool and its checks (no results yet)

**Implementation (without editing `model.py`).** Stimulation is an extra current I added to the targeted units' input for the stimulation epoch. The forward pass already accepts `r0`, so chain three segments:
1. run the original network up to stimulation onset;
2. run an **in-memory deep copy** with the bias raised by the stimulation current for the targeted units (`b_stim = b + I · mask`) from that state;
3. return to the original network from the end state and run to the end of the trial.

The inputs are sliced by time. Never modify the loaded network object in place; always copy (`copy.deepcopy`, or `extract`/`stack` into new objects). Put this in `holo_predictions/lib/stim.py`.

**Checks (all must pass before Phase 2; log them in the report):**
1. **Chaining check.** With I = 0 and noise off, the chained run reproduces a single `forward` pass. Compare rates and outputs over the whole trial on 200 trials of every task: max |Δ| below 1e-5.
2. **Originals untouched.** After a stimulated run, the original network's parameters are bit-identical to a fresh `load_nets` load (hash the state dicts).
3. **Behavioral read-out.**
   - Choice is the hemifield of the network's own response, as in `q1.py`.
   - Also record a continuous decision variable: the right-minus-left projection of the response-ring population vector at response time.
   - Reproduce the stored no-stimulation performance per task against `results/phase0/<run>/perf.csv` (read-only). Report the differences; they should be within trial-sampling error. A difference above 0.03 on any task stops the work until it is explained.
4. **Dose units.** Express I in multiples of each targeted unit's across-trial SD of its total input in the stimulation window (z units), so a "1 SD" pulse means the same for every unit. Also report the resulting rate change of the targeted units as a fraction of their within-task choice selectivity (rate difference, right minus left), the quantity closest to what holography produces.

**Matched-difficulty setting (P8).** At ceiling, the networks cannot show a choice bias. For each task used, build an off-ceiling variant **in `holo_predictions/` only**:
- scale the stimulus input amplitude, and/or add input noise, at test time only (no training);
- calibrate per network so mean accuracy is about 0.70–0.72;
- check that TI/TD labels computed under this setting agree with the stored labels (Spearman ρ of the index, per pair), and report how well they agree.

Report every behavioral prediction in both the ceiling and the matched-difficulty settings.

**Gate 0 (end of Phase 1).** Report the checks, the Section 3 questions, the pilot timing for one pair × one network, and the guard `check`. Stop and wait for Akhil.

### 4.2 Phase 2: ensembles and the core predictions

**Pairs.**
- Headline:
  - T-maze Vis / T-maze Aud (`tm_relu_partial_g100`);
  - Go Mod1 / Go Mod2 (`q1_relu_shared`, the Fig. 5 mouse-like pair).
- Generality: all 351 pairs of `q1_relu_shared`, to show how predictions change with task relation (same family, different family, spatial vs abstract, reversed mapping). Copy `q1.relation` into your module.
- Monkey-like Sac / Pursuit: secondary, reported for completeness.
- Apply the 0.90 network-task exclusion as in Fig. 5.

**Ensembles** (each of size n ∈ {5, 10, 20, 40}, drawn without replacement, at least 20 draws per kind per network and pair):
- TI-R, TI-L: TI units preferring right or left (preference = sign of d′ in the task where stimulation is applied; record whether preference agrees between tasks);
- TI-mixed: half right, half left;
- TD-R, TD-L, TD-mixed;
- Int: intermediate units, matched for preference;
- random choice units (group units), matched for preference;
- non-choice active units;
- **influence-matched:** TD and random ensembles chosen so their network influence (defined in 4.3) matches that of a TI ensemble of the same size, within 10%.

**Measures per ensemble, task, epoch, dose and difficulty setting:**

1. **Choice bias.** ΔP(right) and Δ decision variable, stimulated minus unstimulated, on matched trials (same stimulus, same noise seed). Sign the bias relative to the ensemble's preference so that "+" means "toward the preference of the stimulated units".
2. **Cross-task consistency.** For each ensemble, the bias in task A against task B (stimulation applied in each task on separate trial sets). Across ensembles, regress bias_B on bias_A, and relate the slope to the ensemble's mean index (as in Xue et al. 2026 Fig. 5, v12 ref. 3).

   Predictions to test:
   - TI ensembles bias both tasks the same way;
   - TD ensembles bias one task, or the two tasks in opposite directions, more often in reversed-mapping pairs.
3. **Dose–response.** Bias against dose (0.25–4 SD) and against ensemble size, for each ensemble kind. Report the smallest dose and size at which TI exceeds random by at least 0.05 in ΔP(right) in at least 9 of 10 networks.
4. **Inhibition.** The same with negative current and with full silencing (`silence` mask) of the ensemble during the epoch. Compare with `ed_compute.panel_silence` as a reference, reading its stored output only if it exists; do not re-run that panel.

**Intuitive figures first.** Before any summary, show:
- one example network's trial-by-trial decision variable with and without TI-R stimulation, in both tasks;
- the raw scatter of bias_A against bias_B, one dot per ensemble, colored by ensemble kind.

### 4.3 Phase 3: influence maps (what happens to non-targeted neurons)

1. **Influence map.**
   - For every non-targeted active unit: Δ rate (stimulated minus unstimulated, matched trials) during and just after the stimulation epoch, normalized by its within-condition SD.
   - Group by the responding unit's label (TI / Int / TD / non-choice) × preference relative to the ensemble (same / opposite).
   - The key panel is a 4 × 2 grid of mean Δ for a TI-R ensemble, a TD-R ensemble and a random ensemble.
   - Predictions to test:
     - stimulating TI-R suppresses TI-L (opponent inhibition);
     - the sign for same-preference TI units (amplified or suppressed) is the open question, so report it with its seed-consistency.
2. **Ensemble network influence** (needed for the influence-matched controls). The summed |Δ rate| over all non-targeted units, per unit of dose. Also the linearized version: the summed absolute outflow ‖J[:, S]‖ of the Jacobian at the task's operating point. The Jacobian of the leaky rate network at state r is `J = (1−α)I + α D W_rec`, with D = diag(f′(W_rec r + W_in u + b)).
3. **Context-dependent influence.** For the same ensemble, compare each non-targeted unit's Δ in task A with its Δ in task B.
   - Report the fraction of units whose Δ flips sign between tasks, by responding-unit label.
   - Report the correlation of Δ_A and Δ_B by label.
   - Prediction to test: TD units show the most sign flips, which is the XOR code seen as context-dependent effective connectivity.
   - Confirm with the Jacobians at the two tasks' operating points (copy `find_fp`/`const_input` logic from `dynamics.py`).
4. **Does network structure predict who responds?** Across non-targeted units, regress Δ on:
   - (a) the direct weight from the ensemble, Σ_{j∈S} W_rec[i, j];
   - (b) the unit's noise correlation with the ensemble, from unstimulated trials with private noise on, the quantity the lab measured as coupling;
   - (c) its label and preference.

   This turns the lab's coupling measurements, which can be taken before stimulation, into a per-neuron prediction of the stimulation response.

### 4.4 Phase 4: predictions in the units of the experiment

1. **Measured read-out.** Emulate imaging, so predictions sit at the data's scale:
   - subsample a "field of view" of units (choice-unit count matched to a median mouse session, 172 choice neurons, or capped at the network's group size);
   - add measurement noise k × each unit's within-condition SD, with k taken from `results/q1/<run>/measured.parquet` for the mouse anchor (read only; the T-maze pair has its own calibrated k recorded in `multitask_ti_td/REPORT.md`, so use that);
   - use mouse trial counts.

   Report the influence map and the behavioral bias with noise.
2. **Power analysis.** For the headline contrasts (TI vs influence-matched random bias; cross-task consistency slope TI vs TD; TI-R → TI-L suppression), give the number of stimulation trials per condition needed for 80% power at α = 0.05, as a function of ensemble size and dose. Present this as a table Akhil can compare with his protocol.
3. **Seed-invariance table.** For every prediction, list: sign and effect size (mean ± s.e.m. over networks); the number of networks of 10 with that sign; whether it holds in Softplus and in the T-maze networks; and whether it survives influence matching.

### 4.5 Phase 5: freeze the predictions (before Akhil looks at any stimulation data)

Write `holo_predictions/PREDICTIONS_holo.md`:
- a dated header;
- for each prediction: the quantity, the predicted sign and range, the robust or model-dependent status, and the analysis that will test it in the data (which neurons, which trials, which statistic);
- clearly separated null results ("the model predicts no difference between …").

Then compute its sha256 and write it to `holo_predictions/PREDICTIONS_holo.sha256`. From then on, the file is never edited. Later additions go in a new dated file.

---

## 5. Deliverables (all inside `holo_predictions/`)

```
holo_predictions/
  PROMPT.md                 this file (do not edit)
  README.md                 what is here, how to reproduce, environment variables
  REPORT.md                 question -> how -> result -> what it means, per figure; checks; guard results
  PREDICTIONS_holo.md       frozen predictions (Phase 5) + .sha256
  guard.py                  snapshot / check
  _guard/                   manifests
  lib/                      stim.py, ensembles.py, influence.py, readout.py, power.py (copied logic cites its source)
  run_*.py                  runners; each writes only to holo_predictions/results/
  results/                  parquet / pkl outputs
  notebooks/holo_predictions.ipynb   figure code in cells; reads results only
  figures/                  SVGs
  _tmp/                     MPLCONFIGDIR, scratch
```

## 6. Akhil's standing preferences (follow them)

- **Figures.**
  - Figure code lives in notebook cells, one cell per figure, with the plot function defined inside the cell. Modules hold only data, runners and statistics.
  - Paper style is in `paper_figures/paper_style.py`: Arial 7 pt; `C_TI #1E86B5`, `C_TD #111111`, `C_INT #BBBBBB`, `C_RANDOM #D9B449`; task 1 pink `#EC008C`, task 2 green `#006838`. **Import it read-only or copy the constants. Do not re-save it.**
  - Paired panels: a filled mean circle plus small open per-network circles, no bars.
  - Save with `plt.savefig(fig_dir + 'name.svg', bbox_inches='tight', dpi=800, facecolor='white', edgecolor='none')`, where `fig_dir` is an absolute path inside `holo_predictions/figures/`.
- **Reports.**
  - Plain, direct language.
  - Each figure follows question → how → result → what it means for the experiment.
  - Give decisions to Akhil as concrete consequences, without internal IDs.
- **Terminology.**
  - Use "choice preference", "transfer", "readout", and "TI / TD / intermediate units".
  - Never use "cell types", "classes" or "reuse".
  - Never test the index against 0.5; compare against matched random or shuffle nulls.
- **Statistics.**
  - Wilcoxon signed-rank tests across networks (n = 10) for paired contrasts.
  - Report mean ± s.e.m., n and P.
  - Note that P = 0.002 is the floor with 10 networks.
- **Compute.**
  - Apple M2 Ultra; prefer batched seeds (K = 10 in one forward pass) on MPS, or CPU if MPS gives nondeterminism in the checks.
  - Time a pilot before any grid; run long jobs in the background.
  - If you use joblib/loky, make sure killed workers cannot write anything later. All writes go through one function that refuses any path outside `holo_predictions/`; implement it and use it everywhere.

## 7. Gates (stop and report to Akhil at each one)

| gate | after | report |
|---|---|---|
| 0 | Phase 1 | checks, the Section 3 questions, pilot timing, guard check |
| 1 | Phase 2 | choice-bias and cross-task-consistency results for the two headline pairs, with the example figures |
| 2 | Phases 3–4 | influence maps, context-dependent influence, measured-read-out effect sizes, power table |
| 3 | Phase 5 | `PREDICTIONS_holo.md` draft for Akhil's approval, then frozen with its hash |

Every gate message ends with the output of `python -B -m holo_predictions.guard check`. If it shows any change outside `holo_predictions/`, stop and report.
