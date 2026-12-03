# Spec: Pre-stimulus context ramping in PPC (AVC task)

**For Claude Code.** Read this whole file before writing any code. It contains
non-obvious facts about the existing data pipeline that will silently give wrong
answers if ignored (see §2).

Repo root: `/Users/akhilbandi/Documents/Portfolio/code_projects/Context Paper Code`
Data root: `/Volumes/Akhil Data/Akhil/ProcessedData` (= `BASE_DATA_PATH` in
`GLM_encoding_model/core/session_pipeline.py`)

---

## 1. Scientific goal

Bassi et al. 2026 (*Selective filtering of relevant sensory signals in parietal
cortex*) showed in mouse PPC that **before a stimulus arrives**, activity is
already elevated in the neurons that encode the *behaviourally relevant* cue and
suppressed in neurons encoding the *irrelevant* cue; and that the pre-stimulus
population state predicts both the size of the subsequent sensory response and
the animal's accuracy on that trial. Their network model required a **targeted
contextual input** to the relevant-cue neurons to reproduce this.

We are testing whether the same pre-stimulus mechanism operates in the AVC
cross-modal task (Bandi et al., *Dissociable parietal subnetworks support
adaptive multimodal decisions*), where context is **blocked and never cued** —
the mouse must infer which modality is currently instructive from recent
history. If the pre-stimulus signal is there, it is an *internally generated
prior*, which is a stronger claim than Bassi's externally imposed
active/passive manipulation.

### Hypotheses

- **H1 (Bassi analog).** Visual-encoding neurons show higher pre-stimulus
  activity and a steeper pre-stimulus ramp during **visual blocks** than during
  **audio blocks**; audio-encoding neurons show the mirror pattern. Non-sensory
  classes (Choice / Outcome / Kinematics) show a weaker or absent effect.
- **H2 (new, ties the two papers together).** The pre-stimulus context signal
  lives preferentially in **context-dependent (CD)** neurons rather than the
  **context-invariant (CI)** backbone. The CI backbone should be stable *before*
  the stimulus as well as during it; the CD periphery is where the gate is applied.
- **H3 (functional).** Trial-by-trial pre-stimulus population state along a
  "context axis" predicts (a) the magnitude of the subsequent stimulus-evoked
  response and (b) whether the trial is correct — **within block**, not just
  between blocks.

### Scope

- **Unisensory trials only**: `context == 1` (Visual) and `context == 2` (Audio).
  **Congruent (`context == 0`) and the VACANT/incongruent sessions are out of
  scope for this analysis — do not analyse or plot them.** The cache builder
  still extracts every pruned trial including CG (it costs nothing extra on a
  one-time job and avoids a rebuild later), but every analysis, statistic and
  figure filters to `context in (1, 2)`.
- Alignment: **stimulus onset**, −1 s → +1 s for the primary analysis.
  Cache a wider ±2 s window so the window can be varied without re-extracting.
- Signal: **dF/F is primary** (matches Bassi Fig 3, shows slow ramps clearly).
  **Deconvolved is the mandatory replication** for every headline result (see §2.5).

---

## 2. Critical facts about the existing data — read carefully

### 2.1 The saved epoch windows contain NO pre-stimulus period

`neural_activity_windows_dff.npz` / `_deconv.npz` contain `baseline`, `stimulus`,
`choice`, `iti` (15 + 45 + 45 + 45 = 150 frames). In
`TaskDataProcessor.extract_task_period_activity` (`analysis/Data_alignment.ipynb`,
also `TrialDataHandler` in `analysis/Data_handling.ipynb`):

```python
baseline_activity = trial_data[0:15, :]          # first 15 frames OF THE TRIAL
stimulus_period_activity = trial_data[stim_start : stim_start+45, :]
```

`baseline` is **trial-start-locked, not stimulus-locked**. `sound onset` (the
first frame where `y_position > 50`) has a **median of ~9 frames** and only ~17%
of trials have it ≥ 15. So the `baseline` block overlaps the stimulus block on
most trials, and the 150-frame concatenation has a discontinuity at the seam.

**Do not use these files for this analysis. Build a new cache (§3).**

### 2.2 The 1 s pre-stimulus window crosses the trial boundary

At 15 Hz, −1 s = 15 frames back, but stimulus onset is only ~9 frames into the
trial. The pre-stimulus window therefore lies mostly in the **tail of the
previous trial's ITI**. Trials must be **stitched**: concatenate trial *n−1*'s
array onto trial *n* and index in stitched frame space.

This is only valid when trial *n−1* is temporally contiguous with trial *n*.
In the sessions checked, ~98% of consecutive rows in `task_df_pruned` have
`Trial` ids differing by exactly 1. **Require `Trial[i] - Trial[i-1] == 1`**;
otherwise mark the trial invalid and exclude it. Log the retained fraction per
session — if any session retains < 80%, print a loud warning.

(Bassi did the same thing: their Fig 3a −2→0 s window is also mostly ITI.)

### 2.3 Never use `normalize_activity_previous_trial`

`analysis/data_loading.py::DataLoader.normalize_activity_previous_trial` baselines
each trial on **the previous trial's last 15 frames** — exactly the signal we are
trying to measure. Using it would zero out the effect by construction.

For cross-session pooling, normalise per neuron using a **session-wide** statistic
(mean/SD over all frames of the session), or use the stored `z_dff`. Never a
per-trial pre-stimulus baseline.

### 2.4 Contexts are blocked, so context is confounded with time

Observed context sequences within a session, e.g.
`A(88) → CG(63) → V(57) → A(79) → CG(55) → V(47)` and
`A(83) → CG(76) → V(149) → A(88)`. Runs of ~50–150 trials.

Two consequences:
1. Any context difference could be drift / satiety / arousal. Must be controlled (§6).
2. **Each unisensory context usually recurs in ≥ 2 separate blocks per session.**
   This is the lever: a genuine context effect reverses with the block sequence,
   a drift effect is monotone in session time. Build `block_id` and
   `trial_in_block` into the trial table and use them.

Also: within-session accuracy is often badly unbalanced between modalities
(e.g. 0.86 visual vs 0.54 audio in one session, reversed in another). And the ITI
is **3 s after correct, 5 s after error** (45 vs 75 frames), so the previous
trial's outcome changes which part of the ITI falls in the pre-stimulus window.
**Balance / covary on `prev_outcome`.**

### 2.5 dF/F ramps can be calcium decay

GCaMP6s dF/F decays over ~1 s, so an apparent ramp toward stimulus onset can be
the tail of the previous trial's activity — and the previous trial is usually the
same context. Every headline dF/F result must be replicated on deconvolved
activity, and the pre-stimulus slope should also be reported for the last 500 ms
alone.

### 2.6 Frame rate

`builder_params` in `session_pipeline.py::save_glm_data` says `sampling_rate: 15.6`,
but the ITI frame counts (45 frames = 3 s, 75 frames = 5 s) imply exactly **15.0 Hz**.
Define `FRAME_RATE = 15.0` as a single module constant, verify it empirically at
build time from the ITI durations, and print the inferred value. Do not hardcode
frame offsets anywhere else — always derive from `FRAME_RATE`.

---

## 3. Deliverable 1 — `GLM_encoding_model/prestim/build_stim_locked_cache.py`

All new code lives in a new package `GLM_encoding_model/prestim/` (with
`__init__.py`), so that `GLM_DIR` already being on `sys.path` in the notebooks
makes `from prestim import prestim_analysis as pa` work with no path juggling.
Paths written as `prestim/...` below are relative to `GLM_encoding_model/`.

One-time extraction script, CLI, parallel over sessions (mirror the
`multiprocessing.Pool` pattern already in `analysis/Data_handling.ipynb` cell 7).

**Source:** `{BASE_DATA_PATH}/{mouse_ID}/{date}/glm_data_dict.pkl.gz`, loaded with
`core.session_pipeline.extract_data(mouse_ID, date)`. Each element is:

```python
{'trial_id', 'context', 'choice', 'outcome', 'trial_type',
 'Visual_Stim', 'Audio_Stim',
 'neural':   {'dff': (frames, n_neurons), 'deconv': ..., 'z_dff': ...},
 'movement': {'y_position','x_position','y_velocity','x_velocity','view_angle'},
 'events':   {'sound_onset', 'iti_start', 'trial_length'}}
```

Note this dict contains **only pruned trials**, in order, with `trial_id`
preserved — that is what makes the contiguity check in §2.2 possible.

**Session list:** `config/session_registry.py::PPC_AVC` (40 sessions, 7 mice).

**Algorithm, per session:**

1. Load the dict. Determine `n_neurons` from the first trial; assert it is
   constant across trials.
2. For each trial `i` (skipping `i == 0`):
   - `valid = (trial_id[i] - trial_id[i-1] == 1)`.
   - Build `stitched = np.concatenate([neural[i-1], neural[i]], axis=0)` and
     `onset_global = len(neural[i-1]) + events[i]['sound_onset']`.
   - Slice `stitched[onset_global - PRE : onset_global + POST + 1]` where
     `PRE = POST = round(2.0 * FRAME_RATE)` (±2 s → 61 frames).
   - If the slice would run off either end, mark `valid = False` (do **not** pad
     with zeros — zeros are indistinguishable from real low activity and will
     bias means; if you must store a fixed-shape array, pad with `np.nan` and
     always aggregate with `nanmean`).
   - Do the identical slice for `deconv` and for the 5 movement channels.
3. Stack to `(n_trials, n_window_frames, n_neurons)`.

**Outputs, per session, written next to the source data:**

`{BASE_DATA_PATH}/{mouse_ID}/{date}/stim_locked_windows.npz`
- `dff`   : `(n_trials, 61, n_neurons)` float32
- `deconv`: `(n_trials, 61, n_neurons)` float32
- `movement`: `(n_trials, 61, 5)` float32, channel order
  `['y_position','x_position','y_velocity','x_velocity','view_angle']`
- `t`: `(61,)` float32, seconds relative to stimulus onset (`t[30] == 0.0`)
- `valid`: `(n_trials,)` bool

`{BASE_DATA_PATH}/{mouse_ID}/{date}/stim_locked_trials.csv`
one row per trial in the same order as the arrays:
`Trial, context, choice, outcome, trial_type, Visual_Stim, Audio_Stim,
prev_choice, prev_outcome, prev_context, block_id, block_context,
trial_in_block, session_trial_index, sound_onset, iti_start, trial_length,
n_prev_frames_used, valid`

- `block_id`: run-length index over the `context` column (0-based, increments on
  every context change).
- `trial_in_block`: 0-based position within the block.
- `block_context`: the context of that block (redundant with `context`, keep it —
  it makes groupby code readable).

**CLI:** `--task avc|avc_priming|vacant`, `--mouse-id`, `--date`, `--window 2.0`,
`--signals dff,deconv`, `--workers N`, `--overwrite`.

**Size:** ~1,580 neurons × ~400 trials × 61 frames × 4 bytes ≈ **150 MB per signal
per session**, so ~300 MB/session and ~12 GB for all 40. Print the total at the
end. If that is too much, `--window 1.5` and `--signals dff` cuts it to ~2.9 GB.

**Also write** `prestim/cache_build_log.csv`: session_id, n_trials, n_valid,
frac_valid, n_neurons, inferred_frame_rate, elapsed_s, error.

---

## 4. Deliverable 2 — `GLM_encoding_model/prestim/prestim_analysis.py`

Importable helpers. No plotting side effects at import. Follow the style of the
existing analysis modules (`analysis/avc_analysis.py`,
`GLM_encoding_model/analysis/cpi_reliability.py`): module-level functions or a
thin class, numpy-style docstrings with `Parameters` / `Returns` sections, no
argparse in this file.

### 4.1 Loading

- `load_session_cache(mouse_ID, date)` → `(arrays_dict, trials_df)`.
- `load_all(session_registry, signal='dff')` → list of session dicts.
- `attach_neuron_labels(session)` — join the per-neuron label table (§4.2).

### 4.2 Neuron labels — REUSE, do not recompute

**Canonical path.** `Figure_3_analysis_plots.ipynb` cell 3 already contains
`load_sessions(...)` and `build_neuron_df(...)`, which read
`{BASE_DATA_PATH}/{mouse}/{date}/GLM_uni_results/glm_uni_full.pkl` and
`glm_uni_lesion_all.pkl` and produce exactly the per-neuron table we need. Note
the real key names differ from the README: the full-model result uses
`test_frac_dev` (not `fde`) and — critically — **`test_frac_dev_per_ctx`**, a dict
keyed by context, giving per-context FDE directly. The lesion result uses
`lesion_res['groups']` and `lesion_res['delta_frac_dev']`.

Lift `load_sessions` and `build_neuron_df` into `prestim_analysis.py` (copy them,
don't import from a notebook), keeping `MERGE_GROUPS` / `MERGE_ORDER` /
`RESP_THRESHOLD = 0.1` and the merged-category dominant-group logic identical, so
class labels here are byte-for-byte the ones in Figure 3. Then

```python
cpi = (frac_dev_visual - frac_dev_audio) / (frac_dev_visual + frac_dev_audio)
```

**Quick path / cross-check.** A materialised version of the same table already
exists:

`GLM_encoding_model/analysis/split_coupling_neurons.csv`
— 62,519 rows × 35 cols, 40 sessions. Relevant columns:

| column | meaning |
|---|---|
| `neuron_uid` | `{mouse_ID}_{date}_n{neuron_idx}` |
| `mouse_ID`, `date`, `neuron_idx` | join keys |
| `merged_class` | `Visual`, `Audio`, `Choice`, `Outcome`, `Kinematics`, `mixed`, `unclassified` |
| `is_responsive` | FDE > 0.1 in at least one context (25,406 True) |
| `vis_aud_ci` | the **CPI**: `(FDE_vis − FDE_aud)/(FDE_vis + FDE_aud)` |
| `abs_cpi` | `|CPI|` |
| `fde_base` | full-model FDE |

Derived labels to compute in code (paper thresholds):
- `is_CI = abs_cpi < 0.1` (6,668 responsive neurons)
- `is_CD = abs_cpi >= 0.8` (3,512)
- **`preferred_context` = 1 (Visual) if `vis_aud_ci > 0` else 2 (Audio)** — this is
  the primary definition of preferred context.

Sanity check to assert at load: among `merged_class == 'Visual'`, ~82% have
`vis_aud_ci > 0`; among `merged_class == 'Audio'`, ~92% have `vis_aud_ci < 0`.
If those numbers are wildly different, the join is wrong.

`neuron_idx` indexes the **column** of `neural['dff']`, i.e. the third axis of the
cache arrays. **Assert** `n_neurons_in_cache == max(neuron_idx)+1` per session.

A smaller table `GLM_encoding_model/analysis/notebooks/cicd_candidate_scores.csv`
(8,728 rows) has `frac_dev_visual` / `frac_dev_audio` / `is_CI` / `is_CD` already
materialised — use it to cross-check the derived labels, not as the primary source.

**Reconcile the two paths once, at build time**: assert that `merged_class` in the
CSV equals `dominant_group` from `build_neuron_df` for ≥ 99% of neurons, and that
`vis_aud_ci` agrees with the freshly computed CPI to within 1e-6. If they diverge,
the GLM has been refit since the CSV was written — trust `build_neuron_df`, print
a warning, and rewrite the CSV.

**Secondary, response-based labels (compute fresh):** per neuron, per context,
Bassi's sound modulation index

```
SMI_c = (R_post − R_pre) / (R_post + R_pre)
```

with `R_pre` = mean over [−0.3, 0) s and `R_post` = mean over (0, +1] s, computed
on correct unisensory trials of context `c`. Significance by the Bassi
bootstrap: shuffle the pre/post labels 1,000×, call a neuron modulated if the
true SMI is outside the 2.5–97.5 percentile **and** |SMI| > 0.1. Then
`preferred_context_resp = argmax_c |SMI_c|`. Report the headline result under
both labelings and report the agreement rate between them.

### 4.3 Per-neuron pre-stimulus measures

For each neuron × context (unisensory only, `valid` trials only):

- `pre_mean_1s` — mean over [−1, 0) s
- `pre_mean_300ms` — mean over [−0.3, 0) s (Bassi's window)
- `pre_slope` — OLS slope of activity vs time over [−1, 0) s, in units/s
- `pre_slope_500ms` — same over [−0.5, 0) s (calcium-decay-robust version)
- `pre_ramp_diff` — mean([−0.33, 0)) − mean([−1, −0.67))
- `post_mean_1s` — mean over (0, +1] s
- `SMI_c` — as above

Then the direct Bassi Eq-3 analog, the **Context Engagement Index**:

```
CEI = (R_pref,pre − R_nonpref,pre) / (R_pref,pre + R_nonpref,pre)
```

using `pre_mean_300ms`, where pref/non-pref are set by `preferred_context`.
Positive CEI = higher pre-stimulus activity in the neuron's preferred context.
**Guard the denominator** — dF/F can be negative; if `R_pref + R_nonpref <= 0`,
return NaN and also report the plain difference `pre_mean_300ms(pref) −
pre_mean_300ms(nonpref)` as the primary effect size. (Bassi could use the ratio
form because their dF/F was strictly positive; do not assume that here.)

### 4.4 Trial balancing

A `balance_trials(trials_df, on=[...], seed=)` helper that subsamples to equalise
counts across contexts. Default `on = ['outcome', 'prev_outcome', 'choice']`.
Repeat the subsample 50× and average (same approach as the paper's decoding).
Every headline comparison must be run balanced; report unbalanced as a
supplementary check.

### 4.5 Population / context-axis analysis

Per session, on unisensory trials:

1. **Context axis** `w` = normalised (mean pre-stimulus population vector on
   visual trials − mean on audio trials), using the [−0.3, 0) s window.
   Compute with **4-fold cross-validation**: fit `w` on 3 folds, project the
   held-out fold, concatenate held-out projections (exactly Bassi §0.11).
2. **Stimulus axes**: visual-stimulus axis = mean post-stimulus (0, +1] s
   population vector on visual trials − mean pre-stimulus on visual trials;
   audio-stimulus axis defined analogously. Same CV scheme.
3. **Test A (gain).** Correlate each trial's pre-stimulus context projection with
   its post-stimulus projection onto the *matching* stimulus axis, and onto the
   *non-matching* axis. Selective filtering predicts **positive for matching,
   negative for non-matching** (Bassi Fig 3f–g). Pool trials across sessions,
   Pearson r + permutation p; also report the per-session distribution of r.
4. **Test B (behaviour).** Within block, bin trials by pre-stimulus context
   projection (5 bins) and plot fraction correct. Linear mixed model with session
   and block as random effects — the between-block version of this is confounded,
   the within-block version is the claim (Bassi Fig 3h analog).
5. **Test C (who carries the axis).** Mean |weight| in `w` by `merged_class` and
   by CI/CD. Predictions: sensory > non-sensory, CD > CI. Bassi's Fig 3e analog.
   Compare with unpaired permutation tests, Bonferroni corrected.
6. **Test D (decoding).** Cross-validated linear SVM decoding of block context
   (visual vs audio) from **pre-stimulus population activity alone**. Run with
   (i) all responsive neurons, (ii) CD neurons only, (iii) CI neurons only,
   (iv) Visual+Audio class only, (v) Kinematics only, each **n-matched by random
   subsampling to the smallest group**, 50 repeats. Include a shuffled-label null
   and a **block-label-shuffle-within-session-time null** (§6).

### 4.6 Emergence after a block switch

Split trials by `trial_in_block` into bins (0–4, 5–9, 10–19, 20–39, 40+) and
recompute (a) the per-neuron preferred-vs-non-preferred pre-stimulus difference
and (b) the pre-stimulus context decoding accuracy in each bin.

This is both a control and a result: if the signal **grows** over the first
~10–20 trials of a block, it reflects context *inference*, not drift or a
stimulus-driven aftereffect. If it is flat and present from trial 0, it is more
likely a slow state variable. Say which one you find; do not assume.

---

## 5. Deliverable 3 — `GLM_encoding_model/analysis/notebooks/Prestim_context_ramping.ipynb`

### 5.0 Notebook and figure conventions — MATCH THESE EXACTLY

This notebook has to sit next to `Figure_2/3/5_analysis_plots.ipynb` and look like
it was written by the same person. **Before writing any plotting code, open
`GLM_encoding_model/analysis/notebooks/Figure_3_analysis_plots.ipynb` and
`Figure_5_analysis_plots.ipynb` and copy their conventions.** The rules below are
extracted from those files; where this spec and those notebooks disagree, the
notebooks win.

**Location.** Put the new notebook in
`GLM_encoding_model/analysis/notebooks/Prestim_context_ramping.ipynb`, alongside
the other figure notebooks — not in the top-level `analysis/` folder. Figures go
to `GLM_encoding_model/figures/prestim/`.

**Cell 0 must be a preamble cell in exactly this form** (this is the real cell 0
of Figure 3, extended only where this analysis needs it):

```python
import os, sys, pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from matplotlib import rcParams
from scipy import stats
from scipy.stats import wilcoxon
from scipy.ndimage import gaussian_filter1d

GLM_DIR = '/Users/akhilbandi/Documents/Portfolio/code_projects/Context Paper Code/GLM_encoding_model'
if GLM_DIR not in sys.path:
    sys.path.insert(0, GLM_DIR)
from core.session_pipeline import BASE_DATA_PATH
from prestim import prestim_analysis as pa

fig_dir = '/Users/akhilbandi/Documents/Portfolio/code_projects/Context Paper Code/GLM_encoding_model/figures/prestim/'

# ── Plot style ─────────────────────────────────────────────────────────────
rcParams['font.family']       = 'Arial'
rcParams['axes.spines.right'] = False
rcParams['axes.spines.top']   = False
rcParams['axes.labelsize']    = 7
rcParams['xtick.labelsize']   = 7
rcParams['ytick.labelsize']   = 7
rcParams['figure.dpi']        = 800

# ── Constants ─────────────────────────────────────────────────────────────
CTX_COLORS_STR = {'cg': '#9B59B6', 'visual': '#EC008C', 'audio': '#27AAE1'}
ctx_colors     = {1: CTX_COLORS_STR['visual'], 2: CTX_COLORS_STR['audio']}

MERGE_ORDER  = ['Kinematics', 'Audio', 'Visual', 'Choice', 'Outcome']
MERGE_COLORS = {
    'Kinematics': 'grey',
    'Audio':      '#27AAE1',
    'Visual':     '#EC008C',
    'Choice':     'red',
    'Outcome':    'green',
}
CLASS_COLORS_MERGED = {**MERGE_COLORS, 'mixed': '#95A5A6', 'unclassified': '#BDC3C7'}

RESP_THRESHOLD = 0.1
print('Setup complete')
```

**Colour rules — do not invent a palette.**

- Visual context / Visual-class neurons → `#EC008C` (pink). Audio → `#27AAE1` (blue).
  These are fixed across the whole paper; never swap them.
- Functional classes → `MERGE_COLORS` / `CLASS_COLORS_MERGED` above.
- CI vs CD → `'#555555'` and `'#999999'` (the pair used in Figure 3's decoding panel).
- Greys for neutral elements: `#333333` (text, error bars, brackets), `#555555`
  (reference lines), `#AAAAAA` / `#BDC3C7` (de-emphasised).
- Preferred vs non-preferred within a panel: **solid vs dashed line of the same
  colour**, not two different colours — the colour already encodes the class.

**Sizing and typography.**

- `figsize` in **inches**, small: single panels `(1.5, 1.5)` to `(2.2, 1.5)`;
  two-panel rows `(2.5, 1.5)` to `(2.8, 1.5)`; wide multi-panel `(3.7, 1.5)` or
  `(3.8, 1.6)`. Never a default-size figure.
- `dpi=800` on every `plt.subplots(...)` call, in addition to the rcParam.
- All font sizes 7 pt; only in-panel annotations (p-values, small n labels) drop to
  5–5.5 pt. Titles `fontsize=7`. Axis labels inherit from rcParams.
- `linewidth` 0.8 for brackets/reference lines, 1.0–1.5 for data traces,
  `lw=1, ls='--'` for chance/zero lines.
- `ax.tick_params(axis='both', labelsize=7)` where ticks are set manually.
- Explicit `set_xticks` / `set_yticks` with a short, round list — no auto ticks.
- `sns.despine()` then `plt.tight_layout()` at the end of every figure function.

**Trace panels (Figure A, D, G, H).**

- Mean line + `fill_between` for SEM, `alpha=0.2`, no error bars.
  Figures 3 and 5 use `fill_between` exclusively for time series — follow that.
- `ax.axvline(0, color='gray', ls='--', alpha=0.5, lw=0.8)` at stimulus onset.
- Shade the pre-stimulus quantification window with
  `ax.axvspan(-0.3, 0, color='#BDC3C7', alpha=0.3, lw=0)`.
- x-label `'Time from stimulus onset (s)'`, y-label `'ΔF/F'` (use the actual
  `ΔF/F` glyph, as in `avc_analysis.py`), ticks `[-1, -0.5, 0, 0.5, 1]`.

**Comparison panels (Figure B, C).**

- Follow `plot_decoding_summary` in Figure 3 cell 41: bars at `width=0.55`,
  `alpha=0.85`, `error_kw=dict(elinewidth=1.2, capsize=4, ecolor='#333333')`,
  `zorder=2`; individual session points over the top as
  `ax.scatter(x + jitter, vals, color='#222222', s=8, alpha=0.5, zorder=3)` with
  `rng = np.random.default_rng(seed=...)` and `jitter = rng.uniform(-0.12, 0.12, ...)`.
- Significance brackets drawn as
  `ax.plot([x0, x0, x1, x1], [y_top, y_bar, y_bar, y_top], lw=0.8, color='k')`
  with the p-string at `fontsize=5.5`, `ha='center'`, `va='bottom'`.
- Stars `*/**/***/****` for `<0.05/<0.01/<0.001/<0.0001`, else `p = {p:.3f}`.

**Saving.** Every figure function takes `save_path=None` and ends with

```python
if save_path:
    plt.savefig(save_path, bbox_inches='tight', facecolor='white', edgecolor='none')
plt.show()
return fig
```

Call it as `save_path=fig_dir + 'prestim_traces_by_class.svg'`. **SVG**, and use
the `fig_dir + 'name.svg'` concatenation style the other notebooks use.

**Notebook structure.** Markdown headers exactly like Figure 3: `#` for a major
section, `###` for a step within it (`### Code for ...`, `### Run ...`,
`### Plots`). Define the plotting function and immediately call it in the *same*
cell, as Figure 3 cell 41 does — do not split definition and call across cells.
Loader functions live in `### Code for loading datasets` near the top.

### 5.1 Section order

The notebook orchestrates; the heavy lifting lives in the module. Section order:

0. **Setup & session registry.** Print how many sessions have a cache; build any
   that are missing (or fail loudly with the command to run).
1. **Cache QC.** `frac_valid` per session; distribution of `sound_onset`;
   distribution of `n_prev_frames_used`; a plot of one session's stitched
   pre-stimulus window with the trial boundary marked. **This section must run
   before anything else and must be looked at.**
2. **Label join + sanity checks** (§4.2 assertions).
3. **Figure A — aligned traces.** Mean ±SEM ΔF/F, −1 → +1 s, one panel per
   `merged_class` in `MERGE_ORDER` plus `mixed`, two lines per panel: preferred
   (solid) vs non-preferred (dashed) context, line colour = `MERGE_COLORS[class]`.
   Shade [−0.3, 0) s. SEM across **sessions**, not neurons. Bassi Fig 3a analog.
   `figsize=(3.8, 1.6)`, `1 × 6` panels, `sharey=False`.
4. **Figure B — pre-stimulus level and slope.** Two panels (level, slope), bars by
   class with per-session scatter over the top, paired permutation test brackets.
   `figsize=(2.8, 1.5)`.
5. **Figure C — CEI by class and by CI/CD.** The H2 test. Two panels sharing y:
   left = by class (`MERGE_COLORS`), right = CI vs CD (`#555555` / `#999999`).
   `figsize=(2.5, 1.5)`, `sharey=True`.
6. **Figure D — context axis.** Left: mean projection time course, one line per
   context in `ctx_colors`. Right: mean |weight| by class and by CI/CD.
   `figsize=(3.7, 1.5)`.
7. **Figure E — Test A scatter** (pre-stimulus projection vs post-stimulus
   stimulus-axis projection, matching and non-matching). `figsize=(2.5, 1.5)`,
   points `s=3, alpha=0.25, color='#AAAAAA'`, fitted line `color='k', lw=1.2`,
   `r` and `p` annotated at 5.5 pt — mirror Bassi Fig 3f–g layout.
8. **Figure F — Test B**, accuracy vs pre-stimulus projection, within block.
   `figsize=(1.7, 1.5)`, per-session grey dots + black binned means + fitted line,
   exactly the Bassi Fig 3h layout.
9. **Figure G — emergence after block switch** (§4.6). `figsize=(2.2, 1.5)`.
10. **Figure H — confound panel** (§6). `figsize=(3.8, 1.6)`, 1 × 4.
11. **Deconv replication** of Figures A–C, same code path, `signal='deconv'`.
12. **Summary table** written to `prestim/results_summary.csv`: one row per test
    with effect size, CI, n, p, and which control it survived.

Every figure filters to `context in (1, 2)`. No congruent panels anywhere.

---

## 6. Controls — these are not optional

Every headline claim gets a control panel. Implement all of these:

1. **Kinematics.** Plot `y_position`, `y_velocity`, `x_velocity`, `view_angle`
   in the same −1 → +1 s window, split by context. Test for context differences
   frame by frame (cluster-corrected or Bonferroni). Then re-run the primary
   comparison after (a) quantile-matching trials on mean pre-stimulus speed and
   (b) per-neuron partial regression of `pre_mean_300ms` on
   `[speed, y_position, view_angle, context]`, reporting the context coefficient.
2. **Previous outcome.** Re-run the primary comparison separately for
   `prev_outcome == 1` and `prev_outcome == 0`. The effect must be present in both.
3. **Time-in-session.** (a) Include `session_trial_index` as a covariate in the
   mixed model. (b) For sessions with ≥ 2 blocks of each unisensory context, test
   whether the sign of the effect is consistent across both blocks of the same
   context — a drift artefact cannot do that. (c) **Pseudo-context null**: split
   each block into early and late halves and run the identical pipeline
   contrasting halves *within* the same context. This gives the effect size
   attributable to time separation alone. Report the real effect against this
   null, not only against zero.
4. **Class specificity.** The effect should be larger for Visual/Audio classes
   than for Kinematics. If Kinematics neurons show the same effect, you are
   measuring behaviour, not context.
5. **Deconv replication** (§2.5).

---

## 7. Statistics

- **Primary (per the paper's and Bassi's convention):** compute the per-neuron
  preferred-minus-non-preferred difference, average within session, then a
  **two-sided paired permutation test across sessions** (10,000 iterations).
  Report mean ± s.e.m. across sessions, n = number of sessions.
  Bonferroni-correct across the class comparisons.
- **Secondary:** trial-level linear mixed model
  `activity ~ context * class + prev_outcome + speed + trial_in_block +
   session_trial_index + (1 | mouse/session/block)`, via `statsmodels`.
  Report the `context * class` interaction.
- Report **effect sizes with CIs**, not just p-values. For every test also report
  the pseudo-context null effect size from §6.3.
- Do not use uncorrected mass-univariate frame-by-frame tests as a headline claim.

---

## 8. Engineering requirements

- Python, numpy/pandas/scipy/statsmodels/sklearn/matplotlib. No new heavy deps.
- The cache builder must be **restartable** — skip sessions that already have a
  cache unless `--overwrite`, and never leave a partially-written `.npz`
  (write to a temp file and `os.replace`).
- Memory: `glm_data_dict.pkl.gz` is ~2.2 GB compressed per session. Process one
  session per worker, delete and `gc.collect()` between sessions, cap workers at 4.
- Use `float32` throughout; `np.nan` for missing, `nanmean`/`nanstd` everywhere.
- Every function that returns a statistic must also return `n` (neurons, trials,
  sessions). Print them.
- Fixed `seed` argument on every subsampling / permutation function; default 0.
- Log to `prestim/logs/`.
- Do not modify anything under `GLM_encoding_model/core/` or the existing
  `analysis/` notebooks. New code goes in a new `prestim/` package plus the one
  new notebook.

---

## 9. Build order

1. `build_stim_locked_cache.py`, run on **one session** (`IS-2-1L / 2025-03-10`).
2. QC that session by hand: plot the stitched window, check `frac_valid`, check
   `t[30] == 0`, check that mean dF/F rises after `t = 0` (a stimulus response
   must be visible — if it isn't, the alignment is wrong; stop and debug).
3. Only then run the cache over all 40 sessions.
4. `prestim_analysis.py` label join + §4.2 assertions.
5. Figure A on one session, then all sessions.
6. The rest, in notebook order.

**Stop and report back after step 2** with the QC plot before running the full
cache build. It is a ~12 GB, multi-hour job and the alignment must be verified first.

---

## 10. Explicit non-goals

- Do not re-fit any GLM. All neuron labels come from existing outputs.
- **Do not analyse or plot congruent (`context == 0`) trials, and do not touch the
  VACANT / priming / incongruent sessions.** Visual and audio unisensory only.
- Do not use `neural_activity_windows_*.npz` (§2.1).
- Do not use `normalize_activity_previous_trial` (§2.3).
- Do not pad missing frames with zeros (§3).
- Do not invent a colour palette, figure size, or font — §5.0 is not a suggestion.
  If a plot needs an element §5.0 doesn't cover, copy how `Figure_3` or
  `Figure_5_analysis_plots.ipynb` does it.
- Do not report a context effect without the pseudo-context null from §6.3
  alongside it.
