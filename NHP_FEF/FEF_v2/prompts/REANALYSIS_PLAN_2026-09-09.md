# TI/TD re-analysis plan — 2026-09-09

Akhil's ask: revisit the FEF data with the mouse recipe — model every neuron
with the GLM, split neurons into task-invariant (TI) and task-dependent (TD),
then decode hemifield and 8-direction from the TI and TD subgroups — and say
whether the result should look like the mouse. This document is the plan; no
new analysis has been run for it. Status of every existing piece is stated so
nothing is rebuilt.

---

## 0. Reading the attached decoding figure (panels e–h)

**Provenance.** All four panels are model-free outputs of
`notebooks/WP3_cross_task_decoding_plots.ipynb` (uncommitted working tree):
e = WP3b hemifield coding-direction projections
(`figures/paper_style/cd_projection_grid_LR_trials_*.svg`); f = WP3 8-way
linear SVM (`within_vs_cross_8way_bars.svg`); g/h = WP3b coding-direction
decoding at the session level, hemifield and 90° vs 270°
(`cd_accuracy_summary_session.svg`, `cd_accuracy_summary_90_vs_270_session.svg`).
Window: ±50 ms around movement onset. Monkeys pooled per session (25–26
sessions; circles S, squares Y).

**What it shows.**

1. *Partial generalization.* Cross-task accuracy sits well above chance and
   well below the within-task ceiling in every session: hemifield S→P 0.56 /
   P→S 0.70 against S→S 0.93 / P→P 0.76; 8-way ~0.20 against ~0.55 (chance
   0.125). No session is on the chance line, none on the diagonal.
2. *Asymmetry.* A pursuit-trained axis reads saccades better than the reverse
   (P→S − S→P ≈ +0.12–0.14 on both contrasts). WP7's GLM-implied decoder,
   built from single-unit tuning statistics alone, reproduces only about a
   third of it (implied +0.019 vs measured +0.062), so the asymmetry is not
   just tuning composition. Leading candidates: saccade-only burst units
   (14.7% of neurons vs 4.1% pursuit-only) load the saccade axis with weight
   that carries nothing in pursuit; noise correlations are absent from the
   implied decoder.
3. *The window is conservative.* WP3c showed the shared code is
   movement-execution-locked and strengthens into the pursuit ramp: a
   saccade-trained decoder reads pursuit steady state (100–400 ms) at 0.70
   versus 0.55 at onset ±50 ms. Panel g's 0.56 is the floor, not the estimate.
4. *The mechanism is already measured but not in the figure.* CI-only axes
   align across tasks at +0.67, CD-only axes at −0.60 (13/13 probes, WP3b);
   CI-only 8-way transfer 0.203 vs CD-only 0.076, i.e. below chance (WP3).
   These bars belong next to panel g — they are the load-bearing evidence
   that the partial generalization is a mixture, not a uniformly weak code.

**Caveats to fix before this figure is quoted.**
- Monkeys are pooled at session level; `STANDING_RULES` says S is primary and
  Y a separate replication arm. Y contributes the squares hugging chance.
- The p-values compare adjacent bars (S→S vs S→P, etc.). The informative tests
  are cross-vs-permutation-null per session and CI-only vs CD-only.
- The example printed by the notebook is `0137a rFEF`, but the panel title
  says "left FEF". Verify the label.

---

## 1. Where the mouse recipe already stands in FEF

| axis | what it measures | status | result |
|---|---|---|---|
| Whole-model FDE-CPI (mouse literal) | in which task is the neuron better predicted | DONE — `FEF_Figure_3_analysis_plots.ipynb` on the 48-probe `GLM_base` fits | at FEF cuts 0.33/0.67: across-task CI 0.585 > CD 0.527 (p=0.001), within n.s.; \|CPI\|-decile hemifield curve r=−0.14 n.s. across (mouse −0.71) |
| Model-free DGI | does direction tuning correlate across tasks (noise-corrected) | DONE — WP2/WP3/WP3b | CI-only transfer 0.20 vs CD-only 0.076 (below chance); axes +0.67 / −0.60 |
| Model-based DGI | same statistic on GLM-predicted tuning curves | COMPUTED — `WP6_GLM_base_plots.ipynb` | median +0.73 (S +0.76) vs model-free 0.44; binding ρ=0.32, **below the WP7 acceptance bar of 0.6** |
| CPI_dir (direction-lesion, per task) | is the *direction* code captured in each task | NOT computed — lesion pickles store pooled FDE only, no weights | needs one refit per probe |

**Why the mouse-literal CPI is weak in FEF, and will stay weak.**
- FDE is dominated by task nuisance: FDE_sac 0.139 vs FDE_pur 0.085 (S), median
  CPI +0.42, and at the mouse's 0.1/0.8 cuts only 9.6% of responsive units
  are CI while 58% are saccade-preferring. A burst is easier to predict than a
  ramp at any coding structure.
- The mouse's CD neuron is "captured in one context only" (FDE ≈ 0 in the
  other). FEF's task-dependent neuron is responsive in **both** tasks with a
  reversed preferred direction (median PD shift 155°). Equal FDE in both tasks
  files it as *invariant*. The FDE-CPI CI class is therefore contaminated with
  exactly the units that anti-generalize, which is why it transfers at only
  0.585.
- FEF's FDE-CPI CD class is mostly saccade-only units (one-task exclusivity), a
  different phenomenon from remapping (WP2 keeps the two on separate
  denominators).

So the GLM route the user wants has to classify on the **direction code
specifically**, in two dimensions: is direction captured in both tasks
(exclusivity) and is the tuning aligned (remapping). That is the mouse's own
Fig 2d taxonomy (both / one-only / reversed), which the mouse could collapse
to one CPI number only because "one context only" was PPC's dominant
task-dependent mode.

---

## 2. Work packages

### Phase A — decoding-figure companion (no compute, ~half day)
- Rebuild panels e–h per monkey, then the pooled session-level version for the
  figure. Add the CI-only vs CD-only bars (model-free classes, unit-count
  matched) and the steady-state window as a second row.
- Replace adjacent-bar p-values with cross-vs-null and CI-vs-CD tests.
- Fix the example-probe label. Short `results/` doc, question→method→result.

### Phase B — GLM-native TI/TD axes (register cuts in THRESHOLDS.json first)
- **B1 Direction-invariance index from existing lesions (0 compute).**
  `DII = (ΔFDE_direction_shared − ΔFDE_direction_diff) / (sum)` per neuron from
  the WP6 lesion outputs. +1 = the direction code is the shared component,
  −1 = task-specific. Caveats: the group lasso's invariance prior shrinks
  `direction_diff` toward zero (biases toward TI); Monkey Y's h1 stimulus-flip
  convention (`fef/design/reparam.py`) must be honoured when interpreting
  shared vs diff.
- **B2 Model-based DGI, made usable.** Diagnose the ρ=0.32 binding: restrict to
  units whose direction lesion is non-zero (the notebook's "usable" gate);
  refit the `per_task` direction parameterization on DEV8 (WP7 step 4) to
  measure the prior's pull toward +1; re-test binding against WP7's bar
  (ρ > 0.6 in ≥ 40 probes, S-adjusted).
- **B3 CPI_dir (mouse-faithful, restricted to direction).** One combined refit
  per probe dropping the four direction groups, scored per task →
  `DirFrac_task = (FDE_full − FDE_nodir)/FDE_full`, `CPI_dir` as in PLAN WP7.
  Cost: ~25 min/probe CPU, ~4 h wall on the M2 Ultra with 6 workers.
- **Classification rule (2-D).** TI = direction captured in both tasks
  (`|CPI_dir|` ≤ cut) AND aligned (model DGI ≥ +cut). TD = one task only
  (`|CPI_dir|` > cut) OR anti-aligned (DGI ≤ −cut). Cuts by the registered
  proportion-matching rule on S, applied to Y. The 1-D mouse-literal CPI
  classes are reported alongside as the comparison row, never replaced.
- **Agreement gate.** Unit-level agreement of GLM classes with the model-free
  DGI classes (Cohen's κ and probe-level Spearman; bar registered before
  running). Pass → GLM axis is primary for Phase C; fail → model-free stays
  primary and the GLM axis is reported as corroboration with the disagreement
  diagnosed (design absorbing direction into `sustained_direction` or the eye
  kinematics is the likely culprit, per PLAN WP7).

### Phase C — decoding from TI/TD subgroups (the deliverable, ~1 h compute)
- Targets: hemifield L/R, 90° vs 270°, 8-direction. Train/test: S→S, S→P,
  P→S, P→P. Decoders: the WP3b coding-direction readout (panel-g style) and
  the linear SVM with the C grid extended to 1e-5.
- Windows: onset ±50 ms (headline, matches panel g) and pursuit steady state
  100–400 ms.
- Populations: TI-only vs TD-only, unit-count matched within probe (10 draws),
  plus FDE- and rate-matched draws; random-subpopulation control at the same
  n (the "CD carries X" lesson from the PPC geometry battery — a class claim
  must beat a random subset of the same size).
- Mouse Fig 3f/3h analogs: %TI vs across-task accuracy scatter; per-index
  decile curves with fixed-n matching.
- Nulls: per-probe label permutation, parallelized (Pool(12)). Sign convention
  fixed on the training side; below-chance transfer is signal, never folded.
- Report per monkey (S primary, Y replication), then a pooled session-level
  version in the panel-g style.

### Phase D — write-up
Example units first (per-task tuning curves for TI and TD examples under the
GLM axis), then the three-axis table, then the mouse-vs-FEF side-by-side
(Fig 3i-style bars). Notebook generated from a build script, not hand-edited.

---

## 3. Predictions, written before Phase B runs

- Mouse-literal CPI: stays weak (already 0.585 vs 0.527).
- Direction-specific axis: TI-only transfer well above TD-only; TD-only at or
  below chance under the fixed-sign decoder. The mouse's CD class transferred
  above chance (~0.65) because it is one-context-only, not reversed; FEF's
  below-chance CD arm is a *stronger* form of the mouse result, not a weaker
  one.
- Within-task: TI ≈ TD in FEF (mouse: CI > CD within, driven by one-context
  silence).
- Pooling monkeys keeps the ordering but Y dilutes every effect.

**Bottom line:** the result should be similar to the mouse in kind, stronger in
the task-dependent arm, and visible only with a classifier that scores the
direction code rather than whole-model predictability.

---

## 4. Decisions for Akhil

1. Pool monkeys in the figure panels, or keep S primary / Y replication?
2. Cuts: mouse-literal 0.1/0.8, FEF 0.33/0.67, or the proportion-matching
   rule. The Figure-3 notebook is currently half-reverted and uncommitted
   (0.1/0.8, RESP 0.1, decoding cells empty); it needs settling and a commit.
3. Spend the ~4 h refit on CPI_dir (B3) now, or run B1+B2 first and refit only
   if they fail the agreement gate?
4. Headline window: onset ±50 ms or pursuit steady state.
