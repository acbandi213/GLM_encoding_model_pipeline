# CD-visual vs CD-auditory coupling: Step 0 (existing pooled-CD model, no new fits)

**Date:** 2026-09-14
**Code:** `analysis/reports/cd_split_step0/step0_cd_split.py`, `step0_figures_sameregime.py`
**Figures:** `figures/figure_4_cd_split/step0/` (SVG; PNG previews in `png/`)
**Tables:** `analysis/reports/cd_split_step0/*.csv`

> **TL;DR.** No existing model uses coupling predictors from only CD-visual or only
> CD-auditory neurons; the Figure-4 network model pools both into one CD block
> (|CPI| ≥ 0.8, sign-blind). Splitting the *targets* by sign in that model gives
> two striking asymmetries under the notebook's convention, and **both are
> artefacts of comparing against a base model trained in a different context
> regime** (GLM_uni: visual+audio; network model: CG+visual+audio). Against the
> same-regime base the picture is: the CI block reaches CD-visual and CD-auditory
> targets equally (0.026 vs 0.024, p = 0.62); the pooled CD block helps CD-auditory
> targets somewhat more (0.064 vs 0.047, p = 0.01, 6/7 mice); both CD halves are
> predicted better in their own (on) context than in their off context (7/7 mice).
> The premise that the pooled CD PCA wastes components on the visual/audio axis is
> **refuted**, but pooled PCs do capture each half modestly less well than
> dedicated PCs (3 to 9 points of variance). A split-source model is still the only
> way to answer the source-side question, and it must be designed base-free.

---

## 1. Question

The Figure-4 "CI | CD network" model (`GLM_all_ctx_cpl_subpop`) asks whether a
target neuron is predicted by the CI population or the CD population. CD is
defined by |CPI| ≥ 0.8 regardless of sign, so visual-preferring (CDvis, CPI ≥ +0.8)
and audio-preferring (CDaud, CPI ≤ −0.8) neurons share one 5-PC coupling block.

Before fitting a new model with separate CDvis and CDaud source blocks, what can
the existing model already tell us when its **targets** are split by sign?

1. Does the CI backbone reach CDvis and CDaud targets equally?
2. Does the pooled CD block help one half more than the other?
3. Is the coupling gain concentrated in the target's on-context or off-context?
4. Does the pooled CD PCA actually spend components on the CDvis-vs-CDaud axis
   (the premise for expecting a split to help)?

## 2. Method

All quantities are the notebook's (`Figure_4_analysis_plots.ipynb`, cells 20 to 29):

| quantity | definition |
|---|---|
| `fde_net` | FDE of the full network model [behaviour, CI 5 PCs, CD 5 PCs], contexts 0/1/2 |
| `fde_CI` | FDE of the compound `cd_network` lesion refit (CD block removed) = "CI-only network" |
| `fde_CD` | FDE of the compound `ci_network` lesion refit (CI block removed) = "CD-only network" |
| CI − base | `fde_CI − fde_base` |
| CD − base | `fde_CD − fde_base` |
| unique CI / unique CD | `delta_fd_ci_network` / `delta_fd_cd_network` (drop from full model) |

Two bases are used:

- **notebook convention:** `fde_base` from `GLM_uni` (contexts 1/2 only). This is
  what cells 23 and 26 subtract.
- **same-regime:** `fde_base` from `GLM_all_context` (contexts 0/1/2, the regime the
  network model was trained in).

Classes come from the `GLM_uni` CPI exactly as in the notebook (CI |CPI| < 0.1;
CDvis ≥ +0.8; CDaud ≤ −0.8; responsive FDE > 0.1). Session-level means require ≥ 5
neurons per class per session (KO-5-1L 2026-03-30 drops out of the CD classes:
1 CDvis, 4 CDaud). Paired tests are Wilcoxon over sessions.

Counts (39 sessions, 25,114 responsive):

| class | neurons |
|---|---|
| CI | 6,634 |
| CDvis | 1,488 |
| CDaud | 1,968 |

Premise test (question 4) re-runs the pooled CD PCA from `glm_data_stacked.pkl`
on three example sessions from three mice.

## 3. Where the classes sit

![CPI histogram](../../figures/figure_4_cd_split/step0/png/step0_cpi_hist_classes.png)

![vis vs aud FDE](../../figures/figure_4_cd_split/step0/png/step0_fde_vis_vs_aud_scatter.png)

Most CD neurons are at |CPI| ≈ 1, i.e. essentially zero base FDE in their off
context. That floor is what makes the regime issue below bite for CD but not CI.

## 4. Results

### 4.1 Notebook convention (GLM_uni base): two large asymmetries

![gain bars, uni base](../../figures/figure_4_cd_split/step0/png/step0_gain_bars_by_target.png)

| target | CI − base | CD − base | unique CI | unique CD |
|---|---|---|---|---|
| CI | 0.087 | 0.013 | 0.082 | 0.008 |
| CDvis | 0.036 | 0.057 | 0.020 | 0.041 |
| CDaud | **0.000** | 0.040 | 0.017 | 0.057 |

- CI − base: CDvis 0.036 vs CDaud 0.000, p = 1.4e-7, 33/38 sessions, robust to the
  CD cut-off (0.5 to 0.9) and positive in 6/7 mice. For high-base-FDE CDaud neurons
  the CI-only refit is *worse* than base (top quintile −0.044).
- Evaluation context: CDvis targets gained more in **audio** frames (0.081 vs 0.046)
  and CDaud targets more in **visual** frames (0.095 vs 0.056), i.e. gain in the
  off context, where base FDE is ≈ 0.004 by construction.

Both looked like real biology. Neither survives the next section.

### 4.2 The base is in a different regime

`GLM_uni` is trained on contexts 1/2; the network model (and `GLM_all_context`) on
0/1/2. Switching the base changes CD neurons' FDE in a **sign-dependent** way:

![base regime shift](../../figures/figure_4_cd_split/step0/png/step0_base_regime_shift.png)

| class | all-ctx base − uni base | p |
|---|---|---|
| CI | −0.003 | 0.03 |
| CDvis | +0.013 | 0.01 |
| CDaud | −0.021 | 4e-8 |

Off-context base FDE also moves off the floor when CG is in the training set
(CDvis audio-frame base 0.005 → 0.033; CDaud visual-frame base 0.004 → 0.038). The
uni-base off-context "gain" was therefore mostly regression from a selection floor.

Only 823/1,488 CDvis and 907/1,968 CDaud neurons keep their class when CPI is
recomputed from the all-context model.

### 4.3 Same-regime base (GLM_all_context): what survives

![gain bars, same regime](../../figures/figure_4_cd_split/step0/png/step0_gain_bars_by_target_sameregime.png)

![paired CDvis vs CDaud](../../figures/figure_4_cd_split/step0/png/step0_gain_cdvis_vs_cdaud_paired_sameregime.png)

| target | CI − base | CD − base | CI + CD | all-neuron coupling |
|---|---|---|---|---|
| CI | 0.090 | 0.016 | 0.099 | 0.096 |
| CDvis | 0.026 | 0.047 | 0.067 | 0.043 |
| CDaud | 0.024 | 0.064 | 0.080 | 0.042 |

| CDvis vs CDaud targets | p | sessions CDvis > CDaud |
|---|---|---|
| CI − base | 0.62 | 47% |
| CD − base | **0.01** | 26% (CDaud higher in 6/7 mice; JP-2-1L ≈ 0) |
| CI + CD | 0.065 | 34% |
| all-neuron coupling | 0.54 | 53% |

Sensitivity: with classes redefined from the all-context CPI, CI − base is again
equal (0.025 vs 0.027, p = 0.45, n = 39).

**Reading.** The CI backbone reaches both CD halves equally. The pooled CD block is
worth more to CDaud targets, but this is the leakage-affected diagonal (every CD
target is inside the pooled CD PCA) and the two halves differ in size and in how
well the pooled PCs represent them, so the source of the difference cannot be
attributed from this model.

### 4.4 Evaluation context, same regime

![eval context, same regime](../../figures/figure_4_cd_split/step0/png/step0_gain_by_eval_context_sameregime.png)

| target | visual frames | audio frames | p |
|---|---|---|---|
| CI | 0.098 | 0.100 | 0.41 |
| CDvis | 0.067 | 0.056 | 6e-4 |
| CDaud | 0.062 | 0.085 | 1.5e-11 |

Both halves gain slightly **more in their on context**, in 7/7 mice. The off-context
effect of 4.1 reversed sign; it was the floor artefact. Whether the on-context
advantage comes from same-context CD partners or from the CI block is the
source-side question the existing model cannot answer.

### 4.5 Premise test: does the pooled CD PCA encode the CDvis/CDaud axis?

![CD PCA loadings](../../figures/figure_4_cd_split/step0/png/step0_cd_pca_loadings.png)

![variance captured](../../figures/figure_4_cd_split/step0/png/step0_cd_pca_variance_captured.png)

Three sessions (IS-2-1L 2025-03-12, JP-2-1L 2025-08-19, IS-3-1R 2024-12-23):

- Loadings vs class: |r| per PC between 0.00 and 0.48; no PC is a class axis.
- PC-score variance explained by context (visual vs audio frames): ≤ 4.7% on any PC.
- Frame-level correlation of the two halves' mean activity: −0.18, +0.12, +0.05.
  They are not anti-correlated; the context modulation of mean rate is small
  (z-scored means within ±0.19).
- Variance captured by 5 PCs: CDvis pooled 0.33/0.30/0.35 vs own 0.33/0.34/0.38;
  CDaud pooled 0.31/0.28/0.30 vs own 0.40/0.30/0.37.

The pooled PCA does not waste components on a context-locked axis. It is a
somewhat lossy shared basis, more so for CDaud (the larger half in two of the three
sessions), which is at least consistent with CDaud targets benefiting more from the
pooled block in 4.3 being a representation effect rather than a wiring effect.

## 5. Consequences for the Figure-4 notebook

The CD-target panel of `plot_coupling_gain_bars` (cell 26) subtracts a base from a
different context regime. For CI targets the shift is negligible (−0.003) and the
headline is unaffected. For pooled CD targets the direction also holds either way
(CI − base 0.016 → 0.025; CD − base 0.048 → 0.056), but the per-neuron values and
anything sign-resolved (cell 29, the signed-CPI curve) are contaminated. A
same-regime base (`GLM_all_context_results`, prefix `glm_all_ctx`) exists for all
39 sessions and is a one-line swap in cell 23.

## 6. What this means for the split-source model (Step 1)

1. **Design base-free.** The interesting comparisons (CDvis block vs CDaud block vs
   CI block, and vs a sham random split of CD) are all compound-lesion differences
   *within one fit*. Report those as primary. Any "minus base" number must use a
   base trained on the same contexts.
2. **Regime choice.** Fit on contexts 0/1/2 to compare directly with the pooled
   model and use `GLM_all_context` as base, or fit on 1/2 to match the label model
   and Figure 2/3. Not both in one figure.
3. **Per-context FDE in the lesion pickles.** Step 1 must store it; the on-context
   advantage in 4.4 is only interpretable once it can be assigned to a source block.
4. **Sham split is mandatory.** The CDaud > CDvis pooled-block effect can be a
   representation effect (pooled PCs fit CDaud worse), so the split model's
   comparison of interest is CDvis/CDaud blocks vs size-matched random halves of CD.
5. **Open predictions.** Context-gated wiring predicts a diagonal: CDvis block →
   CDvis targets in visual frames, CDaud block → CDaud targets in audio frames, with
   cross terms near sham. Shared-basis-only predicts split ≈ sham everywhere.
