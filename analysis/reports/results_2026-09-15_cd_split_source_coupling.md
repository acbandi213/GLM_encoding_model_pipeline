# CD-visual vs CD-auditory split-source coupling (no-CI model)

**Date:** 2026-09-15 (batch ran 2026-09-14 17:05 to 2026-09-15 00:03)
**Driver:** `models/unisensory/GLM_cd_split_coupling.py` (default no-CI variant)
**Notebook:** `analysis/notebooks/Figure_4_cd_split_analysis_plots.ipynb` (builder `analysis/build_cd_split_notebook.py`)
**Figures / tables:** `figures/figure_4_cd_split/`
**Results on disk:** `{BASE_DATA_PATH}/{mouse}/{date}/GLM_cd_split_noci_results/cdsplit_noci_session.pkl`
**Log:** `{BASE_DATA_PATH}/cd_split_logs/GLM_cd_split_coupling_20260914_170545.log`

> **TL;DR.** CD-visual neurons are predicted three to four times better by other CD-visual
> neurons than by CD-auditory neurons, and CD-auditory neurons the reverse, with no neuron
> ever inside the population that predicts it. Session level (n = 38): own-class block gain
> +0.015 vs other-class +0.004 for CDvis targets (p = 4e-7, 82% of sessions) and +0.018 vs
> +0.004 for CDaud targets (p = 3e-9, 92%). The interaction (sum of the two own-class
> preferences) is +0.026 ± 0.003, positive in 97% of sessions, p = 1e-11, and positive in
> all 7 mice. The own-class advantage is present on the target's **off-context** test frames
> too (CDvis p = 0.01, CDaud p = 6e-6), so it is not just shared unmodelled sensory drive,
> although it is larger on-context. Same-class coupling is a property of the CD
> sub-populations on top of, and independent of, the CI backbone (the earlier with-CI fits
> gave the same numbers on the sessions they covered).

---

## 1. Question

Figure 4's network model pools all CD neurons into one coupling block. Are CD-visual (CDvis,
CPI ≥ +0.8) neurons coupled more to other CDvis neurons than to CD-auditory (CDaud, CPI ≤ −0.8)
neurons, and vice versa?

## 2. Method

**Labels** from the base unisensory model `GLM_uni` (contexts visual + audio; responsive
FDE > 0.1; CDvis CPI ≥ +0.8; CDaud CPI ≤ −0.8). 38 sessions, 7 mice; KO-5-1L 2026-03-30
excluded (1 CDvis, 4 CDaud).

**Split-half sources (no self-prediction).** Per session, CDvis and CDaud are each randomly
halved with a fixed seed. Fold 1 builds the coupling blocks from halves V1 and A1 and fits
targets V2 ∪ A2; fold 2 swaps roles. Every CD neuron is a target exactly once and is never
inside a PCA that predicts it.

**Two joint fits per fold** (same hyper-parameters as the paper's GLM, group lasso, seeded
70/30 trial split identical to `GLM_uni` in every fold, verified):

| model | predictors |
|---|---|
| `cdvis` | behaviour + 5 PCs of the CDvis source half, 4 raised-cosine lags |
| `cdaud` | behaviour + 5 PCs of the CDaud source half, 4 raised-cosine lags |

No CI block, no lesion refits. Each model stores held-out FDE overall and separately on
visual-context and audio-context test frames. Gains are relative to the behaviour-only
`GLM_uni` FDE on the identical test trials.

**Statistics.** Session level, one value per (session, class) with ≥ 5 targets, paired
Wilcoxon. Headline statistic is the interaction: (own − other) for CDvis targets plus
(own − other) for CDaud targets, which cancels anything that is a property of a block
rather than of the pairing (block size, PC quality).

| | CDvis | CDaud |
|---|---|---|
| targets | 1,487 | 1,964 |
| source-half size, median (min, max) | 28 (2, 89) | 32 (6, 85) |

## 3. Results

### 3.1 Head-to-head: which CD population predicts the neuron better

![scatter](../../figures/figure_4_cd_split/fde_cdvis_vs_cdaud_scatter.svg)

x = FDE of [behaviour + CDvis block], y = FDE of [behaviour + CDaud block].

| targets | below diagonal | median FDE_CDaud − FDE_CDvis | p (neurons) |
|---|---|---|---|
| CDvis | 66% | −0.0055 | 1e-49 |
| CDaud | 29% | +0.0084 | 7e-109 |

The gain version (both axes minus the behaviour-only base) is
`gain_cdvis_vs_cdaud_scatter.svg`; the sides of the diagonal are identical by construction.

### 3.2 Gains by target class × source block

![bars](../../figures/figure_4_cd_split/gain_bars_target_x_block.svg)

| targets | + CDvis block | + CDaud block | own vs other p | own > other |
|---|---|---|---|---|
| CDvis | **+0.0146** | +0.0036 | 4e-7 | 82% of 38 sessions |
| CDaud | +0.0037 | **+0.0183** | 3e-9 | 92% of 38 sessions |

Interaction = +0.0256 ± 0.0028 (SEM over sessions), one-sample Wilcoxon p = 1.5e-11,
positive in 97% of sessions. Neuron level: own > other for 69% of 3,451 targets, median
+0.007.

![paired](../../figures/figure_4_cd_split/own_vs_other_paired_sessions.svg)

### 3.3 On-context vs off-context test frames

![context](../../figures/figure_4_cd_split/gain_by_context_own_other.svg)

| targets | frames | own block | other block | p | own > other |
|---|---|---|---|---|---|
| CDvis | visual (on) | +0.0158 | +0.0024 | 1e-6 | 82% |
| CDvis | audio (off) | +0.0090 | +0.0050 | 0.011 | 66% |
| CDaud | audio (on) | +0.0202 | +0.0042 | 4e-8 | 89% |
| CDaud | visual (off) | +0.0081 | +0.0032 | 6e-6 | 79% |

Own-class coupling is roughly twice as large on the target's preferred context (own on vs
off: CDvis p = 0.004, CDaud p = 5e-7) but remains significant on off-context frames, where
the target is barely behaviour-predictable. Shared unmodelled sensory drive cannot produce
an own-class advantage in the context where neither source nor target is sensory-driven,
so at least part of the effect is context-independent shared variability within each CD
class.

### 3.4 Consistency and confounds

![consistency](../../figures/figure_4_cd_split/consistency_mouse_and_source_size.svg)

- **Per mouse:** own − other is positive for both classes in all 7 mice (weakest KA-1-00
  CDvis, +0.003, 2 sessions).
- **Source-block size:** own − other correlates with (n own sources − n other sources)
  across (session, class) pairs, Spearman r = +0.34, p = 0.003, so block size contributes
  to within-class values. It does not explain the result: sessions where the own block is
  the *smaller* one are still mostly positive, the interaction cancels size across classes,
  and restricting to sessions with ≥ 10 sources per block gives the same interaction
  (+0.025, n = 24, p = 1e-7).
- **With vs without the CI backbone:** the earlier with-CI design (CI block in every model,
  8 sessions before it was stopped) gave own +0.014 / other +0.004 for CDvis and
  +0.017 / +0.003 for CDaud targets, indistinguishable from the no-CI numbers on the same
  sessions. Same-class CD coupling is not the CI backbone seen through same-context neurons.

## 4. Interpretation and limits

Within PPC, context-dependent neurons form two functionally distinct sub-networks defined by
the context they encode: trial-by-trial variability not explained by behaviour is shared
within CDvis and within CDaud far more than between them. This is functional coupling, as
in Figure 4: it does not distinguish direct connectivity from common input. Two checks were
not run: a leave-one-out variant (target excluded from an otherwise full source population,
expensive) and a spatial control (are same-class pairs closer in the field of view, which
could inflate within-class coupling through neuropil contamination). The CD-block gains are
small in absolute terms (~0.015 to 0.02 FDE) next to the CI backbone (~0.09), consistent
with Figure 4.

## 5. Step-0 context (existing pooled model)

Step 0 (`results_2026-09-14_cd_split_step0.md`) showed that the pooled-CD model cannot
answer this question and that its apparent CDvis/CDaud asymmetries were an artefact of
subtracting a base trained on a different context set. The present run uses the label
model's regime throughout, with identical test trials.
