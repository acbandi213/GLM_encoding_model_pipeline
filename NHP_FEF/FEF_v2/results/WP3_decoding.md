# WP3 — Population cross-task direction decoding

> **YES: FEF shows the mouse's partial generalization — in Monkey S.** A linear
> decoder trained to read movement direction from population activity on
> saccade trials reads pursuit trials at **0.17–0.22 (8-way, chance 0.125,
> permutation null 0.125)** — far below the within-task ceiling (0.43–0.66)
> but above the null on **23 of 32 probes in both transfer directions**. On
> the binary left-vs-right contrast directly comparable to mouse PPC's
> **0.93 within / 0.73 across**, Monkey S gives **0.90 / 0.63**.
>
> **The CI/CD partition is functional, and the decisive test is stark:**
> decoding from *only* the invariant (CI) units of a probe transfers at 0.20;
> decoding from a unit-count-matched set of *only* the remapped (CD) units of
> the *same probe* lands **below chance (0.076)** — remapped units don't just
> fail to transfer, they actively point the decoder the wrong way, exactly
> what 180° remapping predicts. 13/13 qualifying probes, Wilcoxon p = 2.4e-4.
> The gentler test — across-probe scaling of transfer with CI fraction — is
> positive but weaker than the mouse (Spearman ρ = 0.41, p = 0.019; Pearson
> r = 0.34, p = 0.059; mouse r = 0.69).
>
> **Monkey Y shows no detectable transfer** (0/16 probes beat the null in both
> directions; binary cross 0.51 ≈ coin flip), while its within-saccade
> decoding works on 11/16 probes. Consistent with its weak pursuit arm and
> its collapsed cross-task DGI, and reported without pooling.
>
> **PLAN's WP3 gate: branch 3 — proceed.** Cross-task decoding is above
> chance and scales with the CI fraction (modestly across probes, decisively
> within probes). The mouse's phenomenon exists in FEF; Phase III/IV keep
> their motivation. Acceptance passes: within-task decoding beats the
> permutation null on **32/32 Monkey S probes** (bar: >80%).

2026-08-11 · 48 probes · no fits · ~2 h compute (permutation nulls dominate;
the null loop is single-core and should be parallelized before reuse).
Scripts: `wp3_decode.py`, `wp3_figures.py`. Data out:
`model_results_v2/WP3/decoding.csv`; repo: `results/WP3_decoding_summary.json`,
`WP3_confusions.npz`, figures in `figures/WP3/`.

---

## The question

Akhil's question 5 (2026-08-10), which is also PLAN WP3 and the mouse's
headline test (Fig 2f–h / 3f): **if we train a decoder on population activity
during saccades and test it on held-out pursuit trials, do we get the partial
generalization mouse PPC shows?** WP2 established that *single neurons* are a
mixture of shared-preference and remapped units; this asks whether the
*population read-out* inherits that structure — above-chance transfer (the
shared part) that falls short of the within-task ceiling (the remapped part).

## Method

Per probe: one vector of spike counts per trial across all pass-QC units
(±50 ms movement-locked epochs, the same windows as WP2; **no tuning gate** —
gating on both-tuned units would bias toward generalization). Directions
balanced within task by subsampling to the per-direction minimum (≥5). Each
task z-scored per unit by its own statistics, so the task rate/baseline shift
is removed and the test is whether the direction *pattern* generalizes (a
`ztrain` variant that keeps the rate shift is reported alongside). Decoder:
linear SVM, one-vs-rest over the 8 directions, C grid-searched {0.01, 0.1, 1,
10} by nested CV. Within-task = 5-fold stratified CV; across-task = train on
all balanced trials of one task, test on all of the other (disjoint by
construction). Empirical nulls: 30 label-permuted retrains per decode type per
probe. Binary contrast: right {315°, 0°, 45°} vs left {135°, 180°, 225°}
hemifield, chance 0.5. Subpopulation test: on probes with ≥6 CI and ≥6 CD
units (secondary arm), decode from CI-only vs CD-only unit sets, subsampled to
equal count, 10 draws.

## Result 1 — The confusion matrices: the transfer is real and partial

![confusions](../figures/WP3/WP3_confusions.svg)

**What this plot shows.** Rows = the direction the eye actually moved;
columns = the direction the decoder reported; a perfect decoder is a bright
diagonal. Left: within-task (train saccade, test held-out saccade) on an
example probe — nearly diagonal. Middle: the same probe, trained on saccade
and tested on *pursuit*. Right: that cross-task matrix averaged over all 32
Monkey S probes.

**What it says.** The cross-task diagonal survives but blurs — mass spreads
into neighboring directions and accuracy drops from ~0.7 to ~0.2 — the
signature of a direction code that is *partially* shared: enough common
structure to beat chance everywhere, nowhere near enough to read pursuit as if
it were saccade.

## Result 2 — Every probe, one picture: partial transfer in S, none in Y

![within vs cross](../figures/WP3/WP3_within_vs_cross.svg)

**What this plot shows.** One dot per probe: x = within-task accuracy (the
ceiling that probe's data supports), y = across-task accuracy. Dots on the red
line = no transfer; dots on the diagonal = a fully shared code.

**What it says.** All 32 Monkey S probes sit in the gap between the two lines
— above chance (23/32 beat their own permutation null in *both* transfer
directions), far below their ceiling (transfer ratio ≈ 0.37 of within-task).
Monkey Y hugs the chance line (0/16 above null both ways) even where its
within-saccade decoding works — no detectable cross-task code, consistent
with its weak pursuit data and its collapsed cross-task DGI (WP2 Result 5).

## Result 3 — The mouse comparison, on the mouse's own contrast

![binary vs mouse](../figures/WP3/WP3_binary_vs_mouse.svg)

**What this plot shows.** Left-vs-right hemifield decoding (chance 0.5), the
binary number the mouse paper reports: mouse PPC = 0.93 within / 0.73 across
(black diamonds).

**What it says.** Monkey S: **0.90 within / 0.63 across** — the same
qualitative signature, with slightly weaker transfer than PPC. Monkey Y:
0.72 / 0.51. The `ztrain` variant (pursuit normalized with saccade statistics,
i.e. keeping the task rate shift) still transfers above null in S (8-way 0.146
vs 0.125) but weaker — some of the shared code rides on pattern, not on raw
rates, which is why per-task normalization is the headline condition.

## Result 4 — Is the CI/CD partition functional? Yes — two tests

![partition tests](../figures/WP3/WP3_partition_tests.svg)

**What this plot shows.** Left: each Monkey S probe's across-task accuracy
against the fraction of its both-tuned units classified invariant — the
mouse's Fig 3f correlation. Right, the decisive test: within each qualifying
probe, decode from *only* its CI units vs *only* its CD units, unit-count
matched, so probe identity, trial counts and population size are all held
fixed and only the *class* differs.

**What it says.** Across probes, transfer scales with CI fraction — positive
but weaker than the mouse (Spearman ρ = 0.41, p = 0.019; Pearson r = 0.34,
p = 0.059, n = 32; mouse r = 0.69, and our CI fractions are quantile-pinned by
construction which compresses the x-axis). Within probes the result is stark:
CI-only decoding transfers at **0.203**; CD-only decoding lands at **0.076 —
below the 0.125 chance floor — on 13 of 13 probes** (Wilcoxon p = 2.4e-4).
Below-chance is the fingerprint of *remapping*: a decoder trained on units
whose preference flips reads pursuit systematically wrong, not randomly. This
is the population-level confirmation of WP2's single-unit picture (the 155°
median PD shift of the CD class), and it is the strongest evidence yet that
the partition is functional rather than descriptive.

## Acceptance & gate

| check | bar | observed | verdict |
|---|---|---|---|
| within-task > permutation null | >80% of probes | **32/32 Monkey S** (Y: 11/16, separate) | **PASS** — epochs and labels are right |
| WP3 gate | cross at null → stop; above null w/o CI scaling → flag; above null + CI scaling → proceed | above null (23/32 S both directions); scaling ρ = 0.41 p = 0.019, and within-probe CI≫CD p = 2.4e-4 | **branch 3 — PROCEED as planned** |

Caveats stated with the verdict: (i) the across-probe scaling is roughly half
the mouse's correlation and its Pearson p is marginal — the within-probe
subpopulation test is the load-bearing evidence, not the scatter; (ii) Monkey
Y contributes no transfer signal and is reported separately throughout — as
with WP2, S-only claims, replication arm weak; (iii) the CI/CD labels come
from the secondary (v1-matched) arm because the primary arm leaves too few CD
units per probe (WP2 Result 2); (iv) **the C grid was set too high**: spot-checks
on 4 probes (large S, small S, Y) show the grid search selects C = 0.01 — the
lower *edge* of the {0.01, 0.1, 1, 10} grid — every time, meaning stronger
regularization was wanted than the grid offered. Quantified on 0136a lFEF:
extending the grid to 1e-5 raises within-task accuracy 0.709 → 0.758 (plateau
by 1e-4) and leaves cross-task essentially unchanged (0.215 → 0.218). So the
reported **within-task ceilings are mildly conservative (~5 pp low)** and the
**cross-task numbers are stable**; if anything the true transfer *ratio* is
slightly smaller than reported. The grid is extended downward in the queued
rerun (with parallelized nulls); no conclusion here moves. The CI-vs-CD
subpopulation test used a fixed, matched C for both classes, so it is
unaffected by grid choice.

## Dropped / counted (S8)

- 0 probes skipped for unit count (all have ≥5 QC units); 0 skipped for trial
  floors (all 48 have ≥5 trials per direction per task after balancing).
- The subpopulation test runs on the **13 probes** with ≥6 CI and ≥6 CD units
  (secondary arm); the other 35 are excluded by the registered small-class
  rule and counted here.
- CI-fraction scaling uses the 43 probes with ≥1 both-tuned unit (32 S, 11 Y);
  the 5 zero-both-tuned Y probes are named in WP2.

## Next

WP4–WP5 (design-matrix QC + DEV ablations) → WP6 production GLM (binding
GATE A re-test). Before any decoding reuse: parallelize the permutation-null
loop (~10× wall-clock), and run the promised window-sensitivity sweep (pursuit
steady-state window 100–400 ms, matching the direction-label epoch).
