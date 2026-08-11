# The CI/CD readouts

Two axes, reported side by side. The first is the v1 measure, kept so every
existing result stays comparable. The second is new and is the one the coupling
analysis should be built on.

---

## 0. The mapping to the mouse

| mouse PPC | macaque FEF |
|---|---|
| **choice** (left / right) — the variable held constant across contexts | **movement direction** (8 directions) — the same 8 in both tasks |
| **context** (visual / audio) — the modality that instructs it | **task** (memory-guided saccade / step-ramp pursuit) — the mode that expresses it |
| CI neuron: choice code equally captured in both contexts | CI neuron: direction tuning preserved across tasks |
| CD neuron: choice code in one context only, or reversed | CD neuron: direction tuning in one task only, or rotated/reversed |

The essential difference: the mouse's two contexts were **behaviorally and
statistically matched** — same maze, same running, same choice, accuracy matched
at 76.1% vs 74.5% (P = 0.547). FEF's two tasks share almost nothing: different
rates, different response shapes, different trial structure, different durations.
That is the entire reason the readout has to change.

---

## 1. Legacy axis — whole-model FDE CPI

    CPI = (FDE_saccade - FDE_pursuit) / (FDE_saccade + FDE_pursuit)   in [-1, +1]

One pooled Poisson GLM per neuron, fit on both tasks together, held-out
fractional deviance explained scored separately on each task's test trials.
`|CPI| ~ 0` -> equally well captured in both -> CI. `|CPI| ~ 1` -> captured in
one only -> CD.

**What it actually measures:** *in which task is this neuron better predicted?*

**Why that is not enough here.** Predictability is a product of coding and
nuisance, and in FEF the nuisance dominates:

- **rate** — 2.1x fewer spikes in pursuit means less explainable Poisson deviance
- **shape** — a burst is easier to predict than a ramp at matched rate
- **clipping** — per-context FDE is clipped at 0, so a neuron with
  `FDE_sac = 0.004, FDE_pur = 0` scores `|CPI| = 1.0` on essentially no
  explained deviance, and one with both clipped scores `CPI = 0` and is filed
  as *invariant*

Measured consequences in v1: signed CPI **+0.21 to +0.45** (should be 0 if the
axis were symmetric), a `FDE_sac/FDE_pur` ratio of **1.48x even among neurons
with real signal in both tasks**, `r(log rate, |CPI|) = -0.394`, and
`r(log rate, coupling gain) = +0.313` — the two correlations that between them
manufacture the entire Figure-4 slope.

**Keep it, with all v1 guards:** the `either`-context gate, the `credible` /
`cd_credible` flags, the edge-artifact flag, and the quantile-matched
responsiveness threshold. Report it as the *predictability* axis, and say so.

---

## 2. New axis — direction-tuning generalization

The question the mouse actually asked was not "where is this neuron better fit?"
but **"does this neuron encode the same variable the same way in both
contexts?"** In FEF that variable is movement direction.

### 2.1 Tuning-vector generalization (DGI) — the primary readout

Reconstruct each neuron's **directional response profile separately in each
task**:

    r_sac(theta),  r_pur(theta)      theta in {0, 45, ..., 315} deg

Then the **Direction Generalization Index** is the correlation between the two
mean-centred profiles:

    DGI = corr( r_sac(theta) - mean_sac ,  r_pur(theta) - mean_pur )   in [-1, +1]

- `DGI ~ +1` — same preferred direction, same tuning shape: **context-invariant**
- `DGI ~  0` — tuning in one task only, or unrelated tuning: **context-dependent**
- `DGI ~ -1` — reversed preference: **context-dependent**, the strong form

This is the direct single-neuron analog of the mouse Fig. 2d panel, where each
neuron's selectivity index was computed per context and the question was whether
it kept its sign (SI 0.894 vs 0.877 = invariant; 0.968 vs 0.011 = one context
only; 0.834 vs -0.752 = reversed). DGI is the same comparison generalized from a
2-point contrast to the full 8-point tuning curve.

**Why this escapes the confounds.** DGI is invariant to any per-task affine
rescaling of the tuning curve. Multiply the entire pursuit profile by 0.3 — which
is roughly what the rate difference does — and DGI does not move. Add a
task-specific baseline offset — which is what `ctx_main` absorbs — and DGI does
not move. The two mechanisms that dominate the FDE-CPI are removed **by
construction**, not by post-hoc control.

### 2.2 The noise ceiling — non-negotiable

Raw DGI is bounded above by how reliably each task's tuning curve is measured. A
neuron with noisy tuning has low DGI for purely statistical reasons, and tuning
is measured *less* reliably in pursuit (fewer spikes) — which would reintroduce
the exact SNR confound the index is supposed to remove.

So DGI must be **corrected for attenuation** using within-task split-half
reliability:

Split the trials of each task into halves **within each direction** (so both
halves stay condition-balanced), then over many random splits:

    rho_sac = corr( r_sac^A(theta), r_sac^B(theta) )        same-task halves
    rho_pur = corr( r_pur^A(theta), r_pur^B(theta) )
    cross   = mean of the four OPPOSITE-half cross-task correlations
              corr(r_sac^A, r_pur^A), corr(r_sac^A, r_pur^B),
              corr(r_sac^B, r_pur^A), corr(r_sac^B, r_pur^B)

    DGI_corrected = cross / sqrt( rho_sac * rho_pur )

Numerator and denominator are both computed on **half-size** tuning curves, so
they carry the same noise level and no Spearman-Brown step-up is needed — that
symmetry is the whole reason the ratio is interpretable. Correlations are
averaged across splits in Fisher-z space (averaging raw r biases toward zero).

Report `rho_sac`, `rho_pur`, and both raw and corrected DGI. Exclude neurons
whose reliability in either task is below a floor (start at 0.2) — below that the
correction divides by noise and DGI_corrected explodes. **This gate replaces the
`credible` gate of v1 and does the same job on a scale-free quantity.**

Do **not** clip `DGI_corrected` at 1. Values slightly above 1 occur when a
reliability sits near the floor, and clipping them would pile artifacts up at the
invariant pole — the mirror image of the v1 bug in which units with both FDEs
clipped to 0 scored `CPI = 0` and were filed as context-invariant.

Implemented and tested in [`fef/readout/tuning.py`](../fef/readout/tuning.py)
(`dgi_with_noise_ceiling`). The test suite's central case: identical tuning in
both tasks but 8x fewer spikes in one — raw DGI falls to 0.78 through pursuit
noise alone, corrected DGI returns to 0.89.

### 2.3 How to build the tuning curves — two independent routes

**(a) Model-free (primary; no GLM required).**
Mean spike count per direction within the task's canonical epoch — Noneman's
epochs: visual [50, 150] ms after target onset, saccade [-50, +50] ms around
saccade onset, pursuit [-50, +50] ms around pursuit onset. Split-halves come from
splitting trials. This route is cheap, transparent, uses the collaborators' own
epoch definitions, and is a positive control for route (b).

For pursuit, `theta` must be the **ramp/movement direction, not the step
direction** — on backward-step trials the target *appears* at `angle + 180`.

**(b) Model-based (from the fitted GLM).**
Hold every non-directional predictor at its task-conditional mean, sweep the
direction harmonics over the 8 directions, and evaluate `exp(eta)` to get a
predicted tuning curve per task. This one benefits from the GLM having removed
eye kinematics, catch-up saccades, and reward — so it estimates *direction tuning
given everything else*, which is the stronger claim. Its split-halves come from
CV folds.

If (a) and (b) disagree materially, the design is absorbing direction into some
other group and the design is wrong. **Run both; the agreement is a design QC
check, not a formality.**

### 2.4 Companion statistics (cheap, worth reporting)

| statistic | definition | why |
|---|---|---|
| **PD shift** | angle between the circular-mean direction vectors of the two tasks, wrapped to [0, 180] | interpretable in degrees; separates "rotated" from "untuned" |
| **SI per task** | Noneman eq. 2, `abs(sum R e^{i2theta}) / sum R` | lets us quote our neurons on the collaborators' own axis |
| **tuning depth ratio** | `(max-min)_pur / (max-min)_sac` | the gain change DGI is deliberately blind to — report it separately so nothing is hidden |

---

## 3. Bridge axis — direction-encoding lesion CPI

The statistic that connects the two, and the one to use if a
**deviance-based** number is wanted that is not confounded by fit quality.

Refit the GLM with all direction-carrying groups removed, and measure the drop
in held-out FDE **within each task, normalized by that task's full-model FDE**:

    DirFrac_task = ( FDE_full,task - FDE_nodir,task ) / FDE_full,task

    CPI_dir = ( DirFrac_sac - DirFrac_pur ) / ( DirFrac_sac + DirFrac_pur )

`DirFrac` asks *what fraction of the deviance this model explains in task T is
directional* — not *how much* deviance it explains. The global sac-over-pur fit
asymmetry appears in numerator and denominator alike and divides out. This is the
v1 CPI with the confounding term cancelled, and it is directly comparable to the
mouse's leave-one-group-out encoding profile (Fig. 3h-j).

---

## 4. Population test that has never been run on FEF

The mouse's headline claim — *partial* generalization — came from a **population
decoder** trained in one context and tested in the other (within 0.93/0.91,
across 0.73/0.73, chance 0.50). Nothing equivalent exists for FEF.

Run it: decode direction from the simultaneously recorded population, within task
vs across task, on direction-balanced trials, per probe.

- **above chance across tasks** rules out the fully context-dependent extreme
- **below within-task** rules out the fully abstract extreme
- the gap is the quantity the CI/CD partition then has to explain

Then the mouse's Fig. 3f test: decode from CI-only vs CD-only subpopulations and
check that cross-task transfer scales with the CI fraction. **This is the test
that makes the single-neuron partition functionally meaningful rather than
descriptive**, and in the mouse it was the decisive one
(`r = 0.693, P < 0.001` across-context accuracy vs CI fraction; CD fraction n.s.).

Caveats: use ramp direction for pursuit; balance trials across direction so the
decoder cannot exploit frequency imbalance; match unit counts between the CI and
CD subpopulations when comparing them.

---

## 5. What to expect, and what each outcome means

| DGI_corrected distribution | reading |
|---|---|
| unimodal near +1 | FEF direction code is abstract across oculomotor mode — *more* invariant than PPC |
| centred near 0 with a positive tail | mixture of CI and CD, mouse-like |
| bimodal at 0 and +1 | two structurally distinct populations, stronger than the mouse's graded picture |
| broad, incl. negative | genuine reversal — FEFsac vs FEFsem subpopulations with opposite tuning |

Given Noneman's central finding (**pervasive** mixed selectivity across visual /
saccade / pursuit epochs, VSP centroid displaced only slightly from the
simplex centroid toward the saccade vertex, mean VSP = [0.306, 0.383, 0.310]),
the prior expectation is a **broad mixture** — which is the interesting case, and
the one that makes the coupling question worth asking.

**The first thing to plot: DGI_corrected against v1 CPI.** If they agree, v1's
asymmetry was cosmetic and everything already computed stands. If they dissociate
— which the rate analysis predicts — DGI is the axis and the coupling result has
to be recomputed on it.
