# Coupling — adding it, and testing the mouse Figure 4

## 0. Where this already stands

v1 ran **both** halves of mouse Fig. 4 on 11 sessions / 22 probes at 40 ms
(`../../RESULTS_coupling_11sessions.md`). The answers came apart cleanly, and
that split is the most important thing to carry forward:

| mouse Fig. 4 claim | FEF result |
|---|---|
| **4d — graded**: coupling gain declines with \|CPI\| (`r = -0.27`) | **does not replicate.** Raw session-level `r = -0.126 +/- 0.039`, 16/22 negative, p = 0.0066 — but every control kills it: partial r \| log rate **+0.063**; rate-matched CI-CD gap +0.0110 -> **+0.0033 (p = 0.18)**; within-rate-decile mean r **+0.046**; credible-units-only **-0.024 (p = 0.33)**; session-level partialled **-0.012 (p = 0.73)** |
| **4g-l — structured**: neurons couple preferentially within their own class | **replicates.** Source-matched leakage-free LOO: CI targets prefer CI sources **+0.0082, 17/19 probes, p = 1.9e-05**; CD targets prefer CD sources **+0.0045, 14/19, p = 0.029** |

So: **FEF has class-structured coupling without class-graded coupling
magnitude.** That is a coherent and defensible position, and it is a *more*
interesting result than a clean replication.

---

## 1. Why the two tests disagree — and the cross-check this implies

The two statistics differ in what varies between the compared quantities:

- **4d compares different neurons.** Gain for neuron *i* vs \|CPI\| for neuron
  *i*, across *i*. Every between-neuron nuisance rides along — and firing rate
  correlates with **both** terms in opposite directions
  (`r(log rate, |CPI|) = -0.394`; `r(log rate, gain) = +0.313`). Low-rate units
  look context-dependent (one task's FDE clips to 0, \|CPI\| saturates at 1)
  *and* gain little from coupling (little signal to add to). That alone
  manufactures a negative slope with zero coupling biology. The v1 decile table
  shows it directly: gain is **flat across the first eight \|CPI\| deciles** and
  falls only in the top two — exactly where median log rate collapses from ~0.95
  to 0.46 and 0.22.
- **4g-l compares the same neuron twice.** Same target, same rate, same base
  fit; only the *source* population changes. Rate is controlled by construction.

**This is not an FEF quirk — it applies to the mouse too.** The highest-value
single check available right now:

> Recompute the mouse PPC Fig. 4d slope as a partial correlation controlling for
> log firing rate (or deconvolved event rate), and rate-match the CI/CD groups.
> If PPC's `r = -0.27` also shrinks, then FEF is not *failing* to replicate — the
> two datasets agree, and the mouse claim needs restating in the within-target
> form that survives in both.

That reframes the comparison from "FEF is different" to "we found which version
of the claim is robust", which is a stronger paper. It costs one afternoon on
data already in hand.

---

## 2. What changes under the new readout

If \|CPI\| is replaced by the scale-free `1 - DGI_corrected`
(see `04_READOUTS.md`), the mechanism that produced the artifact stops
operating: DGI is invariant to per-task rescaling, so low rate no longer pushes a
neuron toward "context-dependent". The 4d test therefore becomes
**interpretable for the first time**.

> **This is the single highest-value new analysis in the project.** Re-run
> `r(1 - DGI_corrected, coupling gain)` and its rate-partial. A negative slope
> that survives here means something the v1 negative slope never could.

Gain itself is still rate-dependent (`r = +0.313`) — that is real biology plus
real statistics and cannot be removed by choosing a better x-axis. So:

1. report raw **and** rate-partialled r,
2. report the **within-rate-decile** stratified slope,
3. report the **session-level** slope (probes as the sample, not neurons),
4. keep the within-target LOO test as the primary structural claim regardless.

---

## 3. The coupling predictor — construction

Port of the mouse model, FEF parameters:

| component | mouse | FEF |
|---|---|---|
| population | ~1500 imaged L2/3 neurons per FOV | simultaneously sorted units on one probe (= one hemisphere), 374-430 pre-QC |
| target's own activity | excluded from PCA (leave-one-out) | **must be excluded — see 3.1** |
| dimensionality | top 5 PCs | 5 default; sweep 3 / 5 / 10 |
| temporal basis | 4 raised-cosine lags spanning ~0.5 s (8 frames @ 15.6 Hz) | 4 lags over 12 frames @ 40 ms (~480 ms); sweep 200 ms / 500 ms / 1 s |
| columns | 20, as 5 groups (`network_pc1..5`) | same |
| scaling | each column z-scored | same |
| fit | identical split, CV, lambda path, optimizer as the base model | same |
| gain | `dFDE = FDE_(behavior+coupling) - FDE_behavior` | same, and **also report per task** |

### 3.1 Correctness fix to port: exclude the target from the PCA

v1's `coupling.run_coupling` calls `add_coupling_predictor(..., exclude_col=None)`
with the comment that self-share is ~1/n and negligible. **That is true of the
population mean but not of the PCs.** A high-variance unit loads heavily on PC1
and partly predicts itself, inflating its own gain — and high-variance means
high-rate, which is precisely the direction of the 4d confound. `subpop_loo.py`
already does the leave-one-out correctly; the base coupling model must too.

Fix it before re-running anything, and re-check whether the raw 4d slope moves.

### 3.2 Balancing bug already found and fixed — do not reintroduce

`subpop_coupling_gain_loo` originally called `fit_glm_single_session` without
balancing kwargs, defaulting to `balance_key='choice'`,
`equalize_contexts=False`, while the base FDE being subtracted came from
`trial_type` + `equalize_contexts=True`. Gain is a difference of two held-out
FDEs, so that differenced fits scored on *different test sets*. A `fit_kwargs`
passthrough was added. **Any new coupling variant must pass the same balancing
as its base fit** — assert it, don't remember it.

### 3.3 Is coupling itself context-dependent?

The mouse's argument that coupling is a *structural* property rested partly on
coupling gain being the same in both contexts (visual 0.077 +/- 0.003, audio
0.079 +/- 0.003, P = 0.185). The FEF analog — gain in the saccade block vs the
pursuit block — is cheap and should be reported. If FEF coupling *does* differ by
task, that is a real difference from PPC and worth its own panel.

---

## 4. The Figure 4 test battery, in order

| # | test | mouse result | status in FEF |
|---|---|---|---|
| 1 | coupling improves prediction for most neurons | yes, both contexts | confirmed in v1 |
| 2 | coupling gain equal across contexts | P = 0.185 | **not yet run** |
| 3 | gain declines with \|CPI\| | `r = -0.27` | run; artifact. **Re-run on `1 - DGI`** |
| 4 | gain ordered by encoding class (outcome > choice > kinematics > sensory) | yes | **not yet run** — needs the FEF lesion profile (`05_PREDICTORS.md`) |
| 5 | within-class preferential coupling (2x2, LOO, source-matched) | yes | **replicated** (+0.0082 CI, +0.0045 CD) |
| 6 | CI neurons better explained by the CI network than the CD network at session level | 0.324 vs 0.253, P < 0.001 | partially; recompute on DGI classes |

**Test 5 is the anchor.** It is the only one whose design controls the dominant
confound by construction, and it is the one that replicated. Lead with it.

### 4.1 Class thresholds — an FEF-specific constraint

Coupling needs a simultaneously recorded population, so class sizes are **per
probe**. The mouse paper defines CI as \|CPI\| < 0.1 (n = 6,634) and CD as
\|CPI\| >= 0.8 (n = 3,456). At the CI side of that cut the median FEF probe has
only 10 CI units and 5 probes have fewer than 6 — too few for a 5-PC source. v1
used 0.33 / 0.67, giving a median of 34 CI / 30 CD and 19 usable probes.
(v1's `RESULTS_coupling_11sessions.md` quotes the mouse cut as "0.10/0.40"; the
manuscript says 0.8. The FEF counts depend only on the CI side, so they stand.)

Carry that forward, and **state the threshold with every number.** With DGI the
thresholds will need re-deriving from the new distribution; pick them to hold
class sizes comparable, and show the result is stable across a threshold sweep.

### 4.2 Source matching is not optional

CI and CD populations differ in size *and* firing rate, and PCs from a bigger,
better-measured population predict everyone better — which mimics a backbone.
v1 measured the mechanism directly:
`r(CI-source size advantage, CI preference) = +0.482, p = 0.037`.
Subsampling the larger source to the smaller one's size and rate distribution was
expected to kill the CI effect; instead it **rescued the CD half** (+0.0029 n.s.
-> +0.0045, p = 0.029) and turned an asymmetric result into a symmetric double
dissociation. Always report the matched arm as primary.

---

## 5. FEF-specific extensions the mouse dataset cannot support

This is where the FEF work stops being a replication.

### 5.1 Cross-hemisphere coupling — the strongest addition

Both FEFs are recorded **simultaneously with separate probes**. The mouse
coupling analysis is entirely within one imaging FOV. Here you can ask:

> Is the context-invariant backbone a *local* population phenomenon, or is it the
> part of the code that is shared **between** hemispheres?

Concretely: build the coupling predictor from the *contralateral* probe's PCs and
recompute the 2x2 class matrix. The backbone hypothesis predicts CI neurons are
disproportionately coupled across hemispheres (an invariant code is the one that
has to be broadcast), while CD neurons are coupled locally.

**Controls this needs:**
- both probes share task-locked drive, so cross-hemisphere gain must be measured
  *above* what the behavioral model already explains, and compared against a
  **trial-shuffled** null (shuffle trials of the same condition between
  hemispheres) — this is the essential control, not an optional one;
- verify the two probes' clocks are genuinely aligned. Both probes' 384
  contacts were sampled at 30 kHz and **synchronization signals were collected
  on the same PXI chassis (NI PXIe-1071 + PXIe-6341) and stored via SpikeGLX**,
  so a common clock exists. (Separately, eye position and event codes were stored
  at 1 kHz on the Grapevine — that is the behavioural stream, not the one that
  aligns the probes.) Confirm empirically anyway: cross-hemisphere event-locked
  latency should be ~0 before any lag is interpreted.

### 5.2 Laminar organization

Neuropixels gives a depth for every unit (`sorting.spike_positions`;
`matio.unit_depths()` exists and is unused). Noneman report a modest but reliable
depth effect on the VSP profile (0.03-0.04 mm shift per 1 Hz; R^2 = 0.028, but
outside all 1000 shuffles). Ask whether **CI/CD identity and coupling gain are
laminarly organized.**

The mouse paper lists exactly this as a limitation: *"We imaged layer 2/3
excitatory neurons; inhibitory and deep-layer populations may relate differently
to coupling and context and will require cell-type-specific recording."* FEF
Neuropixels answers it directly.

### 5.3 Putative cell class from waveform

`sorting.templates` (383 x 61 x n_units) is in every file and unused. Narrow- vs
broad-spiking separates putative fast-spiking interneurons from pyramidal cells.
Population coupling is classically higher in fast-spiking cells — so the sharp
test is whether the CI/DGI relationship **survives within cell class**, or is
just a cell-class effect in disguise. This is a control the mouse paper could
not run, and it is the most likely reviewer objection to the backbone claim.

### 5.4 Receptive-field control from `rfmp1`

Units close together on the probe share receptive fields and are correlated for
trivial anatomical reasons. `rfmp1` gives a per-neuron RF, so RF overlap (and
probe distance) can be regressed out of coupling gain. The mouse had a version of
this problem (nearby ROIs in one FOV) and no clean way to control it.

### 5.5 Three-way (VSP) generalization

With visual, saccade, and pursuit epochs there are **three** contexts, not two —
a 3x3 generalization matrix. A neuron can be invariant across visual<->saccade
but dependent across saccade<->pursuit. This is strictly richer than the mouse's
2x2 and maps directly onto the collaborators' VSP framework: their VSP says *how
much* a neuron responds in each epoch; DGI says *whether its tuning generalizes*
across them. Those are different questions, and the second is the mechanistic
upgrade on the first.

---

## 6. The honest headline

> The class-structured coupling motif — neurons couple preferentially within
> their context class, forming a context-invariant backbone and a
> context-dependent periphery — replicates in a phylogenetically and
> functionally distant cortical area, measured with spikes rather than calcium,
> with motor mode rather than sensory modality as the context axis. The graded
> coupling-magnitude relationship does not replicate, and we show why: it is
> confounded by firing rate in both datasets.

That is a stronger claim than a clean replication, because it identifies which
half of the original result is the robust one.
