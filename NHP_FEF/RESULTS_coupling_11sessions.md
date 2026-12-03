# Does macaque FEF replicate the mouse-PPC coupling result?

**11 sessions · 22 probes · 40 ms bins · 204-predictor design · seed 0 · 2026-07-25**

Figures: `figures/coupling_11sess_40ms/`. Data:
`model_results/all_sessions_{cpi_units,coupling}.csv` (server).

---

## The question

In mouse PPC, adding population-coupling predictors helps **context-INVARIANT**
neurons more than context-DEPENDENT ones: `r(|CPI|, coupling gain) ≈ −0.27`.
Does FEF do the same, with saccade/pursuit as the two contexts?

`CPI = (FDE_sac − FDE_pur)/(FDE_sac + FDE_pur)`; gain = mean over tasks of
`FDE_coupling − FDE_base`, from a base and a coupling fit sharing one CV split.

## Method, and what changed since the last round

This run is on the **full 11 sessions** (previous: 5) at **40 ms** with the
rebuilt design (`DESIGN_MATRIX.md` §3a–3c): both pursuit step directions,
pooled repeated task blocks, and the `stim_offset` / `jump` / `catchup_direction`
groups. Two sessions (0146a, 0147a) are in the analysis for the first time — they
could not be read until the MCOS loader was fixed (`VARIABLES.md` §7).

---

## Result 1 — the raw slope is negative, and now significant

| level | statistic | value |
|---|---|---|
| pooled (n=2186 gated) | Pearson r | **−0.069** (p=0.0013) |
| pooled | Spearman | −0.142 |
| lFEF (n=1020) | Pearson r | −0.089 (p=0.0043) |
| rFEF (n=1166) | Pearson r | −0.043 (p=0.15, n.s.) |
| **session-level (22 probes)** | **mean r** | **−0.126 ± 0.039 SEM**, 16/22 negative, Wilcoxon **p=0.0066** |

This is a genuine change from the 5-session round, where the session-level slope
was −0.111 ± 0.073, 7/10 negative, **p=0.275 (n.s.)**. With 22 probes the raw
effect is real and in the mouse's direction, at roughly half the mouse magnitude.

Raw CI-vs-CD gap: CI gain +0.0495 (n=227) vs CD +0.0385 (n=1224), **+0.0110,
MWU p=6.5e-06** — the mouse's qualitative claim.

`fig1_gain_vs_cpi`

## Result 2 — but it is a firing-rate artifact

Rate correlates strongly with **both** variables, in opposite directions:

| | Pearson | Spearman |
|---|---|---|
| log rate vs \|CPI\| | **−0.394** (p=3e-82) | −0.340 |
| log rate vs gain | **+0.313** (p=7e-51) | +0.303 |

Low-rate units look context-dependent (with few spikes, one task's FDE collapses
to ~0 and \|CPI\| saturates near 1) *and* gain little from coupling (there is
little signal to add to). That alone manufactures a negative \|CPI\|-gain slope.

The decile table shows it directly — gain is **flat** across the first eight
\|CPI\| deciles and only falls in the top two, which are exactly where rate
collapses:

| \|CPI\| decile | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | **8** | **9** |
|---|---|---|---|---|---|---|---|---|---|---|
| median \|CPI\| | 0.05 | 0.15 | 0.23 | 0.32 | 0.41 | 0.51 | 0.63 | 0.76 | 0.95 | 1.00 |
| mean gain | .0496 | .0432 | .0393 | .0398 | .0377 | .0408 | .0437 | .0383 | .0373 | .0331 |
| median log rate | 1.00 | 1.01 | 0.95 | 0.95 | 0.94 | 0.91 | 0.94 | 0.84 | **0.46** | **0.22** |

`fig2_rate_confound`

## Result 3 — four independent controls, one answer

| control | result |
|---|---|
| **partial r \| log rate** (pooled) | **+0.063** (p=0.0033) — flips *positive* |
| **rate-matched CI vs CD** (nearest-neighbour on log rate, 227 pairs) | gap +0.0110 → **+0.0033, p=0.18 n.s.** (rate explains ~70 %) |
| **within-rate-decile slope** (stratify rather than regress) | mean r **+0.046 ± 0.031**, only 3/10 deciles negative |
| **credible units only** (both per-task FDE > 0.02, n=1683) | Pearson **−0.024, p=0.33 n.s.**; partial +0.015 (p=0.53) |
| **session-level, partialled** | **−0.012 ± 0.033**, 11/22 negative, **p=0.73** |

`fig3_controls`, `fig4_credible`

The last two matter most. Restricting to units with real signal in *both* tasks
— dropping the 409/2357 whose \|CPI\| rests on a per-task FDE clipped at zero —
removes the effect entirely, without any rate modelling at all. And the
session-level slope, the statistic that treats probes rather than neurons as the
sample, goes from −0.126 (p=0.0066) to −0.012 (p=0.73).

---

## Answer to Q1 (the slope)

**The graded \|CPI\|-vs-gain slope does not replicate.** The −0.126 session-level
slope is in the right direction and is statistically significant, but it is
produced by low-firing-rate units whose \|CPI\| is saturated by a clipped
per-task FDE. Every control — regression-based, matching-based,
stratification-based, and subset-based — reduces it to zero or reverses it.

**But see Part 2 below: the subpopulation-structure test DOES replicate.** These
are different claims and they come apart cleanly — FEF has class-structured
coupling without a class-graded coupling magnitude.

This is a stronger negative than the 5-session round, which could be dismissed as
underpowered. Here the raw effect is significant and *still* fully explained, so
the null is now positively supported rather than merely un-rejected.

### Confidence and caveats

- **Not a modelling-quality artifact of the kind previously feared.** The design
  was rebuilt from a complete variable inventory before this run, and the
  additions were validated by ablation on 4 probes.
- **But the pursuit fit remains the weak half.** Among units with signal in both
  tasks, FDE_sac 0.144 vs FDE_pur 0.098 (**1.48×**, p=1.3e-79) — essentially the
  1.49× measured before the design work. Coupling gain is a difference of two
  FDEs, so its pursuit half is noisier. This does not create the rate confound,
  but it does limit sensitivity.
- **Four or five probes contribute mostly noise**: 0141a lFEF (3.3 % gated),
  0140a rFEF (5.0 %), 0141a rFEF (5.6 %), 0147a lFEF (FDE_pur 0.016, ratio 4.26).
  0147a is also 0.89 time-confounded between task and session time.
- **Seed 0 only.** The RNN work found this slope noise-dominated across seeds;
  the handoff's rule was multi-seed only if seed 0 showed a clear negative. It
  does not survive controls, so multi-seed is not the priority — but the raw
  session-level figure should be seed-averaged before it is quoted anywhere.

### What would change the answer

1. **Unit QC.** A proper per-unit quality gate (the sorting metrics are *not* in
   the files — `S.protocol.quality_metrics` stores only settings) would remove
   the low-rate saturated units that generate the artifact, rather than
   controlling for them after the fact.
2. **A rate-matched design from the start**, rather than post-hoc matching.
3. **The CI/CD subpopulation model** (`GLM_all_ctx_cpl_subpop`), which the mouse
   Figure 4b uses and which has never been run on FEF.

---

# Part 2 — CI/CD subpopulation coupling (leakage-free LOO)

**19 probes · 564 targets · 2026-07-25.** Figures:
`figures/subpop_loo_11sess/`. Model: [`nhp/subpop_loo.py`](nhp/subpop_loo.py),
port of `models/unisensory/GLM_subpop_coupling_loo.py`.

## The question

Different from Q1. Not "do CI neurons couple *more*?" but "do neurons couple
preferentially **within their class**?" The test is the 2×2 matrix of mean
coupling gain, source population × target class, with every target excluded from
its own class's PCA (leave-one-out — the shared design leaks, because a neuron is
~1/n of its own class's PCs).

The decisive statistic is **within-target**: for one neuron, holding its identity,
firing rate and base fit fixed, does it gain more from its own class's population
or the other's? Only the source changes.

## Two FEF-specific requirements

1. **Class thresholds.** Coupling needs a simultaneously-recorded population, so
   class sizes are per probe. At the coupling-gap thresholds (0.10/0.40) the
   median probe has only 10 CI units and 5 probes have <6 — too few for a 5-PC
   source. Used `CI_THRESH`/`CD_THRESH` (0.33/0.67): median 34 CI / 30 CD,
   19 probes usable.
2. **Source matching.** CI and CD populations differ in size *and* firing rate,
   and PCs from a bigger, better-measured population predict everyone better —
   which mimics a backbone. The matched arm subsamples the larger source to the
   smaller one's size and rate distribution.

A balancing bug had to be fixed first: `subpop_coupling_gain_loo` called
`fit_glm_single_session` without balancing kwargs, defaulting to
`balance_key='choice'`, `equalize_contexts=False`, while the base FDE being
subtracted came from `trial_type` + `equalize_contexts=True`. Gain is a
difference of two held-out FDEs, so that would have differenced fits scored on
different test sets. Added a `fit_kwargs` passthrough (defaults preserve the
mouse/RNN callers' behaviour).

## Result — a double dissociation, and matching STRENGTHENS it

Source-matched block matrix (mean gain):

|  | source CI | source CD |
|---|---|---|
| **CI targets** | **+0.0185** | +0.0101 |
| **CD targets** | +0.0394 | **+0.0440** |

Own-class preference (own − other), paired within target:

| | unmatched | **source-matched** |
|---|---|---|
| CI targets | +0.0107, 18/19 probes, p=9.5e-05 | **+0.0082, 17/19, p=1.9e-05** |
| CD targets | +0.0029, 11/19, p=0.23 **n.s.** | **+0.0045, 14/19, p=0.029** |
| interaction | p=4.8e-05 (asymmetric) | p=0.11 (symmetric) |

Matching was expected to *kill* the CI effect; instead it rescued the CD half.
The mechanism is visible in the unmatched arm: `r(CI-source size advantage,
CI preference) = +0.482, p=0.037`. Whichever source was larger had its column
inflated — inflating one diagonal and deflating the other. Equalising size and
rate corrects both, and a symmetric double dissociation appears.

## Robustness

| check | CI targets | CD targets |
|---|---|---|
| leave-one-probe-out (max p) | 3.8e-05 | 0.048 |
| within-target pref vs target log rate | r=+0.096, p=0.11 | r=+0.001, p=0.99 |
| well-fit targets only (base FDE>0.1) | +0.0088, p=5e-14 | +0.0053, p=7e-07 |
| lFEF | +0.0085, 8/9 probes | +0.0038, 6/9 |
| rFEF | +0.0080, 9/10 probes | +0.0052, 8/10 |

The within-target design controls firing rate **by construction** — the target is
the same neuron in both conditions — which is exactly what Part 1's slope test
could not do. That is the main reason to trust this result and not that one.

Note the LOO makes the own-class source one neuron smaller than the other-class
source (the target is excluded only from its own class). That biases *against*
the observed effect, so the estimates are conservative.

## Answer to Q2

**FEF replicates the mouse-PPC backbone/periphery structure.** Neurons couple
preferentially within their context class: CI→CI exceeds CD→CI (17/19 probes),
and CD→CD exceeds CI→CD (14/19 probes), under a leakage-free leave-one-out test
with source populations matched on size and firing rate.

The CI half is solid (jackknife max p 3.8e-05). **The CD half is real but
marginal** (jackknife max p 0.048, one strong negative outlier at 0160a rFEF,
−0.0338) — it should not be quoted without that caveat, and it is the half worth
adding probes or seeds to.

## How Parts 1 and 2 fit together

They are not in conflict. Part 1 asks whether coupling *magnitude* grades with
\|CPI\|; Part 2 asks whether coupling is *class-structured*. FEF says no to the
first and yes to the second: neurons preferentially couple within their context
class, but context-invariant neurons do not receive more total coupling than
context-dependent ones once firing rate is controlled.

That is a coherent position, and it is a stronger claim than either part alone,
because the two tests fail and succeed for principled reasons — the graded test
is confounded by a rate-vs-\|CPI\| relationship it cannot escape, while the
structural test holds the target fixed and so escapes it by design.
