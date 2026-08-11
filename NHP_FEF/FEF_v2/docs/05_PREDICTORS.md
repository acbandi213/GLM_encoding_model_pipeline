# The v2 design matrix

Starting point: the v1 design — **204 predictors, 16 groups, full rank,
condition number 77.4, max \|r\| with the task indicator 0.299**. That design was
built from a complete variable inventory and every non-obvious inclusion was
decided by ablation on 4 probes, not by plausibility. It is a good design and
most of it carries over unchanged.

The changes below are (i) the one structural change the new readout requires,
and (ii) a short list of things the inventory flagged as available and never
acted on, now testable at 26 sessions rather than 4 probes.

---

## 1. Design principles (carried from v1 — do not relax these)

**Symmetric budget, not identical columns.** Each task gets its
physiologically-appropriate predictors and neither is starved — exactly as the
mouse gives `visual_stim` a matched `audio_stim`, each zero in the other context.
Saccade-exclusive: `go` (4) + `delay` (1). Pursuit-exclusive: `jump` (6). Before
v1 pursuit had *no* exclusive group, which was the original motivation for
`SHARED_PREDICTORS_ONLY`.

**No predictor may alias the task indicator.** CPI and `DirFrac` are read from
the difference between tasks; a predictor correlated with task identity steals
that variance. Guarded by `test_no_predictor_aliases_context`; current max
\|r\| = 0.299. Any variable defined in only one task, or with different levels per
task, must be **centered within its own task** (`_center_nuisance_within_task`) —
this took `delay_boxcar` from 0.606 to 0.000.

**Group lasso + smoothness prior.** Groups are penalized as units
(`lambda * sum_g sqrt(p_g) ||w_g||_2`), plus a second-difference penalty on the
basis weights within each group (`alpha = 0.1`) so tuning curves stay smooth.
Retained because it is what makes leave-one-group-out lesion profiles readable.

**Bases.** Raised cosines, `b_k(u) = [0.5 cos(2 pi (u - c_k)/w_k) + 0.5]`
windowed to `|u - c_k| < w_k/2`, evenly spaced with adjacent bumps overlapping at
half height. Causal (forward-in-time) for event-locked groups.

---

## 2. Groups

Marked **[new]** or **[changed]** relative to v1.

| # | group | cols | scope | models |
|---|---|---|---|---|
| 1 | `target` | 6 | shared | visual response, kernels after target onset |
| 2 | `movement` | 6 | shared | saccade / pursuit-onset motor kernels |
| 3 | `stim_offset` | 4 | shared | `TARG_OFF` (sac) / `PURSUIT_TARG_OFF` (pur) |
| 4 | `go` | 4 | saccade | go cue = FP offset |
| 5 | `delay` | 1 | saccade | memory-period boxcar, within-task centered |
| 6 | `jump` | 6 | pursuit | step direction x target-onset kernels |
| 7 | `reward` | 4 | shared | reward-locked kernels |
| 8 | **`direction_shared`** **[changed]** | 48 | shared | task-**averaged** direction tuning: `[cos t, sin t, cos 2t, sin 2t]` x (target + movement kernels) |
| 9 | **`direction_diff`** **[changed]** | 48 | shared | task-**contrast** direction tuning (same harmonics x kernels, signed +1 saccade / -1 pursuit) |
| 10 | `sustained` | 8 | shared | long basis over the whole trial (covers the pursuit ramp) |
| 11 | `sustained_direction` | 32 | shared | direction harmonics x sustained kernels |
| 12 | `catchup_saccade` | 6 | shared | multi-event kernels summed over every non-primary saccade |
| 13 | `catchup_direction` | 12 | shared | those kernels weighted by each saccade's own executed direction |
| 14 | **`catchup_amplitude`** **[new]** | 6 | shared | those kernels weighted by each saccade's amplitude |
| 15 | `eye_position` | 10 | shared | h, v x 5 lags |
| 16 | `eye_velocity` | 20 | shared | \|speed\|, \|accel\|, signed vx, vy x 5 lags |
| 17 | **`magnitude`** **[changed: on]** | 12 | shared | target eccentricity (10/20 deg, sac) / target speed (10/20 deg/s, pur), standardized within task |
| 18 | **`pupil`** **[new]** | 5 | shared | pupil diameter x 5 lags, centered within task |
| 19 | `context` | 13 | shared | task indicator `ctx_main` + task x (target, movement) kernels |

**Total ~251 columns**, up from v1's 204. Groups 8+9 replace v1's `direction`
(48, 4 harmonics x 12 kernels) + `context_direction` (24, task x 4 harmonics x
the 6 *movement* kernels only) with 48 + 48 = **96** — a genuine **+24 column**
increase, not a free reparameterization.

The extra capacity buys exactly what the readout needs: v1's task interaction ran
on the movement kernels only, so per-task **target-locked** direction tuning — the
visual-epoch tuning — was not recoverable. `direction_diff` extends the
interaction to the target kernels too. The remaining growth is `magnitude` (12,
off in v1), `pupil` (5) and `catchup_amplitude` (6).

**Consequence: v1's QC numbers do not carry over.** Full rank, condition number
(v1: 77.4) and max \|r\| with `ctx_main` (v1: 0.299) must all be **re-measured**
at 251 columns before fitting, not assumed. §7.

---

## 3. The one structural change: direction reparameterization

### Why

v1 had `direction` (task-averaged tuning) and `context_direction` (task x
direction interaction, but only on the *movement* kernels). The new readout needs
the **full per-task direction tuning** to be recoverable from the weights, on
both the target-locked and movement-locked kernels.

### What

Replace with a **shared / difference** parameterization on the same kernel set:

    w_saccade(theta) = w_shared(theta) + w_diff(theta)
    w_pursuit(theta) = w_shared(theta) - w_diff(theta)

This spans exactly the same space as two task-specific direction groups, so it is
a reparameterization, not a capacity change. Both per-task tuning curves are
recovered in closed form.

### The bias this introduces, and how it is handled

Under a group lasso, `direction_shared` and `direction_diff` receive separate
penalty budgets. Shrinking `direction_diff` to zero is the cheapest way to fit a
weakly-tuned neuron, so **this parameterization has a prior toward invariance.**
Two task-specific groups (`direction_sac`, `direction_pur`) have the opposite
bias: neither borrows strength, so a noisy neuron looks context-dependent.

There is no unbiased choice. So:

1. **The primary DGI is computed model-free** (epoch mean rates per direction),
   which has no parameterization at all — see `04_READOUTS.md` §2.3a.
2. **Fit both parameterizations** and report the model-based DGI under each. If
   the model-based DGI moves materially between them, say so and lead with the
   model-free number.
3. The `direction_diff` lesion `dFDE` is a *convenient*, not a *primary*,
   context-dependence statistic, precisely because of this bias.

---

## 4. New / reactivated predictors, with the evidence standard

| group | why now | test before adopting |
|---|---|---|
| **`magnitude`** (eccentricity / speed) | v1 measured +0.00045 mean, significant on 1/4 probes, and called it *underpowered rather than null*. FEF is amplitude-tuned as well as direction-tuned, the two eccentricities are perfectly balanced within every direction, and Monkey S has both while Monkey Y has one — so it is also a **monkey-difference control** | ablation on >=8 probes across both monkeys; adopt if positive in >=6 |
| **`pupil`** | 1 ms resolution, in every file, never read. Arousal/effort is the standard slow covariate and FEF is strongly arousal-modulated | measure \|r\| with `ctx_main` first (expect a task offset -> center within task), then ablate |
| **`catchup_amplitude`** | v1 added catch-up *direction* and it was positive on 4/4 probes. Amplitude is the other half and is large in pursuit (median 1.34 deg, p90 9.5 deg) | ablation; adopt on the same 4/4-style standard |

### Deliberately still out

- **`retinal_slip`, `target_velocity`** — pre-gate ablation gave +0.0003 and
  -0.0003; re-tested on clean gated data (0136a rFEF, pursuit-rich) the
  conclusion held, at +0.0008 on the tuned subset. Any two of
  {eye, target, slip} span the third, and eye velocity already carries target
  motion during tracking (`target_velocity` is 0.86-collinear with it).
- **`drift`** — the basis is 0.886 collinear with `ctx_main` because the tasks
  are time-segregated. Handled by dead-trial gating, which a covariate cannot do.
- **signed acceleration** — tested, +0.0005.
- **spike history** — omitted. At 40 ms bins it cannot capture refractoriness,
  and it risks absorbing slow task signal. Revisit only if fitting at <=10 ms.

---

## 5. The missing `outcome` group — a real gap for the coupling comparison

The mouse's **largest** coupling gain by encoding class was `outcome`
(+0.094, n = 5296), ahead of choice (+0.078). FEF currently has **no outcome
contrast at all**, because error trials are excluded before fitting. So coupling
test #4 (gain ordered by encoding class) cannot be run as specified.

Options, in order of preference:

1. **Reward magnitude / timing variation** within correct trials, if any exists
   in the files — check `dat.params` before assuming not.
2. **Include error trials** with an outcome contrast (correct vs
   `BROKE_FIX`/`BROKE_TARG`/`BROKE_PURSUIT`/`NO_CHOICE`). Real cost: on error
   trials the behavior is different and often truncated, so the kinematic groups
   have to absorb a very different regime. The error pool is small and roughly
   balanced across tasks — on 0136a, 32/432 saccade (**7.4%**) and 137/1467
   pursuit (**9.3%**) — so it may simply be underpowered for an outcome kernel.
   (Do not confuse this with Noneman's 18.1% / 61.4% exclusion rates: those come
   from *their* additional criteria — microsaccade rejection, latency and
   velocity bounds, population-rate outliers — which this pipeline does not
   apply.)
3. **Report the class ordering without an outcome class** and state the omission.

Recommend (3) as the default and (2) as a separate, clearly-labeled model
variant. Do not silently drop the comparison.

---

## 6. Binning, and why the readout is now less hostage to it

v1's most consequential empirical finding was that **pursuit is shot-noise-
limited, not predictor-limited**. On clean gated data with the full design,
25 -> 40 -> 50 ms roughly doubled median `FDE_pur` (0.012 -> 0.022), raised
pursuit PSTH R^2 from 0.20 to 0.34 and responsive units from 18% to 32% on the
same neurons (rank corr 0.97), with CPI stable (+0.19 -> +0.21)
(`prompts/CLAUDE_CODE_HANDOFF_2026-07-24.md` §5). Over the same period the three
*rejected* kinematic candidates — `target_velocity`, `retinal_slip`, signed
acceleration — each moved `FDE_pur` by <= 0.0008. Production bin: **40 ms**, with
`COUPLING_LAG_FRAMES = 12`.

> **A conflict in the v1 record, worth resolving on the new export.** The earlier
> bin sweep (`README.md`; 25 units, v1.1 design, pre-gate) found `FDE_pur`
> *peaking* at 25 ms (0.017) and dipping at 50 ms (0.016), and concluded 25 ms
> was optimal for pursuit. The later measurement above — gated data, full design,
> more units — reversed that and set the 40 ms production default. The later one
> supersedes, but the two have never been reconciled on the same footing.
> **Re-run the sweep once in Stage 3**; it decides the production bin.

Keep 40 ms for the GLM. But note that the **model-free DGI is computed from
epoch spike counts, not binned time series**, so it does not inherit the binning
floor at all. That is a second, independent reason the new readout is more robust
than the old one — and it means DGI can be computed and inspected *before* any
GLM is fit, as an early check on whether the whole framing is viable.

---

## 7. QC invariants to keep as tests

| test | threshold |
|---|---|
| design is full rank | all columns |
| no predictor aliases context | max \|r\| with `ctx_main` < 0.35 |
| condition number | < 100 |
| every optional group toggled on still full rank | — |
| ablation harness passes `equalize_contexts=True` | **must match the production fit** |

The last one is a trap that was hit twice in v1. With equalization off, adding
pursuit trials makes the pooled fit pursuit-dominated and reports
`dFDE_pur = +0.0183` instead of the true `+0.0029` — an artifact that looks
exactly like the hoped-for result. And on a `--trial-step 2` subset the effect
vanishes entirely because both arms hit the same balancing cap. **Assert the
balancing kwargs in the harness; do not rely on remembering.**
