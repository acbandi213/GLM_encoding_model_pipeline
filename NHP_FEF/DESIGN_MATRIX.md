# NHP FEF GLM — design matrix

Behavior-only encoding design for the macaque FEF saccade-vs-pursuit CPI
pipeline. This is the **step-1 deliverable**: the predictor set is locked; trial
selection/balancing (step 2) and fitting (step 3) come next. No coupling yet.

- **Built by:** `nhp/predictors.py` (`NHPPredictorBuilder`), fed by
  `nhp/convert.py` (`NHPSessionConverter`). Parameters in `nhp/config.py`.
- **Contract:** returns `(design_matrices, predictor_names, predictor_info)` —
  the same contract the mouse `generate_predictors` returns, so the downstream
  `stack_design_matrices → prepare_features_for_glm → fit_glm_single_session`
  path and the CPI code are reused unchanged.
- **QC plot:** `figures/design_vs_behaviour.png` (`python -m nhp.plot_design`).
- **Dev/test session:** `kendra_scrappy_0136a`, probe 0 (lFEF). Numbers from the
  original design (§3, §4) were measured at 25 ms; the 2026-07-24 additions
  (§3a–§3c) were measured at **40 ms**, the production bin size, on four probes.
- **Companion:** `VARIABLES.md` — the full inventory of what is in the session
  files, which is where the §3a–§3c changes came from.

---

## 1. The design at a glance

**204 predictors · 16 groups · full rank (204/204) · condition number 77.4**
(measured at 40 ms bins on 0136a lFEF with both pursuit step directions).

| # | group | cols | scope | what it models |
|---|---|---|---|---|
| 1 | `target` | 6 | shared | visual response; raised-cosine kernels after target onset |
| 2 | `movement` | 6 | shared | saccade / pursuit-onset motor kernels |
| 3 | `go` | 4 | **saccade** | go-cue / FP-offset response (memory-guided saccade only) |
| 4 | `reward` | 4 | shared | reward-locked kernels |
| 5 | `direction` | 48 | shared | `[cos θ, sin θ, cos 2θ, sin 2θ]` × (target + movement kernels). The target-locked half uses **step direction** (§3a), the movement-locked half uses movement direction |
| 6 | `context` | 13 | shared | task indicator `ctx_main` + task × (target, movement) kernels |
| 7 | `context_direction` | 24 | shared | task × direction harmonics × movement kernels (tuning may differ by task) |
| 8 | `sustained` | 8 | shared | long raised-cosine basis over the whole trial (covers the pursuit ramp) |
| 9 | `sustained_direction` | 32 | shared | direction harmonics × sustained kernels |
| 10 | `catchup_saccade` | 6 | shared | multi-event kernels summed over every non-primary detected saccade |
| 11 | **`catchup_direction`** | 12 | shared | those same kernels weighted by `cos θ`/`sin θ` of each saccade's own executed direction |
| 12 | `eye_position` | 10 | shared | eye h/v, each lag-expanded (5 lags) |
| 13 | `eye_velocity` | 20 | shared | \|speed\|, \|accel\|, signed vx/vy, each lag-expanded (5 lags) |
| 14 | **`stim_offset`** | 4 | shared | each task's stimulus-offset event: `TARG_OFF` (saccade), `PURSUIT_TARG_OFF` (pursuit) |
| 15 | **`jump`** | 6 | **pursuit** | step direction × target-onset kernels |
| 16 | `delay` | 1 | **saccade** | memory-period boxcar (target onset → go), within-task centered |

Groups 11, 14 and 15 are new (2026-07-24), from the variable inventory in
`VARIABLES.md`. `magnitude` (target eccentricity / target speed) is implemented
but **off** — see §3c.

**The budget is now symmetric.** Saccade-exclusive columns (`go` 4 + `delay` 1
= 5) are matched by pursuit-exclusive columns (`jump` 6), where pursuit
previously had none. That asymmetry was the original motivation for
`SHARED_PREDICTORS_ONLY`.

Sum coding: `ctx_main` is +1 on saccade, −1 on pursuit, so the interaction
columns stay centered across tasks and the `context` groups do not absorb the
task-averaged response the `target`/`movement` groups already carry.

No intercept column: `GLM_CV` fits a per-neuron intercept (`w0`), and a constant
column would be annihilated by the z-scoring in `stack_design_matrices`.

---

## 2. Design principles

**Shared predictors = symmetric budget, not identical columns.** CPI compares
held-out FDE between two tasks, so the design must give each task its
physiologically-appropriate predictors and starve neither — exactly as the mouse
design does (visual gets `visual_stim`, audio gets a matched `audio_stim`, each
zero in the other context). Here:

- **Shared** groups (13) are live in both tasks and carry the bulk of the model:
  target/movement/reward events, direction tuning, the sustained ramp, catch-up
  saccades and their directions, each task's stimulus offset, and eye kinematics.
- **Saccade-specific** groups (`go` 4 cols, `delay` 1) model discrete events that
  have no pursuit analog (there is no go cue or memory delay in step-ramp
  pursuit).
- **Pursuit-specific**: `jump` (6 cols), the step direction of the Rashbass
  step-ramp. Until 2026-07-24 pursuit had NO exclusive group, because only one
  step direction was kept — the design's one real budget asymmetry, since the
  pursuit sensory-drive candidates (`retinal_slip`, `target_velocity`) were both
  tested and rejected as redundant with eye velocity (§3). Pursuit's continuous
  drive is still carried by the shared `sustained` / `sustained_direction` (the
  ramp) and signed `eye_velocity` (the pursuit direction).

**The CPI-validity invariant:** no predictor may alias the task indicator, or it
would steal the task variance CPI is read from. Measured **max \|r\| of any
predictor with `ctx_main` = 0.299** — clean, and UNCHANGED by the new
groups (0.299 both with and without them, including the off-by-default
`magnitude`). Guarded by
`tests/test_converter.py::test_no_predictor_aliases_context`.

**Kernels.** Every event kernel is a raised-cosine bank (`create_cosine_bumps`)
evaluated at the lag from its anchor event; for a point event this equals
convolving a delta with the basis. Continuous regressors (eye kinematics) are
lag-expanded so activity can lead or lag the signal. `catchup_saccade` uses a
true multi-event convolution (sum of the basis over each event).

---

## 3a. Trial selection change: both pursuit step directions (2026-07-24)

`PURSUIT_JUMP_KEEP` was `-1` (backward steps only), discarding **50.3 % of the
correct pursuit trials** — 669 of 1330 on 0136a, the same ~50/50 split in every
session — in the task the model already under-fits. It is now `None`.

**The stimulus geometry, measured rather than assumed.** Projecting eye position
onto the ramp axis, the forward-minus-backward offset plateaus at 2.2° (speed
10) and 4.2° (speed 20) → step size `Δ = speed × 105 ms`, and the measured
`pursuitLatency` median is 105 ms. This is a textbook Rashbass step-ramp: the
backward step is sized to return the target to the fovea exactly at pursuit
onset, while the forward step leaves it ahead — 100 % of `jump=+1` trials show a
catch-up saccade at median 125 ms, versus 48 % at 234 ms for `jump=-1`.

**Consequence for the design:** the target *appears* at `angle+180` on
backward-step trials and at `angle` on forward-step ones. Pooling both without
modelling that puts a 180° confound in the target-locked direction columns —
which is why the data change and the `step_direction` / `jump` predictors are
one package, not three independent choices. Measured: pooling both step
directions with the *old* design makes FDE_pursuit **worse** (−0.0059 on lFEF);
with the two predictors it is +0.0029.

**Why the gain is modest, and where it actually comes from.** `nhp/train.py`
fits with `equalize_contexts=True`, which caps every task at the smallest
per-direction cell count across *both* tasks. On 0136a that cap was set by
pursuit (42/direction → 336 trials per context); with both step directions
pursuit rises to 84/direction and the cap moves to the saccade side
(48/direction → 384). So the extra trials do not enlarge the pursuit training
set directly — **they stop pursuit from starving the saccade side**, and both
tasks gain ~14 % more balanced trials.

Full-data result (40 ms, 50 units, `equalize_contexts=True`):

| probe | arm | FDE_pur | ΔFDE_pur | FDE_sac | sac/pur |
|---|---|---|---|---|---|
| lFEF | backward only | 0.0618 | — | 0.0759 | 1.23 |
| lFEF | both + design | 0.0647 | **+0.0029** | 0.0675 | **1.04** |
| rFEF | backward only | 0.0320 | — | 0.0580 | 1.81 |
| rFEF | both + design | 0.0422 | **+0.0102** | 0.0634 | **1.50** |

Pursuit FDE rises on both hemispheres and the saccade-over-pursuit imbalance —
the thing that makes CPI hard to interpret — falls on both.

> **Ablation harness warning.** `tests/ab_jump_data.py` and
> `tests/ab_predictors.py` pass `equalize_contexts=True` because the production
> fit does. Without it, this same comparison reported ΔFDE_pur **+0.0183** and
> sac/pur 1.26 → 0.81 — pure artifact, because adding pursuit trials with
> equalisation off simply makes the pooled fit pursuit-dominated. Separately,
> running the comparison on a `--trial-step 2` subset hides the effect entirely
> (both arms tie at the same cap). The older `tests/ab_*.py` scripts do not pass
> the flag; that is harmless for them, since their arms share one trial set.

## 3b. Repeated task blocks

0146a (`mdir1/mdir2/purs1/purs2`) and 0147a (`mdir1/mdir2/purs1`) record more
than one block per task; `config.POOL_TASK_BLOCKS` now uses all of them. Same
xml and same condition levels, verified before enabling. 0146a gains 160 saccade
and 640 pursuit correct trials; because its blocks *interleave* in time, pooling
also drops its session-time-vs-task correlation from 0.821 to 0.512 — the only
sessions in the set where drift is separable from task identity. See
`VARIABLES.md` §7.

## 3c. Predictor additions and their evidence

Ablation on 4 probes (0136a/0137a × lFEF/rFEF), 50 units each, 40 ms,
`equalize_contexts=True`. Unique contribution to held-out FDE_pursuit
(all-groups-on minus leave-one-out, paired per unit; \* = Wilcoxon p < 0.05):

| group | 0136a lFEF | 0136a rFEF | 0137a lFEF | 0137a rFEF | default |
|---|---|---|---|---|---|
| `jump` | +0.00158\* | +0.00104\* | +0.00091\* | +0.00075 | **on** — 4/4 positive |
| `stim_offset` | +0.00065 | +0.00225\* | +0.00248\* | +0.00071\* | **on** — 4/4 positive |
| `catchup_direction` | +0.00222\* | +0.00085 | +0.00054 | +0.00134\* | **on** — 4/4 positive |
| `magnitude` | +0.00111\* | +0.00028 | −0.00002 | +0.00044 | **off** — 1/4 significant |
| `step_direction` | +0.00415\* | −0.00043 | −0.00020 | +0.00013 | **on** — correctness, 0 cols |

All groups on beat base on FDE_pursuit on all four probes (p < 0.02 each), and
raise FDE_saccade too.

- **`stim_offset`** is the most robust — positive and significant on 4/4 probes.
  It models the one clearly unmodelled event: `PURSUIT_TARG_OFF` (the ramp
  ending ~1017 ms after target onset, mid-window, followed 17 ms later by a new
  fixation target `TARG3_ON`). The saccade-side counterpart `TARG_OFF` sits
  ~117 ms after onset, close enough that the `target` kernels partly absorb it.
- **`step_direction`** is kept on correctness grounds: it costs zero columns,
  it is required once both step directions are pooled, and it is never
  meaningfully negative. Its measurable benefit is confined to one probe — worth
  stating plainly rather than claiming four-probe support.
- **`magnitude`** (eccentricity 10/20° on saccade, speed 10/20 °/s on pursuit —
  the half of "target location" the design never read) is implemented but off:
  mean +0.00045, the same effect size at which `retinal_slip` (+0.0003) and
  signed acceleration (+0.0005) were rejected, for 12 columns. Underpowered
  rather than null; revisit across more probes.

## 3. Decisions and their evidence

Every non-obvious inclusion/exclusion was decided empirically, not by plausibility.

| decision | rationale | evidence |
|---|---|---|
| **Add `go`, `delay`** | Real saccade events (go cue, memory period) with no pursuit analog; restore the symmetric budget. | The jittered 500–900 ms delay + variable saccade latency make `go` separable from `movement`. |
| **Drop `retinal_slip`** | slip = target_vel − eye_vel; eye velocity already carries target motion during tracking (eye ≈ target). | Ablation (`tests/ab_slip.py`): eye+slip lifts `FDE_pursuit` by **+0.0003** over eye-only — noise. |
| **Drop `target_velocity`** | Redundant with eye + slip (any two of {eye, target, slip} span the third). | Same ablation: eye+target **−0.0003**; and it is 0.86-collinear with eye velocity. |
| **Drop `drift` regressor** | Tasks are time-segregated (saccade 0–18 min, pursuit 19–86 min), so a session-time trend is nearly the task variable itself. | Measured **r = 0.886** between the drift basis and `ctx_main`. A covariate that collinear with the measured variable distorts CPI. The drift problem is handled by **dead-trial exclusion** (step 2), which a covariate cannot do — it can't recover units run down to zero spikes. |
| **Center `delay` within task** | Uncentered, a saccade-only boxcar correlates with the saccade-positive indicator. | Brought `delay` vs `ctx_main` from **0.606 → 0.000** (`_center_nuisance_within_task`). |
| **Add signed `eye_velocity` (vx, vy)** | `|speed|`/`|accel|` are unsigned; smooth pursuit is tuned to the direction of eye velocity. | Part of the earlier pursuit-coverage fix; kept because eye velocity subsumes the sensory drive (above). |
| **Add `sustained` + `catchup_saccade`** | Event kernels alone left ~28% of pursuit bins with no predictor; ~4.3 catch-up saccades/pursuit trial were unmodeled. | Coverage dead-bins 28% → 1%; both near-orthogonal to existing groups. |
| **25 ms bins** | At 10 ms, ~85% of bins are empty and Poisson FDE is floored by the binning, not the design. | Bin sweep (`tests/bin_size_sweep.py`): usable units 5 → 45 going 10 → 25 ms. |

Config flags let every optional group be toggled for re-testing:
`INCLUDE_GO`, `INCLUDE_DELAY`, `INCLUDE_RETINAL_SLIP`, `INCLUDE_TARGET_VELOCITY`,
`INCLUDE_DRIFT`, `INCLUDE_SUSTAINED`, `INCLUDE_CATCHUP`, `INCLUDE_EYE_LAGS`,
`INCLUDE_SIGNED_VELOCITY`.

---

## 4. Collinearity / QC

- **Condition number 77.4** (healthy; < ~100 is fine for a group-lasso GLM).
  Was 62.7 for the 182-column design at 25 ms; 75.2 for the same 182 columns at
  40 ms with both step directions, so the additions cost +2.2, not +14.7.
- **Full rank** 204/204 — guarded by `test_design_is_full_rank` and, with every
  optional group forced on (216 columns), `test_additions_keep_design_full_rank`.
  (An earlier
  drift basis of partition-of-unity raised cosines summed to a constant and made
  the design rank-deficient with no intercept; the drift basis, when used, is now
  `cos(kπt)` half-cosines with no DC term.)
- **Max \|r\| with `ctx_main`: 0.299** — nothing aliases the task term.
  Re-checked with every optional group enabled: still 0.299, guarded by
  `test_additions_do_not_alias_context`. `jump` is pursuit-only and
  `magnitude` carries a different physical variable in each task, so either
  could have become a task contrast; within-task standardisation of
  `magnitude_code` (done in the converter, where the per-task distributions
  are known) is what prevents it.
- The largest cross-group correlations are expected within-family
  (`direction` ↔ `sustained_direction` 0.85, `target` ↔ `sustained` 0.84) and
  are handled by the group lasso; the largest overall (0.976) is within the
  `eye_velocity` group (adjacent lags), benign.

---

## 5. Open caveats carried into steps 2–3

1. **The slip ablation ran on pre-gate data** (dead pursuit trials still in), so
   `retinal_slip` had a diluted chance. The effect (+0.0003) is far too flat to
   flip after gating, but it can be re-confirmed on clean trials in step 3.
2. **`go`/`delay` give saccade two groups pursuit lacks.** This reflects real
   task structure, not a modeling bias — but cross-validated `FDE_saccade` vs
   `FDE_pursuit` will be watched in step 3 to confirm it does not inflate the
   saccade side. (Extra predictors that do not explain held-out variance are
   shrunk by the lasso and do not raise test FDE.)
3. **Spike-history / post-spike filter deliberately omitted.** Park et al. (2014,
   *Nat. Neurosci.*) show it captures ~137% more single-trial info for spike-train
   GLMs, but it was judged unnecessary here and risks explaining away slow task
   signal at 25 ms bins.

---

## 6. What's next (not part of this design)

- **Step 2 — trial selection + balancing:** drop the dead-recording pursuit tail
  (~321/661 trials at <~25% of the alive population rate), then balance training
  to equal saccade/pursuit counts per task × direction (currently 384 vs 656).
- **Step 3 — fitting:** pooled behavior-only GLM on the balanced, gated data;
  held-out `FDE_saccade` / `FDE_pursuit` (and log-likelihood/spike alongside FDE)
  per neuron. This is the gate before any coupling work.
