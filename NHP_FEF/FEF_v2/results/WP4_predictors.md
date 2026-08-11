# The FEF task predictors — what each one is, and how it was validated

*2026-08-11, written at Akhil's request after the WP4e QC verdict. Companion
figures: `figures/wp4/glm_schematic.*` (the mouse Figure-1 analog for FEF),
`figures/wp4/predictor_validation_*.png` (each predictor on an example saccade
and pursuit trial), `figures/wp4/design_vs_behaviour_*.png` (all groups at
once). Full technical detail: `docs/05_PREDICTORS.md`; builder:
`fef/design/predictors.py`.*

## The model in one paragraph

Exactly like the mouse PPC GLM: for every neuron we predict its spike count in
each 40 ms bin from **behavioral variables only** — what stimulus appeared,
where, what the eye did, and which task was being performed. Each behavioral
event or trace is expanded through **raised-cosine basis functions** (smooth
bumps tiling a time window), the model is a Poisson GLM `y = exp(Xb)` fit with
3-fold cross-validation and **group-lasso** regularization (whole predictor
groups are kept or killed together), and performance is read out as **FDE
(fraction of deviance explained) on held-out trials, separately per task**.
Saccade and pursuit trials are fit **pooled in one model with shared
predictors**, which is what makes "does the same tuning carry across tasks?" a
well-posed question about the weights.

## How the trial unfolds, and which predictor owns which part

A trial is a window from −200 to +1500 ms around target onset (Monkey S;
+1350 ms for Monkey Y, whose trials are shorter — see WP4_design.md):

    fixation → TARGET ON → (saccade task: memory delay → GO cue → saccade)
                           (pursuit task: Rashbass step → ramp → tracking)
             → stimulus off → reward

Sixteen groups tile this (S default; column counts in parentheses):

### Event-timing kernels — "something happened at time t"

| group | cols | scope | what it models |
|---|---|---|---|
| `target` (6) | shared | visual transient after target onset (0…500 ms) |
| `movement` (6) | shared | motor burst around movement onset (−150…450 ms; Y −150…200) |
| `go` (4) | saccade-only | response to the go cue (fixation-point offset). Pursuit has NO go kernel because in step-ramp pursuit FIX_OFF coincides with target onset — a pursuit go kernel would duplicate `target` |
| `delay` (1) | saccade-only | memory-period boxcar (target-on → go), **centered within the saccade task** so it cannot double as a task indicator (raw r with task = 0.606 → 0.000) |
| `stim_offset` (4) | shared | each task's own stimulus ending: the memory flash off (~117 ms, saccade) / the ramp end (~1017 ms, pursuit) |
| `reward` (4) | shared | reward delivery (0…250 ms; Y 0…80) |
| `jump` (6) | pursuit-only | step direction (+1 forward/−1 backward) × target kernels — the Rashbass step's visual difference. Dropped for Monkey Y (all-backward = no contrast) |
| `catchup_saccade` (6) | shared | one kernel bank summed over every *non-primary* saccade (4.35 per pursuit trial); the primary movement is excluded so this cannot alias `movement` |

*Why kernels and not indicator columns:* a raised-cosine bank lets the response
have any smooth time course around the event, while keeping the number of
parameters small and the fitted curve interpretable.

### Direction tuning — "…and it depended on where"

| group | cols | what it models |
|---|---|---|
| `direction_shared` (48) | tuning that is the SAME in both tasks: [cos θ, sin θ, cos 2θ, sin 2θ] × (target + movement kernels) |
| `direction_diff` (48) | the same columns × task sign (+1 saccade / −1 pursuit): how tuning DIFFERS between tasks |
| `sustained_direction` (32) | direction × a long 8-bump basis over the whole trial (the pursuit ramp's sustained drive) |
| `catchup_direction` (12) | each catch-up saccade's kernel weighted by that saccade's own executed direction |

Per-task tuning is recovered in closed form: `w_saccade = w_shared + w_diff`,
`w_pursuit = w_shared − w_diff` (`fef/design/reparam.py`). This is the one
structural change from v1, and it exists because the WP7 readout needs
*target-locked* per-task tuning, which v1's interaction (movement kernels
only) could not express. Convention: target-locked halves use the direction
the target *appeared* at (step-direction re-signed — on a backward-step
pursuit trial the target appears at angle+180 before ramping through
fixation); movement-locked halves use the direction the eye *moved*.

### Continuous kinematics — "…and what the eye was doing moment to moment"

| group | cols (S / Y) | what it models |
|---|---|---|
| `eye_position` (10 / 4) | horizontal + vertical eye position × lagged copies over ±200 ms |
| `eye_velocity` (20 / 12) | \|speed\|, \|accel\|, signed vx, vy × lagged copies — vx/vy are the pursuit direction signal |
| `sustained` (8) | slow trial-long envelope (8 bumps over 0…1500 ms) — without it 28% of pursuit bins had <2% of peak predictor energy and FDE_pursuit floored at 0 for most units |

Negative lags let FEF activity *lead* the eye (the ~50–100 ms pursuit lead).
Monkey Y's banks are smaller (3 velocity / 2 position lags) because with one
ramp speed and few saccade trials its position trace is ~linear and its
tracking velocity ~constant, making the ±200 ms lagged copies of those traces
near-collinear — measured, not assumed (WP4_design.md Result 2).

### The task indicator — the group everything else is guarded against

| group | cols | what it models |
|---|---|---|
| `context` (13) | `ctx_main` (+1 saccade / −1 pursuit, every bin) + task × (target, movement) kernels |

This group absorbs "this neuron just fires differently in the two tasks" —
baseline shifts and task-scaled event responses. Every readout of context
dependence ultimately rests on the fitted weights partitioning correctly
between `context`/`direction_diff` (task-dependent) and the shared groups —
which is exactly why the validation below is mostly about proving nothing
else can impersonate the task indicator.

### Off by default (WP5 decides)

`magnitude` (12; eccentricity 10/20° in saccade, speed 10/20°/s in pursuit,
z-scored within task so it is a magnitude contrast, not a task contrast — 
underpowered in v1, +0.00045), `catchup_amplitude` (6), `pupil` (not yet
extracted; the flag deliberately raises). Rejected with v1 evidence and stay
out (S9): `target_velocity` (+0.0003), `retinal_slip` (redundant with eye
velocity during tracking), signed acceleration (+0.0005), `drift`
(0.886-collinear with task — the tasks are time-segregated blocks).

## How the predictors were validated

Five layers, from construction to data:

1. **Construction invariants (21 pytest tests, `tests/test_design.py`).**
   Group contiguity and name/width agreement (the group lasso silently
   mis-penalizes otherwise); the per-task variant equals the shared/diff
   design times an exact transform (max deviation < 1e-9 on real trials);
   closed-form weight recovery round-trips; step-direction re-signing touches
   only target-locked columns; the Monkey-Y h1 flip behaves as derived;
   degenerate groups are dropped from the data (and a config/data mismatch
   *raises* rather than being absorbed).

2. **Identifiability on all 26 sessions × 3 configs (the WP4e sweep,
   `results/WP4_design_qc.csv`).** Full rank everywhere; condition number
   71–99 (S) and 45–93 (Y, after the per-monkey windows); so no predictor is
   a linear combination of others, and the fit is numerically stable.

3. **No predictor impersonates the task indicator.** Max |r| between any
   non-context column and `ctx_main`: 0.239–0.295 (S), 0.136–0.330 (Y), all
   under the 0.35 target — and the worst column is always a go kernel, the
   *expected* moderate correlation of a saccade-only event, not aliasing.
   Task-specific nuisances are centered within their task (delay: 0.606 → 0).
   This is the guard that makes CPI/context readouts meaningful.

4. **Task-liveness accounting.** Every group is either live in both tasks or
   *cleanly* task-specific (go+delay saccade-only; jump pursuit-only);
   "partially dead" groups — the failure mode WP4e caught in Monkey Y's
   reward bank before the window fix — now occur nowhere. The task-exclusive
   budgets are near-symmetric for S (5 vs 6 columns) so neither task is
   starved of dedicated predictors.

5. **Visual verification against behavior** (`design_vs_behaviour_*.png` and
   the per-predictor validation figures): on real trials, each predictor
   lights exactly where its behavioral variable says it should — `movement`
   at the measured movement onset, `catchup_saccade` at each detected
   catch-up saccade, `direction_diff` flipping sign between tasks,
   `eye_velocity` tracking the measured speed trace, `jump` only on pursuit.

What is deliberately NOT yet validated here: whether each predictor *earns its
keep in deviance* on the new export — that is WP5 (leave-one-group-out
ablations on the DEV subset), which starts from this certified design.
