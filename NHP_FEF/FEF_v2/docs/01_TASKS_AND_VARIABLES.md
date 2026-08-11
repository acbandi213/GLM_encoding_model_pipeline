# The tasks, and everything that can drive FEF activity

Sources: Noneman, Lopez, Smith & Mayo (2026) Materials & Methods; `data_format_notes.txt`;
and the empirical inventory in `../../VARIABLES.md` (measured directly from the
`.mat` files on `kendra_scrappy_0136a`, cross-checked across sessions).

Two monkeys (S = "scrappy", Y), bilateral FEF, Neuropixels 1.0 NHP-Long
(24 mm, 384 simultaneous channels, 20 um vertical / 103 um lateral spacing),
30 kHz. Eye position by EyeLink 1000 Plus at 1 kHz. Both tasks run in
**separate blocks within the same session, on the same units.**

---

## 1. Memory-guided saccade (`mdir1`) — the "saccade context"

| # | phase | detail |
|---|---|---|
| 1 | Fixation | central blue circle 0.8 deg; window 2.2 deg (S) / 5.6 deg (Y); hold 200-400 ms |
| 2 | Target flash | white circle 1.4 deg, **100 ms**, at 1 of 8 directions (0,45,...,315 deg). Eccentricity **10 or 20 deg (S)**, 10 deg (Y) |
| 3 | Memory delay | maintain central fixation **500-900 ms** (uniform) with no stimulus on screen |
| 4 | Go cue | fixation point extinguished |
| 5 | Saccade | initiate within 500 ms; latency 50-300 ms; reach target window within 200 ms; hold 200 ms |
| 6 | Reward | liquid |

Blocks = pseudorandomized sweeps of all 8 directions; mean 26.6 (S) / 54.5 (Y)
blocks per session.

Measured event medians (0136a, ms from `START_TRIAL`):
`FIX_ON` 158 - `FIXATE` 188 - **`TARG_ON` 533** - `TARG_OFF` 650 -
**`FIX_OFF` (go) 1360** - **`saccadeOnset` 1562** - `ACQUIRE_TARG` 1588 -
`saccadeOffset` 1621 - `REWARD` 1789 - `END_TRIAL` 2517.

Noneman epochs: **visual** = [50, 150] ms after target flash; **saccade** =
[-50, +50] ms around saccade onset.

**What makes it distinctive:** it is the only task with a *memory* period and a
*go cue*, and the only one in which the sensory event and the motor event are
separated by ~1 s of stimulus-free delay. That temporal separation is what makes
visual and motor contributions individually identifiable — and it is why the
saccade task has two predictor groups (`go`, `delay`) with no pursuit analog.

---

## 2. Step-ramp pursuit (`purs1`) — the "pursuit context"

Rashbass (1961) step-ramp.

| # | phase | detail |
|---|---|---|
| 1 | Fixation | small blue circle 0.54 deg (S) / 0.8 deg (Y); hold 200-400 ms |
| 2 | Step | FP extinguished; white target (0.54/1.14 deg) appears at 1 of 8 eccentric locations. Step duration fixed **110 ms**, sized to ramp speed: 1.1 deg at 10 deg/s, 2.2 deg at 20 deg/s |
| 3 | Ramp | target translates at constant velocity (**10 or 20 deg/s** for S; 10 deg/s for Y) for **1000 ms** |
| 4 | End jump | target jumps forward by the step distance (prevents anticipatory slowing), then stationary; fixate 200 ms |
| 5 | Reward | if gaze within +/-6 deg of target throughout |

Step direction is either **backward** (opposite the ramp) or **forward** (same).
Backward is the classical Rashbass configuration: the step is sized so the
target returns to the fovea exactly at pursuit onset, minimizing catch-up
saccades. **Noneman's analyses use backward-step trials only.**

Measured event medians (0136a):
`FIX_ON` 158 - `FIXATE` 297 - **`FIX_OFF` = `PURSUIT_TARG_ON` 1028** -
**`pursuitOnset` 1142** - `PURSUIT_TARG_OFF` 2045 - `TARG3_ON` 2062 -
`TARG3_OFF` 2278 - `REWARD` 2279 - `END_TRIAL` 2828.

Noneman epoch: **pursuit** = [-50, +50] ms around pursuit onset.

**Three structural facts that matter for modeling:**

1. `FIX_OFF` and `PURSUIT_TARG_ON` are **simultaneous** (both 1028 ms). There is
   no separable go cue — a pursuit "go" kernel would be collinear with the
   target kernel.
2. On backward-step trials the target *appears* at `angle + 180`, then moves
   toward `angle`. Pooling both step directions without a `step_direction`
   regressor puts a 180 deg confound directly in the target-locked direction
   columns. **Any cross-task direction comparison must use ramp/movement
   direction, not step direction.**
3. `PURSUIT_TARG_OFF` (2045) and `TARG3_ON` (2062) sit **inside** the analysis
   window and constitute an unmodeled visual + motor transient with no saccade
   equivalent. v1 added a `stim_offset` group for exactly this; it was the most
   robust of the v1 additions (positive on 4/4 probes).

---

## 3. RF mapping (`rfmp1`) — the ignored third block

314 trials x 11 flashed dots, 12x12 grid spanning +/-21.6 deg at ~3.9 deg
spacing, under active fixation, **on the same units as the two task blocks**.
Never used in v1.

This is a free per-neuron **receptive field**, and it is the one thing that would
convert `angle` from an abstract 8-way factor into retinotopy (target-in-RF vs
out, RF eccentricity, RF-to-target distance). It also supplies a coupling
control (units with overlapping RFs are correlated for trivial reasons).

---

## 4. Every variable that can impact FEF activity

Grouped by kind, with whether it is a legitimate GLM predictor, a nuisance
covariate, or a confound that must be handled by trial selection instead.

### A. Sensory / stimulus

| variable | task | availability | GLM role |
|---|---|---|---|
| target onset | both | `TARG_ON` / `PURSUIT_TARG_ON` | **event kernel** (the visual response) |
| target offset | both | `TARG_OFF` / `PURSUIT_TARG_OFF` | **event kernel** |
| target direction (8) | both | `angle` | **the invariant variable** — see `04_READOUTS.md` |
| target eccentricity | saccade | `distance` (10/20 deg, perfectly balanced within direction) | condition regressor; FEF is amplitude-tuned |
| target speed | pursuit | `speed` (10/20 deg/s) | condition regressor |
| step direction | pursuit | `jump` (-1 backward / +1 forward, ~50/50, fully crossed with direction) | **required** if both are pooled |
| target position/velocity trace | pursuit | derived from speed x angle | tested in v1, redundant with eye velocity |
| retinal slip (target - eye vel) | pursuit | derived | the classical FEFsem drive; tested in v1, +0.0003 (noise) |
| `TARG3_ON` re-fixation target | pursuit | event | unmodeled in v1 outside `stim_offset` |
| fixation point on/off | both | `FIX_ON`/`FIX_OFF` | pursuit `FIX_OFF` is collinear with target onset |
| dot flashes | rfmp1 | `STIM_ON`/`STIM_OFF` per dot | RF estimation |

### B. Motor / oculomotor kinematics

| variable | availability | GLM role |
|---|---|---|
| saccade / pursuit onset | `saccadeOnset`, `pursuitOnset` | **event kernel** (the motor response) |
| eye position (h, v) | `eyePos`, 1 ms, degrees | lag-expanded continuous |
| eye velocity (signed vx, vy; speed) | `eyeVel`, 1 ms | lag-expanded; signed velocity is the pursuit-direction signal |
| eye acceleration | `eyeAcc`, 1 ms | \|accel\| used; signed tested, no help |
| catch-up saccades | `saccades` (onset, offset) pairs | **4.35/trial in pursuit, 100% of trials, median 1.34 deg, p90 9.5 deg.** Amplitude and direction are recoverable from `eyePos[offset] - eyePos[onset]` |
| saccade endpoint error | `saccadeOffset_dRho/dTheta/dist` | the *executed* vs *commanded* vector |
| saccade duration, latency | derived; `saccadeLatency` (median 200 ms), `pursuitLatency` (median 105 ms) | trial-level nuisance, needs within-task centering |
| microsaccades | detectable from `saccades` | Noneman excludes trials with microsaccades during the stimulus |
| blinks | `eyedata` dropouts | nuisance, unmodeled |

### C. Cognitive / task structure

| variable | task | GLM role |
|---|---|---|
| **task identity** | both | **the context axis** — sum-coded indicator + interactions |
| memory delay | saccade | boxcar in v1; 5 duration levels (500-900 ms) unused |
| go cue | saccade | event kernel; no pursuit analog |
| target-onset delay | saccade | 3 levels (200/300/400 ms), unused |
| fixation duration | both | 7 levels (sac) / 41 (pur), unused; \|r\| 0.777 with task -> must be centered within task |
| motor preparation | saccade | implicit in `delay` x `direction` |
| trial index / time in session | both | `imec_sec`; **\|r\| = 0.723 with task identity** (tasks are time-segregated: sac 0-18 min, pur 19-86 min) |

### D. Motivation / internal state

| variable | availability | GLM role |
|---|---|---|
| reward delivery | `REWARD` | event kernel |
| trial outcome | `result` (CORRECT / BROKE_FIX / BROKE_TARG / BROKE_PURSUIT / NO_CHOICE / IGNORED) | error trials excluded; **the mouse's `outcome` group has no FEF analog while errors are dropped** |
| **pupil diameter** | `pupil`, 1 ms, **never read in v1** | arousal/effort covariate; within-task SD ~34 (sac) / 51 (pur) |
| slow drift / satiety | `imec_sec` | confounded with task; handled by trial gating, not a covariate |

### E. Network

| variable | availability | role |
|---|---|---|
| local population activity | simultaneous units on the same probe | **the coupling predictor** |
| **contralateral FEF activity** | the *other* probe, simultaneous | **cross-hemisphere coupling — unavailable in the mouse dataset** |
| spike history | own spike train | deliberately omitted in v1 (risks absorbing slow task signal) |

### F. Per-neuron covariates (moderators, not predictors)

| variable | source | use |
|---|---|---|
| depth along probe | `sorting.spike_positions` (`matio.unit_depths()` exists, unused) | laminar organization of CI/CD and of coupling |
| waveform width | `sorting.templates` (383 x 61 x n_units), unused | narrow vs broad spiking = putative cell class |
| receptive field | `rfmp1` block, unused | retinotopy; coupling control |
| hemisphere | `metadata.probe_label` | **the two hemispheres differ, but v1 contradicts itself on how — see below. Fit and report them separately.** |
| firing rate | derived | **the dominant confound in every v1 result** |

---

## 5. The confounds, stated plainly

Three things are structurally different between the two tasks and every result
must be defended against them:

1. **Firing rate.** FEF fires ~2.1x less during pursuit (0.192 vs 0.090
   spikes/bin at 25 ms; 7.7 vs 3.6 Hz). Fewer spikes = less explainable Poisson
   deviance, independent of coding.
2. **Response shape.** A saccade is a sharp, high-rate, well-timed burst; pursuit
   is a smooth, sustained, low-modulation ramp. A Poisson GLM predicts the first
   far better at any rate. This is the residual 1.49x that v1 could not close
   with predictors (only with bin size).
**An unresolved hemisphere claim.** v1 asserted "lFEF saccade-dominant, rFEF
pursuit-shifted", read as FEFsac vs FEFsem sampling, with opposite CPI baselines.
Its own later measurement points the other way: at 40 ms with the production
design, the saccade-over-pursuit FDE ratio is **1.04 on lFEF and 1.50 on rFEF**,
making rFEF the *more* saccade-dominated probe. And the per-probe CPI floor sweep
has both hemispheres at ~+0.4 (same sign) at the 0.02 floor, separating only at
0.08 on n = 45/20 units from the superseded 25 ms design. **Treat the direction
of the asymmetry as unmeasured**, fit hemispheres separately, and re-derive it on
the new export before building any interpretation on it.

3. **Time.** The tasks are recorded in segregated blocks, so session time
   correlates with task identity at r = 0.72-0.87. Only the two repeated-block
   sessions (0146a, 0147a) interleave, and they are the only sessions in which
   recording drift is separable from task identity.

**Any readout that is a monotone function of predictability inherits all three.**
That is the argument for the scale-free readout in `04_READOUTS.md`.
