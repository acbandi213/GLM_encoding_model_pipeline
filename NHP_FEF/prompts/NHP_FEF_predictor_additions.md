# NHP FEF GLM — predictor additions (review of v1 design matrix)

The v1 design (177 predictors) looks good. Keep everything, including the nice additions: `sustained`/`sustained_direction` and `catchup_saccade`. Add the following, then re-run the same QC design-matrix plot.

## Add (priority order)

**1. `go` — go-cue / fixation-point-offset kernel (saccade task).**
Raised-cosine kernels aligned to FP offset (the go cue) in the memory-guided saccade task. Currently the go event has no predictor; with the jittered 500–900 ms delay and variable saccade latency it's separable from `movement`. Zero-valued in the pursuit block.

**2. `target_velocity` and `retinal_slip` — pursuit sensory drive.**
The model has *eye* velocity but not *target* velocity or retinal slip (target − eye velocity), which is the core drive for FEF pursuit cells. Missing it under-fits true pursuit neurons → deflated FDE_pursuit → **inflated |CPI|** (a CPI-validity issue, not just fit quality). Reconstruct the target-velocity vector from `speed × angle` (constant-velocity ramp); slip = target_vel − eye_vel. Continuous regressors (vx, vy for each), zero in the saccade block.

**3. `drift` — slow within-session baseline (nonstationarity guard).**
First, plot saccade vs pursuit trial times in absolute session time. If the two tasks are **not interleaved** (segregated in time), Neuropixels firing drift is confounded with task and could masquerade as CPI. Add a slow baseline over session/trial time (e.g., a low-order spline or slow cosine set) so CPI reflects coding, not drift. The `context` main effect only removes the mean offset.

## Optional / low priority
- `amplitude_gain` / `speed_gain`: saccade eccentricity (10/20°) and pursuit speed (10/20°/s) as response-gain regressors (partly absorbed by kinematics).
- `eye_acceleration`: in the data (`eyeAcc`); likely redundant with velocity + movement kernels.
- `blink`: nuisance regressor for EyeLink signal-loss/blink artifacts in the eye trace.

## Check (not a predictor)
- Report the design **condition number** and per-group collinearity. `target ↔ go ↔ movement ↔ reward` can be collinear if timing is stereotyped; the jittered delays should decorrelate them — confirm before fitting.

Scope unchanged: still saccade-vs-pursuit CPI, still no coupling (v2). All new regressors go in the shared design and are simply zero in the task where they don't apply.
