# WP4 — the v2 design matrix: port, QC and acceptance

*2026-08-11. Core (builder, reparameterization, invariants, 16 tests) landed in
commit c9218ba; this document reports WP4e — the 26-session QC sweep, the
degeneracy accounting, and the acceptance verdicts. Scripts:
`scripts/wp4_design_qc.py`, `scripts/wp4_design_figure.py`; library:
`fef/design/qc.py`. Data: `results/WP4_design_qc.csv`,
`results/WP4_degeneracy_report.csv`.*

## The question

Before any GLM is fit, the design matrix — the set of ~228 regressors that
describe what happened on every trial (target onset, the eye movement, direction
tuning, catch-up saccades, the task indicator, …) — has to be shown to be
*identifiable*: no regressor may be a disguised copy of another, and above all
**no regressor may secretly encode which task the animal was doing**. If one
does, the "context" readout that the whole coupling arc (WP7–WP11) rests on
would be measuring a bookkeeping artifact, not biology. WP4e asks: **is the v2
design full-rank, well-conditioned, and context-clean on all 26 sessions, in
every configuration WP5–WP7 will use?**

## Method

For each of the 26 sessions the session file is converted once with
`skip_spikes=True` (design QC needs no spikes; with all-zero rates both
population-rate artifact gates are provably no-ops, so the trial set is the
full correct-trial set — **never fit on such a conversion**). Because those
gates are the *only* probe-dependent step, the design is identical for every
probe of a session: one conversion per session covers all 48 probes, and the
QC CSV records `n_probes` instead of duplicating rows.

Each conversion is staged through the **exact pipeline the GLM will see**
(`stack_design_matrices` → z-scoring → `prepare_features_for_glm`; no fit) in
three configurations:

| config | columns (S / Y) | what it exercises |
|---|---|---|
| default | 228 / 222 | the WP6 production design |
| all-optional-on | 246 / 228 | + `magnitude` (12), + `catchup_amplitude` (6) — the WP5 ablation ceiling |
| per_task | 228 / 222 | `direction_sac`/`direction_pur` instead of shared/diff — the WP7 comparison variant |

Measured per design (`fef/design/qc.py::design_qc`): rank and condition number
from the Gram spectrum of the z-scored X; per-column |r| with the task
indicator `ctx_main` (named offenders); cross-group |r| pairs; per-group
task-liveness class (shared / sac-only / pur-only / PARTIAL = failure); the
`feature_group_size` sum check. Per session (`degeneracy_report`): blocks
pooled, jump levels and forward fraction, condition levels vs config,
groups dropped, and r(abs_time, ctx_main). .mat access was serialized (SMB);
the sweep took ~6 min, zero failures.

Acceptance targets (docs/05_PREDICTORS.md §7; v1 baselines at 204 cols:
cond 77.4, max alias 0.299): full rank; **cond < 100**; **max |r| with
ctx_main < 0.35** (0.5 hard).

## Result 1 — Monkey S: PASS on all 16 sessions × all 3 configs

Every S design is full rank (228/246/228 columns), and:

| criterion | range across 16 sessions | verdict |
|---|---|---|
| condition number (default) | 71.0 – 98.9 | **PASS** (< 100) |
| condition number (all-on) | 71.5 – 99.8 | **PASS** — worst is 0142a at 99.8 |
| max \|r\| vs `ctx_main` | 0.239 – 0.295, always a `go` kernel | **PASS** (< 0.35) |
| liveness | go+delay sac-only (5), jump pur-only (6), rest shared | **PASS**, budget \|5−6\| ≤ 4 |
| cross-group max \|r\| | 0.85 (`dir_cos2_targ_b0` ~ `susdir_cos2_b0`) | at v1's expected 0.84–0.85 family ceiling, nothing new above it |

The numbers sit exactly where the v1 design sat (cond 77.4 → 71–99 at +24
columns; alias 0.299 → ≤ 0.295 with the worst offender still the go kernel — the
expected moderate correlation of a saccade-only event with the task indicator,
not aliasing). The direction reparameterization and the two new optional groups
cost essentially nothing in conditioning: all-on adds ≤ 1.0 to cond in every
session. 0142a is the closest call (99.8 all-on) — worth watching in WP5, but
inside the bound.

## Result 2 (headline) — the Monkey Y window, and what it exposes

**The discovery (WP4-core, restated here as the headline it is):** Monkey Y's
trials END 1360–1420 ms (saccade) / 1488–1529 ms (pursuit) after target onset.
The inherited 1500 ms analysis window therefore silently dropped **100% of Y
pursuit trials and ~40% of Y saccade trials** in the converter — the whole Y
arm would have been unfittable, and since v1 never fit Y, the incompatibility
had been latent since the port. Fix: `WIN_POST_MS_BY_MONKEY = {'S': 1500,
'Y': 1350}` (keeps ≥ ~95% of both tasks' correct trials in every Y session).
Y designs have 39 bins where S has 42; the arms are never pooled, so a
per-monkey window is legitimate — but every Y number must state its window and
raw FDE is never comparable across windows.

**The new WP4e finding: the rescued Y arm FAILS design QC, and the failure is
mechanistic, not numerical bad luck.** All 10 Y sessions are full rank and
context-clean (max alias 0.250–0.330 < 0.35), but:

- **condition number 58–2289; 9/10 sessions ≥ 100** (default config; s397
  passes at 58, s412 184, s422 222, the rest 718–2289);
- the **`reward` group is PARTIALLY DEAD** in every Y session — its last two
  kernels carry *zero* pursuit support — which is the one liveness class the
  QC treats as failure;
- the worst cross-group pairs are all `*_move_b5` against its context- or
  diff-signed copy at **r = −0.97 … −1.000**.

Diagnosis (measured on s390, worst, and s412, mildest): a column live in only
one task equals ±its context-signed copy exactly, and Y's late events push
kernel tails off the window end **task-asymmetrically**:

- Y *saccades* execute at the very end of the trial (move onset p5/median/p95 =
  953/1083/1253 ms on s390; 968/1133/1329 on s412). The movement bank spans
  −150…+450 ms around movement onset, so its last basis (support +330…570 ms)
  falls **beyond the 1350 ms window end** on essentially every saccade trial:
  `move_b5` saccade-side energy is 0.000 (s390) / 0.001 (s412) — pursuit-only
  in practice → `move_b5 ≈ −ctx_move_b5 = −dirdiff_*_move_b5` → cond blows up.
- Y *pursuit reward* is delivered at a fixed ~1260 ms (p5–p95 spread ≤ 5 ms!),
  so the last two reward kernels (support ≥ +84 ms after reward) fall beyond
  the window on every pursuit trial: `reward_b2/b3` are 100% saccade-side →
  the PARTIAL liveness failure. (`stim_offset_b3` is 93–99% saccade-side by
  the same mechanism — near-miss, not yet a liveness failure.)
- Severity tracks how much saccade-side support `move_b5` retains, which is why
  s397 (earliest saccades, alias of `move_b5` only −0.29) passes and s390
  (latest) is worst.

**The pre-registered fallback does not apply.** The plan's documented fallback
— "if cond ≥ 100, reduce `DIRECTION_HARMONICS` before dropping groups" — was
written for harmonic-driven collinearity. The measured failure is **kernel-tail
truncation at the Y window end**: `move_b5 ~ ctx_move_b5` contains no direction
harmonic at all, so reducing harmonics cannot fix it (it would only remove the
`dirdiff` copies of the same pair). Per the WP2 precedent this is reported as
failed-with-diagnosis, with the criterion intact and the *design*, not the
threshold, needing the change.

**Options for the fix (decision parked with Akhil, recommendation first):**

1. **Per-monkey kernel windows** (recommended): shorten the movement-locked and
   reward banks for Y to what the trial actually has room for, then re-run
   this QC to confirm cond < 100. Same principle as the per-monkey analysis
   window (arms are never pooled); uniform across all 10 Y sessions.
2. Data-driven **tail-basis dropping** — more surgical, but group widths would
   be decided per trial-set; two mechanisms for one problem.
3. **Accept the conditioning** — rejected: the collinear pair sits in the
   `context` group, which is exactly the CPI/coupling readout.

### RESOLUTION (same day — Akhil chose option 1; implemented and re-certified)

Per-monkey exceptions in `fef/config.py`, applied by the builder at
`build(monkey=…)`, explicit kwargs still win:

- `MOVE_WIN_MS_BY_MONKEY['Y'] = (−150, +200)` (6 bases kept);
- `REWARD_WIN_MS_BY_MONKEY['Y'] = (0, +80)` (4 bases kept, so the reward
  group width stays S-comparable);
- **plus a second, distinct degeneracy the window fix exposed**: with the
  windows fixed, 8/10 Y sessions still sat at cond 120–184, and the smallest
  Gram eigenvector was always the **lagged eye-position bank** — Monkey Y has
  ONE ramp speed and few saccade trials, so its position trace is ~linear in
  time on most trials (and its tracking velocity ~constant), making the
  ±200 ms lagged copies near-collinear (the second-difference of a line is
  zero). Two position lags span a line exactly; hence
  `POS_LAG_BASES_BY_MONKEY['Y'] = 2` and `EYE_LAG_BASES_BY_MONKEY['Y'] = 3`
  (velocity keeps the ~50–100 ms pursuit lead expressible). Trimming the
  position bank alone was measured insufficient (cond 148–184) — the
  single-ramp-speed velocity collinearity is real.

**Re-certified on all 26 sessions × 3 configs (78/78 rows, 0 failures):**

| arm | config | cols | cond | max alias | verdict |
|---|---|---|---|---|---|
| S ×16 | default / all-on / per_task | 228 / 246 / 228 | 71.0–99.8 | ≤ 0.295 | **PASS** (bit-identical to the pre-fix S rows — the dicts are exceptions-only) |
| Y ×10 | default / all-on / per_task | 208 / 214 / 208 | **45.1–93.2** | ≤ 0.330 | **PASS** — inside the S arm's own range |

Y's design is 208 columns (222 − 6 position-lag − 8 velocity-lag columns).
**The Y arm is unblocked for WP6.** Pinned by
`tests/test_design.py::test_monkey_Y_kernel_windows`.

## Result 3 — A5 degeneracy handling verified on all 26 sessions

- **`jump` dropped in 10/10 Y sessions** (single step-direction level, all
  backward, forward fraction 0.000) and retained in 16/16 S sessions; the
  config cross-check (`JUMP_DEGENERATE_MONKEYS`) raised nowhere.
- **Step-direction eras confirmed on the new export**: forward-step fraction
  0.499–0.503 in the six era-1 sessions, 0.247–0.251 in the ten era-2 sessions.
- **`magnitude` dropped for Y** under the all-on config in 10/10 (single
  eccentricity and single ramp speed), kept for S, and the **measured condition
  levels match config in 26/26 sessions** — including the exceptions 0142a
  (ramp {15, 20}) and 0147a (eccentricity {10, 15, 20}).
- Y budget asymmetry is exactly the documented one: saccade-exclusive 5 cols
  (go 4 + delay 1), pursuit-exclusive 0 (jump dropped). The S symmetric-budget
  test does not apply to Y.

## Result 4 — A6 closed: time-vs-task for the repeated-block sessions

`r(abs_time, ctx_main)`, measured for the first time on the two new
repeated-block sessions (frame-level equivalent; sign reflects block order):

| session | blocks | \|r\| | verdict |
|---|---|---|---|
| 0145a | mdir1/2 + purs1/2 (4) | **0.365** | best-decorrelated session in the S arm — the v1 pooling argument HOLDS here |
| 0146a | 4 | 0.463 | v1 measured 0.512 — holds on the new export |
| 0147a | 3 | 0.888 | v1 measured 0.773 — *worse* on the new export; its extra block does NOT decorrelate it |
| Ya_250522_s399 | mdir1 + purs1/2/3 (4) | **0.781** | repeats are pursuit-only, so task stays time-segregated — the pooling argument does NOT transfer |
| all other 22 | 2 | 0.60–0.99 | the expected time-segregated band |

The v1 claim "repeated-block sessions decorrelate time from task" survives for
0145a/0146a, was already marginal for 0147a, and is **false for
Ya_250522_s399** — any drift-vs-task argument must not lean on s399.

## S8 accounting

Zero sessions or configs failed to build or QC (78/78 rows clean). Nothing
was subsetted: full correct-trial sets, all groups reported. Dropped by the
degeneracy rules (all intentional, all recorded): `jump` (10 Y sessions),
`magnitude` (10 Y sessions, all-on config only). Per-probe rows are not
duplicated because skip_spikes designs are provably probe-independent (see
Method); the production per-probe trial sets (with artifact gates live) will
be re-checked by the WP6 staging QC on the fitted designs.

## Caveats that carry forward

1. Every Y number states its window (−200…+1350 ms, 39 bins); raw FDE is never
   comparable across the S/Y windows.
1b. Y's kernel banks differ from S (movement −150…+200 vs −150…+450, reward
   0…+80 vs 0…+250, eye lags 3/2 vs 5/5 → 208 vs 228 columns): per-column
   weight comparisons across arms are undefined for `movement`, `reward`,
   `eye_position`, `eye_velocity`; compare at the group/readout level only.
2. `magnitude_code` is a within-session z-score; 0142a/0147a are not
   level-comparable with other S sessions in any cross-session weight
   comparison.
3. Monkey Y h1 stimulus-flip: with all-backward pursuit, target-locked
   harmonic-1 shared/diff columns swap roles on the pursuit side (h2 does not
   flip); interpretation of Y's shared-vs-diff split must apply the
   convention in `fef/design/reparam.py`.
4. The GLM trial filter still uses `DROP_DEAD_TRIALS`; wiring the WP0.5
   recording-truncation gate into the converter is a WP5 staging decision
   (plan §5 open item 1).

## Figure

`figures/wp4/design_vs_behaviour_{0136a_lFEF, Ya_250619_s412_*}.png/.svg`
(`scripts/wp4_design_figure.py`): behaviour (eye position/velocity) on top, one
heatmap row per predictor group, real spike raster at the bottom, three trials
per task. Read a column top-to-bottom: `movement` lights at movement onset,
`catchup_saccade` at the grey ticks, `sustained` across the pursuit ramp,
`direction_diff`/`context` flip sign between tasks. The Y panel shows the
missing `jump` row, the 39-bin window — and, visibly, the saccade-side
truncation of the late movement/reward kernels that Result 2 quantifies.
