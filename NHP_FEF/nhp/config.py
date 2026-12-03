"""
config.py
=========
Configuration for the NHP FEF GLM/CPI pipeline.

Values marked VERIFIED were measured on `kendra_scrappy_0136a`; see
notebooks/01_convert_and_inspect.ipynb for the evidence behind each.
"""

import os

# ── Paths ─────────────────────────────────────────────────────────────────────
NHP_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO_ROOT = os.path.dirname(NHP_ROOT)

# Directory holding the raw per-session `<sess>_g0-<hash>.mat` files.
# Data now lives ONLY on the lab server (Pitt runyan-fs). Override with the
# NHP_SESSIONS env var if the mount path differs.
SERVER_ROOT = '/Volumes/Akhil Data/Akhil/FEF_Data'
SESSIONS_DIR = os.environ.get('NHP_SESSIONS', SERVER_ROOT)
SESSION_GLOB = '*_g0-*.mat'

# Results root — a subfolder on the SAME server, so nothing is written to the
# local machine. Injected into session_pipeline.BASE_DATA_PATH at runtime
# (see nhp.train). Override with NHP_RESULTS.
RESULTS_DIR = os.environ.get('NHP_RESULTS', os.path.join(SERVER_ROOT, 'model_results'))

# ── Task / context coding ────────────────────────────────────────────────────
# The whole CPI trick: label saccade trials context=1 and pursuit context=2, so
# the existing `vis_aud_ci` computation becomes the saccade-vs-pursuit CPI with
# no new maths. Codes 1/2 are required by the pipeline's context handling.
SACCADE_BLOCK = 'mdir1'
PURSUIT_BLOCK = 'purs1'
CTX_SACCADE = 1
CTX_PURSUIT = 2
CONTEXT_LABEL = {CTX_SACCADE: 'saccade', CTX_PURSUIT: 'pursuit'}

# ── Repeated task blocks ─────────────────────────────────────────────────────
# Most sessions record one block per task (`mdir1`, `purs1`). Two do not:
# 0146a has mdir1/mdir2/purs1/purs2 and 0147a has mdir1/mdir2/purs1, and in BOTH
# the blocks interleave in time rather than running as one saccade block then one
# pursuit block. Pooling every block of a task is worth doing on two counts:
#
#   * DATA. 0146a goes from 320 -> 480 correct saccade and 640 -> 1280 correct
#     pursuit trials; 0147a gains 35 saccade trials.
#   * CONFOUND. Because the blocks interleave (sac 7-920s, pur 947-2812,
#     sac 2855-3321, pur 3346-5258), pooling them drops 0146a's correlation
#     between session time and task identity from 0.821 to 0.512. Every other
#     session is time-segregated at ~0.72-0.87. These are therefore the only
#     sessions in which recording drift can be separated from task identity —
#     see INCLUDE_DRIFT, which is off precisely because of that confound.
#
# Verified identical between blocks before enabling: same xml
# (`dirmem_withhelp_varDelays` / `pursuit_task`) and the same condition levels.
# Set False to restore the single-block behaviour used up to this point.
POOL_TASK_BLOCKS = True
SACCADE_BLOCK_PREFIX = 'mdir'
PURSUIT_BLOCK_PREFIX = 'purs'

# ── Binning and trial window ─────────────────────────────────────────────────
# 25 ms, not 10: at 10 ms ~85% of bins are empty and Poisson FDE is floored by
# the binning (usable units 5 -> 45 going 10 -> 25 ms; tests/bin_size_sweep.py).
# Kernels span 400-600 ms so 25 ms stays well time-resolved, and it is ~2.5x
# cheaper. 50 ms lifts saccade FDE further but blurs the pursuit ramp.
BIN_MS = 25.0            # spike-count bin width

# Trial window, in ms relative to target onset (TARG_ON / PURSUIT_TARG_ON).
# VERIFIED against measured event times (medians, ms from START_TRIAL):
#   saccade : target 533  go 1360  movement 1562  reward 1789  end 2517
#   pursuit : target 1019 go 1019  movement 1118  reward 2270  end 2819
# The window must cover the pre-target baseline through the reward for BOTH
# tasks; [-200, +1500] does so with margin at each end.
WIN_PRE_MS = -200.0
WIN_POST_MS = 1500.0

# ── Trial filters ────────────────────────────────────────────────────────────
RESULT_CORRECT = 'CORRECT'   # VERIFIED: the `result` categorical label string
                             # (the numeric 150 lives in `dat.result`, not `tbl`)

# Step-ramp pursuit: which `jump` (step-direction) trials to keep.
# VERIFIED: `jump` takes only {-1, +1} — there is no 0 level, contrary to
# data_format_notes.txt which lists "0 = none".
#
# None = keep BOTH step directions. Keeping only backward steps discarded 50.3%
# of the correct pursuit trials (669 of 1330 on 0136a, the same ~50/50 split in
# every session), and pursuit is the under-fit task, so that was the largest
# single data lever in the file. `jump` is fully crossed with direction (82-85
# trials per angle x jump cell), so nothing is confounded by including it.
#
# THE STIMULUS GEOMETRY, measured on 0136a (see INCLUDE_JUMP / step_direction):
# this is a Rashbass step-ramp. The target steps by D along the ramp axis and
# then ramps at `speed` in direction `angle`. Projecting eye position onto the
# ramp axis, the forward-minus-backward offset plateaus at 2.2 deg (speed 10)
# and 4.2 deg (speed 20), i.e. D = speed x 105 ms — and the measured
# pursuitLatency median is 105 ms. So the BACKWARD step is sized to bring the
# target back to the fovea exactly at pursuit onset, and the FORWARD step leaves
# it ahead: 100% of jump=+1 trials show a catch-up saccade at median 125 ms,
# versus 48% at median 234 ms for jump=-1.
#
# The consequence for the design is that the target APPEARS at direction
# `angle + 180` on backward-step trials and at `angle` on forward-step ones, so
# the two cannot share target-locked direction columns. Set PURSUIT_JUMP_KEEP to
# -1 or +1 to restore a single-step-direction sample.
PURSUIT_JUMP_KEEP = None

MIN_REPS_PER_CONDITION = 5   # min trials per (task, direction)
ARTIFACT_SD = 3.0            # drop trials whose population rate exceeds this
                             # many SD from the session mean (paper's rejection)

# ── Stability gate: drop dead-recording trials ────────────────────────────────
# The two tasks are recorded in separate, time-segregated blocks (saccade first,
# then pursuit), and on kendra_scrappy_0136a the pursuit block runs down toward
# zero spikes: ~321 of 661 pursuit trials sit below 10% of the alive population
# rate (r = -0.87 with session time). Those dead trials are pure noise the model
# cannot fit, so they deflate FDE_pursuit and inflate |CPI| — a recording
# artifact, NOT a task property (early-pursuit rate matches saccade, ratio 1.08x).
# The high-rate ARTIFACT_SD rejection above only removes HIGH outliers, so this
# gate removes the LOW/dead tail: trials whose population rate falls below
# DEAD_RATE_FRAC of a robust "alive" baseline (median of the liveliest half).
# Task-blind (uses population rate only). Set DROP_DEAD_TRIALS=False to disable.
DROP_DEAD_TRIALS = True
DEAD_RATE_FRAC = 0.30       # keep trials with pop rate >= this x alive baseline

# ── Eye kinematics ───────────────────────────────────────────────────────────
# eyePos/eyeVel/eyeAcc are (n_ms, 2) = (horizontal, vertical), 1 ms resolution.
# VERIFIED in degrees: measured saccade amplitudes 10.45 / 19.51 deg against
# commanded 10 / 20 deg, direction error median 2.1 deg, peak speeds 485-840 deg/s.
EYE_H, EYE_V = 0, 1

# ── Predictor basis sizes ────────────────────────────────────────────────────
N_TARGET_BASES = 6       # raised cosines after target onset
N_MOVE_BASES = 6         # raised cosines around movement onset
N_GO_BASES = 4           # raised cosines after go cue (saccade only)
N_REWARD_BASES = 4       # raised cosines after reward
TARGET_WIN_MS = (0.0, 500.0)
MOVE_WIN_MS = (-150.0, 450.0)
GO_WIN_MS = (0.0, 400.0)
REWARD_WIN_MS = (0.0, 500.0)
# Narrower reward window used when SHARED_PREDICTORS_ONLY is set: at 500 ms the
# last basis falls past the end of the pursuit window (reward sits later in the
# pursuit trial), leaving it live on saccade trials only.
REWARD_WIN_SHARED_MS = (0.0, 250.0)

DIRECTION_HARMONICS = 2  # [cos t, sin t, cos 2t, sin 2t]

# ── Sustained (pursuit) predictors ───────────────────────────────────────────
# MEASURED PROBLEM (v1 design, 0136a_lFEF): the GLM explained saccade trials but
# essentially NOTHING on pursuit — FDE_pursuit median 0.000, 270/374 units at
# exactly 0, no unit above 0.1 — even though the pursuit data carries direction
# tuning nearly as strong as saccade (selectivity index median 0.234 vs 0.272).
# So the failure was in the design matrix, not the data. Two causes:
#
#   1. COVERAGE. Event kernels are short (movement spans [-150,+450] ms) but
#      pursuit is a sustained ramp from onset (bin ~30) to reward (bin ~145).
#      28% of pursuit bins carried <2% of peak event/direction energy, versus
#      7% for saccade — most of the pursuit epoch had no predictor at all.
#   2. NO SIGNED VELOCITY. The eye group held position (h, v) plus UNSIGNED
#      speed and acceleration magnitudes. Smooth-pursuit neurons encode the
#      DIRECTION of eye velocity, which no column represented.
#
# The fix adds a long sustained basis spanning the whole trial (interacted with
# direction, so tuning can persist through the ramp) and signed velocity vx/vy.
# Set INCLUDE_SUSTAINED = False to reproduce the original v1 design exactly.
# ── Shared-predictor constraint ──────────────────────────────────────────────
# CPI compares FDE between two tasks, so the two tasks must be given the SAME
# explanatory power. The mouse design does this: visual and audio each get a
# matched set (visual_context_pos / audio_context_pos, visual_stim_pos /
# audio_stim_pos) — symmetric by construction.
#
# The NHP design was NOT symmetric. Measured on kendra_scrappy_0136a, columns
# identically zero on one task but live on the other:
#
#     go             4 cols dead on every pursuit trial (pursuit FIX_OFF
#                    coincides with target onset, so there is no distinct cue)
#     reward         1 basis falls outside the pursuit window
#     task_nuisance  delay_boxcar + saccade_distance are saccade-only,
#                    pursuit_speed is pursuit-only
#
# Net: saccade could draw on 6 more live predictors than pursuit, inflating
# FDE_saccade for structural reasons and biasing CPI positive — the same
# direction as the asymmetry that makes the metric uninterpretable.
#
# With this set, the design is restricted to predictors defined on BOTH tasks:
# the `go` and `task_nuisance` groups are dropped and the reward window is
# narrowed so every basis is live in both. Set False to restore the asymmetric
# design (the fitted results in results/ up to v1.2 used False).
SHARED_PREDICTORS_ONLY = True

# ── Catch-up saccades ────────────────────────────────────────────────────────
# `saccades` records every detected saccade. On pursuit trials these are the
# catch-up saccades made while tracking the ramp, and apart from the one primary
# movement NOTHING in the design accounted for them. Measured on
# kendra_scrappy_0136a, inside the analysis window and >150 ms from move_onset:
#
#     pursuit : 4.29 unmodelled saccades/trial, 100% of trials have >= 1
#     saccade : 1.75 unmodelled saccades/trial,  90% of trials have >= 1
#
# ~4.3 unexplained saccadic events per pursuit trial in a saccade-related area,
# 2.5x more than the saccade task — matching the direction of the FDE asymmetry
# that makes CPI uninterpretable. Modelled as a plain nuisance kernel shared
# across both tasks (no direction interaction, no per-task split) so the group
# cannot absorb variance the CPI is meant to measure.
INCLUDE_CATCHUP = True
N_CATCHUP_BASES = 6
CATCHUP_WIN_MS = (-100.0, 300.0)
CATCHUP_EXCLUDE_MS = 150.0   # saccades this close to move_onset belong to `movement`

# ── Eye-kinematic lags ───────────────────────────────────────────────────────
# The eye regressors previously entered INSTANTANEOUSLY: rate at time t as a
# linear function of eye signal at time t, with no temporal basis at all. A
# saccade response is a point event so the event kernels carry its timing, but a
# pursuit response is driven by the continuous velocity signal AND leads it by
# ~50-100 ms in FEF. A window spanning negative lags lets activity lead the eye.
INCLUDE_EYE_LAGS = True
N_EYE_LAG_BASES = 5
EYE_LAG_WIN_MS = (-200.0, 200.0)   # negative = neural activity LEADS the eye

# ── Symmetric task-specific predictors (predictor-additions review) ───────────
# "Shared design" in the mouse sense = SYMMETRIC BUDGET, not identical columns:
# visual gets visual_stim, audio gets a matched audio_stim, each zero in the
# other context. So each task gets its physiologically-appropriate regressors and
# neither is starved. Here:
#   saccade side : `go` (FP-offset / go-cue kernel; memory-guided saccade only)
#                  `delay` (memory-period boxcar, target onset -> go)
#   pursuit side : `target_velocity` (reconstructed step-ramp target vx, vy)
#                  `retinal_slip`    (target_vel - eye_vel; the FEF pursuit drive)
# target_velocity/slip are the pursuit sensory drive the v1 design lacked, which
# under-fit true pursuit cells and inflated |CPI| (a CPI-validity issue).
INCLUDE_GO = True
INCLUDE_DELAY = True
# Both pursuit sensory-drive groups are OFF: the ablation (tests/ab_slip.py)
# showed neither lifts held-out FDE_pursuit over eye_velocity alone
# (eye+slip +0.0003, eye+target -0.0003 on 0136a_lFEF). Eye velocity already
# carries the target motion during tracking (eye ~= target), so slip = target -
# eye and target velocity are redundant on top of it. Pursuit is served by the
# SHARED groups: sustained / sustained_direction (the ramp) + signed
# eye_velocity (the pursuit direction). Flip either on to restore + re-test.
INCLUDE_TARGET_VELOCITY = False
INCLUDE_RETINAL_SLIP = False
# target_velocity / slip are velocity signals like eye_velocity, so they reuse
# the eye lag basis (INCLUDE_EYE_LAGS / N_EYE_LAG_BASES / EYE_LAG_WIN_MS).

# ── Drift (nonstationarity guard) ─────────────────────────────────────────────
# Slow baseline over normalized session time. mdir1 and purs1 are recorded in
# separate, time-segregated blocks, so slow Neuropixels drift is confounded with
# task and could masquerade as CPI. This covariate absorbs the GRADED part of the
# drift; the DEAD-recording tail is handled by trial exclusion (step 2), because
# a covariate cannot recover units that have run down to zero spikes.
#
# OFF by default: measured r = 0.886 between the drift basis and the context
# indicator on kendra_scrappy_0136a — because the tasks are time-segregated, a
# session-time trend is nearly the same variable as task identity, so the
# covariate would fight the `context` term CPI is read from. Drift is handled by
# EXCLUDING dead-recording trials (step 2). Flip on for interleaved-task sessions.
INCLUDE_DRIFT = False
N_DRIFT_BASES = 4        # cos(k*pi*t) trend basis over normalized session time

INCLUDE_SUSTAINED = True
N_SUSTAINED_BASES = 8
SUSTAINED_WIN_MS = (0.0, 1500.0)   # from target onset; spans target -> reward
INCLUDE_SIGNED_VELOCITY = True
INCLUDE_SIGNED_ACCEL = False   # signed eye accel (eye_ax/ay) in the velocity group;
                               # pursuit-initiation drive — under predictor testing.

# ── Predictor additions from the variable inventory (see VARIABLES.md) ───────
# Decided by ablation (tests/ab_predictors.py), matching how every other optional
# group here was decided. Measured on 4 probes (0136a/0137a x lFEF/rFEF), 50 units
# each, 40 ms bins, equalize_contexts=True to match the production fit.
#
# UNIQUE contribution to held-out FDE_pursuit — all-groups-on minus
# leave-one-out, paired per unit, * = Wilcoxon p < 0.05:
#
#   group               0136a_l    0136a_r    0137a_l    0137a_r   verdict
#   jump              +0.00158*  +0.00104*  +0.00091*  +0.00075   ON  (4/4 pos)
#   stim_offset       +0.00065   +0.00225*  +0.00248*  +0.00071*  ON  (4/4 pos)
#   catchup_direction +0.00222*  +0.00085   +0.00054   +0.00134*  ON  (4/4 pos)
#   magnitude         +0.00111*  +0.00028   -0.00002   +0.00044   OFF (1/4 sig)
#   step_direction    +0.00415*  -0.00043   -0.00020   +0.00013   ON  (correctness)
#
# All groups on beat base on FDE_pursuit on all four probes (p < 0.02 each).
#
# NOTE on the ablation harness: it MUST pass equalize_contexts=True. The older
# tests/ab_*.py scripts do not, which is harmless for them (their arms share one
# trial set) but was not harmless here — see PURSUIT_JUMP_KEEP.

# STEP DIRECTION. The direction the target APPEARS at, as opposed to the
# direction it then moves in. They differ only on backward-step pursuit trials,
# where the target is displaced to `angle + 180` before ramping through fixation
# (see PURSUIT_JUMP_KEEP). With both step directions pooled, a single set of
# target-locked direction columns has to fit stimuli on opposite sides of the
# fovea, so the target-locked harmonics use step direction while the movement-
# and sustained-locked harmonics keep using the movement direction `angle`.
# Zero extra columns; it re-signs existing ones.
INCLUDE_STEP_DIRECTION = True

# JUMP main effect: step direction x target-onset kernels. Lets the onset
# transient differ in size/time between forward and backward steps, on top of
# the re-signed direction columns above. Pursuit-side only (zero on saccade).
INCLUDE_JUMP = True

# STIMULUS OFFSET. Each task's visual stimulus ends inside the analysis window
# and neither end is modelled:
#   saccade : TARG_OFF, the memory-guided flash ending ~117 ms after onset
#   pursuit : PURSUIT_TARG_OFF, the ramp ending ~1017 ms after onset, followed
#             17 ms later by TARG3_ON, a NEW fixation target
# The pursuit one is the serious omission — a visual+motor transient in the
# middle of the window with only the slow `sustained` basis covering it, where
# the saccade-side events sit within ~120 ms of kernels that already exist.
# One shared group anchored on each task's own offset event: symmetric budget,
# same as `target`/`movement`.
INCLUDE_STIM_OFFSET = True
N_STIM_OFFSET_BASES = 4
STIM_OFFSET_WIN_MS = (0.0, 400.0)

# CATCH-UP SACCADE DIRECTION. `catchup_saccade` fits every non-primary detected
# saccade with one amplitude- and direction-blind kernel bank, but there are
# 4.35 of them per pursuit trial (100% of trials, median 1.34 deg, p90 9.49) in
# a saccade-selective area. This adds direction: the multi-event kernels are
# weighted by cos/sin of each saccade's own executed direction.
INCLUDE_CATCHUP_DIRECTION = True
CATCHUP_HARMONICS = 1        # [cos t, sin t] per catch-up saccade

# STIMULUS MAGNITUDE — the missing half of "target location". Each task has a
# balanced 2-level magnitude that no predictor group reads:
#   saccade : distance, 10 / 20 deg eccentricity (exactly 25 trials per
#             angle x distance cell)
#   pursuit : speed, 10 / 20 deg/s (81-84 per angle x speed cell)
# FEF is amplitude-tuned as well as direction-tuned. One shared group carrying
# each task's own magnitude, z-scored WITHIN task so it cannot alias context.
#
# OFF: positive on 3 of 4 probes but significant on only one, mean +0.00045 —
# the same effect size at which `retinal_slip` (+0.0003) and signed accel
# (+0.0005) were rejected, and it costs 12 columns. Not a null result, an
# underpowered one: worth revisiting across more probes, or restricted to the
# units where amplitude tuning is expected rather than the top-50 by rate.
INCLUDE_MAGNITUDE = False

# ── Responsiveness / CPI thresholds (match the mouse analysis) ───────────────
# ── Functional coupling (ports the mouse §2.2 coupling readout) ───────────────
# Coupling model = base design + add_coupling_predictor: the top COUPLING_N_PCS
# population PCs, each convolved with COUPLING_N_LAG_BASES causal raised cosines
# spanning COUPLING_LAG_FRAMES bins. Within-probe population (each hemisphere is
# its own population). Coupling GAIN per neuron = mean over tasks of
# (FDE_coupling_task - FDE_base_task), matching the mouse Fig-4 definition.
#
# The scientific test: Pearson r between |CPI| and gain among gated neurons.
# The mouse PPC value is r ~ -0.27 (context-INVARIANT neurons couple MORE). This
# asks whether FEF replicates that. NB the RNN work found this slope
# noise-dominated across seeds, so it is read multi-seed, and controlled for
# firing rate (both gain and |CPI| co-vary with pursuit-epoch rate).
COUPLING_N_PCS = 5
COUPLING_N_LAG_BASES = 4
COUPLING_LAG_FRAMES = 12   # ~480 ms at 40 ms bins (was 20 at 25 ms; retuned when
                           # 40 ms was adopted — keep matched to BIN_MS so the
                           # coupling window stays ~500 ms, the mouse's ~512 ms).
INVARIANT_THRESH = 0.1     # |CPI| < this  -> CI (context-invariant) for the gap test
COUPLING_CD_THRESH = 0.4   # |CPI| >= this -> CD; mouse used the same split

RESP_THRESHOLD = 0.1     # per-context FDE above which a unit is "responsive"
CI_THRESH = 0.33         # |CPI| < this  -> context-invariant
CD_THRESH = 0.67         # |CPI| >= this -> context-dependent

# Responsiveness gate mode (see nhp/cpi.py::classify):
#   'either' — responsive if EITHER per-task FDE > RESP_THRESHOLD. This keeps the
#              context-dependent / edge population (well modelled in one task,
#              silent in the other) that a both-tasks gate discards. Because the
#              two tasks share one predictor budget, a unit fit in one task but
#              not the other is genuine context-dependence, not a design gap — so
#              its silence is interpretable, and it belongs in the sample.
#   'full'   — legacy: FDE_full > RESP_THRESHOLD, optionally AND both per-task
#              FDEs > MIN_TASK_FDE (require_task_signal). Kept for back-compat.
# 'either' also avoids the pooled-gate pathology that 'full' has: a pure
# between-task rate difference clears FDE_full while explaining nothing within
# either task (CPI 0 -> false "CI"); requiring one task to individually clear
# RESP_THRESHOLD rules that out.
GATE_MODE = 'either'

# Minimum per-task FDE required in BOTH tasks before a unit's CPI is read.
# This is NOT a refinement of RESP_THRESHOLD, it is a separate necessary
# condition: FDE_full and the per-task FDEs are scored against different nulls
# (pooled grand mean vs each task's own mean), so a unit can clear FDE_full on a
# pure between-task rate difference while explaining nothing within either task.
# Its CPI is then 0/(0+eps) = 0, which reads as "context-invariant" when the
# unit is in fact maximally context-dependent. See nhp/cpi.py::classify.
MIN_TASK_FDE = 0.02


def probe_date_key(sess_number: str, probe_label: str) -> str:
    """
    Pipeline `date` key for one probe, e.g. '0136a_lFEF'.

    Each probe is fit as its own population, so it gets its own results
    directory under RESULTS_DIR/{monkey}/{date}/.
    """
    return f'{sess_number}_{probe_label}'
