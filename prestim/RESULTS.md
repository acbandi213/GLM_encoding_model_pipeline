# Pre-stimulus context ramping in PPC (AVC task) — results

Testing whether the Bassi et al. 2026 pre-stimulus mechanism operates in the AVC
cross-modal task, where context is **blocked and never cued**, so any pre-stimulus
context signal is an *internally generated prior* rather than an externally imposed one.

**Dataset.** 40 sessions, 7 mice, 62,519 neurons (25,406 task-responsive), 8,202 valid
unisensory trials. Visual (`context == 1`) and audio (`context == 2`) only — congruent
trials and the VACANT/priming sessions are excluded everywhere.

All numbers below are from the complete 40-session run. Statistics are the paper's
convention: per-neuron preferred-minus-non-preferred difference, averaged within session,
then a two-sided paired permutation test **across sessions** (10,000 iterations,
n = number of sessions), Bonferroni-corrected across classes.

---

## 1. What was built, and why it had to be built

The existing epoch files (`neural_activity_windows_dff.npz`) could not be used. Their
`baseline` block is `trial_data[0:15]` — **trial-start-locked, not stimulus-locked** —
while stimulus onset is a median of 9 frames into the trial, so on ~83% of trials the
"baseline" already overlaps the stimulus.

So a new cache was built: `stim_locked_windows.npz`, ±2 s around stimulus onset at 15 Hz
(61 frames), for all 40 sessions.

**Stimulus onset** is the frame at which the animal reaches **maze position y = 50**. That
is the onset for *both* contexts and is the same landmark the GLM itself uses
(`predictor_builder.audio_start_position = 50.0`; the visual predictors also run from
`stim_onset`). The trial dict calls it `events['sound_onset']`, which is a misnomer.

**Trials had to be stitched.** At 15 Hz a 1 s pre-stimulus window is 15 frames, but onset
is only ~9 frames into the trial, so the window runs back into the previous trial's ITI.
Trial *n−1* is concatenated onto trial *n* and the window sliced in stitched frame space,
which is only legitimate if the two trials are temporally contiguous.

**Contiguity was verified at the source**, not assumed: in `imaging.pkl.gz` the ViRMEn
iteration indices satisfy `start_it[n] == iti_end_it[n−1] + 1` for **416/416** consecutive
pairs in the checked session. The session is one continuous stream that trials tile with
no gaps. Trials are still required to satisfy `Trial[i] − Trial[i−1] == 1`; **97.2%**
survive on average (minimum 87.6%, no session below 80%).

### Two corrections to the spec's assumptions

**Frame rate is 15.0 Hz, confirmed from suite2p `ops['fs']` in every session** — not the
`sampling_rate: 15.6` recorded in `session_pipeline.save_glm_data`, which is stale. The
spec's proposed ITI-based check would not have worked: the ITI here is a *constant* ~5 s
(≈299 ViRMEn iterations) regardless of outcome, not 3 s after correct and 5 s after error.
**`prev_outcome` therefore does not change the ITI length**, contrary to §2.4.

**The pre-stimulus window is not a quiet baseline.** The trial starts ~0.6 s before
stimulus onset, so the [−1, 0) s window contains the tail of the previous ITI, the
teleport, and the first ~0.6 s of running. Bassi's [−0.3, 0) s window lies **entirely
inside the current trial on 100% of trials** — it is the run-up from y ≈ 20 to y = 50.
Splitting trials by time-to-onset shows the large population transient near t = 0 tracks
the **trial start** with slope ≈ 0.64, i.e. it is mostly a running-onset event with a
smaller stimulus-locked component on top.

The genuinely stimulus-locked response is visible in the sensory classes: Visual-class
neurons are flat until exactly t = 0 and then step up, peaking at **+0.2 s**. That is the
positive control confirming alignment, together with y_position crossing 50 at t = 0 on
**100%** of valid trials.

**Consequence for the analysis.** Because onset is a *position* landmark, the number of
frames from trial start to onset is a behavioural (running-speed) variable — and it
**differs between contexts**. Animals reach position 50 later in audio blocks. Since the
running transient sits inside the pre-stimulus window and its position depends on that
variable, it can manufacture an apparent context difference. It is therefore balanced on
and carried as a covariate throughout (`frames_to_stim`), and it comes out significant in
the trial-level mixed model (p = 0.0014) alongside speed (p = 0.0032). This confound is
real and is controlled, not ignored.

---

## 2. Result 1 — the pre-stimulus context signal lives in context-dependent neurons

**This is the clearest positive finding, and it is the H2 test.**

| population | pref − non-pref (ΔF/F) | p (Bonf.) |
|---|---|---|
| **CD** (\|CPI\| ≥ 0.8, n = 3,512) | **+0.0076** | *** |
| **CI** (\|CPI\| < 0.1, n = 6,668) | −0.0007 | n.s. |
| **CD − CI**, paired across sessions | **+0.0083 [+0.0036, +0.0142]** | **p = 0.0002, n = 40** |

It replicates three independent ways:

- **Deconvolved activity:** CD − CI = +0.0012, p = 0.0001.
- **Context-axis weights:** CD neurons carry **+13.3%** more |weight| in the
  cross-validated context axis than CI neurons ([+0.075, +0.194], p = 0.0002, n = 40).
- **Decoding:** context decodes better from CD neurons (0.713) than CI neurons (0.653) at
  matched n.

**Meaning.** The context-invariant backbone is stable *before* the stimulus as well as
during it; the context-dependent periphery is where the pre-stimulus gate is applied.
This is the result that ties the two papers together, and it is the one I would build a
figure around.

---

## 3. Result 2 — the effect is not drift, satiety, or time-in-session

Contexts are blocked, so context is confounded with time. Three independent controls:

**Pseudo-context null (the important one).** Each block is split into early and late
halves and the *identical* selectivity pipeline is run contrasting halves within the same
context — the effect size attributable to time separation alone.

| | selectivity (ΔF/F) |
|---|---|
| real (visual vs audio) | **+0.0139** |
| pseudo (early vs late, same context) | +0.0033 |
| **real − pseudo** | **+0.0106 [+0.0084, +0.0130], p = 0.0001, n = 40** |

The real effect is **4.2× the time-only null** and significantly above it. Reporting
against zero alone would have overstated it by that factor.

**Sign consistency across blocks.** Each unisensory block is contrasted against the
temporally *adjacent* block(s) of the other context, so a monotone drift is differenced
out locally. Blocks of the same context agree in sign in **33/52 session × context pairs
(63.5%, chance 50%)**, and **74.8% of all 143 blocks** point toward the preferred context
(per-session mean +0.0020, p = 0.0001, n = 39). A drift artefact cannot reverse with the
block sequence, so this is consistent with a genuine context effect.

**Previous outcome.** The effect is present after both correct (+0.0026, p = 0.0001) and
error (+0.0026, p = 0.020) trials.

**Kinematics.** Context differences in movement during the pre-stimulus window are mild:
after Bonferroni correction, 0.7–2.0 of the 15 pre-stimulus frames differ, depending on
channel. The comparison also survives quantile-matching on pre-stimulus speed and partial
regression on `[speed, y_position, view_angle]`.

---

## 4. Result 3 — H1 holds on deconvolved activity but the ΔF/F *level* is unreliable

This is the finding that needs the most care, because the two signals disagree in sign.

**Deconvolved activity (trustworthy).** Visual and Audio classes are the two largest
effects, both positive, ~2.7× Kinematics — exactly the H1 prediction:

| class | pre-stim level | 1 s slope | 500 ms slope |
|---|---|---|---|
| **Visual** | **+0.00127** *** | **+0.00183** *** | **+0.00442** *** |
| **Audio** | **+0.00122** *** | **+0.00191** *** | **+0.00385** *** |
| Kinematics | +0.00047 *** | +0.00055 *** | +0.00132 * |
| Choice | +0.00046 *** | +0.00058 *** | +0.00102 n.s. |
| Outcome | +0.00026 n.s. | +0.00032 n.s. | +0.00027 n.s. |

The calcium-decay-robust 500 ms slope is the *largest* effect for both sensory classes,
which is the opposite of what a decay artefact would produce.

**ΔF/F (mixed).** The *slope* agrees with deconv and is again largest for the sensory
classes (Visual +0.0086 ***, Audio +0.0096 ***). But the *level* **reverses sign** for
exactly those classes (Visual −0.0069 *, Audio −0.0089 **) while Kinematics (+0.0042 ***)
and Outcome (+0.0064 **) go positive.

**Meaning.** In the preferred context, sensory neurons start *lower* and ramp *more
steeply* in ΔF/F, converging on a larger response. The ΔF/F level in a 300 ms window that
sits on the decaying tail of the previous trial is not a clean measure of pre-stimulus
state — §2.5's concern, showing up as an actual sign flip. **Report the deconvolved
result and the slope; do not report the ΔF/F level as the headline.** If the ΔF/F level
had been taken at face value it would have supported the *opposite* conclusion.

**A caveat that must travel with this result.** The sensory-class finding is
**labelling-dependent**. The GLM-based preferred context and Bassi's response-based SMI
labelling agree on only **58.7%** of sound-modulated neurons (60.9% among responsive), and
under the SMI labelling the Visual and Audio effects drop to non-significant (Visual
p = 1.0, Audio remains p = 0.0015). The CD/CI result (§2) does not depend on this choice.

---

## 5. Result 4 — H3 is not supported

**Test A (gain).** The pre-stimulus context projection does *not* predict the size of the
subsequent sensory response in the predicted direction:

- matching stimulus axis: r = −0.024 (per-session p = 0.39)
- non-matching axis: r = +0.058 (per-session p = 0.039)

Selective filtering predicts positive-for-matching and negative-for-non-matching. Both
effects are tiny and the significant one has the **wrong sign**.

**Test B (behaviour).** Accuracy rises across within-block quintiles of the pre-stimulus
projection (0.675 → 0.710), but the mixed model with session and block random effects
gives **p = 0.18**. Not significant.

**Meaning.** The pre-stimulus context signal is present and is carried by CD neurons, but
this analysis provides no evidence that it gates the sensory response or predicts accuracy
trial-by-trial. That is a real negative and should be reported as one.

---

## 6. Result 5 — pre-stimulus context decoding is *not* by itself evidence

This is the most important methodological caution in the whole analysis.

| population | accuracy |
|---|---|
| All responsive | 0.674 |
| CD | 0.713 |
| Visual + Audio | 0.704 |
| Kinematics | 0.666 |
| CI | 0.653 |
| Label shuffle (null) | 0.527 |
| **Block-label shuffle within session time (null)** | **0.688** |

Against the naive shuffled-label null, 0.674 vs 0.527 looks like a strong context signal
(p = 0.0001). But when block *identities* are permuted while the temporal block structure
is preserved, the null reaches **0.688** — and the real value sits **significantly below
it** (−0.0138, p = 0.033).

**Meaning.** In a blocked design, pre-stimulus population state drifts slowly and blocks
are contiguous chunks of time, so ~0.69 decoding accuracy is obtainable from *any*
block-shaped labelling. Pre-stimulus context decoding on its own therefore says nothing
here. The per-neuron preferred-vs-non-preferred contrast (§2, §3) is the right instrument
because it has an internal control the decoder lacks.

**The same caveat applies to the emergence analysis.** Decoding accuracy rises
monotonically with position in block (0.626 → 0.803 from trials 0–4 to 40+), which looks
like context inference sharpening over ~10–20 trials. But the per-neuron effect is
**flat** across the same bins (+0.0019 to +0.0025), and distance-from-switch is exactly
what the drift null exploits. I would not claim inference dynamics from this.

---

## 7. Bottom line

**Supported.** There is a pre-stimulus context signal in PPC, it is above the time-only
null by a factor of 4.2, it is consistent across blocks and across previous outcomes, and
it is carried preferentially by **context-dependent** neurons rather than the
context-invariant backbone (H2). On deconvolved activity, sensory-encoding neurons show
the largest pre-stimulus level and ramp effects (H1).

**Not supported.** The pre-stimulus state does not predict the magnitude of the sensory
response or trial-by-trial accuracy in this dataset (H3).

**Do not report.** ΔF/F pre-stimulus *level* (sign-flips vs deconvolved); raw
pre-stimulus context decoding (does not beat the block-shuffle null); the emergence
trajectory as evidence of inference (tracks drift).

**Caveats to state in any write-up.** The pre-stimulus window contains the trial start and
running onset rather than a quiescent baseline; time-to-onset differs between contexts and
is controlled but not eliminated; and the sensory-class result depends on which
preferred-context labelling is used.

---

## 8. Files

| path | what |
|---|---|
| `prestim/build_stim_locked_cache.py` | cache builder; CLI, restartable, atomic writes |
| `prestim/prestim_analysis.py` | all analysis functions (loading, labels, measures, population, controls, stats) |
| `prestim/cache_build_log.csv` | per-session build record (40 rows, 0 errors, 8.40 GB) |
| `prestim/results_summary.csv` | one row per test: effect, CI, n, p, control survived |
| `analysis/notebooks/Prestim_context_ramping.ipynb` | figures; one figure per cell |
| `figures/prestim/*.svg` | figure output |
| `{BASE_DATA_PATH}/{mouse}/{date}/stim_locked_windows.npz` | per-session cache |
| `{BASE_DATA_PATH}/{mouse}/{date}/stim_locked_trials.csv` | per-session trial table |

Rebuild the cache with:

```bash
python -m prestim.build_stim_locked_cache --task avc --workers 3
```

### Known issue in the notebook

The `block_sign_consistency` summary line in the confounds cell uses an inline lambda with
a Python precedence trap — `a.all() or b.all() if len(s) > 1 else np.nan` parses as
`a.all() or (b.all() if len(s) > 1 else np.nan)`, which lets single-block groups leak in
and reports ~1.9% instead of the correct 63.5%. Replace that line with the tested helper:

```python
agree_blocks = pa.block_sign_agreement(block_signs)
print(f"blocks of the same context agree in sign in {agree_blocks['agreement']*100:.1f}% "
      f"of session x context pairs (n = {agree_blocks['n_pairs']}, chance = 50%)")
print(f"{agree_blocks['frac_blocks_positive']*100:.1f}% of {agree_blocks['n_blocks']} "
      f"blocks point toward the preferred context")
```
