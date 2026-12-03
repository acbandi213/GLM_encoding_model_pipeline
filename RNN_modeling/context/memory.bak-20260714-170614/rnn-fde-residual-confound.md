---
name: rnn-fde-residual-confound
description: "N=256 two-axis FAILED (+0.527) — but the diagnosis is NOT CD-block scaling: coupling gain tracks LEFTOVER RESIDUAL (1-FDE), and the RNN's CI backbone is TOO well fit (FDE 0.477 vs real 0.265). Verified against the real 40-session dataset."
metadata: 
  node_type: memory
  type: project
  originSessionId: 932babde-f700-4fba-b258-49664bbf7944
---

**The N=256 definitive test of the two-axis model (`model_encoding.py`) FAILED (2026-07-14).**
Config: seed 1, N=256, iters 1000, cs=0.7, cg=0.15 (tag `enc_N256_s1_a9791279`).
GATE-1 global LOO slope = **+0.527** (want <0; data −0.27). CI gain 0.072 ≤ CD gain 0.185.
Better than the sensory-only-CD model (+0.753, CD 0.318) but the SIGN IS STILL WRONG.

**The redesign's own goal WAS achieved** — so "fragment CD across encoding types" is NOT the fix:
- CD is genuinely spread: functional-CD spread {kinematics 9, choice 22, outcome 5, sensory 3, mixed 6}.
- Population healthy: responsive 107/256 (0.418, real 0.406 ✓), CD two-sided (visCD 27 / audCD 18), acc 0.893.
- Fragmenting axis 1 did not help because the slope is not caused by the CD block at all (see below).

**THE REAL DIAGNOSIS (quantitative, verified vs the real data):**
1. **The slope lives INSIDE the backbone, not between blocks.** Within structural-CI units only,
   corr(gain,|CPI|) = **+0.583** (n=85). Holding structural class constant does not remove it. The
   structural design is actually working, just swamped: struct-CI gain 0.126 > struct-CD gain 0.108,
   corr(gain, struct_CD) = −0.069 (correct sign, tiny).
2. **Coupling gain ≈ f(leftover residual) = f(1 − FDE).** corr(fde_total, gain) = −0.374.
3. **|CPI| is fit-quality contaminated by construction.** CPI = (fde_vis − fde_aud)/(fde_vis + fde_aud + 1e-8)
   [`core/session_pipeline.py:625`] — a RATIO with fit quality in the DENOMINATOR, so a badly-fit unit
   gets a noise-dominated ratio pinned near ±1 = spuriously "CD". RNN: corr(fde_v+fde_a,|CPI|) = −0.747;
   worst-fit quartile 85.2% CD, best-fit quartile 0.0% CD. Slope decays as the confound predicts:
   +0.53 (all) → +0.17 (best half) → **+0.01 (best quartile)**. Partial corr controlling FDE = +0.40
   (does NOT fully collapse → contamination is a large driver, NOT the whole story).

**THE DECISIVE COMPARISON — ran the same analysis on the REAL data** (mounted at
`/Volumes/Akhil Data/Akhil/ProcessedData`, 40 fitted sessions, pooled n=25,406 responsive ≈ the paper's
25,114; reads `<mouse>/<date>/GLM_uni_results/GLM_uni_full.pkl`, no refit needed):

| quantity | REAL | RNN N=256 |
|---|---|---|
| fraction responsive | 0.406 | 0.418 ✓ |
| CD fraction (|CPI|≥0.8) | **0.138** | **0.421** (3.0× too many) |
| mean FDE of CI units | **0.265** | **0.477** ← THE ANOMALY |
| mean FDE of CD units | 0.196 | 0.191 ✓ (matches!) |
| FDE ratio CD/CI | **0.740** | **0.400** |
| corr(fde_v+fde_a,|CPI|) | **−0.404** | −0.747 (1.9× stronger) |
| worst-fit quartile → frac CD | 0.314 | 0.852 |

**KEY: the confound EXISTS IN THE REAL DATA TOO (−0.404, consistent across all 40 sessions, range
−0.49…−0.28) and the real data STILL yields −0.27.** So the confound alone is not the discriminator.
The discriminator is the **CI backbone's FDE**: the RNN's CD units are fit ~exactly like real CD units
(0.191 vs 0.196), but the RNN's CI backbone is fit ~2× too well (0.477 vs 0.265) → no residual left to
couple (gain 0.072) while CD retains residual (0.185) → CD couples more → positive slope. This is the
quantitative confirmation of the Phase-5 qualitative note "the CI backbone is too well-modeled".

**=> The target is now a NUMBER, not a knob feel: drive CI FDE 0.477 → ≈0.265 while holding CD ≈0.19
(match the real CD/CI FDE ratio 0.74 and CD fraction 0.138).** The backbone needs MORE shared UNMODELED
variance. `ci_shared_noise` is the knob that injects exactly that (export-only → one training serves a sweep).

**CORRECTIVE TO THE HANDOFF:** `CLAUDE_CODE_PHASE5_TWOAXIS_HANDOFF.md` suggests strengthening the gate
(`cd_gate_off` → 0.05–0.10) to push more units past |CPI|≥0.8. **That is the WRONG direction** — a harder
gate silences CD units further in their non-preferred context, lowering their FDE and pushing them deeper
into the noise tail that manufactures the positive slope. The RNN already has 3× too many CD units.

**DIAGNOSIS CONFIRMED, AND `ci_shared_noise` IS A DEAD END (cs sweep at N=256, export-only, 2026-07-14).**
The control worked — cs=0.0 (no shared gain) gives the HIGHEST CI FDE, exactly as the residual-variance
diagnosis predicts. But cs is **bounded well short of the target** and cannot reach CI FDE 0.265:

| cs | 0.0 | 0.7 | 1.2 | 1.8 | REAL target |
|---|---|---|---|---|---|
| mean FDE of CI units | 0.581 | 0.477 | **0.357** (floor) | 0.406 (rises!) | **0.265** |
| fraction responsive | 0.480 | 0.418 | 0.309 | **0.133** | 0.406 |
| FDE ratio CD/CI | 0.380 | 0.400 | 0.561 | 0.499 | 0.740 |
| corr(fitquality,\|CPI\|) | −0.738 | −0.747 | −0.538 | — | −0.404 |

**cs=1.2 LOO = +0.079 is DEGENERATE, NOT progress — do not read it as a near-pass.** The slope fell
+0.527→+0.079 but **both gains went NEGATIVE (CI −0.031, CD −0.025)**: a negative gain means the network PCs
make held-out prediction WORSE, i.e. the coupling signal COLLAPSED. The "flat" slope is a correlation between
two near-zero noise quantities, not a reproduction. This is the memory's "cs=1.0 over-modulates → gains
collapse" warning, now confirmed at N=256. **So cs is bounded from BOTH ends — below by an unreachable FDE
target, above by coupling collapse. There is no window; the lever is closed.**
**IMPLICIT GATE CRITERION, NOW EXPLICIT: a valid config needs SUBSTANTIAL POSITIVE gains (data 0.06–0.09)
AND a negative slope.** Any config reporting a good slope with ~zero gains is measuring nothing — always check
`ci_mean_gain`/`cd_mean_gain` before believing a slope.

CI FDE is **non-monotonic** — it bottoms at ~0.357 (cs≈1.2) then RISES. Cause: **survivorship bias** — as cs
grows, marginal units fall under the responsive threshold (FDE>0.1), so the surviving "CI" units are the
best-fit ones and their mean climbs back (at cs=1.8 only 4 CI units remain — noisy but directionally clear).
CD FDE stays ~0.19–0.22 throughout (the shared gain is CI-specific, as designed). **So cs cannot hit the
target at any value; do NOT keep tuning it.** Raising cs also craters responsiveness (0.133 vs real 0.406).

**NEXT LEVER (Akhil approved 2026-07-14): `nuisance_gain` — possibly the MECHANISM, not a confound.**
`task_behav.nuisance_gain` (m2/m3 "spontaneous" movement) is exported as `movement.nuisance_*` but NOT
modeled by the base GLM's velocity predictors → at gain>0 it is an **UNMODELED, context-invariant, low-rank
shared signal** on the units that read out movement (the CI backbone, via `motor_route`). That is EXACTLY the
missing ingredient. The two-pop build set it to **0** as a "design-review confound" (`task_behav.py:83-90`)
because it could produce a coupling gradient without recurrence. But real PPC HAS it (Stringer/Musall
uninstructed movement), so it may be the actual mechanism. CAVEAT: Phase 4 tried "behavioral-variance
dominance" and got the WRONG sign — but that was WITHOUT the CI-backbone architecture.
**THE DECISIVE PAIR:** structured + nuisance vs `--homogeneous` + nuisance. Structured negative & homogeneous
flat → backbone causally necessary → MECHANISM. Both negative → nuisance alone → CONFOUND, review was right.

**NUISANCE RESULT (2026-07-14) — the intervention WORKS but MY MECHANISM WAS WRONG. Read both halves.**
`nuisance_gain=1.0`, N=256, seed 1, cs=0.7, structured (train hash `ba0c5e29`; homogeneous = `b35344d2_homog`):

| config | LOO slope | CI gain | CD gain | responsive | CI FDE | valid? |
|---|---|---|---|---|---|---|
| cs=0.7 baseline (no nuis) | +0.527 | 0.072 | 0.185 | 0.418 | 0.477 | valid, wrong sign |
| cs=1.2 (no nuis) | +0.079 | −0.031 | −0.025 | 0.309 | 0.357 | **DEGENERATE** |
| **structured + nuisance** | **+0.031** | **0.049** | **0.061** | 0.398 | 0.514 | **VALID, flat** |
| homogeneous + nuisance | +0.104 | −0.059 | −0.012 | 0.428 | — | **DEGENERATE** |
| REAL | −0.27 | 0.087 | 0.063 | 0.406 | 0.265 | — |

1. **MY FDE MECHANISM IS REFUTED.** I predicted nuisance → unmodeled backbone variance → CI FDE 0.477→0.265.
   **CI FDE went UP to 0.514.** The test was VALID (checked `export_behav.py:78-81`: y_velocity=M_SPEED,
   x_velocity=M_STEER only — nuisance is genuinely NOT in the GLM's predictors). Likely why: the nuisance
   movements are **smooth deterministic sinusoids the net is TRAINED to reproduce**, with efference fed back
   as input (`train_behav.py:9` loss = MSE over [speed, steer, nuisance x2]) → the backbone becomes MORE
   structured/movement-locked → the GLM explains it BETTER. Real uninstructed movement is stochastic and
   trial-unique; a learned sinusoid is not. **`nuisance_gain` is not a model of unmodeled movement — it is a
   learned motor task.** So "give the backbone unmodeled variance" remains UNTESTED as a hypothesis.
2. **BUT THE INTERVENTION HELPED, via an unknown route.** Slope **+0.527 → +0.031** (flat) with **REAL positive
   gains**, and for the first time the coupling MAGNITUDES MATCH THE DATA (CD 0.061 vs real 0.063; CI 0.049 vs
   0.087). **The standing "model coupling is ~3x inflated vs data" caveat is GONE with nuisance on.** Behaviour
   preserved (acc 0.888) and responsiveness 0.398 ≈ real 0.406.
3. **GATE-1 STILL FAILS** — flat (+0.031) is not negative (−0.27). Best non-degenerate result to date ≠ a pass.
4. **The confound-vs-mechanism test is INCONCLUSIVE on the slope**: the homogeneous control DEGENERATED
   (gains negative) so its +0.104 measures nothing. It does establish that **a flat structure has NO coupling
   at all** → the backbone is necessary for coupling to EXIST (not an idle bystander). But it cannot support
   "backbone necessary for the NEGATIVE slope".
5. **THE GAP IS NOW PRECISE AND SMALL: need CI gain (0.049) to OVERTAKE CD gain (0.061)**; data 0.087 > 0.063.

**GATE-2 (block LOO) on the cs=0.7 baseline:** CI←CI 0.0584 > CI←CD 0.0500 (1.17×, data 6.7×) and
CD←CD 0.2238 > CD←CI 0.0350 (6.40×, data 3.3×) — both dissociations DIRECTIONALLY CORRECT. **CD←CD fell
0.289 (twopop) → 0.224**, so the two-axis redesign did bound it — but it is still ~3.5× the data's 0.063,
which is exactly why CD out-couples CI. (The nuisance config's global CD gain is 0.061, so its CD←CD is
likely near-real — worth measuring.)

**`gain ≈ f(1−FDE)` IS REFUTED AT THE PER-UNIT LEVEL — do not repeat this claim.** The class-MEAN
agreement (model CD FDE 0.200→gain 0.061 vs real 0.196→0.063) looked like a mechanism and is
COINCIDENCE. Per-unit: baseline r(FDE,gain) = −0.374, **nuisance config r = −0.029 (≈ZERO)**, pooled
fit `gain = 0.129 − 0.111·FDE` with **R² = 0.033**. The fit's own extrapolation fails: it predicts CD
gain 0.107 at the real CD FDE vs the actual 0.063. **So "get CI FDE to 0.265 and the gate passes" is
NOT supported** — FDE is a real *contaminant* of |CPI| (that part stands, verified vs real data) but it
does NOT determine coupling gain. Script: session scratchpad `gain_vs_fde.py`.
**Genuinely useful side-finding: nuisance DECOUPLES gain from fit quality** (r −0.374 → −0.029). That is
why the confound weakens (−0.747 → −0.669) and the magnitudes become realistic — with nuisance on, the
readout measures coupling rather than partly measuring "how badly is this unit fit".

**`ci_shared_noise` IS CLOSED IN BOTH REGIMES (with and without nuisance).** Every cs > 0.7 collapses the
coupling. With nuisance (train hash `ba0c5e29`): cs=0.7 → slope +0.031 / CI 0.049 / CD 0.061 (VALID);
cs=1.0 → slope **−0.078** but CI −0.006 / CD −0.022 (**DEGENERATE — the negative sign is a collapse
artifact, NOT a pass**); cs=1.3 → +0.112 / CI −0.061 / CD −0.037 (degenerate). Also, with nuisance ON, cs
no longer lowers CI FDE at all (0.514 → 0.513) — it only kills marginal units (responsive 0.398 → 0.293
→ 0.250). **Stop tuning cs.**

**BUG FOUND + FIXED (mine, 2026-07-14): `cd_gate` must be `persistent=False`.** It was a normal buffer, so
it rode in the checkpoint `state_dict`; `load_state_dict` then OVERWROTE the freshly-drawn graded gate with
the training-time values → **every gate sweep was a SILENT NO-OP** (the graded-gate run reproduced the
cd_gate_off=0.15 config digit-for-digit: responsive 102 / CI 30 / CD 34 / visCD 15 / audCD 19). Fixed in
`model_encoding.py`. No other run was affected — they all used cd_gate_off=0.15, exactly the value the
checkpoint held, so they were correct by coincidence. **Lesson: any buffer derived from EXPORT-ONLY config
must be persistent=False, else the checkpoint silently overrides the sweep.**

**BEST CONFIG TO DATE = nuisance_gain 1.0, cs 0.7, structured (`enc_N256_s1_ba0c5e29`)**: slope **+0.031**
(from +0.527), CI 0.049 / CD 0.061 (REAL, ≈ data 0.087/0.063), responsive 0.398 (real 0.406), acc 0.888.
FLAT, not negative → **gate-1 still FAILS**. Remaining gap: **CI (0.049) must overtake CD (0.061)**.

**GRADED GATING (`cd_gate_off=0.45, cd_gate_spread=0.5` + nuisance): FIXES THE POPULATION, BREAKS THE GATE.**
CD fraction **0.333 → 0.200** (real 0.138 — most of the way there) and CI count 30→35, confirming the handoff's
"strengthen the gate to 0.05–0.10" is BACKWARDS (the excess CD units were badly-fit units with noise-inflated
|CPI|). **But the slope got WORSE: +0.031 → +0.260** (CI gain 0.049→0.019, CD gain 0.061→**0.119**).
**MECHANISM (important, and it vindicates the ORIGINAL co-active-CD-block story):** with a weaker mean gate +
spread, the units still clearing |CPI|≥0.8 are those drawn with the STRONGEST gates = the most extremely
context-gated = the most CO-ACTIVE within their context. **Making the CD population PURER CONCENTRATES the
co-activity → CD←CD goes UP.** Corollary/caveat: the nuisance config's flat +0.031 may itself be partly an
artifact of CD being DILUTED with weakly-coupled marginal units, not a genuine CI>CD reversal.
**THIRD REFUTATION of `gain ≈ f(1−FDE)`:** here CI FDE went DOWN (0.514→0.462) while CI gain ALSO went DOWN
(0.049→0.019) — opposite to the residual prediction. The relationship is dead; **FDE contaminates |CPI| but
does NOT determine coupling gain.** Stop invoking it as a mechanism.

**NEXT LEVER (untried, running 2026-07-14): `g_ci` — it is currently 0.0, i.e. the CI↔CI sub-block has
NEVER been renormalized** (only the global g=1.2). Making the backbone near-critical amplifies recurrent
noise along the BACKBONE's OWN modes = internally generated, GLM-unmodeled, CI-specific variance — the
structural version of what cs fakes at export time, and unlike cs it does not scale all activity down (so
it should not crater responsiveness). RISK from twopop history: super-critical g_ci sends noise HIGH-RANK
and the top-5 coupling PCs miss it; g_ci=2.2 breaks training. Testing g_ci ∈ {1.5, 1.8} × nuisance=1.0.
**PRE-EXISTING BUG (fixed 2026-07-14): the `g_ci` branch was DEAD CODE that had NEVER run.**
`model_encoding.py` had `int(is_ci.sum())` but `is_ci` never existed as a local (only `is_cd` / `is_ci_t`)
→ **any `g_ci>0` raised NameError at construction**. Unnoticed because g_ci defaults to 0.0. Fixed to use
`is_ci_t`. So the CI backbone was never renormalized — not a design choice, a dead branch.
**Calibration once fixed:** at g_ci=0 the CI-block radius is ALREADY **1.196** (the global g=1.2 renorm
effectively sets it, since the backbone IS the dense part) → g_ci=1.3 would be only a ~9% nudge. Use 1.5/1.8.
**GENERAL LESSON from BOTH bugs (cd_gate persistence + g_ci NameError): a knob that SILENTLY DOES NOTHING
looks exactly like a knob that DOESN'T HELP.** Both would have produced a clean, wrong "this lever is
exhausted" conclusion. Before believing any negative sweep result, prove the knob actually changed something
(different outputs; a no-op reproduces a prior config DIGIT-FOR-DIGIT — real stochastic runs never do).

**New driver/model knobs added (2026-07-14):** `run_encoding_seeds.py --nuisance_gain` (in the TRAIN hash →
forces retrain) and `--cd_gate_spread` (EXPORT-only). `model_encoding.cd_gate_spread` draws each CD unit's
off-context gate from Beta(mean=cd_gate_off) so context-dependence is GRADED not binary — targets the |CPI|
shape (N=256 had 75% of responsive units at the extremes vs real 40%, CD fraction 0.421 vs 0.138).
spread=0 is bit-identical to the old scalar path. rdtag gains `_gs{spread}` (else configs share cached pkls).

Diagnostics are now a reusable module: **`RNN_modeling/analysis/diagnose_fde_confound.py`**
(`--date <rdtag> [--no-real] [--no-loo]`; reads cached fits + the real data, refits nothing).
Doc: `report/results_phase5_M5.1_twoaxis_N256.html`. See [[rnn-phase5-twopop]] for history.
