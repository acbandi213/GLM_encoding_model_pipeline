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

Diagnostics live in the session scratchpad (pc_diag.py / diag2.py / diag3.py / diag_real.py / compare.py);
port them into `RNN_modeling/analysis/` if they are to be reused. See [[rnn-phase5-twopop]] for history.
