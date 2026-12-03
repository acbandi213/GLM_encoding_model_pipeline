---
name: rnn-phase5-twopop
description: "Phase 5 of the RNN subproject — the BUILT two-population network (model_twopop) and the definitive M5.1 finding: structural scaffold correct, but the ΔFDE coupling READOUT still inverts (CD>CI)"
metadata: 
  node_type: memory
  type: project
  originSessionId: bef6e9cf-3ffa-4ce5-86c8-33fded34687d
---

Phase 5 of the [[rnn-modeling-subproject]] (spec: `RNN_modeling/prompts/CLAUDE_CODE_PHASE5_PROMPT.md`)
BUILDS the two-population architecture directly (assigned, not earned) instead of chasing emergence
([[rnn-phase4-ppc-model]] exhausted emergence — every route gave the WRONG coupling sign, CD>CI).
M5.1 gate = reproduce the paper's coupling READOUT finding (coupling gain ↓ |CPI|, CI backbone couples
more, data r=−0.27) as the block before the Part-B perturbation deliverable.

**BUILT (2026-07-13):**
- `rnn/model_twopop.py` — `TwoPopRecurrentNetwork` (drop-in for PPCRecurrentNetwork). Fixed block
  envelope `struct = amp ⊙ Bernoulli-mask ⊙ hollow-diag` gating a learnable `W_rec`: dense/strong
  CI↔CI (density 0.78), moderate CD↔CD, weak/sparse cross. Routing masks (enforced every forward):
  sensory+belief→CD, outcome+navigation+**efference→CI**, motor/decision readout←CI, tonic
  `cd_baseline` keeps CD non-silent. Levers added while diagnosing: `g_ci` (renorm the CI↔CI sub-block
  near-critical), `n_ci_shared`/`ci_shared_noise` (low-rank shared "state" mode on CI), `homogeneous`
  control. Reuses BehavTrainer/BehavRNNSessionExporter/GLMReadout unchanged (readout NOT touched).
- `analysis/run_twopop_seeds.py` — driver. **Config-HASH cache tag** (every model+task knob hashed →
  no stale-checkpoint reuse, the design-review bug class), CD-population diagnostics + gate hard-flag,
  reports global+block LOO. `task_behav.nuisance_gain` (0 removes the unmodeled nuisance movement).
- **Adversarial design review** (4-lens workflow → per-finding verify, 10 load-bearing findings) run
  BEFORE compute: caught a real wiring bug (input routing not wired into config), the whole stale-cache
  class (fixed via hash), and a confound (unmodeled nuisance movement could FAKE a negative slope →
  removed). Transcript under `subagents/workflows/`.

**M5.1 RESULT — the scaffold is correct but the ΔFDE READOUT still INVERTS (5 N=96 smoke sweeps).**
- WORKS: task trains (steady acc 0.83–0.90); **CD-population formation SOLVED** (route efference to CI +
  stronger MODELED evidence coh 0.6–0.7 → healthy two-sided CD, 7–13 units — the Phase-4 "no CD" problem
  is fixed); **structural alignment robustly CORRECT** — backbone = context-invariant + structurally
  most-coupled, corr(structCoupling,|CPI|) ≈ −0.4 to −0.55 across ALL 15 configs.
- FAILS THE GATE: the GLM ΔFDE coupling READOUT slope is POSITIVE (**+0.44 … +0.74**, want −0.27) in
  EVERY config with a real CD population (10/10). CDgain 0.22–0.31 > CIgain 0.07–0.17. Non-positive slopes
  occur ONLY when the CD population COLLAPSES (|CPI|<0.8 for all units → gate untestable). So the model gives
  a healthy CD population OR a non-positive slope, never both — the SAME Phase-4 tension, now confirmed to
  survive the fully-built architecture.
- MECHANISM (two-sided wall, each lever hits one side): (1) **CI backbone is too well-modeled** — it drives
  movement/choice/outcome/position (all base-GLM predictors), so any shared fluctuation on it (incl. a
  directly-injected low-rank mode) is absorbed into the modeled subspace → little residual → low coupling
  gain. Velocity-OFF confirms this (CIgain 0.07→0.13–0.17) but CD still higher, and it's unfaithful. (2)
  **CD context-gating co-activity is a stubborn shared mode** — all CD units of a modality co-active in
  their context → shared residual → high coupling; feature diversity (K=8), moderate noise reduction, and
  non-silencing baselines don't break it. Only trivializing the task (evidence_noise 0.1 → acc 0.99, battery
  collapse) or collapsing CD cuts CDgain. g_ci super-critical fails (high-rank noise the top-5 PCs miss;
  g_ci 2.2 breaks training). Low-rank CI drive strong enough to matter COLLAPSES CD.
- Doc: `report/results_phase5_M5.1_twopop.html` (+ `report/fig_twopop_M5.1_wall.png`).
  Data: `report/twopop_seed_metrics.csv`.

**ROUND 1 fork → Akhil chose Opt 2 (shared CI state variability). ROUND 2 result (2026-07-13): Opt 2 WORKS
but is NECESSARY-NOT-SUFFICIENT.** Implemented as an EXPORT-TIME (not training — never collapses CD)
per-trial MULTIPLICATIVE gain modulation shared low-rank across the CI backbone (Stringer/Musall shared
state; `model_twopop.ci_shared_modulation`, applied in `export_behav._finalize_behav`; `n_ci_shared`/
`ci_shared_noise`, export-only so one training serves all values) + a CD-side analogue `cd_private_noise`
(private per-unit gain, decorrelates CD). A recurrent-injection version also flipped the slope hard
(−0.39) but wrecked export behavior/balance — the observed-activity gain modulation is the clean path
(behavior + CD population fully preserved). Findings (N=96, 11 smoke sweeps):
- Shared CI gain lifts CIgain 0.07→0.11 (peak at ci_shared_noise~0.5, n_ci_shared=3 low-rank; MORE modes
  = higher-rank = WORSE, the top-5 PCs miss it) and drops the NAIVE global slope +0.65→−0.04. Behavior
  preserved (acc 0.875, battery 248 trials). Structural alignment stays correct (−0.4..−0.6) throughout.
- The ci_shared_noise AMPLITUDE is critical (find it via the PC-loading diagnostic — SVD Y, check whether
  top-5 PCs load on CI vs CD units): cs=0.3 CD still dominates the PCs; **cs=0.7 CI dominates cleanly
  (per-unit top-5 loading CI=0.081 ≫ CD=0.011)**; cs=1.0 over-modulated (gains collapse to 0.01). My first
  LOO was on cs=1.0 → global +0.008 (FLAT), which wrongly read as a CD-floor wall. **cs=0.7 is the sweet spot.**

**ROUND 2 = A PASS at N=96 (2026-07-14), config cs=0.7 (coh 0.6, ev 0.30, rec_noise 0.10, n_ci_shared 3):**
- **GATE-1 global LOO slope = −0.077** (negative! toward data −0.27), CI gain 0.077 > CD 0.062 (substantial gains).
- **GATE-2 block dissociation STRONG + correct: CI←CI 0.081 ≫ CI←CD 0.015 (5.4×), CD←CD 0.121 ≫ CD←CI 0.018
  (6.6×).** |CPI|-scaling matches the paper: corr(|CPI|,CI-coupling)=−0.281 (data −0.093), corr(|CPI|,CD-
  coupling)=+0.631 (data +0.239). Behavior/CD healthy (acc 0.875, CD two-sided).
So the shared-CI-state mechanism (Akhil's Opt 2) at the RIGHT amplitude reproduces BOTH the negative global
slope AND the subnetwork dissociation. NAIVE slope is a bad proxy here (+0.003 while LOO −0.077) — trust LOO.
Note the CD-surgery lever (cd_dynamics_noise, decorrelate CD) does drop CDgain but COLLAPSES the CD population
at the needed strength → NOT the path; the CI-amplitude sweet spot (cs 0.7) is. cd_private_noise (mult. gain)
does NOT decorrelate (scale-invariant).
Fig: `report/fig_twopop_M5.1_round2.png`; doc: `report/results_phase5_M5.1_twopop.html`.
**N=256 CONFIRMATION FAILED (2026-07-14) — the N=96 pass was a SMALL-CD ARTIFACT.** Same config (cs 0.7) at
N=256: global LOO slope = **+0.753 (WRONG sign)**, CD_mean gain 0.318 ≫ CI_mean 0.070. Block dissociation still
directional (CI←CI 0.062>CI←CD 0.036 1.7×; CD←CD 0.289≫CD←CI 0.050 5.8×) but CD←CD self-coupling is ENORMOUS
(0.289). WHY: N=96 had only 5 CD units → the co-active CD block was too small to dominate the population PCs, so
the shared-CI gain could win (−0.077). N=256 has 25 CD units → the CD co-active block is large + coherent →
dominates the top-5 PCs → CD couples most → positive slope. **The CD-block self-coupling SCALES with CD
population size; the shared-CI-gain amplitude fix does NOT scale and cannot overcome a properly-sized CD block.**
So M5.1 is NOT passed at N=256. Fig: report/fig_model_slope_rd_twopop_N256_ci0.6_s1_42fcba08_cs0.7.png.
This DIRECTLY VALIDATES the cross-group-CD insight above (the monolithic co-active CD block is THE core problem)
— the CD-across-encoding-groups redesign is now REQUIRED, not an optional fidelity upgrade. NEXT: build the
two-orthogonal-axes model (encoding type × context-dependence), NOT more amplitude tuning. Do not run the
multi-seed batch on the sensory-only-CD model. (Watcher bug note: `pgrep -f "run_twopop_seeds.*n_units 256"`
matches the watcher/check command's OWN args → false "still running"; grep the log for "appended metrics" instead.)

**NEXT-ITERATION DESIGN NOTE (Akhil, 2026-07-14) — CD neurons exist ACROSS encoding groups, not just sensory
(THE likely real fix for the CD-floor wall).** Paper Fig h–j: functional encoding groups (by the lesion
ΔdevianceExplained profile) — Kinematics 27.8%, Choice 32.6%, Outcome 21.1%, Visual 6.5%, Audio 3.7%, Mixed
8.3% — EACH has its own CPI distribution: Audio/Visual are almost all CD (spike at ∓1/±1), but Choice, Outcome,
Kinematics, Mixed are PEAKED at CI (0) WITH bumps at ±1 = a CD minority in every group. So context-dependence
(CPI) is ~ORTHOGONAL to encoding type. My current model CONFLATES CD≡sensory (CD = one context-gated sensory
block) → those units co-activate → HIGH CD←CD self-coupling (0.08–0.12) = the exact floor that fought the
negative global slope and forced the fragile cs=0.7 shared-CI-gain tuning. FIX for next iter = TWO ORTHOGONAL
AXES: (1) encoding type (kinematics/choice/outcome/sensory/mixed, set by drive + readout); (2) context-
dependence — context-modulate/gate a SUBSET WITHIN each type so CD members are SPREAD across groups (CD-choice,
CD-outcome, CD-kinematics + CD-sensory). Heterogeneous CD tracks DIFFERENT signals → does NOT co-vary as a
block → CD←CD drops → negative global slope emerges robustly, NOT reliant on the amplitude knob. Bonus: unlocks
reproducing Fig i (group composition), Fig j (per-group CPI), and the deferred GATE-3 encoding-class coupling
ordering (outcome/choice/kinematics couple MORE than sensory — data: 0.094/0.078/0.075 ≫ 0.030/0.022).
**The LESION machinery ALREADY EXISTS (Akhil confirmed): `core.session_pipeline.run_lesion_models` returns
per-group `delta_frac_dev` (= paper Fig-h Dev_full−Dev_reduced encoding profile) for ALL groups; GLMReadout
already calls it via `fit(run_lesion=True)` but currently only harvests the `network_pc` coupling groups.**
Group→encoding-type map: choice→Choice, outcome→Outcome, velocity(+position_only)→Kinematics, audio_stim
(+audio_context)→Audio, visual_stim(+visual_context)→Visual. So the ONLY new code is a THIN classifier on top:
per responsive unit, argmax the behavioral-group deltas → encoding type (Mixed = no dominant group), then the
per-group CPI histograms + per-class coupling means. NOT a pipeline fork. Current N=256 (CD=sensory-only) stays
valid as the simplified reproduction; the cross-group-CD build is the fidelity+robustness upgrade.

**TWO-AXIS REDESIGN BUILT + N=96-VALIDATED (2026-07-14; Akhil approved the build).** New: `rnn/model_encoding.py`
(`EncodingTwoAxisNetwork`) — AXIS 1 encoding type (kinematics/choice/outcome/sensory/mixed via per-type input
routing) × AXIS 2 context-dependence (CI/CD; CD = export-time context-gate `cd_gate_off` attenuating a CD
unit's drive in its non-preferred context). CI (context-invariant, across ALL types) = dense recurrent
backbone; CD (across types) = weak periphery; shared low-rank CI state gain = backbone coupling. So CD is now
SPREAD across encoding groups → fragmented → CD←CD should stay bounded → slope negative even at N=256. Driver
`analysis/run_encoding_seeds.py` (CSV report/encoding_seed_metrics.csv); export CD-gate hook added to
export_behav (guarded). Sanity check passed (CD spread {kin12,cho13,out10,sen35,mix7} at N=256; block conn +
gate correct). **N=96 smoke PASSED**: trains acc 0.85, built-in-CD↔|CPI| corr +0.65, functional CD spread
across types (NOT sensory), no bugs (only 2 functional CD at N=96 small-N → may need cd_gate_off≈0.05–0.10).
**DEFINITIVE TEST NOT YET RUN = N=256 LOO** (does CD←CD stay bounded / slope stay negative at the scale that
broke the old model?). **FULL SELF-CONTAINED HANDOFF for a fresh session: `RNN_modeling/prompts/
CLAUDE_CODE_PHASE5_TWOAXIS_HANDOFF.md`** (history, architecture, files, gotchas, prioritized next steps: N=256
test → encoding-group classifier + Fig i/j + gate-3 → homogeneous control → multi-seed batch [ask first] → Part B).
