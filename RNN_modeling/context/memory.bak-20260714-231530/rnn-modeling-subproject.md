---
name: rnn-modeling-subproject
description: "RNN_modeling/ subproject — PPC recurrence model (Kong adaptation), status of the two regimes and key hard-won findings"
metadata: 
  node_type: memory
  type: project
  originSessionId: 00477572-c1fe-4ce8-a990-13bc3e531f13
---

`RNN_modeling/` (in the GLM_encoding_model repo) adapts Kong et al. 2026 to the cross-modal
PPC task: train a recurrent net on visual↔audio context switching, read its units through the
EXISTING GLM pipeline (imported, never forked), compare to a feedforward control. See
`RNN_modeling/README.md` for full detail.

Two regimes, both built + validated (notebooks 01-04, all execute clean):
- **regime i (explicit cue)** — `rnn/task.py`, `rnn/train.py`, notebooks 01/02. M1 passes; M2
  readout shows recurrent > feedforward coupling (needs recurrent noise ON during export).
- **regime ii (latent, FAITHFUL to the real task)** — `rnn/task_latent.py`, `rnn/train_latent.py`,
  `readout/export_latent.py`, notebooks 03/04. No cue; context inferred from reward history;
  closed-loop truncated-BPTT trainer with a cue-annealing curriculum; near-threshold matched
  accuracy (coh_scale=0.35 → ~75%, matches real mice 76.1/74.5); long ~50-correct blocks;
  place-field navigation. Behaviour: recurrent ~0.75 matched, +switch cost, decodable belief;
  feedforward flat/at-chance. Readout (shipped default gain=2/lambda_pos=1): recurrent 45
  responsive / 16 CI / 8 CD, median coupling gain 0.176; feedforward 64 responsive / 0 CD,
  coupling 0.078 (clean negative control).

Key hard-won findings (took much compute to discover):
1. The GLM coupling readout only isolates recurrence if recurrent NOISE is on during export
   (noise propagates through W_rec → shared fluctuations; W_rec=0 → independent → no coupling).
2. An unmodeled distractor / any unmodeled input leaks into the coupling term — model it as the
   irrelevant modality's stim so the GLM regresses it out.
3. Near-threshold latent units encode info as per-trial DC offsets (~96% of variance); the GLM
   only has localized temporal bases, so it can't read a DC offset → ~no responsive units. Fix
   = place-field position inputs (position_mode='placefields') so units get GLM-readable
   position-locked temporal structure. A bare position ramp does NOT work (task-irrelevant → not
   encoded). To make units MORE readable: aux position-decoding loss (ModelConfig.aux_position +
   LatentTrainConfig.lambda_position) + place_field_gain. TRADEOFF: stronger position coding is
   context-invariant → raises responsive/CI but DILUTES CD/coupling (the recurrence signal).
   Default gain=2/lambda_pos=1 is a moderate balance. Deeper fix for readability+CD =
   context-gated place fields (needs richer training pressure than a uniform aux loss).

**Phase 1 (analysis hardening, done 2026-07-09; no retraining).** Four reusable methods added
to `readout/glm_readout.py`, surfaced as notebook-04 panels, driven by `analysis/phase1_hardening.py`
(writes report/phase1_results.pkl + phase1_metrics.csv + 4 figs), regression-locked by
`tests/test_phase1_regression.py`:
- §1.1 block coupling — the apparent backbone/periphery DOUBLE DISSOCIATION (CI 5.4× / CD 4.9×,
  corr ±sign) is a SELF-PREDICTION ARTIFACT, caught by an adversarial audit: the subpop coupling
  PCA includes the target unit itself. The leakage-corrected `block_coupling_loo()` (target excluded
  from own-class PCA, 24 single-unit refits) COLLAPSES it: CI-net→CI 0.209→0.032 (ratio 0.82× — CI
  backbone arm GONE), CD-net→CD 0.434→0.121 (ratio 1.36× — weak CD periphery survives, 7/8 units);
  corr(|CPI|,CI-net) −0.20→+0.55, corr(|CPI|,CD-net) +0.84→+0.48. So at this single dense (L1=0)
  point the backbone/periphery architecture is NOT cleanly present — whether it EMERGES with
  recurrence is the sweep's job. USE block_coupling_loo (not block_coupling) as the standard.
  Coupling is also DIRECTIONAL evidence (magnitudes inflated vs data 0.06–0.09).
- §1.2 `validate_coupling_lesion()` — fast nested coupling gain vs canonical network_pc lesion:
  r=0.972, Bland-Altman bias +0.004±0.036 → keep the cheap 2-fit nested gain for the sweep.
- §1.3 `weak_vs_strong_cd()` — per-context GLM fits: all 8 CD units visual-preferring (the modality
  asymmetry Phase 2 §2.1 targets), 7 weak-form + 1 strong-form/remapping (unit 62). Joint ratio-
  artifact guard over-flags (7/8) because it can't see remapping; per-context fits are definitive.
- §1.4 `hidden_dimensionality()` — PR/k90 on the smoothed activity: recurrent PR 17.4/k90 53 <
  feedforward PR 26.7/k90 60 (lower-D, matches Kong). Single-seed diagnostic. On RAW Poisson deconv
  both ≈62 (shot noise inflates), so the direction is specific to the de-noised signal.
Phase-1 boundary: awaiting Akhil's confirm before Phase 2 (fidelity fixes: modality-symmetry export
recode §2.1, within-trial dynamics §2.2). Recommended path is fidelity-first (1→2→3).

Not yet built: Phase 2 fidelity fixes, M3 recurrence sweep (L1 on W_rec + spectral gain g),
M4 knockdown, M5 multisensory.
Real task provided by user: VR T-maze, grating (visual) 0/90°, audio ripple ±90°, context
switches after 50 CORRECT trials (uncued), ~75% matched accuracy.
