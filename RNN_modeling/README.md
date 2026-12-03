# RNN_modeling — PPC recurrence model (single-network path)

> **▶ NEW SESSION / NEW MACHINE START HERE:**
> 1. Read `context/memory/` (portable project memory — `MEMORY.md` index first, then `rnn-phase5-twopop.md`).
>    Claude Code's live memory dir is machine-specific and does **not** sync; these copies are the substitute.
>    See `context/README.md`.
> 2. Read `prompts/CLAUDE_CODE_PHASE5_TWOAXIS_HANDOFF.md` — **the current task** (Phase 5 two-axis redesign:
>    encoding type × context-dependence). It is self-contained: history, architecture, files, gotchas, next steps.
>
> Current state (2026-07-14): the two-axis model `rnn/model_encoding.py` is built and N=96-validated. The
> definitive **N=256 LOO test** is the next step. You do **not** need the 18 GB `results/` — drivers retrain on
> a cache miss. (The sections below describe the older M1/M2 path and are historical context.)

Adapting Kong et al. (2026, *Neuron*) to the cross-modal PPC decision task: train a
recurrent network on visual↔audio context switching, then read its hidden units
through the **existing** `GLM_encoding_model` pipeline (imported, not forked) so the
model is judged by the identical CPI + coupling analysis run on the real data.

This directory implements **M1** (task + model + training) and **M2** (single-network
GLM readout + feedforward negative control). The recurrence sweep (**M3**) is not
built yet — see `PPC_RNN_recurrence_model_PLAN.md`.

## Layout

```
rnn/
  task.py         class CrossModalTask      — EXPLICIT-CUE task (regime i), open-loop
  task_latent.py  class LatentCrossModalTask — LATENT task (regime ii): no cue, reward-
                                               inferred context, closed-loop, +position axis
  model.py        class RecurrentNetwork     — PyTorch rate RNN; L1-on-W_rec recurrence knob
  train.py        class Trainer              — open-loop trainer (regime i)
  train_latent.py class LatentTrainer        — closed-loop trainer + curriculum (regime ii)
readout/
  export.py        class RNNSessionExporter        — open-loop rollout -> glm_data_dict
  export_latent.py class LatentRNNSessionExporter  — closed-loop rollout -> glm_data_dict
  glm_readout.py   class GLMReadout                 — wraps the existing GLM pipeline + CPI + coupling
notebooks/
  01_task_and_behavior.ipynb           M1 (regime i): accuracy / psychometric / switch cost
  02_single_network_readout.ipynb      M2 (regime i): CI/CD + coupling + feedforward control
  03_latent_behavior.ipynb             M1 (regime ii): reward-inferred latent behaviour
  04_latent_navigation_readout.ipynb   M2 (regime ii): CI/CD + coupling on latent+navigation units
  build_notebooks.py / build_latent_notebook.py / build_latent_readout_notebook.py
configs/
  single_network.py   frozen regime-i hyperparameters
  latent_network.py   frozen regime-ii hyperparameters
  calib_realistic.py / calib_latent_readable.py  parameterized calibration scripts
results/              checkpoints + GLM outputs (fake-session BASE_DATA_PATH root)
report/               one-page results report (rnn_results_report.html) + figure PNGs
```

Two regimes, per the plan's staged (i) then (ii):
- **regime i (explicit cue)** — `task.py` + `train.py` + notebooks 01/02. The network is told
  the context via a cue channel. Complete: M1 behaviour passes, M2 readout shows recurrent >
  feedforward coupling.
- **regime ii (latent)** — `task_latent.py` + `train_latent.py` + `export_latent.py` + notebooks
  03/04. Faithful to the real task: NO cue, context inferred from reward history, closed-loop,
  near-threshold (~75%) matched accuracy (calibrated coh_scale=0.35), long ~50-correct blocks,
  place-field navigation axis. Behaviour (M1) validated; readout (M2) resolved via place-field
  navigation — recurrent shows CD units + coupling, feedforward control shows neither (see Status).

Core logic lives in the `.py` classes; notebooks are thin run-to-validate drivers.

## How to run

```bash
python notebooks/build_notebooks.py          # (re)generate the notebooks
jupyter nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.timeout=1800 notebooks/01_task_and_behavior.ipynb
jupyter nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.timeout=3600 notebooks/02_single_network_readout.ipynb
```

Notebook 01 trains and checkpoints a recurrent and a feedforward network (~2 min each,
CPU). Notebook 02 loads those checkpoints, exports each network's battery, and runs the
GLM readout (~1–1.5 min per GLM fit; the recurrent readout fits 4 models, the feedforward
2). Nothing here needs a GPU or the external `/Volumes/...` data drive.

## Integration with the GLM pipeline (verified facts)

- `glm_data_dict = {trial_idx: trial_dict}`; each trial dict follows
  `testing/synthetic_session.py`. Only `neural.deconv` is replaced with RNN activity;
  `movement`/`events` reuse the synthetic 200-frame kinematics (turn onset at frame 125).
- The readout mirrors `models/unisensory/GLM_uni_coupling.py`: `save_glm_data` ->
  `open_glm_stacked_data` applies the **identical** `Y_SCALE (×10)` + Gaussian
  smoothing (`σ=5`) real data receive (these live in `open_glm_stacked_data`, **not**
  `stack_design_matrices`), then contexts are filtered to `[1,2]`, coupling predictors
  are added, and a Poisson group-lasso GLM is fit (3-fold CV).
- CI/CD masks come from `get_ci_cd_masks` on the no-coupling model: CI `|CPI|<0.1`,
  CD `|CPI|≥0.8`, gated by `FDE_full>0.1` (the Fig 3/4 extremes).
- `BASE_DATA_PATH` is monkeypatched to `results/` with fake `mouse_ID='RNN'`.

## Design decisions worth flagging (deviations / choices not spelled out in the plan)

1. **Coupling gain via nested models, not the 13-group lesion loop.** `run_lesion_models`
   refits every predictor group (~15 min/network). Instead the readout fits a no-coupling
   model (= `GLM_uni`, the CI/CD labelling model) and a coupling model (= `GLM_uni_coupling`)
   and takes `coupling_gain = FDE(coupling) − FDE(no-coupling)` — the same quantity the
   `network_pc*` lesions estimate, in 2 fits. This also matches the pipeline's real
   two-model structure. `run_lesion_models` is still available via `fit(run_lesion=True)`.
   **Validated in Phase 1 §1.2:** the nested gain tracks the canonical `network_pc`
   lesion at **r = 0.972** (bias +0.004 ± 0.036), so the fast version is used for the sweep.

2. **Irrelevant modality = uninformative random-side DISTRACTOR, not pure noise.** With
   the irrelevant channel as pure noise, the network can infer context *within* a trial
   (just detect which channel carries structure), so it never needs to hold context across
   trials — the switch cost and the recurrent-vs-feedforward contrast both collapse. A
   random-side distractor keeps the task unisensory (one instructing modality) while making
   context un-inferable within a trial, so recurrence becomes necessary. The distractor is
   stored as the irrelevant modality's `Audio_Stim`/`Visual_Stim` so the GLM **regresses it
   out** — an unmodeled distractor otherwise leaks into the coupling term.

3. **Intermittent context cue (`cue_prob=0.5`).** The explicit cue is shown on only half
   the trials; on uncued trials the network must recall context from recurrent state,
   producing a recurrence-dependent post-switch cost.

4. **Recurrent noise is ON during rollout export (`rollout_noise=True`), and the model is
   trained with `recurrent_noise=0.1`.** This is the crux of a meaningful coupling readout:
   the injected noise ξ_t propagates through `W_rec` to create *shared* trial-to-trial
   fluctuations (noise correlations) that the coupling PCs detect. In the feedforward
   control (`W_rec=0`) the same noise stays independent per unit → no coupling. With noise
   off, activity is a deterministic function of inputs and the feedforward control shows
   just as much coupling.

5. **Poisson observation noise on the exported deconv** (`observation_noise='poisson'`,
   `SimulatedNeurons` precedent) so per-unit FDE is realistic (~0.1–0.3) rather than the
   near-deterministic ~0.8 you get injecting the smooth rate directly.

## Phase 1 — analysis hardening (pre-sweep; no retraining)

Four analyses added to `GLMReadout` and surfaced as panels in notebook 04, each
callable at every future sweep point. Driver: `analysis/phase1_hardening.py`
(writes `report/phase1_results.pkl`, `report/phase1_metrics.csv`, and the figures);
regression test: `tests/test_phase1_regression.py`. Run on `results/RNN/latent_v1_rec`
(+ its feedforward twin as the floor). **No RNN retraining** — the only compute is
GLM re-fits (§1.2 lesion, §1.3 per-context, §1.1 leave-one-out). **Each finding was put
through an adversarial audit** (5 independent skeptics recomputing from the pkls); it
caught a decisive self-prediction confound in §1.1 (below) and sharpened the caveats on
§1.2–1.4 — those corrections are baked into the numbers reported here.

- **§1.1 block coupling — the "double dissociation" is a self-prediction artifact at
  this recurrence level (corrected via leave-one-out).** The naive `block_coupling()`
  (self-inclusive subpopulation PCA) shows CI units predicted **5.4×** better by CI-net
  coupling (0.209 vs 0.039) and CD units **4.9×** better by CD-net (0.434 vs 0.089),
  with `|CPI|` scaling CD-net gain **+0.84** / CI-net **−0.20** — the sign+ratio of the
  real Fig 4. **An adversarial audit found this is a leakage artifact:** the coupling
  PCs are fit on `Y[:, class_mask]`, which **includes the target unit itself** (a CD
  unit is 1/8 of the CD PCA, and the lag-0 basis carries its instantaneous activity),
  so the within-class diagonal is inflated by units predicting themselves. The
  leakage-corrected **`block_coupling_loo()`** (target excluded from its own class's
  PCA; 24 single-unit refits) **collapses the effect**: CI-net→CI 0.209→**0.032** (now
  *below* the off-diagonal 0.039, ratio **0.82×** — the CI "backbone" arm vanishes),
  CD-net→CD 0.434→**0.121** (vs 0.089, ratio **1.36×** — only a weak CD "periphery" arm
  survives, 7/8 CD units); the correlations flip to **both positive** (CI-net +0.55,
  CD-net +0.48). **So the backbone/periphery architecture is NOT cleanly present at this
  single dense (L1=0) recurrence point** — testing whether it *emerges with recurrence*
  is exactly the sweep's job, now with the leave-one-out test as the standard.
  Regression test locks both the raw numbers and the qualitative collapse. Coupling is
  also DIRECTIONAL evidence (magnitudes inflated vs data ~0.06–0.09; decision 4).

- **§1.2 `validate_coupling_lesion()` — nested gain vs the canonical lesion.** The
  fast nested coupling gain (`FDE_coupling − FDE_base`, 2 fits) is validated against
  the canonical per-group `network_pc` lesion from `run_lesion_models` (13 refits),
  via Pearson correlation + Bland–Altman. Result: **r = 0.972**, Bland–Altman bias
  **+0.004 ± 0.036** (near-zero, tight limits of agreement) — the two agree, so the
  cheap 2-fit nested gain is **trustworthy for the sweep**. Audit caveat: both quantities
  share the identical full-coupling FDE term, so raw r overstates independence; the
  **partial correlation controlling for FDE_coupling is 0.82** (still strong), and the
  near-zero Bland–Altman bias — the genuinely informative part, since a different baseline
  reference is all that differs — is the primary evidence.

- **§1.3 `weak_vs_strong_cd()` — weak-form vs strong-form (remapping) CD.** The joint
  model's per-context FDE cannot tell "silent in one context" from "active in both
  with different tuning", so this fits a **separate GLM per context** and reads each
  high-`|CPI|` unit's FDE in its non-preferred context. Current `latent_v1_rec`: all
  **8 CD units are visual-preferring** (the modality asymmetry Phase 2 §2.1 fixes),
  **7 weak-form** (silent in audio) + **1 candidate strong-form/remapping** (unit 62:
  held-out test FDE 0.12 visual / 0.14 audio when fit separately). Audit caveat: that
  single strong-form call is **estimator-marginal** (its independent 3-fold CV FDE is
  0.095, just below the 0.1 cut) and "silent in audio" is a threshold definition — several
  "weak" units carry sub-threshold audio tuning; treat n_strong=1 as a fragile n=1 and use
  the `strong_robust_cd_mask` (test AND CV > 0.1) for a conservative count. The joint
  `(FDE_visual, FDE_audio)` ratio-artifact guard scatter flags **7/8** as one-context-only
  — but it **over-flags**: it can't see remapping, and the per-context fits are what
  definitively rescue unit 62 (its audio tuning is real, just invisible to the shared-weight
  joint model). The two are complementary and both tracked at every sweep point.

- **§1.4 `hidden_dimensionality()` — participation ratio + k90.** On the smoothed
  activity the GLM analyzes (suppresses per-unit Poisson shot noise): recurrent
  **PR 17.4 / k90 53** vs feedforward **PR 26.7 / k90 60** — the recurrent net is
  **lower-dimensional**, matching Kong's manifold prediction (more recurrence → lower-D).
  Corroborated on responsive-only units (**PR rec 13.4 < ff 20.7**). Audit caveats: the
  gap is **de-noising-specific** — on the raw Poisson deconv both nets sit near **PR ~62**
  (shot noise inflates PR toward n_units), so cite PR only on the smoothed signal; and it
  is a **single seed** — the monotone "recurrence → lower-D" claim needs the sweep.

## Status / caveat

**Regime i (explicit cue) readout:** the feedforward control's coupling does **not** fall to
zero — a common-input floor remains because the hand-designed base predictors don't perfectly
capture the RNN's mixed-selectivity encoding, so the population PCs mop up some shared stimulus
drive in both networks. The recurrence-specific signal is the **difference** (recurrent −
feedforward): the recurrent net shows more coupling, more CD units, fewer CI units, in the
direction Kong predict. Needs recurrent noise ON during export (see decision 4). See notebook 02.

**Regime ii (latent) behaviour** is a clean success (notebook 03): recurrent ~74% matched
accuracy, a positive reward-inference switch cost, and a context belief that is linearly
decodable from the hidden state and sharpens across a block; the feedforward control sits well
below with a flat switch cost and no decodable belief.

**Regime ii (latent) readout — diagnosed and resolved with place-field navigation.**
Symptom: with a bare position *ramp*, only ~2-4 of 128 units passed the FDE>0.1 filter.
Measured cause (not "belief is a magic variable"): **96% of each unit's variance was a per-trial
DC baseline** (modulated by context/choice/belief) with only ~4% within-trial temporal structure.
The GLM has one intercept per neuron and otherwise only *localized temporal* bases (place fields,
stimulus-time-locked bumps), so it structurally cannot express a per-trial DC offset — the
information is there, in a form the GLM can't read. Real PPC units aren't like this: navigating
the corridor gives them strong position-locked temporal structure, which is what the GLM reads.
Fix (uses the GLM's OWN position features, no new regressor): `position_mode='placefields'` — a
bank of Gaussian position-tuned inputs so units inherit localized place-field temporal responses.
Result (notebook 04): responsive units rise to ~36 (recurrent) / ~58 (feedforward), and the
contrast is clean — **recurrent: ~10 CD units, coupling ~0.29; feedforward: 0 CD units, coupling
~0.10.** The feedforward control's units are pure position cells (all context-invariant); only the
recurrent net, which holds a context belief, produces context-dependent coding and coupling.
Readability knob (implemented): an **auxiliary position-decoding loss**
(`ModelConfig.aux_position=True`, `LatentTrainConfig.lambda_position`) forces the hidden state to
actively decode corridor position, and `place_field_gain` sets the navigation drive strength.
Raising them lowers the recurrent net's baseline fraction (0.91 → ~0.79 at gain 2 / λ_pos 1, →
~0.57 at gain 5 / λ_pos 2) and lifts responsive units (33 → ~48). **TRADEOFF:** stronger position
coding is context-INVARIANT, so it inflates CI and *dilutes* the CD/coupling signal (e.g. gain 3 /
λ_pos 2: responsive 33→48 but recurrent CD 10→3, coupling 0.26→0.13). The feedforward control
stays at 0 CD throughout, so the recurrent>feedforward direction holds, but the effect size
shrinks. The config ships a moderate default (gain 2 / λ_pos 1); dial it per your priority
(readability vs CD contrast). The deeper fix — context-GATED place fields (units that are place
cells in one context only) — would give readability AND CD, but needs a richer training pressure
than a uniform aux loss.
