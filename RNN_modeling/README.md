# RNN_modeling — PPC recurrence model (single-network path)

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
