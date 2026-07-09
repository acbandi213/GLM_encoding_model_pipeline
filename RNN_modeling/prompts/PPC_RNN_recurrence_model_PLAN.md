# PPC recurrence model — implementation plan

Adapting Kong et al. (2026, *Neuron*, "Recurrent connectivity shapes spatial coding in hippocampal CA3 subregions") to the cross-modal PPC decision task. Single recurrent network, **recurrence swept as the control variable**, hidden units read out through the existing `GLM_encoding_model` pipeline so the model is judged by the identical CPI + coupling analysis run on the data.

## Scientific goal

Kong show that recurrence level sets a stability↔flexibility tradeoff: sparse/low-recurrence networks are stable and context-invariant, dense/high-recurrence networks are dynamic and context-specific. In our data, context-invariant (CI) neurons form a tightly coupled backbone and context-dependent (CD) neurons form a self-coupled periphery. This model tests, in our task, whether:

1. **effective recurrence sets the CI/CD balance** (more recurrence → more CD, fewer CI);
2. the **backbone+periphery coupling motif emerges** from training, including the reference-dependence (CI high *global* coupling, CD high *within-module* coupling) that reconciles our result with theirs;
3. an **in-silico recurrence knockdown** shifts the population toward CI/stable — a model prediction for a future PPC perturbation, analogous to their VGLUT1 cKO.

Start with unisensory **visual↔audio context switching** (alternating blocks, matching the real switch dynamics). Add multisensory (congruent/conflict) later.

## Repo layout

Build in **`RNN_modeling/`** at the root of the `GLM_encoding_model` repo (import the GLM code, do not fork it). Core logic as `.py` classes; experiments in notebooks to validate:

```
RNN_modeling/
  rnn/
    task.py        # class CrossModalTask     — trial generator (visual<->audio blocks)
    model.py       # class RecurrentNetwork    — PyTorch rate RNN; L1 recurrence knob
    train.py       # class Trainer             — training loop, checkpoints
    sweep.py       # class RecurrenceSweep      — orchestrate the recurrence sweep x seeds
  readout/
    export.py      # class RNNSessionExporter   — rollout -> glm_data_dict (reuse synthetic_session schema)
    glm_readout.py # class GLMReadout           — wraps existing GLM pipeline + CPI + coupling
  notebooks/       # thin validation drivers: behavior, CI/CD, coupling, dimensionality
  results/         # checkpoints + GLM outputs (fake-session BASE_DATA_PATH root)
  configs/
```

## 1. Task / environment (`task.py`)

- **Trial**: fixed-length timestep sequence (approach → decision window). Binary L/R choice reported in the decision window.
- **Contexts**: visual (V) and audio (A), presented in **alternating blocks** (~15–30 trials/block) so the network must hold a rule/context state across trials — the switch regime where recurrence matters and CD-like units should appear.
- **Inputs per timestep** (with Gaussian noise, σ≈0.3 per Kong): `[visual_evidence, audio_evidence, context_cue, go_pulse, (running_speed)]`.
  - In V blocks the visual channel is side-instructing (e.g. +grating→L, −→R) and audio is uninformative noise; in A blocks, vice versa.
- **Output**: choice logit (L/R). Optional second output = reward/outcome, to allow latent context inference.
- **Context-signaling regimes** (try in order):
  - (i) explicit *noisy* context input — easier, matches Kong. **Start here.**
  - (ii) latent context inferred from recent reward history — matches the implicit rule-switch in the real task.
- **Evidence strength** parametrized to yield a psychometric curve (for a behavioral sanity check).

## 2. Model (`model.py`)

Continuous-time rate RNN:

`h_{t+1} = (1−α)·h_t + α·f(W_rec·h_t + W_in·x_t + b + ξ_t)`, α = dt/τ, ξ Gaussian.

- `f` = ReLU (keeps activity ≥0 → clean Poisson readout) or tanh; ~100–256 units; readout `W_out·h → choice`.
- **Primary recurrence knob**: L1 penalty λ on `W_rec` (Kong's exact method), swept ~8–12 log-spaced values from sparse (λ high, ~0.1) to dense (λ low, ~0.001). Retrain to loss plateau at each level (their fairness criterion).
- **Secondary knobs** (optional cross / robustness): explicit Erdős–Rényi connectivity mask `p`; spectral-radius/gain `g`. Hold all else fixed.
- **Controls**: Dale-constrained variant (Kong did this); a purely feedforward network as a negative control for the coupling readout.
- 5–10 seeds per recurrence level for error bars.

## 3. Training (`train.py`, `sweep.py`)

- Adam, LR ~1e-4, small batches; loss = choice cross-entropy + λ·‖W_rec‖₁ (+ optional outcome term).
- Interleave blocks exactly as in the task; verify loss saturation before analysis.
- Save per (level, seed): weights, and rollout hidden activity on a **balanced test battery** (equal counts across context × stimulus × choice, matching the decoding-balance requirement in the paper).

## 4. Readout integration — reuse `GLM_encoding_model` (`export_to_glm.py`, `analysis.py`)

**Integration point**: emit each trained network's rollout as a synthetic session in the repo's exact schema, then run the existing pipeline unchanged. This is largely *reuse* — the pieces already exist in the repo (verified): `testing/synthetic_session.py` (schema template), `testing/simulated_neurons.py` (activity-injection pattern), `models/unisensory/GLM_uni_coupling.py` (the visual+audio+coupling flow, `CONTEXTS=[1,2]`, `n_pcs=5, n_lag_bases=4, lag_frames=8`), and `add_subpop_coupling_predictors` + `get_ci_cd_masks` in `core/session_pipeline.py` (CI/CD partitioned coupling).

- Target format: `{BASE_DATA_PATH}/{model_ID}/{level_seed}/glm_data_dict.pkl.gz`, per-trial dicts with keys:
  - `trial`: context (1=visual, 2=audio; 0=CG later), choice (0=L,1=R), outcome, stimulus identity
  - `movement`: y_position (≈ task phase/position), x_velocity, y_velocity (≈ input speed)
  - `neural`: deconv = hidden-unit activity (units as "neurons"); dff/z_dff as needed
  - `events`: turn_onset (= decision frame), sound_onset, iti_start
- Run the pipeline (**Model 3, with coupling**): `extract_data → generate_predictors (GLMPredictorBuilder) → stack_design_matrices → fit_glm_single_session (group-lasso Poisson, 3-fold CV) → run_lesion_models`.
- Outputs per unit: FDE per context → **CPI = (FDE_visual − FDE_audio)/(FDE_visual + FDE_audio)** → CI (|CPI|<0.1) / CD (|CPI|≥0.8); the 20-predictor coupling group (top-5 PCs of the rest × 4 lag bases) → **coupling gain ΔFDE**; partitioned refit → CI-CI vs CD-CD block coupling.

**Caveats to encode:**
- Apply the FDE_full > 0.1 responsive filter.
- Guard the |CPI|→1 ratio artifact: for CD-tagged units, check both context FDEs are meaningfully positive (plot the joint (FDE_visual, FDE_audio)); don't count "one high / one ≈0" edge cases as real CD.
- Y preprocessing to match the repo: deconv × Y_SCALE (10), Gaussian σ = 5 frames — confirm these still apply to model activity.
- API verified against the repo; still confirm **where Y scaling/smoothing is applied** (deconv×10, σ=5-frame — `stack_design_matrices` vs `open_glm_stacked_data`) and **how `BASE_DATA_PATH` is set** (point it at `RNN_modeling/results/`, fake `mouse_ID='RNN'`).

## 5. Experiments

1. **CI/CD balance vs recurrence** — CI and CD fractions as a function of λ/p. Prediction (Kong): CD↑, CI↓ with density.
2. **Coupling architecture emergence** — coupling gain vs |CPI| (expect negative slope, cf. data r=−0.27); CI-CI vs CD-CD block coupling; the reference-dependence test (global coupling: CI>CD; within-module coupling: CD>CI). Locate the recurrence level whose coupling pattern best matches the PPC data.
3. **Dimensionality** — participation ratio / k90 of hidden activity vs recurrence (expect sparse→high-D); relate to CI/CD fractions.
4. **In-silico recurrence knockdown** — take a dense (CD-rich) network, prune/penalize `W_rec`, re-run the readout → expect a shift toward CI/stable (PPC analog of VGLUT1 cKO). A concrete prediction for a future experiment.
5. **Multisensory (later)** — add congruent + conflict trial types; test whether CD units reorganize identity across a conflict block-switch while the coupling architecture is preserved (cf. Fig 6). Optional abstracted Hopfield module for the pure attractor-remapping logic (dense stores/discriminates more contexts; sparse recovers stably).

## 6. Verification / rigor

- **Behavioral**: high within-context accuracy, a graded psychometric curve, and a measurable switch cost across blocks — before trusting any neural readout.
- **Negative control**: run the readout on the feedforward network → expect ~no coupling structure and few CD units, confirming the pipeline isn't manufacturing the effect.
- **Schema check**: validate one exported `glm_data_dict` end-to-end through the pipeline before launching the sweep.
- **Statistics**: multiple seeds, mean±SEM, shuffle/permutation tests mirroring the figures.
- **Quantitative anchor**: check whether any recurrence level lands the model's CI/CD fractions and coupling numbers near the actual PPC values.

## 7. Milestones

- **M1** — task + RNN train; network chooses correctly within-context and switches across blocks.
- **M2** — single-network GLM readout produces CI/CD + coupling on model units.
- **M3** — full recurrence sweep + Experiments 1–3 with figures.
- **M4** — recurrence-knockdown (Experiment 4).
- **M5** — multisensory / conflict (Experiment 5).

## Open choices to confirm before coding

- RNN framework: PyTorch (recommended, cleaner custom recurrence) vs TensorFlow (matches Kong's Keras LSTM and your GLM stack).
- Context regime: start explicit-cue (i), or go straight to latent-inference (ii)?
- Recurrence knob to lead with: L1 on `W_rec` (matches Kong) vs explicit sparsity mask `p`.
