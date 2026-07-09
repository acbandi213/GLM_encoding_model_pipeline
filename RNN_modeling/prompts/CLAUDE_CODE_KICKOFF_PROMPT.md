# Claude Code kickoff — PPC recurrence model (single-network end-to-end)

## Goal
Read `PPC_RNN_recurrence_model_PLAN.md` (in this `RNN_modeling/` folder) — the full spec. Your job **this session**: stand up the modeling subproject and get the **single-network path working end to end** — train one recurrent network on the visual↔audio context-switching task until it behaves correctly, then read its hidden units out through the **existing** `GLM_encoding_model` pipeline to produce CI/CD labels + coupling. **Stop before the recurrence sweep (M3)** and report.

## Where to build
Work in **`RNN_modeling/`** at the root of the `GLM_encoding_model` repo (already created; this prompt and `PPC_RNN_recurrence_model_PLAN.md` are inside it):
`/Users/akhilbandi/Library/Mobile Documents/com~apple~CloudDocs/Documents/Portfolio/code_projects/Context Paper Code/GLM_encoding_model/RNN_modeling/`

Structure — **core logic in `.py` files as classes; experiments/plots in notebooks I can run to validate:**
```
RNN_modeling/
  rnn/
    task.py         # class CrossModalTask      — trial/sequence generator (visual<->audio blocks)
    model.py        # class RecurrentNetwork     — PyTorch rate RNN; L1 recurrence knob
    train.py        # class Trainer              — training loop, checkpointing
    sweep.py        # class RecurrenceSweep       — (later) orchestrate the recurrence sweep
  readout/
    export.py       # class RNNSessionExporter   — RNN rollout -> glm_data_dict (reuse the schema below)
    glm_readout.py  # class GLMReadout           — wraps the existing GLM pipeline + CPI + coupling
  notebooks/
    01_task_and_behavior.ipynb      # M1 validation: accuracy, psychometric, switch cost
    02_single_network_readout.ipynb # M2 validation: CI/CD, coupling gain, negative control
  results/          # saved checkpoints + GLM outputs (fake-session BASE_DATA_PATH root)
  configs/          # yaml/py config per experiment
```
Rule: **notebooks are thin drivers** that import the classes, run an experiment, and plot. No core logic lives only in a notebook.

## Locked design (do not redesign)
- One recurrent network; recurrence swept later as the control variable.
- Task first = **unisensory visual↔audio** context switching, alternating blocks. No multisensory (congruent/conflict) yet.
- Read out RNN units through the existing pipeline — **import and call it; do not fork or reimplement the GLM.**

## Defaults already chosen (flip only with a one-line reason)
- **PyTorch** for the RNN (separate from the TensorFlow GLM stack).
- **Explicit noisy context input** to start.
- **L1 penalty on the recurrent weight matrix** as the lead recurrence knob (matches Kong et al.).

## VERIFIED integration facts (confirmed against the repo — but re-check before relying)

**Schema — `glm_data_dict` is `{trial_idx: trial_dict}`.** Reuse `testing/synthetic_session.py:generate_synthetic_session` as the template; it produces exactly this per-trial dict:
```python
{
  'neural':   {'deconv': ndarray (n_frames, n_units)},   # inject RNN activity here (nonneg)
  'movement': {'y_position', 'y_velocity', 'x_velocity'}, # each (n_frames,)
  'events':   {'trial_length', 'sound_onset', 'turn_onset', 'iti_start'},
  'Audio_Stim':  float or np.nan,   # 0.0 = left cue,  90.0 = right cue
  'Visual_Stim': float or np.nan,   # -90.0 = left,    90.0 = right
  'choice': int,   # 0=L, 1=R
  'outcome': int,  # 0=error, 1=correct
  'context': int,  # 1=visual, 2=audio  (0=CG is multisensory — skip for now)
  'trial_type': context*4 + choice*2 + outcome,
}
```
Frame convention (default 200 frames/trial, ~15.6 Hz): approach ramp `y 0→504`, turn threshold 505, `turn_onset` at frame 125, `iti_start` at 140. Map RNN trial phases (approach → decision/turn → outcome) onto this timeline and **reuse the synthetic kinematics** for `movement`/`events` — only replace `neural.deconv` with the RNN's per-unit activity (the `SimulatedNeurons` class in `testing/simulated_neurons.py` shows this injection pattern).

**Readout pipeline — this is the unisensory+coupling model you want; mirror `models/unisensory/GLM_uni_coupling.py`.** It sets `CONTEXTS=[1,2]`, `INCLUDE_COUPLING=True`, `COUPLING_PARAMS=dict(n_pcs=5, n_lag_bases=4, lag_frames=8)` and runs:
```python
from core.session_pipeline import (
    generate_predictors, stack_design_matrices, prepare_features_for_glm,
    add_coupling_predictor, add_subpop_coupling_predictors, get_ci_cd_masks,
    fit_glm_single_session, run_lesion_models, BASE_DATA_PATH,
)
# direct-call path (from synthetic_session docstring):
dm, names, pinfo = generate_predictors(glm_data_dict, include_velocity=False)
X, Y, metadata, groups = stack_design_matrices(glm_data_dict, dm, pinfo, neural_metric='deconv')
X, pinfo, _ = add_coupling_predictor(X, Y, pinfo, n_pcs=5, n_lag_bases=4, lag_frames=8)  # -> network_pc1..5
pinfo_split, fgs = prepare_features_for_glm(pinfo)
model_cv, all_results, _, _ = fit_glm_single_session(X, Y, metadata, fgs, pinfo_split, mouse_ID, date, contexts=[1,2])
lesion = run_lesion_models(X, Y, metadata, all_results, pinfo_split, mouse_ID=mouse_ID, date=date)
```
- GLM is **Poisson, exp link, group-lasso, 3-fold CV** (`core/glm_class.py:GLM_CV`). FDE = fraction of deviance explained (see `deviance`/`null_deviance` there and `frac_dev_explained` in `analysis/cpi_reliability.py`).
- **Coupling gain** = ΔFDE from the `network_pc*` lesion groups (already produced by `run_lesion_models`).
- **CI/CD partitioned coupling** already exists: `add_subpop_coupling_predictors` + `get_ci_cd_masks` — use these, don't reinvent.
- **CPI** = (FDE_visual − FDE_audio)/(FDE_visual + FDE_audio) on held-out context-split trials; `analysis/cpi_reliability.py` computes it (column `vis_aud_ci`). Note two binnings exist: Fig 3/4 extremes (CI `|CPI|<0.1`, CD `|CPI|≥0.8`) vs the 3-way `[0,0.33,0.67,1.0]` in cpi_reliability — use `get_ci_cd_masks` as the canonical source and confirm which threshold it applies.

## STEP 0 — confirm the specifics before writing the readout (quick)
Open `core/session_pipeline.py`, `core/glm_class.py`, `models/unisensory/GLM_uni_coupling.py`, `testing/synthetic_session.py`, `testing/simulated_neurons.py`, `analysis/cpi_reliability.py`. Confirm: the exact signatures above; **where Y scaling/smoothing is applied** (`deconv×10`, σ=5-frame — is it in `stack_design_matrices`, or only in `save/open_glm_stacked_data`? match it for the direct-call path); and **how `BASE_DATA_PATH` is set** (fit/lesion save under `BASE_DATA_PATH/{mouse_ID}/{date}/` — point it at `RNN_modeling/results/` and use a fake `mouse_ID='RNN'`, `date='<config_tag>'`). Report a short confirmation + any discrepancy, then proceed.

## STEP 1 — M1: task, model, training (`rnn/*.py` + `notebooks/01_*.ipynb`)
- `CrossModalTask`: visual & audio evidence channels, noisy context cue, go pulse; alternating blocks (~15–30 trials); a **balanced test battery** across context × stimulus × choice. Trial phases map onto the 200-frame timeline above.
- `RecurrentNetwork`: continuous-time rate RNN (~128 ReLU units → nonneg activity for the Poisson readout), readout to a choice logit, L1 on `W_rec`.
- `Trainer`: Adam, choice cross-entropy + L1, train to loss plateau.
- **M1 done criteria (show in notebook 01):** high within-context accuracy, a graded psychometric curve vs evidence strength, a visible switch cost across context blocks. **Ask me before any training run expected to exceed a few minutes.**

## STEP 2 — M2: single-network readout (`readout/*.py` + `notebooks/02_*.ipynb`)
- `RNNSessionExporter`: roll out the trained net on the test battery; build one `glm_data_dict` (contexts 1 & 2) with RNN activity in `neural.deconv`; save under `RNN_modeling/results/RNN/<tag>/`.
- `GLMReadout`: run the verified pipeline sequence → per-unit FDE per context → CPI → CI/CD (via `get_ci_cd_masks`) → coupling gain (`network_pc*` lesions) → CI–CI vs CD–CD (`add_subpop_coupling_predictors`).
- **Validation gates (show in notebook 02):**
  - Round-trip one exported session cleanly through the pipeline before trusting outputs.
  - Apply the FDE_full>0.1 responsive filter; for CD units, confirm both context FDEs are meaningfully positive (plot joint (FDE_visual, FDE_audio) — guard the |CPI|→1 ratio artifact).
  - **Negative control:** run the identical readout on a feedforward (no-recurrence) network → expect ≈ no coupling structure / few CD units. If the control shows structure, the readout is manufacturing it — stop and debug.

## STOP and report
Deliver: (1) Step 0 confirmation, (2) notebook 01 with M1 behavior, (3) notebook 02 with single-network CI/CD + coupling + negative control. **Do not launch the recurrence sweep (M3)** until I confirm.

## Working style
- Core logic in `.py` classes; notebooks are thin, run-to-validate drivers.
- Keep commits small and self-contained (one module per commit where sensible).
- Surface every assumption, especially any schema field or scaling step you had to guess.
- If the GLM pipeline won't import cleanly (paths, TF version, deps), stop and tell me — do not reimplement it.
