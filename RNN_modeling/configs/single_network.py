"""
single_network.py
=================
Frozen configuration for the M1/M2 single-network path. Both notebooks and any
driver script import from here so the "chosen" hyperparameters live in one place.

Recurrence (L1 on W_rec) is the control variable swept later (M3); here it is
fixed to a modest default. The feedforward negative control flips
ModelConfig.recurrent -> False (nothing else changes).
"""

from rnn.task import TaskConfig
from rnn.model import ModelConfig
from rnn.train import TrainConfig

SEED = 1

# Task: unisensory visual<->audio switching. Intermittent context cue (cue_prob<1)
# forces the network to hold context across uncued trials -> recurrence-dependent
# post-switch cost.
TASK = TaskConfig(
    n_timesteps=30,
    go_start=20,
    iti_timesteps=5,
    coherences=(0.06, 0.12, 0.25, 0.50),
    input_noise=0.30,
    context_noise=0.30,
    irrelevant_mode='distractor',  # irrelevant modality = uninformative random-side
                                   # distractor -> context must be KNOWN, not inferred
                                   # within-trial -> recurrence-dependent switch cost
    cue_gain=1.0,
    cue_duration=None,
    cue_prob=0.5,                  # cue shown on 50% of trials; the rest need recall
    block_len_range=(15, 30),
)

# Model: 128-unit ReLU rate RNN; L1 on W_rec is the recurrence knob.
# recurrent_noise is ESSENTIAL: it is what propagates through W_rec to create the
# shared fluctuations (noise correlations) that the coupling readout detects. With
# no recurrent noise, activity is a deterministic function of inputs and the
# feedforward control shows just as much coupling (nothing is recurrence-specific).
MODEL = ModelConfig(
    n_units=128,
    dt=0.1,
    tau=1.0,
    recurrent_noise=0.10,
    g=1.2,
    recurrent=True,
    seed=SEED,
)

# Training: Adam + choice CE + lambda_l1 * ||W_rec||_1.
# lambda_l1=0 -> the dense (high-recurrence) end of Kong's L1 sweep, appropriate
# for demonstrating coupling on a clearly-recurrent single network. M3 sweeps this
# upward toward sparse/low-recurrence.
TRAIN = TrainConfig(
    lambda_l1=0.0,
    lr=3e-3,
    n_iterations=1200,          # ~2 min/net on CPU; accuracy plateaus ~0.92 by here
    batch_size=16,
    n_trials_per_rollout=24,
    log_every=250,
    seed=SEED,
)

# Evaluation / export use LONG blocks to approximate the real task's switch
# criterion (context switches after 50 CORRECT trials -> ~60-75 trials/block at
# near-threshold accuracy). Training keeps shorter blocks (TASK.block_len_range)
# so rollouts contain switches and stay tractable; the learned switch policy
# generalises to long blocks at eval/export.
EVAL_BLOCK_RANGE = (60, 75)

# Readout export
EXPORT_N_REPS = 8           # trials = n_reps * 2ctx * 2side * 4coh = 128
TARGET_DECONV_MEAN = 0.08   # mean firing rate of injected (Poisson-sampled) deconv

# Fake-session identity under RNN_modeling/results/
MOUSE_ID = 'RNN'
DATE_TAG = 'single_network_v1'
