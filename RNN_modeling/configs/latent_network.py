"""
latent_network.py
=================
Frozen configuration for the LATENT (regime ii) single-network path — the faithful
version of the real PPC task: no context cue, context inferred from reward history,
closed-loop, near-threshold matched accuracy, long ~50-correct blocks.

Calibrated: coh_scale=0.35 -> recurrent ~74% accuracy, matched across contexts
(visual ~0.73, audio ~0.73; real mice 76.1% / 74.5%), positive switch cost, and a
context belief linearly decodable from the hidden state (sharpening across a block).
The feedforward control (W_rec=0) sits well below with a flat switch cost and no
decodable belief.
"""

from rnn.task_latent import LatentTaskConfig
from rnn.model import ModelConfig
from rnn.train_latent import LatentTrainConfig

SEED = 1
COH_SCALE = 0.35             # near-threshold, matched to real mice

# Task: training uses SHORT blocks (frequent switches -> learn the switch policy);
# eval uses LONG blocks (real 50-correct); export uses MODERATE blocks (switches +
# both contexts present).
TRAIN_BLOCK = (12, 22)
EVAL_BLOCK = (60, 75)
EXPORT_BLOCK = (25, 40)

TASK = LatentTaskConfig(
    n_timesteps=22,
    go_start=15,
    coh_scale=COH_SCALE,
    input_noise=0.30,
    feedback_amp=1.0,
    position_mode='placefields',   # place-field navigation coding (see task_latent.py):
    n_place_fields=8,              #   gives units localized position-locked temporal
    place_field_gain=2.0,         #   structure the GLM's position predictors can read
    block_len_range=TRAIN_BLOCK,
)

# Input channels: 6 core (visual, audio, prev_choice, prev_reward, cue, go) + the
# position block (n_place_fields=8 place-field channels) = 14.
# aux_position + TRAIN.lambda_position make the hidden state actively decode corridor
# position -> stronger place-field temporal structure -> MORE GLM-readable units.
# TRADEOFF: stronger position coding is context-INVARIANT, so it raises responsive/CI
# counts but dilutes the context-dependent (CD) coding. gain=2.0 / lambda_position=1.0
# is a moderate balance; raise them for readability, lower to sharpen the CD contrast.
MODEL = ModelConfig(
    n_units=128,
    n_inputs=TASK.n_inputs,
    dt=0.1,
    tau=1.0,
    recurrent_noise=0.10,
    g=1.2,
    recurrent=True,
    aux_position=True,
    seed=SEED,
)

TRAIN = LatentTrainConfig(
    lambda_l1=0.0,
    lambda_position=1.0,        # auxiliary position-decoding weight (see MODEL note)
    lr=3e-3,
    n_iterations=1000,
    batch_size=32,
    rollout_trials=44,
    tbptt_trials=12,
    cue_gain0=1.0,
    cue_anneal_frac=0.45,
    coh0_scale=0.70,
    coh_anneal_frac=0.45,
    log_every=200,
    seed=SEED,
)

# Export
EXPORT_N_STREAMS = 8
EXPORT_N_TRIALS = 48
TARGET_DECONV_MEAN = 0.08

MOUSE_ID = 'RNN'
DATE_TAG = 'latent_v1'
