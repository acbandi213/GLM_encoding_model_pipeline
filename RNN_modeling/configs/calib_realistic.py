"""
calib_realistic.py
==================
Parameterized single-config calibration for aligning the task to the REAL PPC
task (near-threshold ~75% accuracy, long performance-defined blocks). Trains one
network (recurrent or feedforward) at a given coherence scale, then evaluates
behaviour on a long-block session. Prints one JSON line prefixed RESULT_JSON:.

Usage:
  python configs/calib_realistic.py --coh_scale 0.35 --recurrent 1 \
      --n_iter 900 --train_block 15 30 --eval_block 60 75 --seed 1
"""
import argparse, json, os, sys, time
import numpy as np, torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from rnn.task import CrossModalTask, TaskConfig
from rnn.model import RecurrentNetwork, ModelConfig
from rnn.train import Trainer, TrainConfig

BASE_COH = (0.06, 0.12, 0.25, 0.50)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--coh_scale', type=float, default=0.35)
    ap.add_argument('--input_noise', type=float, default=0.30)
    ap.add_argument('--recurrent', type=int, default=1)
    ap.add_argument('--cue_prob', type=float, default=0.5)
    ap.add_argument('--n_iter', type=int, default=900)
    ap.add_argument('--rollout_trials', type=int, default=24)
    ap.add_argument('--train_block', type=int, nargs=2, default=[15, 30])
    ap.add_argument('--eval_block', type=int, nargs=2, default=[60, 75])
    ap.add_argument('--rnoise', type=float, default=0.10)
    ap.add_argument('--lam', type=float, default=0.0)
    ap.add_argument('--threads', type=int, default=2)
    ap.add_argument('--seed', type=int, default=1)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)

    cohs = tuple(round(c * a.coh_scale, 4) for c in BASE_COH)
    train_task = CrossModalTask(TaskConfig(
        coherences=cohs, input_noise=a.input_noise, cue_prob=a.cue_prob,
        irrelevant_mode='distractor', block_len_range=tuple(a.train_block)), seed=a.seed)
    model = RecurrentNetwork(ModelConfig(n_units=128, seed=a.seed,
                                         recurrent=bool(a.recurrent), recurrent_noise=a.rnoise))
    tr = Trainer(model, train_task, TrainConfig(
        n_iterations=a.n_iter, batch_size=16, lambda_l1=a.lam,
        n_trials_per_rollout=a.rollout_trials, log_every=10**9, seed=a.seed), device='cpu')
    t0 = time.time(); tr.train(verbose=False)

    # Evaluate on a LONG-block session (realistic 50-correct approximation).
    eval_task = CrossModalTask(TaskConfig(
        coherences=cohs, input_noise=a.input_noise, cue_prob=a.cue_prob,
        irrelevant_mode='distractor', block_len_range=tuple(a.eval_block)), seed=a.seed + 500)
    tr.task = eval_task
    ev = tr.evaluate(n_trials=1200, post_switch_window=3)

    out = {
        'coh_scale': a.coh_scale, 'input_noise': a.input_noise,
        'recurrent': bool(a.recurrent), 'cohs': cohs,
        'acc_overall': round(ev['acc_overall'], 4),
        'acc_visual': round(ev['acc_by_context'][1], 4),
        'acc_audio': round(ev['acc_by_context'][2], 4),
        'ctx_gap': round(abs(ev['acc_by_context'][1] - ev['acc_by_context'][2]), 4),
        'switch_cost': round(float(ev['switch_cost']), 4),
        'acc_post_switch': round(float(ev['acc_post_switch']), 4),
        'acc_mid_block': round(float(ev['acc_mid_block']), 4),
        'train_seconds': round(time.time() - t0, 1),
    }
    print('RESULT_JSON:' + json.dumps(out))


if __name__ == '__main__':
    main()
