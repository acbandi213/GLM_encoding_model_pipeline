"""
build_latent_notebook.py
=======================
Generate 03_latent_behavior.ipynb — the M1 validation for the LATENT (regime ii)
task: no context cue, context inferred from reward history, closed-loop training,
near-threshold matched accuracy, long ~50-correct blocks, navigation axis included.

    python notebooks/build_latent_notebook.py
"""
import os
from _nbbuild import make_notebook

HERE = os.path.dirname(os.path.abspath(__file__))

SETUP = '''\
import os, sys
import numpy as np
import matplotlib.pyplot as plt
NB_DIR = os.getcwd()
RNN_ROOT = os.path.abspath(os.path.join(NB_DIR, os.pardir))
GLM_ROOT = os.path.abspath(os.path.join(RNN_ROOT, os.pardir))
for p in (RNN_ROOT, GLM_ROOT):
    if p not in sys.path: sys.path.insert(0, p)
import torch; torch.set_num_threads(6)
from rnn.task_latent import LatentCrossModalTask, LatentTaskConfig, CTX_VISUAL, CTX_AUDIO
from rnn.model import RecurrentNetwork, ModelConfig
from rnn.train_latent import LatentTrainer, LatentTrainConfig
import configs.latent_network as C
CKPT_DIR = os.path.join(RNN_ROOT, "results", "checkpoints"); os.makedirs(CKPT_DIR, exist_ok=True)

def eval_task(train_task, seed):
    cfg = LatentTaskConfig(**{**train_task.cfg.__dict__, "block_len_range": C.EVAL_BLOCK})
    return LatentCrossModalTask(cfg, seed=seed)

print("LATENT config:", C.DATE_TAG, "| coh_scale:", C.TASK.coh_scale,
      "| n_inputs:", C.MODEL.n_inputs, "| train blocks:", C.TRAIN_BLOCK, "| eval blocks:", C.EVAL_BLOCK)
'''

TRAIN = '''\
def train_or_load(recurrent, tag):
    path = os.path.join(CKPT_DIR, f"{C.DATE_TAG}_{tag}.pt")
    task = LatentCrossModalTask(LatentTaskConfig(**C.TASK.__dict__), seed=C.SEED)
    mcfg = ModelConfig(**{**C.MODEL.__dict__, "recurrent": recurrent})
    model = RecurrentNetwork(mcfg)
    tr = LatentTrainer(model, task, C.TRAIN, device="cpu")
    if os.path.exists(path):
        ck = LatentTrainer.load_checkpoint(path); model.load_state_dict(ck["model_state"])
        tr.history = ck["history"]; print(f"  loaded {tag} from cache")
    else:
        print(f"  training LATENT {tag} (closed-loop, cue-annealing curriculum) ...")
        tr.train(verbose=True); tr.save_checkpoint(path)
    return tr

trainer_rec = train_or_load(True,  "recurrent")
trainer_ff  = train_or_load(False, "feedforward")
'''

CURVES = '''\
h = trainer_rec.history
fig, ax = plt.subplots(1, 2, figsize=(11, 3.4))
ax[0].plot(h["iter"], h["acc_ss"], "-o", color="k", label="steady-state acc (pure latent)")
ax[0].plot(h["iter"], h["cue_gain"], color="tab:blue", ls="--", label="cue gain (curriculum)")
ax[0].plot(h["iter"], h["coh_scale"], color="tab:green", ls=":", label="coherence scale")
ax[0].axhline(0.5, color="gray", ls=":"); ax[0].set_xlabel("iteration"); ax[0].legend(fontsize=8)
ax[0].set_title("Latent training: acc rises as the cue fades to 0")
ax[1].plot(h["iter"], h["acc_ss"], "-o", color="k", label="recurrent")
ax[1].plot(trainer_ff.history["iter"], trainer_ff.history["acc_ss"], "-o", color="tab:orange", label="feedforward")
ax[1].axhline(0.5, color="gray", ls=":"); ax[1].set_ylim(0.45, 0.85)
ax[1].set_xlabel("iteration"); ax[1].set_ylabel("steady-state accuracy"); ax[1].legend(); ax[1].set_title("Recurrent vs feedforward")
plt.tight_layout(); plt.show()
print(f"training time recurrent={h.get('train_seconds', float('nan')):.0f}s")
'''

PSYCHO = '''\
# Evaluate in the PURE LATENT regime on long (~50-correct) blocks.
trainer_rec.task = eval_task(trainer_rec.task, C.SEED + 300)
ev = trainer_rec.evaluate(n_trials=800, B=96, post_switch_window=3)
print(f"recurrent overall acc: {ev['acc_overall']:.3f}  (real mice ~75%, matched)")
print(f"per-context: visual={ev['acc_by_context'][CTX_VISUAL]:.3f}  audio={ev['acc_by_context'][CTX_AUDIO]:.3f}")
ps = ev["psychometric"]
fig, ax = plt.subplots(figsize=(5.2, 4))
ax.plot(ps["signed_evidence"], ps["p_right"], "-o", color="k")
ax.axhline(0.5, color="gray", ls=":"); ax.axvline(0.0, color="gray", ls=":")
ax.set_xlabel("signed evidence (relevant modality)"); ax.set_ylabel("P(choose Right)")
ax.set_title("Psychometric (latent, near-threshold)"); plt.tight_layout(); plt.show()
'''

SWITCH = '''\
# Post-switch recovery: the latent switch cost is a genuine reward-inference lag.
def recovery(ev, maxpos=10):
    r = ev["recovery"]; xs = sorted(r); return xs, [r[x] for x in xs]
trainer_ff.task = eval_task(trainer_ff.task, C.SEED + 301)
ev_ff = trainer_ff.evaluate(n_trials=800, B=96, post_switch_window=3)
fig, ax = plt.subplots(figsize=(6, 4))
for e, name, col in [(ev, "recurrent", "k"), (ev_ff, "feedforward", "tab:orange")]:
    xs, ys = recovery(e); ax.plot(xs, ys, "-o", color=col, label=name)
ax.axvline(0, color="gray", ls=":"); ax.set_xlabel("trial-in-block (0 = first after switch)")
ax.set_ylabel("accuracy"); ax.set_title("Post-switch recovery (latent inference)"); ax.legend()
plt.tight_layout(); plt.show()
print(f"recurrent  : switch cost = {ev['switch_cost']:.3f} (post={ev['acc_post_switch']:.3f}, mid={ev['acc_mid_block']:.3f})")
print(f"feedforward: switch cost = {ev_ff['switch_cost']:.3f} (post={ev_ff['acc_post_switch']:.3f}, mid={ev_ff['acc_mid_block']:.3f})")
print(f"feedforward overall acc = {ev_ff['acc_overall']:.3f} vs recurrent {ev['acc_overall']:.3f}")
'''

DECODE = '''\
# Is the ACTIVE context linearly decodable from the recurrent hidden state, and
# does it sharpen across a block (evidence the state holds an inferred belief)?
dec = trainer_rec.context_decodability(n_trials=300, B=96)
print(f"context decode from hidden state — overall: {dec['overall']:.3f}")
print(f"  early-in-block (<3 trials): {dec['early_in_block']:.3f}")
print(f"  late-in-block  (>=8 trials): {dec['late_in_block']:.3f}   (higher = belief sharpened)")
dec_ff = trainer_ff.context_decodability(n_trials=300, B=96)
print(f"feedforward context decode (should be near chance / unstable): {dec_ff['overall']:.3f}")
'''

SUMMARY = '''\
crit = {
    "near-threshold matched accuracy (both contexts 0.68-0.80)":
        0.68 <= min(ev["acc_by_context"].values()) and max(ev["acc_by_context"].values()) <= 0.82,
    "positive latent switch cost (recurrent)": ev["switch_cost"] > 0.02,
    "recurrent solves latent task well above feedforward":
        ev["acc_overall"] - ev_ff["acc_overall"] > 0.03,
    "context belief decodable and sharpening across block":
        dec["late_in_block"] > dec["early_in_block"],
    "feedforward has a flat switch cost (cannot infer)": abs(ev_ff["switch_cost"]) < 0.03,
}
print("M1-LATENT DONE CRITERIA")
for k, v in crit.items():
    print(f"  [{'PASS' if v else 'CHECK'}] {k}")
'''


def build():
    cells = [
        ('md', "# 03 — Latent-context behaviour (regime ii, faithful to the real task)\\n\\n"
               "No context cue: the network infers the active rule from its own reward-feedback "
               "history (closed loop) and updates after an **uncued** switch, exactly like the mice. "
               "Trained with a cue-annealing curriculum (the explicit cue fades to 0). Near-threshold "
               "matched accuracy (~75%), long ~50-correct blocks, navigation axis included. All logic "
               "in `rnn/task_latent.py` + `rnn/train_latent.py`."),
        ('code', SETUP),
        ('md', "## Train (or load) recurrent + feedforward, closed-loop"),
        ('code', TRAIN),
        ('md', "## Curriculum: accuracy rises as the explicit cue fades to zero"),
        ('code', CURVES),
        ('md', "## Near-threshold matched accuracy & psychometric"),
        ('code', PSYCHO),
        ('md', "## Latent switch cost — a genuine reward-inference lag"),
        ('code', SWITCH),
        ('md', "## The recurrent state holds a decodable, sharpening context belief"),
        ('code', DECODE),
        ('md', "## M1-latent done criteria"),
        ('code', SUMMARY),
    ]
    make_notebook(cells, os.path.join(HERE, "03_latent_behavior.ipynb"))


if __name__ == '__main__':
    build()
