"""
sweep_audio_cd.py
=================
Test MANY solutions for the "no audio-selective CD neurons" problem. Each job
trains a recurrent net (symmetric two-channel cue throughout) under one config
variant + seed, exports, fits the base GLM, and records the CPI split
(visual-CD CPI>=+0.8, audio-CD CPI<=-0.8, audio-leaning CPI<-0.3, CI).

Solutions probed:
  * seed pooling            — different seeds break the modality symmetry differently
  * recurrence (spectral g) — Kong: more recurrence -> more CD units
  * navigation strength     — weaker place fields -> less context-INVARIANT dilution
  * cue-anneal schedule     — how long the (symmetric) context cue is taught
  * coherence / difficulty  — harder task -> stronger context-dependence

Resumable: skips a job whose checkpoint already exists. Writes a tidy CSV +
a pooled summary (audio-CD units pooled across seeds within each variant).

    python RNN_modeling/analysis/sweep_audio_cd.py            # run the job list
    python RNN_modeling/analysis/sweep_audio_cd.py --summary  # just re-summarize
"""
import argparse
import csv
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RNN_ROOT = os.path.abspath(os.path.join(HERE, os.pardir))
GLM_ROOT = os.path.abspath(os.path.join(RNN_ROOT, os.pardir))
for p in (RNN_ROOT, GLM_ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

import torch  # noqa: E402
torch.set_num_threads(6)
from rnn.task_latent import LatentCrossModalTask, LatentTaskConfig  # noqa: E402
from rnn.model import RecurrentNetwork, ModelConfig                 # noqa: E402
from rnn.train_latent import LatentTrainer, LatentTrainConfig       # noqa: E402
from readout.export_latent import LatentRNNSessionExporter          # noqa: E402
from readout.export import ExportConfig                             # noqa: E402
from readout.glm_readout import GLMReadout, ReadoutConfig           # noqa: E402
import configs.latent_network as C                                  # noqa: E402

RESULTS = os.path.join(RNN_ROOT, "results")
CKPT = os.path.join(RESULTS, "checkpoints")
SWEEP_DIR = os.path.join(RESULTS, "audio_cd_sweep")
os.makedirs(SWEEP_DIR, exist_ok=True)
CSV_PATH = os.path.join(RNN_ROOT, "report", "audio_cd_sweep.csv")

# variant name -> (model overrides, task overrides, train overrides)
VARIANTS = {
    "symcue":        ({}, {}, {}),
    "g1.5":          ({"g": 1.5}, {}, {}),
    "g2.0":          ({"g": 2.0}, {}, {}),
    "navlo":         ({}, {"place_field_gain": 1.0}, {}),
    "cueanneal0.65": ({}, {}, {"cue_anneal_frac": 0.65}),
    "hardcoh":       ({}, {"coh_scale": 0.28}, {}),
}

# Prioritised job list: seed-pool the base symmetric-cue variant first, then probe
# the other levers at a couple of seeds each.
JOBS = (
    [("symcue", s) for s in (1, 2, 3, 4, 5, 6)]
    + [("g1.5", s) for s in (1, 2)]
    + [("g2.0", s) for s in (1, 2)]
    + [("navlo", s) for s in (1, 2)]
    + [("cueanneal0.65", s) for s in (1, 2)]
    + [("hardcoh", s) for s in (1, 2)]
)


def _cfgs(variant, seed):
    mo, to, tro = VARIANTS[variant]
    mcfg = ModelConfig(**{**C.MODEL.__dict__, "recurrent": True,
                          "n_inputs": LatentTaskConfig(**{**C.TASK.__dict__, **to}).n_inputs,
                          "seed": seed, **mo})
    tcfg_task = LatentTaskConfig(**{**C.TASK.__dict__, **to})
    trcfg = LatentTrainConfig(**{**C.TRAIN.__dict__, "seed": seed, **tro})
    return mcfg, tcfg_task, trcfg


def run_job(variant, seed):
    tag = f"{variant}_s{seed}"
    ckpath = os.path.join(CKPT, f"acd_{tag}.pt")
    mcfg, tcfg_task, trcfg = _cfgs(variant, seed)
    if not os.path.exists(ckpath):
        model = RecurrentNetwork(mcfg)
        task = LatentCrossModalTask(tcfg_task, seed=seed)
        tr = LatentTrainer(model, task, trcfg)
        print(f"\n=== train {tag} (g={mcfg.g}, pf_gain={tcfg_task.place_field_gain}, "
              f"coh={tcfg_task.coh_scale}, cue_anneal={trcfg.cue_anneal_frac}) ===")
        res = tr.train(verbose=False)
        tr.save_checkpoint(ckpath)
        acc = res.get("acc", float("nan"))
    else:
        ck = LatentTrainer.load_checkpoint(ckpath)
        model = RecurrentNetwork(ModelConfig(**ck["model_config"])); model.load_state_dict(ck["model_state"])
        model.eval(); acc = float("nan")

    task_x = LatentCrossModalTask(
        LatentTaskConfig(**{**tcfg_task.__dict__, "block_len_range": C.EXPORT_BLOCK}), seed=C.SEED + 100)
    exp = LatentRNNSessionExporter(model, task_x, ExportConfig(
        target_deconv_mean=C.TARGET_DECONV_MEAN, observation_noise="poisson", rollout_noise=True, seed=7))
    gdd = exp.build_glm_data_dict(n_streams=C.EXPORT_N_STREAMS, n_trials=C.EXPORT_N_TRIALS,
                                  rng_seed=2, obs_rng=np.random.default_rng(3))
    rd = GLMReadout(RESULTS, mouse_ID="RNN", date=f"acd_{tag}", config=ReadoutConfig())
    r = rd.fit(glm_data_dict=gdd, run_subpop=False, verbose=False)
    cpi, resp = r["cpi"], r["responsive"]
    row = dict(variant=variant, seed=seed, acc=round(acc, 3),
               responsive=int(resp.sum()), ci=int(r["ci_mask"].sum()),
               cd=int(r["cd_mask"].sum()),
               visual_cd=int(((cpi >= 0.8) & resp).sum()),
               audio_cd=int(((cpi <= -0.8) & resp).sum()),
               audio_lean=int(((cpi < -0.3) & resp).sum()))
    print(f"  {tag}: resp={row['responsive']} CI={row['ci']} CD={row['cd']} "
          f"| visual-CD={row['visual_cd']} audio-CD={row['audio_cd']} audio-lean={row['audio_lean']}")
    return row


def summarize(rows):
    print("\n" + "=" * 74)
    print("AUDIO-CD SWEEP SUMMARY (per variant, pooled across seeds)")
    print("=" * 74)
    variants = {}
    for r in rows:
        variants.setdefault(r["variant"], []).append(r)
    print(f"  {'variant':16s} {'seeds':5s} {'visualCD':9s} {'audioCD':8s} {'audio-lean':10s} {'any audio?'}")
    for v, rs in variants.items():
        vcd = sum(r["visual_cd"] for r in rs); acd = sum(r["audio_cd"] for r in rs)
        al = sum(r["audio_lean"] for r in rs)
        print(f"  {v:16s} {len(rs):<5d} {vcd:<9d} {acd:<8d} {al:<10d} "
              f"{'YES' if acd > 0 else ('lean' if al > 0 else 'no')}")
    tot_a = sum(r["audio_cd"] for r in rows)
    print(f"\n  TOTAL audio-CD units across all jobs: {tot_a}")
    if tot_a > 0:
        winners = [f"{r['variant']}_s{r['seed']}" for r in rows if r["audio_cd"] > 0]
        print(f"  -> solution(s) that produced audio-CD: {winners}")
    else:
        print("  -> NO config-knob solution produced audio-CD; escalate to a symmetrizing "
              "loss / context-gated coding (§2.2).")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", action="store_true")
    args = ap.parse_args()
    rows = []
    if not args.summary:
        for variant, seed in JOBS:
            try:
                rows.append(run_job(variant, seed))
            except Exception as e:
                print(f"  [FAIL] {variant}_s{seed}: {e}")
        with open(CSV_PATH, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader(); w.writerows(rows)
        print(f"\n  wrote {CSV_PATH}")
    else:
        import csv as _c
        with open(CSV_PATH) as f:
            rows = [{k: (int(v) if v.isdigit() else v) for k, v in r.items()}
                    for r in _c.DictReader(f)]
    summarize(rows)


if __name__ == "__main__":
    main()
