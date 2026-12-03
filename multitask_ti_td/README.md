# multitask_ti_td — Yang-style multitask RNNs read with the paper's TI / TD lens

The brief is `PROMPT.md`. Results and decisions: `REPORT.md`. Pre-registered predictions: `PREDICTIONS.md`.

```
tasks.py      the extended battery: Yang et al. 2019's 20 tasks + 7 anchor tasks (trial parameters in numpy, rendering in torch)
model.py      BatchedYangRNN: Yang's leaky rate RNN, K seeds trained together on the GPU (the BatchedRateRNN pattern)
train.py      interleaved training, evaluation, checkpoints, provenance check (config hash + regenerated noise-free fingerprint)
phase0.py     Phase 0 read-out: performance, right/left choice accuracy, task variance, clusters, cluster lesions, FTV
notebooks/    one notebook per question; figure code lives in the cells
figures/      SVGs, one folder per notebook
runs/         checkpoints: runs/<run>/seed<k>/model.pt (+ ckpt_<iter>.pt), config.json, history.json, timing.json
results/      read-out tables: results/<phase>/<run>/
```

Reproduce Phase 0 (both runs can train at the same time on the MPS GPU):

```
python -m multitask_ti_td.train --name p0_softplus_separate --act softplus --iters 30000
python -m multitask_ti_td.train --name p0_relu_separate --act relu --iters 30000
python -m multitask_ti_td.phase0 p0_softplus_separate
python -m multitask_ti_td.phase0 p0_relu_separate
jupyter nbconvert --to notebook --execute --inplace multitask_ti_td/notebooks/Phase0_battery_validation.ipynb
```

Reproduce the main-figure networks and read-outs (shared output ring, ReLU; ~3.5 h of training on the MPS GPU). The figure itself is
`paper_figures/figure_rnn.ipynb`, which only reads the stored results:

```
python -m multitask_ti_td.train --name q1_relu_shared --act relu --layout shared --easy_dm --ref_code --iters 20000
python -m multitask_ti_td.phase0 q1_relu_shared
python -m multitask_ti_td.q1 all q1_relu_shared
python -m multitask_ti_td.pair_heldout q1_relu_shared --min_perf 0.9
```

Imports from `ti_td_network_model/` (per-network gradient clipping) and, from Q1 on, `analysis/` (snCCGP, decoders); neither is edited.
