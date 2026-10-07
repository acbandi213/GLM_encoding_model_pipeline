# ti_td_network_model — networks with built-in TI / TD / mixed units (Stage 1)

Rate RNNs whose units are assigned at initialisation to a task-independent (TI) or task-dependent (TD) pool, trained on
simple mouse-like (cue V / A, same choice) and monkey-like (saccade / pursuit, same direction) task pairs, and read with
the paper's own decoding pipeline. `PREDICTIONS.md` was committed before training; `SUMMARY.md` reports the outcome.

```
tasks.py           task pairs (MouseLike, MonkeyLike); a new pair = a new subclass, nothing else changes
model.py           RateRNN (one network) and BatchedRateRNN (the seeds of one condition trained together, bit-equivalent)
train.py           loss = task MSE + lambda * TI / TD constraint; learning history; checkpoints with pool assignments
analysis.py        the data pipeline on a network: session, snCCGP per unit, quartile labels, within / across / XOR / task
                   decoding, removal, silencing, robustness (paper functions imported from analysis/)
calibrate.py       input-noise pilot and lambda pilot (results/calibration/)
run_all.py         one command: train -> index -> decode -> aggregate -> figures (skips existing outputs)
figures.py         figures a-h in figures/
summary_tables.py  condition-level tables in results/tables/
data_reference.py  data values for the comparison panels (from the notebooks' pipeline, not the slides)
configs/           base_<pair>.yaml (model, training, noise), grid.yaml (lambdas, seeds, variants), generated/ (every config run)
```

Reproduce (GPU for training is optional: `--device mps`; the CPU path gives the same networks up to floating point):

```
python -m ti_td_network_model.calibrate 1500        # noise pilot (optional; values are in configs/base_*.yaml)
python -m ti_td_network_model.calibrate lambda 2000 # lambda pilot (optional; values are in configs/grid.yaml)
python -m ti_td_network_model.run_all train --device mps
python -m ti_td_network_model.run_all index
python -m ti_td_network_model.run_all decode
python -m ti_td_network_model.run_all aggregate
python -m ti_td_network_model.run_all figures
python -m ti_td_network_model.summary_tables
```

Checkpoints: `results/<pair>/<condition>/seed<k>/model.pt` (state_dict, config, `pool` = 1 TI / 0 TD / -1 unconstrained,
learning history). Stage 2 loads them with `train.load_checkpoint`.
