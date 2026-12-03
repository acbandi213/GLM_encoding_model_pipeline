# Source audit: existing functions called directly

Audited 2026-10-29 by reading the source. Each function below is called from `holo_predictions/` without a copy, because it opens files read-only and writes nothing to disk. Everything else that was needed was copied into `lib/`, and the copy names its source.

| function | file | reads | writes | notes |
|---|---|---|---|---|
| `load_nets` | `multitask_ti_td/train.py` | `config.json`, `seed*/model.pt` (`torch.load`, map to CPU) | nothing | returns a new in-memory module |
| `provenance_check` | `multitask_ti_td/train.py` | the same files as `load_nets` | nothing | regenerates the noise-free fingerprint in memory (`provenance_perf` → `eval_set`, `run_trials`) |
| `eval_set` | `multitask_ti_td/train.py` | nothing | nothing | trial parameters from `default_rng([seed, 31])` |
| `run_trials` | `multitask_ti_td/train.py` | nothing | nothing | input noise is shared across the K networks (the stored analyses use this) |
| `perf_by_task` | `multitask_ti_td/train.py` | nothing | nothing | Yang's rule at the last valid step |
| `Battery`, `render`, `popvec`, `hemifield`, `resp_ring_rates`, `performance`, constants | `multitask_ti_td/tasks.py` | nothing | nothing | pure functions |
| `BatchedYangRNN.forward`, `extract`, `stack` | `multitask_ti_td/model.py` | nothing | nothing | `forward` draws `randn_like` once per step (this is what makes chained noise replay exact) |

Importing `multitask_ti_td.model` also imports `ti_td_network_model.model` (for `BatchedRateRNN.clip_per_network`). Run every process with `python -B` / `PYTHONDONTWRITEBYTECODE=1` so no `__pycache__` is written there.

**Never called** (they write to disk): `q1.features` / `run_pairs` / `run_measured`, all `ed_compute.panel_*` / `gpu_*` / `save`, all `dynamics.stage_*` / `save`, `phase0.run`, `train.train` / `save_checkpoints`, and the mains of `pair_heldout` and `paper_link`.

Stored tables are read with pandas only:
- `results/q1/<run>/units.parquet`
- `results/phase0/<run>/perf.csv`
