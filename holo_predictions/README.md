# Holographic stimulation predictions (multitask RNNs)

Model predictions for the holographic experiment in mouse PPC, from the paper's trained networks, used read-only. The brief is `PROMPT.md`.

**Start here:**
- `PREDICTIONS_holo.md`: the frozen predictions (2026-10-30). Its hash is in `PREDICTIONS_holo.sha256`. Never edit it; later additions go in a new dated file.
- `REPORT.md`: the running log, with checks, decisions and corrections.
- `report_*.html`: readable reports with figures.
- `notebooks/holo_predictions.ipynb`: all figures; reads `results/` only.

**Pre-registered plans (hashed before their runs):** `HYPOTHESES_recruitment_2026-10-29*.md`, `PLAN_phase4_2026-10-29.md`.

**Code:**

| file | does |
|---|---|
| `guard.py` | snapshot / check that nothing outside this folder changes |
| `lib/` | stimulation, trials, read-outs, labels, ensembles, recruitment statistics, power; `SOURCE_AUDIT.md` lists existing functions called directly |
| `run_phase1.py` | stimulation checks, dose units, off-ceiling calibration |
| `run_reliability.py`, `run_labels.py` | label reliability; ~71 % labels |
| `run_phase2.py` | choice-bias pilot |
| `run_influence_match.py`, `run_recruitment.py` | matched controls; responses of non-stimulated units |
| `run_phase4.py` | measured read-out and trial counts |

**To reproduce,** from the repository root:

```bash
export PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR="$PWD/holo_predictions/_tmp/matplotlib"
python -B -m holo_predictions.guard snapshot
python -B -m unittest holo_predictions.tests.test_stim
python -B -m holo_predictions.run_phase1 --stage all --threads 8
python -B -m holo_predictions.run_labels
python -B -m holo_predictions.guard check
```

`guard snapshot` is only needed once, before the first project import. `results/`, `figures/` and `_guard/` hold outputs. `_tmp/` holds caches and scratch, and the report PNGs.
