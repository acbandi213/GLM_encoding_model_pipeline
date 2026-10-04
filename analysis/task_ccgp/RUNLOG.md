# Run log — task identity and CCGP(task)

Laptop (Apple M3, 8 cores, 16 GB), `runyan_lab_alignment` env (`/opt/anaconda3/envs/runyan_lab_alignment/bin/python`,
Python 3.11.7, numpy 1.26.4, scikit-learn 1.2.2), 4 loky workers inside a session, BLAS threads 1. Branch `task-ccgp`
(from `error-trials` at 941b7a7). Session store read from `~/scratch/ti_td_profile/store/`; this analysis writes to
`~/scratch/task_ccgp/` only. Server mounted (`/Volumes/Akhil Data`, SMB), **3.6 MB/s** measured on a 125 MB read
(about 14 MB/s on 2026-10-03).

Seeds: halves 0–9 (`make_halves`); FEF 90° / 270° trials `default_rng([2026100402, 8, split seed])`; draws
`default_rng([2026100402, species, session index, split seed, direction])`.

## 2026-10-04 — Phase 0 (inventory)

- `python -m analysis.task_ccgp.run_inventory`: mouse 11 s, FEF 26 s (reads the 48 FEF epoch files and the 39 mouse
  trial tables from the server once; cached in `~/scratch/task_ccgp/cache/{fef8,mouse_meta}/`). Counts only.
- FEF 8-direction tables: the hemifield rows equal the stored pipeline matrix exactly in all 26 sessions (asserted).
- A first probe that opened whole 1.1 GB session files over the server was stopped after 10 min; array shapes are read
  from the npz headers instead.

## 2026-10-04 — Phase 1 (gate)

`python -m analysis.task_ccgp.run_gate`, 201 s, RSS 0.6 GB, recomputed from the session store into
`~/scratch/task_ccgp/gate_store/` (the 2026-10-03 checkpoints were not used for the numbers).

| | TD | random | TI | n |
|---|---|---|---|---|
| mouse, target | 0.548 | 0.808 | 0.908 | 35 |
| mouse, notebook draws | 0.5477 | 0.8081 | 0.9080 | 35 |
| mouse, 50 own draws | 0.5491 | 0.8076 | 0.9080 | 35 |
| FEF, target | 0.321 | 0.580 | 0.778 | 17 |
| FEF, notebook draws | 0.3213 | 0.5804 | 0.7781 | 17 |
| FEF, 50 own draws | 0.3224 | 0.5906 | 0.7776 | 17 |

**PASSED** with the notebook's own draws (largest difference 0.0004; 2,901 rows identical to the notebook-code rows of
2026-10-03). With 50 independent draws FEF random is 0.5906, +0.011 from the target: the target comes from 5 draws per
set, and this difference was already logged on 2026-10-02 and 2026-10-03 as Monte-Carlo noise of that protocol.
