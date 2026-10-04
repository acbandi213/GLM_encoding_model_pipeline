# Run log — error trials

Laptop (8 cores, 16 GB), `runyan_lab_alignment` env, 4 loky workers inside a session, BLAS threads 1. Branch `error-trials`.
Session store read from `~/scratch/ti_td_profile/store/`; checkpoints in `~/scratch/error_trials/`. Server not mounted.
Seeds: halves 0–9 (`make_halves`); draws `default_rng([20261004, session index, split seed, direction])`.

## 2026-10-04 — Phase 0, Phase 1, smoke test

- Inventory: seconds. Gate: 0.5477 / 0.8081 / 0.9080 with the notebook draws, 0.5491 / 0.8076 / 0.9080 with 50 draws,
  n = 35 (5 s from yesterday's checkpoints). PASSED.
- Smoke test (IS-2-1L_2025-03-10, 331 choice neurons, reader n ≈ 70; KO-5-1L_2026-03-05, 154 neurons, n = 18):
  5.9 s and 1.2 s per session; parent RSS 0.4 GB, workers 2.2 GB. Projected full run: about 2 min for 39 sessions,
  so 50 draws and 20 balanced repeats are kept.
- Fixed during the smoke test: a session × task with errors on one turn side only was scored as if balanced; it is now
  excluded (accuracy undefined).
