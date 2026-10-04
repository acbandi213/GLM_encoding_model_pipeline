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

## 2026-10-04 — full run (`run_main`)

| step | wall | notes |
|---|---|---|
| main (Phases 2–4, 39 sessions) | about 1.5 min | first session 7.1 s → projected 4.6 min; parent RSS ≤ 0.5 GB, workers about 2 GB |
| control 2, switch-matched correct trials | < 1 min | 15 sessions pass (4 visual, 13 audio) |
| control 4, correct-only labels | about 1 min | |
| Phase 5, FEF (26 sessions; 17 enter) | < 10 s | |
| control 5, disagreement (1,000 shuffles) | about 1 min | logistic regression with session fixed effects, not a random effect |
| notebook | about 1 min | |

No reduction of draws (50 draws, 20 balanced subsamples). **Control 3 (running speed) not run: the server was not mounted.**
Sessions entering: visual 17, audio 21, at least one task 28 (within), 27 (across). Two visual sessions that pass the
≥ 5-errors-per-side rule over all trials drop out because the label half has fewer than 6 TI or TD neurons or fewer than
8 correct trials per turn side in the decode half.

## 2026-10-04 — control 3, running speed (`run_speed`, server mounted)

Speed per trial = mean of sqrt(y_velocity² + x_velocity²) over the decode-window frames, from `movement_windows.npz`
(read one session at a time; per-trial values cached in `~/scratch/error_trials/speed/`). Error trials are faster
(p < 1e-4), so Phase 2 was repeated with speed-matched correct trials: 42 s, 15 sessions pass. Also written: the
unmatched result restricted to the same sessions (`index_within_speed_subset_unmatched.csv`).
