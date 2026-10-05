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

## 2026-10-04 — Phase 2 (pre-registration)

`PREREGISTRATION.md` committed as 20ae711, after the inventory and the gate and before the engine existed.

## 2026-10-04 — smoke test (2 sessions per species)

`python -m analysis.task_ccgp.run_smoke` (50 neuron draws × 20 trial subsamples, 4 workers), 2 min 39 s wall.

| session | group / n | units | held-out block pairs | one unit | session | RSS parent (+ workers) |
|---|---|---|---|---|---|---|
| mouse IS-2-1L_2025-03-10 | 331 / 68 | 20 | 4 | 8.0 s | 27 s | 0.23 GB (+ 2.50 GB) |
| mouse KO-5-1L_2026-03-05 | 154 / 18 | 20 | 0 | 0.5 s | 4 s | 0.30 GB (+ 2.21 GB) |
| FEF 0136a | 42 / 11 | 20 | 0 | 2.4 s | 20 s | 0.30 GB (+ 1.88 GB) |
| FEF 0145a | 82 / 11 | 19 | 4 | 11.9 s | 82 s | 0.37 GB (+ 2.27 GB) |

Code checks:
- The generic rule (`lib/decode.py`) against `decoders.ccgp` and `decoders.within_dichotomies` on the same tensor:
  max |difference| 0 (CCGP(task), CCGP(choice), 5-fold task, 5-fold XOR).
- Single-neuron CCGP(task) against `sn_ccgp._centroid_acc` (the snCCGP estimator): 1e-16.
- Choice transfer on all trials of the `fig3f` window with a pooled z-score, TI / TD / random, against the gate engine
  on the same two mouse sessions: within 0.0023 (independent draws).
- Mouse window cache: the `fig3f` window recomputed from the server files equals the stored pipeline matrix exactly
  (max |difference| 0.00) in both sessions.
- FEF 8-direction tables: hemifield rows identical to the pipeline matrix (asserted for all 26 sessions in Phase 0).

Match quality (standardised mean difference to the class, tuning strength / activity): matchTD mouse +0.04 / −0.01,
FEF −0.12 / −0.05; matchTI mouse −1.00 / −0.15, FEF −0.51 / −0.06. **Nearest-neighbour matching does not balance
tuning strength for TI** (TI neurons are the most strongly tuned in the group). The one-dimensional match failed in the
same way (`analysis/reuse_separation/RUNLOG.md`: 2.7 / 1.5). The primary contrast uses matchTD, which is balanced.

The error-trial rows (task × cue × turn) are empty in both mouse smoke sessions (fewer than 5 trials in an error cell).
Smoke values are in `results/smoke/`; they are two sessions per species and are not results.

### Runtime estimate for the full run (laptop, 4 workers, 50 draws × 20 subsamples)

| step | compute | server reads (3.2–5.6 MB/s today) | basis |
|---|---|---|---|
| Phase 3.1, 4.1–4.2, block-held-out (built) | mouse 7.4 min, FEF 8.5 min | — | projected from the smoke sessions by units × n × trials |
| mouse window cache, 37 sessions left (26 GB) | — | 78–136 min | measured: 235 s and 174 s for the two smoke sessions |
| P5: TI′ / TD′ labels and rerun | about 10 min | — | 0.6 × the primary run |
| Phase 5: pseudo-task (100 shifts), within-block, alternation regression, speed covariate | about 30 min | — | estimate |
| Phase 3.2 time-resolved | mouse 4 min, FEF 18 min | 1 min (FEF movement bins, 168 MB) | measured on one unit: 1.3 s and 12.5 s |
| Phase 3.3 cross-temporal | about 20 min | — | estimate, not timed |
| Phase 4 statistics, FEF von Mises check, intercept check | about 10 min | — | estimate |
| FEF raw extraction (fixation onset, trial end / ITI, eye position, saccades) | — | 70–100 min for the 17 sessions that enter, about 2 h for all 26 | measured on 0136a: spike arrays 22 s, trial tables 197 s for 1,899 attempted trials |
| notebook and figures | about 5 min | — | earlier runs |

**Total about 4.5–6 h on the laptop, of which 2.5–4 h is server reads.** Compute alone is about 1 h 55 min. The primary
tests without the whole-trial time course and without the FEF raw extraction are about 1 h 15 min of compute plus the
mouse decision-window reads (30–45 min if that window is read on its own, a third of the bytes).

The prompt's rule (over 2 h: draws 50 → 25, then 70 → 35 splits) would save about 30 min of compute and nothing on the
reads. Not applied; left for Akhil to decide.

## 2026-10-04 — change of plan: task-type decoding in the sensory period

Akhil set the pre-registered design aside after the smoke test (PREREGISTRATION.md, section 10). Replacement:
`python -m analysis.task_ccgp.run_sensory`, 262 s wall for all sessions of both species (4 workers; parent 0.8 GB,
workers 1.3 GB), local data only (stored stimulus epochs, the FEF target-locked 25-ms bins, the trial tables cached in
Phase 0). Seeds `default_rng([2026100402, 7, species, session index, split seed, direction])`; 50 neuron draws × 20
balanced trial subsamples; n = min(n_TI, n_TD) ≥ 3 (the rule of the 2026-10-03 size-matched run).

- Mouse 35 sessions (36 without the pre-turn trial restriction), FEF 21 (15 S, 6 Y).
- Window checks before running: mouse ITI start falls inside the stored stimulus epoch on 0.9% of trials and within 1 s
  after it on 7.6%; FEF pursuit starts a median 95 ms (S) / 134 ms (Y) after target onset, so the stored +50..+150 ms
  epoch contains pursuit onset on 86–95% of Monkey S pursuit trials. The primary FEF window is therefore +50..+100 ms
  with pursuit onset at 100 ms or later; the +50..+150 ms bins rebuilt here equal the stored epoch exactly (asserted).
- Results and checks: `SENSORY_TASK_DECODING.md`, `results/sensory_{sessions,tests,per_animal}.csv`,
  `figures/sensory_task_decoding.{pdf,png}`.

## 2026-10-04 — FEF before target onset

Second pass of `run_sensory` (store `~/scratch/task_ccgp/pretarget/`, the first-pass checkpoints untouched; same seeds,
so the same neuron sets): windows `pre_target` (−100..0 ms before target onset, the stored `Xpre`) and
`pre_target_matched` (trials whose trial-start-to-target interval is in the range shared by the tasks). Under a minute.
The matched window has enough trials only in Monkey Y (6 sessions with n ≥ 3); in Monkey S the saccade and pursuit
intervals do not overlap (saccade up to about 740 ms, pursuit from about 750 ms). A −400..0 ms window was not used:
target onset is less than 400 ms after trial start on 9–23% of Monkey S saccade trials.
