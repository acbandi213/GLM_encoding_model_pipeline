# Run log — reuse vs separation

## Environment

`runyan_lab_alignment` conda env (the figure notebooks' kernel): Python 3.11.7, numpy 1.26.4, pandas 2.1.4, scipy 1.11.4,
scikit-learn 1.2.2, joblib 1.2.0, statsmodels 0.14.0, matplotlib 3.8.0, pyarrow 14.0.2. Nothing installed.
M2 Ultra, 24 cores, 128 GB; joblib / loky with 20 workers, BLAS threads pinned to 1 (`lib/paths.py`).
Paper code hashes (AST-extracted source): `setup_population` 22e11422e9af6c9a, Fig 4 functions 35a46a441e324ce1 —
unchanged since the 2026-09-24 null-model run.

## Seeds

| what | seed |
|---|---|
| label / decode halves | `make_halves`, the paper's 10 interleaved seeds 0–9 |
| neuron and trial draws, Q1–Q3 | `default_rng([20261002, species, session index, split seed, direction, feature])` |
| draws, Q5 | `default_rng([20261002, species, session index, split seed, direction, 5])` |
| label shuffles, Q5 | `default_rng([20261002, species, session index, 6])`, one permutation per shuffle for the whole session |
| paper decoder folds | `cd_decode(seed=42 + draw)` |
| bootstraps | `default_rng(0)` |

## 2026-10-02 — Phase 0 (inventory) and Phase 1 (gate)

Session store built from the paper's setup in 65 s (`lib/data.py: build_store`); every session matrix, trial list and
group equals the paper's (asserted). One write attempted by the setup script (neuron accounting csv) was redirected.

Gate (`python -m analysis.reuse_separation.run_gate`, 50 s wall):

| quantity | audited | notebook code | this code path, notebook draws | this code path, 50 draws |
|---|---|---|---|---|
| mouse across TD | 0.548 | 0.5477 | 0.5477 | 0.5491 |
| mouse across random | 0.808 | 0.8081 | 0.8081 | 0.8076 |
| mouse across TI | 0.908 | 0.9080 | 0.9080 | 0.9080 |
| mouse n sessions | 35 | 35 | 35 | 35 |
| FEF across TD | 0.321 | 0.3213 | 0.3213 | 0.3224 |
| FEF across random | 0.580 | 0.5804 | 0.5804 | **0.5906** |
| FEF across TI | 0.778 | 0.7781 | 0.7781 | 0.7776 |
| FEF n sessions | 17 | 17 | 17 | 17 |

- With the notebook's own neuron draws this code path equals the notebook's rows exactly (2,901 rows, max |Δ| = 0).
- With 50 independent draws, seven of eight numbers are within ±0.01. FEF random is +0.0106 above the audited value.
  Cause: Monte-Carlo noise in the paper's 5-draw random population. With 400 random draws per split and direction the
  expectation is 0.590; the 5-draw protocol has SD 0.004 around it (95% range 0.583–0.597), and the notebook re-creates
  its RNG for each direction, which makes its draws less independent still. The audited 0.580 is one low realisation;
  the mouse value is unaffected (expectation 0.8076, SD 0.001).
- Decoder validation: batched rule vs `cd_decode` on identical balanced trials — across identical (max |Δ| 0.0),
  within 0.9111 vs 0.9116 (mouse) and 0.8563 vs 0.8561 (FEF).

## 2026-10-02 — smoke tests (2 sessions per species, outputs under results/smoke and scratch/smoke)

Sessions: mouse IS-2-1L_2025-03-10 (331 group neurons), KO-5-1L_2026-03-05 (154); FEF 0136a (42), 0145a (82, repeated blocks).

| analysis | core-seconds per session | notes |
|---|---|---|
| Q1–Q3 geometry, decode window | 15–24 | 16 neuron sets × 50 draws × 20 split-directions |
| Q2 geometry, pre-stimulus (+ mouse −1..0 s) | 7–14 each | |
| Q4 model terms | 3 | plus about 2–4 min of bootstraps in the parent process on the full data |
| Q5 FEF target-locked extraction | 25–35 per session | raw .mat over the external drive, 4 readers; verified against `counts_baseline` |
| Q5 time-resolved arrays | 1–6 | mouse alignment check max |Δ| 2e-7 |
| Q5 decoding + 200 shuffles | 50–250 | FEF sessions with many trials are the slowest |

Runtime estimate for the full runs at 20 workers: gate 1 min (done), Q1–Q3 about 4 min, Q4 about 4 min, Q5 about
6 min of input building and 10–15 min of decoding, notebook and figures about 3 min — **about 30 min wall in total**,
about 3 core-hours. Scratch use about 2 GB.

## Analysis choices fixed before the full run

1. Decode window = the pipeline's (`fig3f` mouse, ±50 ms FEF); labels from the label half by the paper's pooled
   quartile rule; subsets of size min(n_TI, n_TD), 50 draws, each on its own balanced four-condition trial draw.
2. Pooled z-score for task, XOR, SD and CCGP(task); the paper's per-task z-score for CCGP(choice) (`pipe_across`).
   XOR under the per-task z-score and CCGP(choice) under the pooled z-score are reported as secondary.
3. Tuning-matched random = nearest neighbour without replacement on label-half mean |d′| (primary, as in the prompt);
   caliper-matched pairs (|Δd′| ≤ 0.1) reported alongside because nearest-neighbour matching is known to fail for TI.
4. Mouse pre-stimulus window = trial start → stimulus onset on raw dF/F; −1..0 s as sensitivity. FEF = −100..0 ms
   before target onset.
5. Drift controls for task identity (exploratory): early-block-trained / late-block-tested task decoding and
   early-vs-late decoding within task, for every neuron set; a kinematics-only task decoder in the mouse.
6. Q4: type-III shares from unweighted cell means (primary); noise-corrected variance components and the partial
   Spearman given model R² as secondary; Poisson deviance shares for FEF.
7. Q5: mouse aligned to stimulus onset (trial start is a median 0.67 s earlier and variable), raw dF/F, 5-frame
   windows stepped by 3; FEF 100-ms windows stepped by 25 ms, target-locked and movement-locked. Latency = first window
   of the earliest significant cluster on the stimulus- / target-locked segment; label shuffles permute labels once
   per session (changed during the smoke test: permuting independently per split made the null too narrow, and
   pre-target direction decoding at 0.51 came out "significant" in one FEF session).
8. Hierarchical bootstrap: animals then sessions for the mouse (7 animals); sessions within monkey for FEF (2 animals).

## 2026-10-02 — Q1 and Q3, all sessions (Q2, Q4, Q5 not run, at Akhil's request)

`run_q1` 106 s wall (geometry 92 s at 20 workers, about 17 core-minutes); `run_q3` reads the same checkpoint (seconds).
Sessions entering: subsets mouse 35 / FEF 17 (15 Monkey S, 2 Monkey Y); removal conditions mouse 37 / FEF 21 (15 S, 6 Y).
Figures: `lib/plots.py` → `figures/q1_0_raw_tuning`, `q1_xor`, `q3_ccgp_sd` (.pdf, .png).

| | mouse | FEF |
|---|---|---|
| XOR, TD vs tuning-matched random (primary) | 0.617 vs 0.571, Δ +0.046 [0.012, 0.074], p = 2.9e-7, 31/35 sessions | 0.779 vs 0.687, Δ +0.092 [0.068, 0.118], p = 1.5e-5, 17/17 |
| XOR, TI / random / full group | 0.591 / 0.597 / 0.636 | 0.701 / 0.707 / 0.767 |
| Δ XOR, −TD vs random removal | −0.014 [−0.023, −0.003], p = 1.6e-5 | −0.043 [−0.058, −0.029], p = 3.2e-5 |
| Δ XOR, −TI | +0.001, p = 0.47 | +0.006, p = 0.59 |
| Δ CCGP(choice), −TI / −TD | −0.096 / +0.024 | −0.204 / +0.112 |
| removal asymmetry (primary) | −0.134 [−0.158, −0.107], p = 1.5e-11 | −0.366 [−0.442, −0.290], p = 9.5e-7 |
| Δ SD, −TD (primary) | −0.005 [−0.010, +0.002], p = 0.010 | −0.008 [−0.014, −0.002], p = 0.032 |
| Δ SD, −TI (primary) | −0.020 [−0.029, −0.013], p = 1.3e-9 | −0.020 [−0.028, −0.011], p = 0.0012 |
| SD, TI-only vs TD-only | 0.733 vs 0.685, p = 1.4e-6 | 0.796 vs 0.769, p = 0.035 |

Tuning match quality (standardised difference in label-half mean |d′|): TD vs matched 0.04 (mouse) / 0.12 (FEF);
TI vs nearest-neighbour matched 2.7 / 1.5 (fails, as expected); TI vs caliper-matched 0.16 / 0.12. With caliper pairs
TI carry less XOR than their matched partners: mouse 0.570 vs 0.606 (n = 31, p = 4.5e-5), FEF 0.690 vs 0.755 (n = 12, p = 0.0024).
