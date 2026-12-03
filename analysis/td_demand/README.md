# TD demand — do higher task demands recruit more task-dependent (TD) neurons?

Brief: `prompts/PROMPT_td_task_demand.md`. Predictions, written before any analysis: `PREDICTIONS.md` (2026-10-21).
Nothing here is committed.

| question | status | code | notebook | cache |
|---|---|---|---|---|
| Q0 definitions + predictions | done | — | — | `PREDICTIONS.md` |
| Q1 RNN, task relationship fixed | done 2026-10-21 | `rnn_q1.py` | `analysis/notebooks/TD_demand_Q1.ipynb` | `multitask_ti_td/ed_cache/td_demand/` |
| Q2 mouse uni pair vs ICG (conflict) pair, CG control | done 2026-10-21 | `mouse_q2.py` | `analysis/notebooks/TD_demand_Q2.ipynb` | `{BASE_DATA_PATH}/_td_demand_cache/q2_*.pkl` |
| Q3 mouse demand within the conflict block | early vs late STOPPED (power rule); behaviour link done 2026-10-21 | `mouse_q3.py` | `analysis/notebooks/TD_demand_Q3.ipynb` | `q3_feasibility.pkl` |

Reproduce, then run the notebooks:

```
python -m analysis.td_demand.rnn_q1 all
python -m analysis.td_demand.mouse_q2 all
python -m analysis.td_demand.mouse_q3
```

The first takes about 2 min on the MPS GPU; the second about 30 s. Figures are saved as SVG to `analysis/td_demand/figures/Q1/` and
`analysis/td_demand/figures/Q2/`.

## Q2 result in one paragraph

Akhil's scope: the conflict paradigm's ICG trials vs uni, wrong-cue trials kept, both labelling schemes. Same 698 dual-task choice
neurons, 9 session pairs, 3 mice, all at matched counts (5–13 trials per cell) with single-subsample estimates.

- **ICG vs uni: the same.** 21.6 vs 20.7 % TD; median index 0.626 vs 0.627. The headline prediction fails.
- **ICG vs the congruent trials of the same block (CG): slightly more TD** (21.6 vs 18.6 %, 8/9 pairs, p = 0.039; mixed model
  p = 0.17).
- **That small excess is carried only by neurons that code a cue's side** (cross-fitted: 27 → 34 % TD); choice-coding neurons are
  flat. As in the networks, this is stimulus coding, not demand.
- **Uni-TI neurons keep transferring in conflict.** Uni-TD neurons regress to ~0.55 when re-measured (the uni class is mostly noise at
  these counts).

## Q3 result in one paragraph

- **Early vs late after a covert switch cannot be tested.** Only 5 of 9 pairs have both rules in both windows (6–15 trials per cell); the
  Wilcoxon floor over 5 pairs is p = 0.0625; and "early" is not reliably the harder state.
- **The fallback split by running accuracy fails too:** low-accuracy stretches sit under one rule.
- **Behaviour link across pairs runs opposite to demand.** Better ICG performance goes with more ICG TD (rho = +0.73, p = 0.025), led by
  cue-side coders. ICG accuracy ≈ whether the mouse really switches cues between rules (rho = 0.95). Partly session-wide (uni +0.53).

## Q1 result in one paragraph

Three manipulations hold the task pair fixed:
- the number of distractors (0 → 2) with the relevant modality switching;
- congruent vs incongruent trials of Ctx DM 1 vs Ctx DM 2, plus the distractor switched off;
- stimulus coherence from chance to the easiest training level.

**None of them recruits TD units through demand.**
- **More distractors: less TD.** 20 → 12 % (9/10 networks).
- **Conflict: more TD (5 → 22 %, 10/10), but all of it from cue-side coders.** They are mechanically reversed when the relevant cue swaps
  sides. Choice-side coders stay at 4 %.
- **Distractor off: no change.**
- **Harder evidence: the bulk of units transfers less** (index toward 0.5, 10/10), **but the TD tail does not grow** once a direction-bias
  artefact near chance is removed. The easy end has *more* TD (cue-side coders again).

## Traps found

- **The noise floor.** The TD cut (snCCGP ≤ 0.481) sits only 0.019 below 0.5, so the label-shuffle floor for % TD depends steeply on the
  trial count: ~0.3 % at ~900 trials per (task × choice) cell, ~2 % at ~450, 5–12 % at the main figure's ~240. It reaches 10–18 % at
  ~240 when the two tasks' left/right proportions differ, because the 'fast' threshold transfers the majority side. Compare % TD only at
  matched, choice-balanced counts, and always show the floor.
- **Direction bias near chance.** At near-chance coherence the networks' choice is set by the stimulus-axis orientation, with a mapping
  that differs between tasks. This makes position-coding units look TD. Balance choices within each axis orientation (`geom` step).
- **Averaging over subsamples.** Averaging the index over subsamples before classifying makes the pair with spare trials (ICG, CG)
  much less noisy than the one without (uni). The shuffle floor was 22–26 % vs 44 % at 5–13 trials per cell. Classify single
  subsamples and average the fractions.
- **OpenMP segfault.** Importing torch after sklearn segfaults (exit 139) on this Mac. `rnn_q1.py` imports torch first.
