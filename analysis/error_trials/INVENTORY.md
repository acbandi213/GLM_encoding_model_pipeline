# Inventory — error trials (Phase 0)

Written 2026-10-04 on the laptop. Mouse only. The server was not mounted; everything below comes from the local session
store built on 2026-10-03 (`~/scratch/ti_td_profile/store/`, see `analysis/ti_td_profile/INVENTORY.md`). Per-session
counts: `results/inventory_trials.csv`.

## 1. Correct and error trials per session and task

| | visual task | audio task |
|---|---|---|
| pipeline trials per session, median (range) | 97 (23–157) | 109 (39–190) |
| fraction correct, median (range) | 0.73 (0.46–1.00) | 0.67 (0.44–0.99) |
| error trials, median (range) | 24 (0–77) | 34 (1–95) |
| error trials by turn, median L / R | 13 / 9 | 18 / 12 |
| sessions with < 20 errors (all trials) | 17 of 39 | 10 of 39 |
| sessions with < 20 errors in a decode half | 30 of 39 | 23 of 39 |
| sessions with ≥ 5 errors on each turn side (enter the analysis) | 19 | 21 |

Sessions entering: 10 with both tasks, 9 visual only, 11 audio only, 9 with neither (30 of 39 sessions, all 7 mice:
IS-2-1L 8, KO-5-1L 7, JP-2-1L 5, KO-6-00 4, KA-2-00 3, KA-1-00 2, IS-3-1R 1). Several sessions have all their errors on
one turn side (a side bias); a balanced error-trial accuracy is undefined there, which is what the ≥ 5-per-side rule removes.

## 2. Cue side, turn and the definition of error

Stored per trial: task (`ctx`), turn (`y`, 0 left / 1 right) and outcome (`oc`, +1 / −1). The pipeline trials have a
valid turn and outcome only (no timeouts or aborts), and outcome = (turn == cue side) on every trial, so cue side = turn
on correct trials and the opposite side on error trials. Error = outcome −1.

## 3. Trials since switch, running speed

- **Trials since the last task switch:** available (position of the trial in its task block, from the stored block index).
- **Running speed in the decode window:** not in the local store. It needs each session's `movement_windows.npz` from
  the server (a few MB per session). Only pre-stimulus kinematics are stored locally.

## 4. Balancing and cross-validation conventions of the pipeline

- Label / decode halves: `make_halves`, 10 interleaved seeds, balanced within task × turn; both directions.
- Decoder: coding-direction rule (difference of class means, unit norm, midpoint threshold; no regularisation), features
  z-scored within task over the decode-half trials (`zctx`). Within-task accuracy: 5-fold stratified CV.
- Minimum 8 trials per class and task (`MIN_PER`); reader size n = min(n_TI, n_TD) ≥ 6.

## 5. Differences from the prompt

1. Decode window = the pipeline's `fig3f` window (the one that produced the labels and the gate), not −2..−1 s before the turn.
2. Error trials are pooled over the 10 splits × 2 directions: each error trial is predicted whenever it falls in a decode
   half, and balanced accuracy is computed once per session × task over all its error trials.
3. Correct-trial training sets are balanced by turn only (within correct trials turn = cue side).
