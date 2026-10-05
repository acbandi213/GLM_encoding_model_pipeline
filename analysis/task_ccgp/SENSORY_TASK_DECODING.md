# Do TD neurons carry task-type information in the sensory period?

Run 2026-10-04. This replaces the pre-registered CCGP(task) design, which was set aside after its smoke test
(`PREREGISTRATION.md`, section 10). Code: `lib/sensory.py`, `run_sensory.py`. Tables: `results/sensory_*.csv`.

## Question

TD neurons are in the choice / direction population alongside TI neurons. Do they hold something TI neurons do not —
specifically, which task the animal is in — during the sensory period, before the turn (mouse) or the movement (monkey)?

## How it was tested

- **Sets, all the same size** n = min(n_TI, n_TD) per session (at least 3; mouse median 30 neurons, FEF median 10),
  50 draws each: **TD**; **TI** (size-matched); **random (all)**, drawn from every task-responsive neuron of the
  session, choice neurons included (mouse FDE > 0.10, median 663 neurons; FEF FDE > 0.05 and spike-sorting QC, median
  171); and **random (choice / direction)**, drawn from the choice or direction population only, as a reference.
- **Labels and decoding on different trials:** TI / TD classes from the label half, decoding on the other half; the
  paper's 10 splits × both directions, averaged per session.
- **Decoder:** the pipeline's linear decoder (difference of class means, midpoint threshold), task 1 vs task 2, 5-fold
  cross-validated, on equal numbers of trials per task × turn (hemifield) cell so that a choice imbalance cannot be
  used; 20 balanced trial subsamples per draw. Features z-scored over all trials, not per task.
- **Sensory window, mouse:** the stored stimulus epoch, 1–4 s after trial start (stimulus onset is at 0.7 s on the
  median trial). Trials whose window comes within 1 s of ITI start are dropped (7.6% of trials), so the window ends
  before the turn on every trial.
- **Sensory window, monkey:** +50 to +100 ms after target onset. Pursuit begins a median 95 ms after target onset in
  Monkey S (134 ms in Monkey Y), so pursuit trials are kept only when pursuit starts at 100 ms or later (about 40% of
  Monkey S pursuit trials, 78% of Monkey Y). Saccades come more than 0.7 s after the target.
- **Statistics:** session is the unit; paired Wilcoxon; hierarchical bootstrap CIs (animals, then sessions).

## Result

![task-type decoding in the sensory period](figures/sensory_task_decoding.png)

| | TI | TD | random (all) | random (choice / direction) | TD − TI | TD − random (all) |
|---|---|---|---|---|---|---|
| **Mouse PPC** (35 sessions, 7 mice) | 0.723 | 0.788 | 0.771 | 0.765 | **+0.064** [+0.043, +0.101], p = 4e-7 | **+0.016** [+0.001, +0.041], p = 0.014 |
| **Macaque FEF** (21 sessions, 15 S + 6 Y) | 0.697 | 0.700 | 0.764 | 0.693 | +0.003 [−0.023, +0.030], p = 0.81 | **−0.063** [−0.086, −0.041], p = 1e-4 |

**Mouse: yes.** TD sets decode task type better than size-matched TI sets in 89% of sessions and in all 7 mice
(+0.046 to +0.125 per mouse). They are also above random responsive neurons, by a small margin (71% of sessions; 5 of 7
mice, with IS-3-1R at −0.016 and KO-5-1L at 0.000). TI sets are *below* random neurons (−0.048 [−0.079, −0.027],
p = 4e-6): TI neurons carry less task-type information than a typical responsive neuron, TD neurons slightly more.

**Monkey: no.** TD and TI direction neurons decode task type equally (Monkey S +0.011, Monkey Y −0.016), and both are
below random FEF neurons (S −0.057, Y −0.079 for TD). In FEF the task-type signal in this window is carried more by
neurons outside the direction population than by either tail of it.

## Checks

- **Task blocks (mouse).** Tasks run in blocks, so a task decoder could pick up slow drift. In the 15 sessions with at
  least two blocks of each task (5 mice), training on some blocks and testing on a held-out block of each task gives
  TI 0.661, TD 0.728, random (all) 0.693: TD − TI +0.067 [+0.032, +0.126], p = 0.002; TD − random (all) +0.036
  [+0.019, +0.052], p = 0.003, positive in all 5 mice. The ordinary 5-fold values on the same sessions are 0.729 / 0.795
  / 0.773. Accuracies fall by 0.07–0.08 for every set and the differences stay.
- **Task blocks (monkey).** Only 0145a and 0146a alternate tasks. Held-out-block accuracy there: TD 0.572 and 0.649, TI
  0.637 and 0.741. Two sessions, no test; they do not favour TD.
- **Window choice.** Mouse with every trial (36 sessions): 0.727 / 0.796 / 0.777, TD − TI +0.069. FEF in the wider
  +50..+150 ms window with every trial (pursuit has already begun on most Monkey S trials): 0.753 / 0.751 / 0.816,
  TD − TI −0.003. These reproduce the 2026-10-03 numbers (mouse 0.727 vs 0.796; FEF 0.753 vs 0.751).
- **Larger sets only (n ≥ 6).** Mouse TD − TI +0.062 (34 sessions); FEF +0.009 (14 sessions, all Monkey S).

## Monkey, before target onset (added 2026-10-04)

Akhil's suggestion: in the monkey, decode task type before the target appears. The window is −100 to 0 ms before target
onset (the pipeline's baseline window), every trial, same sets and decoder. Nothing is on the screen and nothing moves
in either task, so the tasks cannot be told apart by the stimulus or by pursuit onset.

![mouse sensory period, FEF before target onset](figures/task_decoding_mouse_sensory_fef_pretarget.png)

| FEF, −100..0 ms before target | TI | TD | random (all) | random (direction) | TD − TI | TD − random (all) |
|---|---|---|---|---|---|---|
| all sessions (21) | 0.693 | 0.712 | 0.787 | 0.697 | +0.019 [−0.009, +0.047], p = 0.19 | −0.075 [−0.097, −0.053], p = 1e-5 |
| Monkey S (15) | 0.736 | 0.764 | 0.834 | 0.747 | +0.027 | −0.070 |
| Monkey Y (6) | 0.585 | 0.584 | 0.671 | 0.572 | −0.001 | −0.087 |

**Same answer as the post-target window.** TD is not reliably above TI (62% of sessions; +0.025, p = 0.15 in the 14
sessions with at least 6 neurons per set), and both are well below random FEF neurons. These reproduce the 2026-10-03
pre-target numbers (TI 0.693, TD 0.712).

Two things to know about this window:
- **The wait for the target differs between tasks.** Target onset comes a median 550 ms after trial start in the
  saccade task and 1,024 ms in the pursuit task in Monkey S, and the two ranges do not overlap (Monkey Y: 586 vs 892 ms,
  overlapping). A decoder can therefore read how long the monkey has been fixating, not only which task it is in.
  Matching that interval is possible only in Monkey Y: on its 6 sessions the accuracies go from 0.585 / 0.584 / 0.671
  (TI / TD / random) to 0.566 / 0.558 / 0.661, and TD − TI stays at zero (−0.008). Those sets are 3–4 neurons.
- **One block per task in 19 of 21 sessions**, so time and task are confounded for every set alike. In the two
  alternating sessions, held-out-block accuracy is TD 0.515 and 0.624, TI 0.567 and 0.716.

## What this does and does not show

- In mouse PPC, TD neurons carry more task-type information than TI neurons during the sensory period, and this is
  consistent with TD neurons contributing something to the choice population besides choice. The margin over random
  responsive neurons is small (+0.016), so the stronger statement is "TD more than TI", not "TD more than the rest of
  the population".
- In FEF the same test gives no difference between TD and TI, after target onset or before it.
- "Task type" in the sensory period is not separable from the stimulus: the tasks differ in what is shown (grating vs
  sound; flashed target vs moving target). The decoder can use stimulus-specific responses as well as any abstract
  task signal.
- "Random (all)" is drawn from task-responsive neurons, the population the paper's classes are defined on, not from
  every recorded neuron.
- Sessions not included: mouse IS-2-1L_2025-04-02, KO-6-00_2026-03-12, KO-6-00_2026-03-23 (too few neurons or trials)
  and JP-2-1L_2025-08-19 (too few trials once late-window trials are dropped); FEF 0140a and four Monkey Y sessions
  (fewer than 3 TI or TD neurons).
