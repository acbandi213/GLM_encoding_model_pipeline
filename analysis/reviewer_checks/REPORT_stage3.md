# Reviewer checks · Stage 3: the macaque TD reversal by pursuit step direction (2026-10-22)

Notebook `stage3_pursuit_step.ipynb` (executed). Tables `tables/stage3_*.csv`. Figures `figures/stage3_index_fwd_vs_bwd.{png,svg}` and `figures/stage3_three_point_by_step.{png,svg}`.

**Setting.** Monkey S, all 16 sessions, 938 direction units. **Mode: full.** Labels, trial halves and subset draws are the paper's (`066f0f72`; 10 splits × 2 directions, 5 draws). The per-unit index uses 20 balanced subsamples; the readouts use 5. The paper's readout code is unchanged except for one new sandbox hook, `e['decode_mask']`, which keeps only the condition's trials in the readout half. Session is the unit for the readouts. Tests are two-sided Wilcoxon signed-rank with exact P.

**Question.** On backward-step trials the pursuit target first appears on the side opposite to the eye movement. Is the TD reversal (macaque TD-only below 0.5) a unit coding the *target's* side rather than the *movement's*?

## Item 4 · Balance (stated first: it shapes everything below)

In every session the six hemifield movement directions are equally represented in each step condition. Forward and backward conditions get the same number of pursuit trials: the smallest direction × step cell, 15–98 trials per direction, i.e. 45–294 per hemifield (`tables/stage3_balance.csv`). Saccade trials are always all used (240–481). A *mixed* condition with the same trial count, half from each step, controls for trial count.

Era 2 sessions (0142a–0160a) have about three times more backward than forward trials. The paper pools both steps, so the paper's macaque numbers are dominated by backward trials.

## Item 3 · TD-only / random / TI-only readouts by step direction (14 sessions with ≥ 6 TI and ≥ 6 TD units)

| condition | measure | TD-only | random | TI-only | TD vs 0.5 P | TD vs random P | TI vs random P | TD < 0.5 |
|---|---|---|---|---|---|---|---|---|
| forward | saccade → pursuit | 0.473 | 0.658 | 0.817 | 0.626 | 2.44e-04 | 1.22e-04 | 7/14 |
| forward | pursuit → saccade | 0.486 | 0.720 | 0.945 | 0.761 | 8.54e-04 | 1.22e-04 | 8/14 |
| forward | mean | **0.479** | **0.689** | **0.881** | 0.715 | 6.10e-04 | 1.22e-04 | 8/14 |
| backward | saccade → pursuit | 0.322 | 0.499 | 0.610 | 2.44e-04 | 1.22e-04 | 1.22e-04 | 13/14 |
| backward | pursuit → saccade | 0.233 | 0.507 | 0.774 | 2.44e-04 | 1.22e-04 | 1.22e-04 | 13/14 |
| backward | mean | **0.278** | **0.503** | **0.692** | 2.44e-04 | 1.22e-04 | 1.22e-04 | 13/14 |
| mixed | mean | 0.383 | 0.632 | 0.829 | 0.0085 | 1.22e-04 | 1.22e-04 | 11/14 |

Forward − backward, mean of both directions:

| | Δ | P |
|---|---|---|
| TD-only | +0.201 | 1.22e-04 |
| random | +0.186 | 1.22e-04 |
| TI-only | +0.189 | 1.22e-04 |

The forward − backward differences are also P ≤ 2.4e-04 in each transfer direction alone.

Within-pursuit accuracy, forward vs backward: TD 0.767 vs 0.746, random 0.790 vs 0.701, TI 0.869 vs 0.728.

The asymmetry between directions runs the same way in both conditions: pursuit → saccade is the larger effect, with TD lower and TI higher.

## Items 1–2 · The per-unit index by step direction (mean of 20 balanced subsamples)

| paper class | units | paper index | forward | backward | mixed | forward > 0.5 | backward > 0.5 | fwd − bwd (units P) | sessions fwd > bwd (P) |
|---|---|---|---|---|---|---|---|---|---|
| TD | 199 | 0.393 | 0.478 | 0.411 | 0.446 | 38 % | 9 % | +0.067 (3.6e-06) | 10/16 (0.093) |
| Int | 531 | 0.518 | 0.518 | 0.507 | 0.515 | 60 % | 53 % | +0.011 (2.1e-04) | 13/16 (0.0027) |
| TI | 208 | 0.659 | 0.664 | 0.563 | 0.647 | 92 % | 72 % | +0.101 (6.6e-19) | 16/16 (3.1e-05) |

Across all 938 units, forward − backward = +0.043 (median +0.019), P = 7.7e-24. The per-session median is above 0 in 15 of 16 sessions (P = 6.1e-05).

The forward-vs-backward scatter is X-shaped. Using the paper's cuts in both conditions:

| pattern | TD units | Int units | TI units |
|---|---|---|---|
| consistent in both (≥ TI cut in both) | 0 | 0 | 94 (45 %) |
| **reversed in both** (≤ TD cut in both) | **74 (37 %)** | 0 | 0 |
| **target-side**: consistent forward, reversed backward | **48 (24 %)** | 14 | 47 (23 %) |
| reversed forward, consistent backward | 3 | 8 | 14 |
| other | 74 | 509 | 53 |

## Item 5 · GLM step-direction term

The step-direction term, `delta_jump`, codes forward vs backward only; it is a main effect, not a target-side term.

| | n | mean ΔFDE | test |
|---|---|---|---|
| TI units | 208 | 0.00054 | |
| TD units | 199 | 0.00072 | rank-sum over units P = 0.39 |
| per-session median TI − TD | 16 sessions | −0.00014 | Wilcoxon P = 0.71 |

Only 1 of 14 sessions has a within-session rank-sum P < 0.05. The term is small and does not distinguish TI from TD. As Stage 0f anticipated, it cannot test the target-side account.

## Which outcome

**Partial: the population-level reversal is a backward-step effect; the TD deficit is not.**

1. **The below-chance part goes away on forward steps.** TD-only populations sit at chance on forward-step trials (0.479, P = 0.71 vs 0.5; 8/14 sessions below) and at 0.278 on backward-step trials (13/14 below). The reversal is carried by backward-step trials, where target and movement are on opposite sides.
2. **TD units still do not transfer on forward steps.** TD-only stays far below random (0.479 vs 0.689, P = 6.1e-4). The TD/TI distinction itself is not a target-position artefact. That is the same picture as the mouse: TD at chance, not reversed.
3. **Backward steps hurt everyone, not only TD.** Random populations fall to chance (0.503) and TI-only from 0.881 to 0.692. Within-pursuit choice accuracy also drops for random and TI on backward steps. So backward-step trials are trials on which pursuit-period FEF activity is less tied to the movement side for most units. TI units' index also drops on backward steps (+0.10 forward − backward, 16/16 sessions), contrary to the prediction that TI units would not move.
4. **Among the paper's TD units there are two kinds:**
   - 37 % are reversed in both step conditions: movement-related reversers that no account based on target position explains;
   - 24 % are reversed only on backward steps, the target-side pattern the reviewer described. That pattern is equally common among TI units (23 %).

**Consequences for the paper.**
- The macaque Fig. 4 numbers pool both steps and are dominated by backward trials in era 2. Say so, and report the forward / backward split, e.g. as an ED panel from `stage3_three_point_by_step`.
- "FEF TD units reverse their preference" should become "FEF TD units do not transfer; on backward-step pursuit trials, where the target appears opposite to the movement, they reverse".

**Stop.** Stage 4 (rotation surrogate) is next. At the full setting it needs 50 rotations × 65 sessions × the full index. Before running it I'll check the runtime in fast mode and, if needed, propose a reduced design.
