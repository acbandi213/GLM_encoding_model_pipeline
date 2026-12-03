# Scratch — do TD neurons decode choice well when used in the task they prefer?

Date: 2026-10-12. Nothing in the paper notebooks or the paper cache was changed.
Code: `analysis/notebooks/scratch_td_pref_cache/td_pref_test.py` and `td_pref_test2.py` (tables in the same folder). Figures here.

## Question

In Fig. 4 (`Fig4_composition.ipynb`) the within-task accuracy of a TD-only decoder is the average of the two tasks. A TD
population mixes neurons that prefer task 1 and neurons that prefer task 2, so in either task only part of the population is
useful. If every TD neuron were decoded in the task it prefers, would TD-only within-task decoding be as high as random or TI?

## How

Exactly the Fig. 4 procedure (same 10 interleaved splits, same quartile labels from one half, same coding-direction decoder on
the other half, both directions, size-matched draws). One extra step: on the **label half**, every neuron gets a preferred task
(the task where its single-neuron accuracy is higher). On the **decode half**, for each task c, the decoder is built only from TD
neurons that prefer c and is scored within task c. The same is done for TI neurons, for a random draw of choice neurons, and for a
random draw matched to the TD neurons on preferred task and label-half single-neuron accuracy ("tuning-matched"). Sessions
qualify when at least 6 TD and 6 TI neurons prefer the same task (mouse 35/39, FEF 16/26; in FEF the qualifying task is always
saccade).

## Result

Within-task accuracy in the preferred task (session means; `pref_three_point_stats.csv`):

| | TD, both tasks (current Fig. 4) | TD, preferred task | random | random, tuning-matched | TI |
|---|---|---|---|---|---|
| Mouse PPC (35) | 0.684 | 0.717 | 0.814 | 0.773 | 0.914 |
| Macaque FEF (16) | 0.897 | 0.915 | 0.890 | 0.928 | 0.967 |

- **FEF: the idea works.** In their preferred task TD neurons decode as well as a tuning-matched random draw (p = 1.0) and
  better than a plain random draw (p = 0.04). Their only deficit is cross-task: train in the preferred task and test in the other
  gives 0.39, i.e. reversed (`pref_signature_fef.svg`).
- **Mouse: the idea does not work.** Using the preferred task adds 0.03 and TD stays far below random (p = 6e-11) and below
  the tuning-matched draw (p = 6e-11). Restricting to TD neurons that are tuned on the label half (max single-neuron accuracy
  ≥ 0.55) gives 0.732, still 0.08 below random.
- **Why the mouse differs** (`pref_scatter_mouse.svg`, `neurons.csv`): the mouse TD class is not mostly "task 1 only / task 2
  only / flip" neurons. On a half of the trials (about 53 trials per task), 27 % of mouse TD neurons are below 0.55 in both tasks,
  and the task preference is barely reproducible between halves (58 % agreement, chance 50 %; FEF 87 %). Only 56 % of mouse TD
  neurons are tuned on both halves (FEF 86 %, mouse TI 97 %). Their single-neuron accuracy in the preferred task drops from 0.60
  on the label half to 0.56 on the decode half, below the intermediate class (0.58) and far below TI (0.72). The preferred-task
  framing can only fix a mixing problem; it cannot add information the neurons do not carry on single trials.
- The current Fig. 4 number is not an averaging artefact either: for a mouse TD draw the two tasks give 0.734 and 0.718, and even
  the better of the two (an optimistic, double-dipped number) is 0.767 vs 0.881 for random.

## What this means for the notebooks

- The mouse within-task panel in Fig. 4 stands as it is: TD-only decoding is lower because mouse TD neurons carry weaker
  single-trial choice information in either task, not because the decoder mixes two task preferences.
- The FEF within-task panel is correctly read as "no deficit" already (TD 0.81 vs random 0.79, n.s.), and the preferred-task
  version sharpens it: FEF TD neurons are strong, reliable, task-bound encoders whose deficit is purely cross-task.
- Suggested change, if any: add the preferred-task three-point (`pref_three_point_*.svg`) and the pref / other / across
  signature (`pref_signature_*.svg`) to FigS3 (composition controls) as the control for the "mixed preferences" objection, with
  one sentence in the Fig. 4 text. No change to the main-figure metric.

---

# Part 2 — gating out neurons without choice selectivity (2026-10-12)

Code: `scratch_td_pref_cache/gate_census.py`, `gate_three_point_alltrials.py`. Tables: `gate_census.csv` (one row per choice neuron, all trials:
accuracy in each task, best-task accuracy `wmax`, label-shuffle p value, the same on each trial half, mouse GLM choice ΔFDE),
`gate_census_summary.csv`, and `gate_three_point_summary.csv` (the Fig. 4 three-point under every gate).

## Candidate gates and what they keep (all trials)

| gate | mouse kept | mouse TD tail: flip / one-task / untuned | mouse TD tail same on both halves | FEF kept | FEF sessions ≥ 15 neurons |
|---|---|---|---|---|---|
| none (paper) | 8,187 (100 %) | 18 / 50 / 32 % | 44 % | 1,123 (100 %) | 20 |
| best-task acc ≥ 0.55 | 83 % | 22 / 75 / 0 % | 48 % | 74 % | 17 |
| best-task acc ≥ 0.60 | 64 % | 22 / 65 / 0 % | 53 % | 51 % | 15 |
| label-shuffle p < 0.05 | 54 % | 19 / 62 / 0 % | 57 % | 73 % | 15 |
| tuned on both halves (≥ 0.55) | 72 % | 21 / 58 / 15 % | 51 % | 66 % | 17 |

("same on both halves" = of the neurons in the bottom quartile on half A, the share also in the bottom quartile on half B; chance 25 %.)
The shuffle null differs by species because trial counts differ: a mouse neuron needs about 0.62 best-task accuracy to pass at
p < 0.05, an FEF neuron about 0.55. The mouse GLM choice deviance drop correlates only moderately with best-task accuracy
(Spearman 0.40): 90 % of top-half-ΔFDE neurons are tuned at 0.55, but so are 77 % of bottom-half neurons, so the GLM is a weak gate
for this window.

## Does a gate fix the TD within-task point in Fig. 4? No, in the mouse.

Fig. 4 three-point, size-matched TD-only / random / TI-only, within = average of both tasks (`gate_three_point_summary.csv`):

| gate | mouse within TD / rand / TI | mouse across TD / rand / TI | FEF within TD / rand / TI | FEF across TD / rand / TI |
|---|---|---|---|---|
| none (paper) | 0.73 / 0.86 / 0.94 | 0.55 / 0.81 / 0.91 | 0.81 / 0.79 / 0.86 | 0.32 / 0.58 / 0.78 |
| label half, ≥ 0.55 | 0.73 / 0.86 / 0.93 | 0.55 / 0.81 / 0.91 | 0.83 / 0.82 / 0.87 | 0.32 / 0.62 / 0.82 |
| all trials, ≥ 0.60 | 0.78 / 0.87 / 0.93 | 0.59 / 0.82 / 0.90 | 0.84 / 0.84 / 0.87 | 0.30 / 0.61 / 0.82 |
| all trials, shuffle p < 0.05 | 0.79 / 0.87 / 0.93 | 0.61 / 0.82 / 0.90 | 0.83 / 0.83 / 0.87 | 0.32 / 0.62 / 0.81 |
| tuned on both halves | 0.76 / 0.87 / 0.93 | 0.57 / 0.81 / 0.90 | 0.83 / 0.83 / 0.87 | 0.32 / 0.61 / 0.82 |
| mouse GLM ΔFDE top half | 0.71 / 0.85 / 0.93 | 0.57 / 0.81 / 0.91 | — | — |

Every TD-vs-random within-task difference in the mouse stays at p ≈ 1e-10; the FEF difference stays at zero. All across-task effects
keep sign and significance under every gate.

- A gate on the label half only (the version that keeps the label / decode separation clean) changes nothing in the mouse: the bottom
  quartile of snCCGP among neurons that are tuned on the label half is still weakly tuned on the decode half (preferred-task
  single-neuron accuracy 0.67 → 0.58 for label-half "flippers", 0.64 → 0.57 for one-task neurons). With ~53 trials per task per half,
  selecting the lowest cross-task accuracies among same-half tuned neurons mostly selects noise.
- Gates on all trials (so the neuron is tuned on the decode half too) raise mouse TD within from 0.73 to at most 0.79 — the strictest
  gate, keeping 54 % of neurons — against 0.87 for random. The remaining gap is the part of TD that is not an untuned-neuron artefact.
- In the FEF, every gate keeps TD = random within task and TD reversed across task; the gates only cost sessions (17 → 11–14).

## Where this leaves the brainstorm

1. The histogram tails are not the problem that the within-task panel suggests. Removing untuned neurons is cosmetically right (the
   TD tail then contains only flip and one-task neurons, no 0.5/0.5 neurons) but does not change any Fig. 4 result, and in the mouse
   it does not bring TD-only within-task decoding to random.
2. The actual mouse issue is reliability: with 50 trials per task per half, both the tuning and the cross-task accuracy of one neuron
   are noisy, so the lowest quartile is enriched for neurons whose decode-half tuning is weak regardless of any gate.
3. If a gate is adopted, the defensible choice is the label-shuffle test on all trials (adapts to each species' trial count, zero
   untuned neurons in the TD tail, best half-to-half agreement), applied before the quartiles, with the cost stated: mouse 8,187 →
   4,461 neurons, FEF 1,123 → 818, FEF sessions ≥ 15 neurons 20 → 15. It should be presented as a robustness check, not as a fix for
   the within-task panel, because it is not one.

---

# Part 3 — defining TI / TD from the weights of a population across-task decoder (2026-10-12)

Code: `scratch_td_pref_cache/weight_contribution_test.py`; table `weight_contribution.csv` (per neuron, per trial half).

**What the proposal reduces to.** A decoder trained in task 1 and tested in task 2 decides with the sum over neurons of
(task-1 weight × task-2 activity). A neuron's contribution to that across-task decision is its task-1 weight times its task-2
choice selectivity, averaged over the two directions. With the paper's coding-direction decoder this is c_i = d1_i × d2_i (the two
unit-norm, within-task z-scored class-mean differences), and the contributions sum exactly to the cosine between the two tasks'
coding directions. Positive = helps transfer, negative = opposes (preferred side flips), near zero = one-task or untuned. The
absolute weight of a readout trained on both tasks pooled cannot do this job: flippers and untuned neurons both get small weight
(rank correlation with snCCGP only 0.26 FEF / 0.50 mouse; AM3 found the same graded 0.2–0.3 relation).

**Numbers (median over sessions, rank correlations):**

| | mouse | FEF |
|---|---|---|
| contribution index vs snCCGP, same half | 0.86 | 0.90 |
| logistic-weight version vs coding-direction version | 0.95 | 0.91 |
| reliability across halves: snCCGP | 0.56 | 0.57 |
| reliability across halves: contribution index | 0.56 | 0.72 |
| reliability across halves: single-task selectivity d1 | 0.76 | 0.95 |

**Do the "opposers" exist on independent trials?** Bottom quartile on half A, measured on half B: FEF mean contribution negative,
70 % still oppose, and 25 % of all FEF direction neurons oppose on both halves against 16 % expected from independent noise.
Mouse: mean contribution on half B is zero, 46 % oppose (a coin flip), and 13 % oppose on both halves against 8 % expected, so about
5 % of mouse choice neurons are reliable flippers. This is the same whichever index defines the tail (snCCGP, contribution,
logistic). The mouse TD tail's tuning on the other half is 0.60 under every index (TI 0.73–0.75), so nothing changes for the
within-task point.

**Assessment.** The weight-based index is the signed, continuous cousin of snCCGP and ranks neurons the same way (0.86–0.90). It
adds a natural zero (no transfer either way) and, in the FEF, better half-to-half reliability. It does not add new information in
the mouse, the multivariate (logistic) step changes nothing, and because the contributions sum to the population cosine, defining
classes from them makes the Fig. 4 composition result closer to an identity than an independent test. Keep snCCGP as the index;
the one thing worth taking from this is the reliable-opposer count as the cleanest statement that flipping neurons exist in the FEF
and are rare in the mouse.
