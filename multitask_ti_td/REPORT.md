# Multitask RNNs read with the TI / TD lens — report

Brief: `PROMPT.md`. Predictions: `PREDICTIONS.md`. Code map: `README.md`.

---

## Phase 0 — build and validate the extended Yang battery (2026-10-19)

**Status: done (2026-10-19). Gate: Akhil decides the settings for Q1 (decisions at the end of this section).**

### What was built

- **The battery (`tasks.py`)**: Yang et al. 2019's 20 tasks, re-implemented in PyTorch from their Methods, plus 7 anchor tasks for
  the pairs our data measured:

  | anchor pair | tasks | what changes between the two tasks | data it stands for |
  |---|---|---|---|
  | modality | Go Mod1 / Go Mod2 | the cue arrives on input ring 1 vs ring 2; same response | mouse PPC / M2 |
  | movement type | Sac / Pursuit | memory-guided saccade (flash, delay, go) vs step-ramp pursuit (at go the target steps forward or backward, then moves; respond with its motion direction) | macaque FEF |
  | task | Cat / Match | same sample–delay–test stimuli; "is the test in the upper half?" vs "is the test in the same half as the sample?" (answer yes = right, no = left) | human MFC, across task |
  | effector | Cat / Cat-B | the same Cat task answered on output ring A vs ring B | human MFC, across effector |

  Inputs: fixation, two stimulus rings (32 units each, as Yang), a third "motion" ring (used only by Pursuit), 27 rule units.
  Outputs: fixation, response ring A, response ring B. Background tasks always answer on ring A. In layout `separate` (Phase 0)
  Pursuit and Cat-B answer on ring B; layout `shared` puts them on ring A (Q1 compares the two; same architecture in both).
- **Analysis trials** draw stimulus directions from a 12-direction grid (15°, 45°, …, 345°), so no response ever lies on the
  right / left boundary at 90° / 270°, and every task gets a binary right / left choice for the TI / TD index.
- **Network (`model.py`)**: Yang's leaky rate RNN (256 units, τ = 100 ms, dt = 20 ms, private noise 0.05, input noise 0.01, sigmoid
  outputs, recurrent weights initialised at 0.5 × identity), 10 seeds trained together on the GPU.
- **Training (`train.py`)**: all tasks interleaved (Ctx DM 1 / 2 five times as often, as Yang), Adam 1e-3, 64 trials per step,
  Yang's loss mask; stop when every network holds ≥ 0.95 on every task for two evaluations in a row.
- **Provenance**: every saved network carries its configuration hash and a noise-free performance fingerprint; the read-out
  re-checks both before using a network.

### One change from Yang's reference setting (and why)

With no penalty on firing rates, the networks blew up within ~10 training steps: ReLU networks under every initialisation and at
both 1e-3 and 1e-4 learning rates, Softplus networks under Yang's identity initialisation (rates reached 10³–10¹⁵ and training
stalled with the fixation output stuck on). The cause is Adam's first updates of the recurrent weights: every rate is positive, so
the gradient of a weight row has one sign along the whole row; Adam turns that into equal-sized steps, which add a uniform
positive loop to the recurrent matrix within a few steps. A small L1 penalty on rates (1e-4, one of the four levels in Yang's own
sweep) prevents it in both activations and costs nothing in learning speed (pilot of 300 steps: ReLU learned fastest with it).
All Phase 0 networks use it.

### A second change: the reference code's easier decision tasks

The first runs used the coherences of Yang's Methods. After 10,000 steps (0.64 million trials per network) they had stalled below
0.90 on the low-coherence decision tasks: e.g. Softplus Ctx DM 1 / 2 at 0.62 / 0.65, apparently stuck in the "use both modalities"
shortcut Yang describes. Yang trained 10 million trials per network (his reference code's default), which at our speed would be ~27 h
per batch of 10 networks, too slow for the Q1–Q4 grids. The networks reported below therefore use three settings from Yang's own
reference code that differ from his Methods:
- the `easy_task` coherences (decision tasks ×10, delayed decision tasks ×2);
- non-match test directions at least 20° from the sample (Methods: 10°);
- no loss on the first 100 ms of each trial.

Every other task, including all seven anchors, is unchanged. The stalled runs are kept as a reference (panel b2). This was recorded
in `PREDICTIONS.md` as a dated amendment before any result of the new runs.

### Figure 0 (sanity, not for the paper) — `notebooks/Phase0_battery_validation.ipynb`, SVGs in `figures/Phase0/`

Networks: `runs/p0e_softplus_separate`, `runs/p0e_relu_separate`. Ten seeds each, 20,000 steps (1.28 million trials per network).
Every checkpoint passed the provenance check.

**a — one trial of each anchor task.**
- *Question:* does each anchor task do what it is meant to?
- *How:* inputs, both output rings and the fixation output, for one trial per anchor task.
- *Result:* each task answers on the intended ring at the intended time. Pursuit's backward step briefly puts the target on the
  opposite side of the position ring before it crosses over; Cat-B answers on ring B.
- *For the paper:* none (sanity).

**b — performance on every task.**
- *Question:* do the networks learn all 27 tasks (Yang: > 0.90 on every task)?
- *How:* Yang's scoring rule, 200 trials per task.
- *Result:*
  - Mean over tasks: 0.988 (Softplus) and 0.984 (ReLU).
  - Anchor tasks: ≥ 0.965 in every network (all but one network ≥ 0.99).
  - One task falls short: DNMS averages 0.90 (Softplus, range 0.87–0.95) and 0.85 (ReLU, 0.79–0.90).
  - Excluding DNMS, 8 / 10 Softplus and 7 / 10 ReLU networks are ≥ 0.90 on every task; the rest miss by ≤ 0.06 on one or two
    delayed decision or DMS tasks.
- *Why DNMS lags:* the errors are perceptual. Match trials are 94–100 % correct, but non-match tests close to the sample are
  missed, and in DNMS many 40°–90° non-matches are missed too. This improves slowly with training.
- *Caveat:* only one network (Softplus seed 5) met the stopping rule (≥ 0.95 on every task); the others stopped at the
  20,000-step cap.

**b2 — Yang's coherences vs the easier ones.**
- *Question:* what did the switch change?
- *Result:* only the decision tasks moved: from 0.62–0.90 at 10,000 steps with Yang's coherences to ≥ 0.94 (mean) with the
  easier ones. Every other task is at ceiling in both settings.

**c — learning curves.**
- *Result:* mean performance is 0.97 by 5,000 steps (0.32 million trials), 0.98 by 10,000 and 0.99 by 20,000. The worst task per
  network keeps creeping up, so more training would raise DNMS further.

**d / d2 — task-variance clusters (Yang Fig. 2).**
- *Question:* do units organise into task-family clusters as in Yang's networks?
- *How:* normalised task variance, k-means, silhouette score.
- *Result:*
  - Yes, qualitatively. The example network splits into clusters for the anti tasks, decision tasks, delayed decision tasks,
    match / non-match tasks, Pursuit, and the Cat / Match anchors.
  - Median best k is 18.5 (Softplus; Yang about 15) and 13 (ReLU).
  - But the silhouette curve is flat from k ≈ 8 to 30 (about 0.28–0.30, against 0.06–0.14 after shuffling each unit's task
    profile). So the units are clearly structured, but the number of clusters is not sharply defined, and the best k ranges from
    9 to 29 across networks.
  - I choose k among 5–30 rather than Yang's 2–30, because k = 2 (units active in the decision tasks vs the rest) often edges out
    the flat curve.
- *For the paper:* the battery has Yang's modular task organisation, but "15 clusters" should not be quoted for these networks.

**e — cluster lesions (Yang Fig. 2e).**
- *Result:* silencing one cluster hurts a median of 2 (Softplus) and 3 (ReLU) of the 27 tasks by more than 0.10; about 30 % of
  clusters hurt no task at all. Lesions are specific to task families, as in Yang.

**f — FTV for Yang's Fig. 4 pairs.**
- *Result:* each pair compared with the shape Yang reported:

  | pair | Yang's shape | ours |
  |---|---|---|
  | DM 1 vs Anti | disjoint | matches in both activations: peaks at ±1 (41 % / 66 % of units at the ends) |
  | Ctx DM 1 vs Ctx DM 2 | disjoint-equal | matches: peaks at ±1 plus a central peak (stronger end peaks in ReLU) |
  | DM 1 vs Ctx DM 1 | mixed | broad central peak (ReLU adds end peaks) |
  | Dly DM 1 vs DM 1 | inclusive | skewed toward Dly DM 1 as expected (12 % / 26 % at +1 vs 1 % / 9 % at −1), but less cleanly than Yang's |
  | DMC vs DNMC | disjoint-mixed | broad bump with an end peak |

  ReLU networks show more end-peaked (disjoint) distributions throughout.
- *For the paper:* Yang's single-unit task relationships are reproduced, which is the basis Q1 builds on.

**g — the four anchor pairs.**
- *Question:* are the anchor tasks learned, and is the binary right / left choice well defined?
- *How:* analysis trials on the 12-direction grid.
- *Result:* Yang performance ≥ 0.965 and right / left choice accuracy ≥ 0.985 for every anchor task in every network; right and
  left are balanced (49.5–50 % right). The TI / TD index can be computed on all four anchor pairs.

### Timing

| | |
|---|---|
| training, one batch of 10 networks | 0.615 s per step with two batches sharing the MPS GPU (≈ 32 network-steps / s in total); 20,000 steps = 3.4 h |
| per network | 1.28 million trials; mean performance 0.97 already at 5,000 steps (≈ 50 min) |
| read-out (performance, task variance, clusters, lesions, FTV) | 2.4 min per batch of 10 on the GPU (10 min on the CPU) |
| CPU instead of GPU | ≈ 18 network-steps / s with 20 single-thread processes, so the GPU is ~2× faster; CPU and GPU together are possible |
| projection for Q1 | 2 layouts (shared / separate) × 2 activations = 4 batches ≈ 7 h at 20,000 steps, or ≈ 3.5 h at 10,000 steps (mean 0.98) |

### Predictions scored (see `PREDICTIONS.md`)

| | prediction | outcome |
|---|---|---|
| P0.1 | every network ≥ 0.90 on every task | **not met.** DNMS below 0.90 in 10 / 10 ReLU and 5 / 10 Softplus networks; 2–3 networks per activation also miss by ≤ 0.06 on a delayed decision or DMS task |
| P0.2 | anchor tasks ≥ 0.95, right / left choice ≥ 0.95 | **met** (≥ 0.965 and ≥ 0.985) |
| P0.3 | distinct clusters, best k 8–20 (Softplus) | **partly met.** Median k 18.5, but range 9–29 and a flat silhouette curve: structured, but no sharply defined number of clusters |
| P0.4 | FTV: DM 1 / Anti disjoint, Dly DM 1 / DM 1 inclusive, Ctx DM 1 / 2 disjoint-equal | **met** (inclusive only weakly in Softplus) |
| P0.5 | cluster lesions specific to task families | **met** (median 2–3 of 27 tasks hurt) |

### Decisions for Akhil before Q1

1. **Which networks Q1 builds on.**
   - *Recommended:* the easier decision tasks (as now). Every task except DNMS is learned, and a batch of 10 networks costs about
     1.5–3.5 h.
   - *Alternative:* keep Yang's Methods coherences and train much longer (≈ 27 h per batch). That rules out the Q4 sweep.

   The anchors, the TI / TD tasks Q1 is about, are the same either way.
2. **Training length.**
   - 10,000 steps gives mean 0.98, at half the cost of 20,000 steps.
   - 20,000 steps gives 0.99 and DNMS about 0.03 higher.

   *Recommended:* 20,000 steps for the Q1 networks, because Q1 is the headline; 10,000 steps for the Q4 sweep.
3. **The low DNMS score.** It is a background task, but it does not reach 0.90 in every network. I would report it rather than
   tune it (e.g. by widening the non-match offset further).

**Akhil's answers (2026-10-19):** (1) easier decision tasks, as recommended; (2) 20,000 training steps for the Q1 networks;
(3) DNMS below 0.90 is reported as is. Before Q1 he asked for an intuitive, plot-led description of Phase 0
(`notebooks/Phase0_explainer.ipynb`, figures in `figures/Phase0_explainer/`).

---

## Q1 — which relationship between two tasks makes units reuse the same choice code? (2026-10-19)

**Status: done; gate. Akhil picks the figures to keep.** Notebook `notebooks/Q1_transfer_grammar.ipynb` (executed);
SVGs in `figures/Q1/`; read-out `q1.py` → `results/q1/<run>/`; predictions written before the shared-output training and
scored below.

**Networks.** Four conditions of 10 networks each: {Softplus, ReLU} × {separate output rings (Phase 0 networks), one shared
ring (new, 20,000 steps, mean performance 0.99 / 0.98)}. In `separate`, Pursuit and Cat-B answer on their own ring B; in `shared`,
everything answers on ring A.

**What was measured.**
- Choice = the side (right / left) of each network's own response, errors included; no-go trials left out.
- For every unit and every one of the 351 task pairs:
  - the paper's snCCGP between the two tasks;
  - within-task accuracy per task;
  - the unit's choice d′ in each task;
  - the gain-free FTV (where its tuning lives).
- Group = units with within-task accuracy ≥ 0.55 in either task. Group units split into three classes:
  - same code (tuned in both tasks, same side);
  - reversed (tuned in both, opposite sides);
  - one-task (|FTV| ≥ 0.5).
- Single-cell share that survives = (snCCGP − .5) / (within − .5), held-out: group chosen on half of the trials, scored on the
  other half, the same form as for the data.
- Population = the paper's coding-direction decoder (`cd_decode`).
- Window: last 300 ms before go, or 100–400 ms after go for pairs where a task carries no choice before go.
- Rule added after the first look at the shared networks: a network is left out of a pair if it performs either task below
  0.80. This affects 2 ReLU-shared networks that never learned Match (performance 0.41 and 0.31) and 3 ReLU-separate networks on
  DNMS (0.79).

**F1 — the plane: example units, raw preference scatter, the two axes** (`q1_f1a/b/c`).
- *Question:* what does a unit that reuses its code look like, compared with one that reverses or one that chooses in one task
  only?
- *How:*
  - Example units' right- vs left-choice activity in both tasks of a pair (a).
  - Every unit's choice d′ in task A against task B (b).
  - The plane of FTV (x: where tuning lives) against snCCGP (y: same code?) (c).
  - Pairs shown: Go Mod1 / Go Mod2, Go / Anti, Cat / Match, Sac / Pursuit (separate rings).
- *Result:* all three unit types exist in the same network.
  - Go Mod1 / Go Mod2: 55 % same code, 8 % reversed, 37 % one-task. The TI tail (top 20 %) sits on the diagonal of (b).
  - Go / Anti: 25 % same, 23 % reversed, 52 % one-task. The TD tail sits on the anti-diagonal: reversed units exist.
  - Cat / Match: 74 % one-task, but most of them keep the same sign weakly, so their snCCGP is high. In the plane they sit at
    FTV ≈ +1 with high snCCGP.
  - Sac / Pursuit (separate rings): one-task and reversed units dominate.
- *For the paper:* the two axes are complementary. FTV alone (Yang) calls a Cat / Match unit "one-task" even when the code it
  has in the weak task matches. snCCGP alone cannot tell a one-task unit from a reversed one. This is the device that turns the
  paper's TI / TD lens into a general description.
- *Caveat:* model units are far more reliable than neurons, so here nearly all active units pass the group gate (≈ 90 %); data
  comparisons use the measured read-out (F4).

**F2 — the map over all 351 pairs** (`q1_f2_map`).
- *Question:* which kind of relationship between two tasks predicts that single units reuse their choice code?
- *How:* every pair gets one relationship class, in this priority:
  1. answered on different output rings;
  2. reversed mapping (one task answers toward the stimulus, the other away from it);
  3. spatial vs abstract answer (Cat / Match / Cat-B answer yes = right, no = left, unrelated to the stimulus direction);
  4. same operation (same task family, differing in timing, modality or context);
  5. different operation (same response mapping and output).
- *Result:* a clear ordering, the same in all four conditions:

  | relationship | single-cell share | % same code | % reversed | population across-task decoding |
  |---|---|---|---|---|
  | same operation | 0.70–0.77 | 59–61 % | 4–5 % | 0.96–0.99 |
  | different operation | 0.57–0.69 | 48–51 % | 5–6 % | 0.95–0.98 |
  | spatial vs abstract answer | 0.18–0.29 | 12–17 % | 9–25 % | 0.77–0.87 |
  | reversed mapping | 0.19–0.26 | 23–29 % | 15–19 % | 0.70–0.81 |
  | different output ring | 0.01 | 11–15 % | 14–23 % | 0.52 (chance) |

- *For the paper:* the "transfer grammar".
  - What sets single-unit reuse is the **output side**: whether the two tasks drive the same response channel through the same
    stimulus-to-response mapping.
  - It is not the input stream: a different modality is in the "same operation" class.
  - It is not, beyond a small cost, the cognitive operation: a different operation costs about 0.1 of share.
  - Changing the mapping or the output collapses single-unit reuse, even when the population can still decode across tasks
    (0.70–0.87).
- *Caveat:*
  - The classes are my coding, made after Phase 0 and before this read-out, but not pre-registered in this form.
  - Choice = response side, so in "pro" tasks it coincides with the stimulus side, as in the FEF data.

**F3 — the shared-output law, generalised** (`q1_f3_shared_vs_separate`).
- *Question:* does a shared output decide transfer beyond the one task pair of the earlier two-task model?
- *How:* the movement anchor (Sac / Pursuit) and the effector anchor (Cat / Cat-B), each trained with separate and with shared
  output rings.
- *Result:*
  - **Movement:**
    - Separate rings give across-task decoding at chance: 0.49 in both activations, single-cell share 0.01, 21–23 % of group
      units reversed.
    - A shared ring gives 0.99, single-cell share 0.47–0.52 and 8–12 % reversed.
  - **Effector:**
    - Separate rings give a single-cell share of 0.15–0.22 (10–25 % reversed). The population still decodes across (0.91–0.93),
      because some units keep a common code that a decoder can find.
    - A shared ring gives 0.96–0.97 (a control: the two tasks are then identical except for the rule input).
- *For the paper:* the effector result holds in a second, independent pair and in a 27-task network, not only in the two-task
  model. One difference from the two-task model: separate outputs give chance-level, not reversed, population transfer for
  Sac / Pursuit (0.49 here vs 0.46 there).

**F4 — the data on the map** (`q1_f4_data_on_map`).
- *Question:* does one principle place the five data rows correctly?
- *How:*
  - Measured read-out: data trial counts, and measurement noise calibrated only to each dataset's within-task accuracy.
  - Mapping: M2 and PPC → modality anchor; FEF → movement; human task → task anchor; human effector → effector anchor.
- *Result* (single-cell share; Softplus / ReLU):

  | data row | data | separate rings | shared ring |
  |---|---|---|---|
  | human effector | 1.09 | 0.20 / 0.14 | **1.04 / 1.02** |
  | M2 | 0.86 | 0.65 / 0.59 | 0.63 / 0.58 |
  | PPC | 0.78 | 0.63 / 0.60 | 0.61 / 0.59 |
  | human task | 0.40 | 0.67 / 0.48 | 0.66 / 0.57 |
  | FEF | 0.23 | 0.00 / 0.00 | 0.55 / 0.55 |
  | rank correlation with the data | | 0.1 / 0.3 | **0.7 / 0.9** |

  Population shares give rank correlation 1.0 in both shared conditions, but the network values are compressed near the top
  (0.79–1.01 vs data 0.19–1.16).
- *For the paper:* half of a headline, not all of it.
  - With one shared output ring, the networks put the five rows in roughly the data's order. The human button / saccade
    dissociation (task kills transfer, effector does not) appears only if the two effectors behave like one shared output
    downstream of the choice. That is a concrete prediction about human MFC.
  - FEF (0.23) falls between the two layouts (0.00 separate, 0.55 shared). This fits saccade and pursuit sharing part of their
    motor output, which the two-task model already suggested.
  - The fit fails in magnitude for two rows. Modality transfer is too low (0.6 vs 0.8) and task transfer too high (0.6 vs 0.4)
    in every condition.
- *Caveat:*
  - Five points; M2 and PPC share an anchor.
  - The human rows are pseudopopulations with wide CIs (task share CI −0.18 to 0.68).
  - Only the shared condition is close, and the layout was a design choice.

**F5 — the paper's session law over task pairs** (`q1_f5_ti_predicts_transfer`).
- *Question:* is the paper's "%TI predicts across-task decoding" one case of a general network law?
- *Result:*
  - Over pairs, %TI (top-20 % snCCGP cut pooled over pairs) predicts population across-task decoding: ρ = 0.85 / 0.95
    (separate) and 0.75 / 0.91 (shared).
  - % reversed predicts it negatively: ρ = −0.73 to −0.84.
  - The relation is a saturating curve. Above about 20 % TI, decoding is at ceiling.
- *For the paper:* the within-species session effect (r = 0.66) has a cross-task-pair analogue in every network condition.
- *Caveat:* pairs are not independent (tasks recur across pairs).

**Window check.** On the 190 pairs where both windows are valid, pre-go and response-window measures rank pairs the same way:
ρ = 0.95–0.97 (share) and 0.92–0.98 (across). Shares are slightly higher in the response window (+0.05 to +0.09).

### Predictions scored (Q1, see `PREDICTIONS.md`)

| | prediction | outcome |
|---|---|---|
| Q1.1 | pro / anti pairs reverse (across < 0.5; reversed > 50 % of shared units) | **not met.** Across 0.61–0.78; reversed 37–45 % of shared units. Transfer is partial, not reversed, though pro / anti has the most reversed units of any same-output class |
| Q1.2 | modality: share ≥ 0.7, population ≥ 0.8, reversed < 10 % | **partly met.** Population 0.89–0.99 ✓; share 0.56–0.59 ✗; reversed 8–12 % (borderline) |
| Q1.3 | task anchor: one-task > 50 %, share below modality | **met** (one-task 63–74 %; share 0.04–0.12 lower). The measured read-out puts the two level (0.48–0.67 vs 0.58–0.65) |
| Q1.4 | effector: separate share ≤ 0.4 with ≥ 20 % reversed; shared ≥ 0.9 | **met** (0.15–0.22 with 23 % / 64 % of shared units reversed; shared 0.96–0.97) |
| Q1.5 | movement: separate across < 0.5, shared > 0.5, share gap ≥ 0.3 | **partly met.** Separate 0.49 (chance, not reversal); shared 0.99 ✓; gap 0.45–0.51 ✓ |
| Q1.6 | anchors ordered like the data, ρ ≥ 0.8 | **partly met.** Shared ring ρ = 0.7 (Softplus) / 0.9 (ReLU), population 1.0; separate 0.1–0.3. Magnitudes off for modality, task, FEF |
| Q1.7 | %TI predicts across over pairs (ρ ≥ 0.6), % reversed negatively (≤ −0.6) | **met** (0.75–0.95; −0.73 to −0.84) |
| Q1.8 | Softplus and ReLU give the same map (ρ ≥ 0.7) | **met** (0.86–0.92) |

### Keep / maybe / drop (my recommendation)

- **Keep F2 (the map).** It is the cleanest new result: single-unit reuse is set by the output mapping, across 351 pairs, 40
  networks, two activations. It is also the "transfer grammar" the section was meant to find.
- **Keep F3.** It generalises the effector finding to a second pair and a large network, at small cost.
- **Keep F1 (a + b; c optional).** It introduces the two axes with example units; F1c can merge into F1b.
- **Maybe F4.** The shared-ring ordering is suggestive (ρ 0.7–0.9) and gives a human-effector prediction. But the magnitudes
  miss for three rows, and it depends on a layout choice. It could become a strong headline if a graded "partial output overlap"
  network places FEF at 0.23. That is a cheap follow-up: one more layout where pursuit shares only part of the ring.
- **Supplement F5.** It confirms the law but repeats F2's message.

### Decisions for Akhil

1. **Which figures to keep** (above).
2. **Whether to add one "partial overlap" layout** before Q4, in which Pursuit answers on a ring that half-overlaps ring A. This
   tests whether output overlap is a dial that places FEF between the two extremes, at about 3.5 h of training. Without it, F4
   stays a two-point bracket for FEF.
3. **Next by the brief's order is Q4** (mechanism and robustness across settings), which reuses these networks plus a trimmed
   sweep.

---

## RNN section layout (2026-10-20)

**Akhil's decision:** M2 and the human (Minxha) data are not in the paper. Comparisons are with mouse PPC and macaque FEF only.
Q1-F4 in its five-row form is superseded by Figure 6 below.

He asked for six figures:
1. the network, training and tasks;
2. Softplus vs ReLU;
3. snCCGP by kind of task pair, marking the mouse-like and monkey-like pairs;
4. which tasks give a TI / TD mix and which task features decide it;
5. %TI vs across-task decoding;
6. other comparisons with the paper's data.

Built in `notebooks/RNN_section_figures.ipynb` (SVGs in `figures/RNN_section/`); laid out with captions at
https://claude.ai/artifact/FZuvKHJ6FnrVwSKSt2X4zA (`figures/RNN_section/rnn_section_figures.html`).

**New read-outs:**
- `paper_link.py` reads the mouse-like pair (Go Mod1 / Go Mod2) and the monkey-like pair (Sac / Pursuit, both layouts) exactly
  like the data:
  - data trial counts and calibrated measurement noise;
  - the paper's index with 20 % tails pooled over the 10 networks;
  - the paper's `decode_job`: within / across, size-matched subsets, removal vs random;
  - FTV makeup of the TD tail;
  - data-sized "sessions" for %TI vs across.
- `q1.feature_regression` regresses each pair's measures on seven task features at once.

**Results:**

| | networks | data |
|---|---|---|
| mouse-like snCCGP (median; % below 0.5) | 0.58–0.59; 23–24 % | PPC 0.57; 25 % |
| monkey-like snCCGP (median; % below 0.5) | separate 0.50, 49 %; shared 0.57, 17–23 % | FEF 0.515, 42 % |
| feature effects on single-cell share (R² 0.78–0.86) | different output ring −0.35 / −0.42; reversed mapping −0.36 / −0.47; abstract vs spatial answer −0.34 / −0.44; answer at onset −0.06 / −0.18; task family −0.07; input rings 0 to −0.09; memory delay ≈ 0 | |
| %TI vs across, over pairs | ρ 0.75–0.95 | |
| %TI vs across, over data-sized sessions | r 0.26–0.54, slopes 0.23–0.59 | r 0.65 / 0.65, slopes 0.80 / 0.93 |
| across-task decoding | mouse-like 0.94–0.98; monkey-like separate 0.49, shared 0.93–0.95 | PPC 0.87; FEF 0.65 |
| TD-only / random / TI-only | mouse-like 0.26–0.34 / 0.84–0.87 / 0.97–0.99; monkey-like separate 0.28 / 0.50 / 0.70 | PPC 0.54 / 0.79 / 0.91; FEF 0.32 / 0.60 / 0.80 |
| removal minus random (−TI / −TD) | mouse-like −0.07 to −0.11 / +0.02 to +0.05; monkey-like separate −0.12 / +0.13, shared −0.08 / +0.05 | PPC −0.08 / +0.02; FEF −0.19 / +0.10 |
| TD units that are one-task | 72–82 % | PPC 71 %, FEF 84 % |

**For the paper:**
- The mouse-like pair reproduces the PPC data on the index distribution and on removal.
- FEF matches the separate-output networks on the single-neuron measures (subsets, removal, what TD neurons are) but sits
  between separate and shared outputs on population transfer. That points to partially shared output.
- **Open:** one partial-overlap network would test this (≈ 3.5 h).
- **Open:** Akhil's item list ended with "The plots showing %TI vs" (cut off). I read it as %TI vs across-task decoding (Figure 5).

---

## Faithful mouse pair and partial pursuit output (2026-10-26, training)

**Question.**
1. Do mouse-like TD units still reverse when the mouse pair is modelled like the real task?
2. Does a partly shared eye output place the saccade / pursuit pair where FEF sits?

The second question is the "partial overlap" left open in Q1.

**Why these two.** The 2026-10-26 review of Fig. 5 / ED Fig. 8 found two modelling gaps:
- **Mouse pair.** The real visual cue is grating orientation, which has no side (0° means left, 90° means right), and the mice get no rule
  cue. Go Mod1 / Go Mod2 gives both tasks a location cue answered by pointing at it, plus its own rule unit.
- **Saccade / pursuit pair.** With one shared eye ring it transfers far more than FEF (measured read-out 0.95 vs 0.65); with separate
  rings it transfers far less (0.50).

**How.**
- **Networks.** Five new conditions of 10 ReLU networks each, with the Fig. 5 settings. The battery is the 27 Fig. 5 tasks plus two
  T-maze tasks:
  - **T-maze Vis:** a grating on a new orientation input ring, mapped arbitrarily to left / right.
  - **T-maze Aud:** a sound at left / right on input ring 2, answered toward the sound.
  - The two tasks share ONE rule unit, so only the cue tells the network which task it is in. Each has two cue values and two
    answers, with Go Mod1 timing.
- **Pursuit output.** Pursuit's answer is split between the shared eye ring (fraction g) and its own ring (1 − g), with
  g = 0, 0.25, 0.5, 0.75, 1. Cat-B answers on the shared ring, as in Fig. 5.
- **Code.**
  - `tasks.py`: `tmaze`, layout `partial`, `render_kw`.
  - `train.py`: `--pursuit_share`, `--mouse_tasks`.
  - Read-outs: the T-maze pair added to `q1.run_measured` (calibrated on PPC) and to `paper_link` (`mouse_tmaze`).
- **Old runs are unchanged.** Rendered inputs / targets / masks and the provenance check of the old runs are byte-identical before
  and after the edit.
- **Scripts.** Launch with `runs/launch_tmaze_partial.sh`; read-outs with `runs/analyse_tmaze_partial.sh`. Predictions are in
  PREDICTIONS.md (written before training).
- **Note.** Under Fig. 5's own pair types, the faithful T-maze pair is a "spatial vs abstract" pair (the visual answer is unrelated
  to any stimulus direction), whereas Go Mod1 / Go Mod2 is "same operation".

**Training.** 5 × 10 networks × 20,000 steps (about 11 h at background priority). All 50 checkpoints pass the provenance check.
- T-maze Vis, T-maze Aud and Pursuit are at 1.00 in every network.
- The other 27 tasks are as in Fig. 5 (mean 0.975–0.982 vs 0.981). The same matching tasks (DNMS, Match, DMC) are the weak ones.

**Check that the new endpoints reproduce the old networks** (measured read-out, Sac / Pursuit):
- g = 1: across 0.94, three-point 0.40 / 0.77 / 0.92. Fig. 5 networks: 0.95, 0.41 / 0.76 / 0.92.
- g = 0: across 0.47. Old separate networks: 0.50.

**Result 1 — the faithful mouse pair moves the TD units toward the data, but does not fully reach it.**
> **Withdrawn 2026-10-27:** at matched noise the T-maze TD units reverse as much as Go Mod's; see "Matched-noise check" below.

Everything below is the measured read-out with PPC trial counts, noise calibrated on within-task accuracy, and 20 % tails over 10
networks. Ranges are over the five conditions.

| | T-maze (faithful) | Go Mod1 / Mod2 (same networks) | PPC data |
|---|---|---|---|
| TD-only / random / TI-only across | 0.45–0.49 / 0.82–0.84 / ≥ 0.99 | 0.33–0.38 / 0.86–0.88 / 0.97–0.99 | 0.54 / 0.79 / 0.91 |
| full across | 0.99 | 0.98–0.99 | ≈ 0.82–0.87 |
| TD units: one-task / reversed | 86 % / 14 % (mean) | 79 % / 20 % (mean) | 71 % one-task |
| snCCGP median; % below 0.5 | 0.59–0.60; 27–29 % | 0.58; 21–23 % | 0.57; 25 % |
| −TI minus random removal (across) | −0.19 to −0.24 | −0.06 to −0.09 | −0.08 |

- **Meaning.** When the visual cue has no side and the network gets no task-specific rule, mouse-like TD units mostly stop reversing.
  - The TD-only readout moves from clearly below chance (0.36) to just under chance (0.48), next to PPC's 0.54.
  - So much of the model's mouse "reversal" came from Go Mod1 / Mod2 making both cues spatial; it is not a property of every network.
- **Still off.**
  - Population decoding is at ceiling (0.99 vs about 0.85).
  - TI units carry the transfer more exclusively than in PPC: removing them costs −0.2 vs −0.08.
  - The calibration needed much more measurement noise (k ≈ 12 vs 0.19). Each T-maze side has one cue, so a unit's spread is only
    network noise. Go Mod1 / Mod2 spreads each side over six directions.
- **Pair type.** By Fig. 5's rule the faithful pair is a "spatial vs abstract" pair, not "same operation".

**Result 2 — partly shared eye output places the model at FEF.**

| pursuit share on the eye ring, g | 0 | 0.25 | 0.5 | 0.75 | 1 | FEF |
|---|---|---|---|---|---|---|
| full across-task decoding | 0.47 | 0.54 | 0.59 | 0.77 | 0.94 | 0.65 |
| TD-only / random / TI-only | 0.31 / 0.49 / 0.67 | 0.34 / 0.52 / 0.72 | 0.35 / 0.54 / 0.76 | 0.38 / 0.62 / 0.85 | 0.40 / 0.77 / 0.92 | 0.32 / 0.60 / 0.80 |
| % snCCGP below 0.5 | 50 | 48 | 46 | 36 | 22 | 42 |
| single-cell share (held-out) | 0.00 | 0.05 | 0.09 | 0.25 | 0.56 | 0.23 |
| −TI / −TD minus random (across) | −0.11 / +0.12 | −0.13 / +0.11 | −0.15 / +0.11 | −0.18 / +0.10 | −0.09 / +0.04 | −0.19 / +0.10 |

- **Meaning.** Output overlap is a dial, not a switch, and it bends upward near the shared end.
  - Interpolated, the g that matches FEF is about 0.58 (population across), 0.61 (% below 0.5) and 0.73 (single-cell share).
  - Between g = 0.5 and 0.75 every FEF number is matched within about 0.06: the three-point, both removal effects and the snCCGP shape.
  - So "saccade and pursuit share roughly 60–75 % of their output pathway" explains FEF with one parameter, where fully shared or fully
    separate outputs each miss.
- **Caveat.** g is a modelling knob (fraction of the pursuit command routed through the shared ring), not a measured anatomical
  quantity. The claim is about the direction (partial sharing), not the number.

**Not done yet.**
- Figure panels.
- ~~The full 406-pair read-out of the new networks~~ done 2026-10-27, see the next section.
- Whether the T-maze effect comes from the non-spatial cue or from the shared rule unit; one ablation task each would separate them.

## Fig. 5 on the 29-task networks (2026-10-27)

**Question.** If Fig. 5, S7 and S8 move to the 29-task g = 1 networks (Fig. 5 battery + the two T-maze tasks), do the Fig. 5 results
change?

**How.** `q1 pairs` + `pair_heldout --min_perf 0.9` on `tm_relu_partial_g100` (`runs/readout_g100_full.sh`), then the Fig. 5 panel
statistics computed exactly as `paper_figures/figure_5.ipynb` does (the same code reproduces the current figure on `q1_relu_shared`).
Full printout: `results/paper_link/fig5_old_vs_g100.txt`.

**Result — every Fig. 5 result keeps its sign, size and significance.**

| | old: 27 tasks, 351 pairs | new: 29 tasks, 406 pairs |
|---|---|---|
| cuts TD / TI | 0.481 / 0.634 | 0.474 / 0.632 |
| pairs: same / different family / spatial vs abstract / reversed | 45 / 171 / 72 / 63 | 45 / 195 / 100 / 66 |
| d % TI vs % TD: same family | 26.4 vs 11.2 | 26.2 vs 10.5 |
| d: different family | 23.0 vs 13.8 | 23.2 vs 13.6 |
| d: spatial vs abstract | 16.0 vs 28.1 | 17.2 vs 26.4 |
| d: reversed mapping | 13.7 vs 33.0 | 13.1 vs 34.3 |
| e across (same / diff / spat-abs / reversed) | 0.99 / 0.99 / 0.88 / 0.81 | 0.99 / 0.97 / 0.86 / 0.75 |
| f slope per 10 % TI; r | +0.109; 0.75 | +0.109; 0.71 |
| g TD / random / TI, same family | 0.38 / 0.86 / 0.96 | 0.37 / 0.85 / 0.95 |
| g reversed mapping | 0.23 / 0.68 / 0.96 | 0.20 / 0.63 / 0.95 |

All d contrasts p = 0.002 (n = 10 networks, the minimum); all g contrasts p < 1e-11 over pairs. Restricting the new networks to the 351
old pairs gives the same picture, so the small shifts come from retraining, not from the added pairs.

**Warning — the T-maze pair in the Fig. 5 (noise-free) read-out.** T-maze Vis vs Aud: across 1.00, 58 % TI, 25 % TD, TD-only across
0.01, i.e. its TD units reverse COMPLETELY (Go Mod1 / Mod2 in the same networks: 0.15; Sac / Pursuit 0.22). The 0.48 of Result 1 above
appears only in the measured read-out, which for this pair needed k ≈ 12 measurement noise (vs 0.19 for Go Mod). So Result 1 ("the faithful
pair stops the TD reversal") may be the extra noise pulling TD-only toward chance, not the cue format. Not yet tested: both pairs at the
SAME noise level.


---

## Dynamical-motif analyses after Driscoll, Shenoy & Sussillo 2024 (2026-10-27)

**Status: computed, panels in `notebooks/RNN_dynamics_motifs.ipynb` (SVGs `figures/RNN_dynamics/`, mock-up `figS9_MOCKUP.png`);
compute `dynamics.py` → `ed_cache/dyn/`. No network retrained. Not committed.**

Fig. 5 networks (`q1_relu_shared`) unless stated; 0.90 network-task exclusion; TI / TD = Fig. 5's 20 % tails; every simulation uses
fresh trials.

| analysis | result |
|---|---|
| State transplant (190 pre-go pairs; ~22 units moved into the other task's state at go, stimulus blanked after go) | answer follows the donor: TI 0.11–0.38, random 0.04–0.05, TD 0.01–0.02 (TI > random and TD < random in every type, Wilcoxon over 10 networks); across = within for every unit set; whole state 0.99 in every type. The network reads TI units the same way in both tasks and does not read TD units even within their own task |
| Starting state (Driscoll Fig. 4c) | stimulus-response alignment vs % TD ρ −0.53 over pairs, −0.14 within type (10/10 networks, p 0.002); pre-stimulus distance only between types (within p 0.77); TI units carry 0.26–0.49× their share of the pre-stimulus task distance, Int units the most |
| Fixed points under input interpolation (190 pairs; trial input before go, paired by stimulus) | median speed 1e-7, \|eig\| ≈ 1, own answer from fixed point 0.96–0.98. Unit fixed-point transfer vs index ρ 0.44 (10/10). Choice-axis alignment TI 0.64–0.92 vs TD −0.11–0.01 in every type. Motif sharing predicts % TI over pairs (axis alignment ρ 0.85, carried answer 0.83; both hold within type, p 0.002; Int-only alignment too). Reversed pairs: delay tasks share one response-memory attractor (carried answer 0.87), pairs with the stimulus on at go bifurcate (0.39) |
| Output-sharing dial (`tm_relu_partial_g*`, Sac / Pursuit response epoch) | choice-axis alignment −0.02 / 0.05 / 0.06 / 0.31 / 0.87 over g 0–1 (TI 0.18 → 0.92, TD ≈ −0.2 until g = 1); Pursuit attractor read under Sac keeps its side 0.59 → 0.95; jump ratio 0.30 → 0.16 (Go Mod1/2 0.15). FEF's g ≈ 0.6–0.75 = mostly separate attractors sharing a TI core. Go Mod1/2 and T-maze both one smooth shared motif (TI 0.92 / 0.95, TD −0.12 / −0.16) |

Recommended Figure S9 panels: transplant three-point and across-vs-within; example bridges; unit fixed-point transfer vs index;
alignment by class; motif sharing vs % TI; dial alignment, paths, carried / jump; stimulus-response alignment vs % TD. Left out:
bridge rotation (mixes labels in reversed / abstract pairs), who carries the starting distance, mouse pairs in the dial runs.

## Matched-noise check of the faithful mouse pair (2026-10-27)

**Question.** Does the T-maze pair's TD-only readout (0.48 vs Go Mod 0.36) survive when both pairs get the same measurement noise?

**How.** `noise_swap.py`: both pairs of the g = 1 networks through the same paper_link read-out at k = 0, 0.19, 0.5, 1, 2, 4, 11.25 (0.19 and
11.25 are the two pairs' calibrated values). Also the absolute noise (median over active units of k × within-condition SD).
Output: `results/paper_link/noise_swap/tm_relu_partial_g100.csv`. The calibrated rows reproduce the stored values (0.329, 0.470).

| k | abs. noise Go Mod / T-maze | TD-only Go Mod / T-maze | random Go Mod / T-maze | TI-only Go Mod / T-maze | full within Go Mod / T-maze |
|---|---|---|---|---|---|
| 0 | 0 / 0 | 0.18 / 0.02 | 0.88 / 0.98 | 0.98 / 1.00 | 1.00 / 1.00 |
| 0.19 | 0.013 / 0.002 | 0.33 / 0.14 | 0.86 / 0.97 | 0.98 / 1.00 | 1.00 / 1.00 |
| 1 | 0.070 / 0.011 | 0.44 / 0.22 | 0.76 / 0.96 | 0.91 / 1.00 | 0.98 / 1.00 |
| 2 | 0.140 / 0.023 | 0.49 / 0.29 | 0.65 / 0.96 | 0.77 / 1.00 | 0.93 / 1.00 |
| 4 | 0.280 / 0.045 | 0.50 / 0.36 | 0.57 / 0.93 | 0.62 / 1.00 | 0.79 / 1.00 |
| 11.25 | 0.787 / 0.128 | 0.50 / 0.47 | 0.52 / 0.83 | 0.55 / 1.00 | 0.67 / 1.00 |

**Result — the T-maze effect does NOT survive.**
- At the same k, T-maze TD units reverse MORE than Go Mod at every level below 11.25.
- At the same absolute noise the two pairs give the same TD-only value (≈ 0.13: T-maze 0.47, Go Mod 0.49).
- The 0.48 vs 0.36 came from the calibration: T-maze single units are so clean (one cue per side) that matching PPC's single-unit
  within-task accuracy (0.60) needs ~10× more absolute noise, and that noise pulls TD-only toward chance.
- So Result 1 above is withdrawn: the model's mouse-like TD reversal is NOT caused by Go Mod's spatial visual cue. A faithful T-maze pair
  reverses just as much. What the T-maze pair does differ in: its population code is far more robust (within / TI-only stay at 1.00
  under noise that takes Go Mod to 0.67 / 0.55), and single TD units are more often one-task (85–92 % vs 73–82 %).


## Pursuit-output dial on the 27 Fig. 5 tasks, and S7 g (2026-10-27)

**Question.** Akhil kept Fig. 5 and S8 on the 27-task networks and asked for only the pursuit-output dial in S7 g. The dial had been
trained with the two T-maze tasks (29 tasks), so it was retrained on the 27 Fig. 5 tasks for consistency.

**How.** `runs/launch_dial27.sh`: five sets of 10 ReLU networks, `pd_relu_partial_g{000,025,050,075,100}`, layout `partial`
(pursuit's target split g on the shared eye ring, 1 − g on its own ring), 20,000 steps, background priority. g = 1 renders
byte-identical trials to the Fig. 5 set-up. Read-out (`runs/analyse_dial27.sh`): provenance (all ok), phase0, q1 features + measured,
paper_link monkey_like with FEF trial counts and FEF-calibrated noise. Predictions P.0–P.4 written before training (PREDICTIONS.md).

**Result (10 networks per g; mean across-task decoding, Sac vs Pursuit).**

| g | noise k | within | full across | TD-only | random | TI-only |
|---|---|---|---|---|---|---|
| 0 | 0.84 | 0.996 | 0.460 | 0.296 | 0.483 | 0.655 |
| 0.25 | 0.84 | 0.994 | 0.542 | 0.330 | 0.520 | 0.718 |
| 0.5 | 0.94 | 0.988 | 0.588 | 0.328 | 0.543 | 0.761 |
| 0.75 | 0.94 | 0.993 | 0.768 | 0.373 | 0.622 | 0.843 |
| 1 (= Fig. 5) | 1.12 | 0.991 | 0.951 | 0.404 | 0.767 | 0.922 |
| FEF data | | 0.565 | 0.65 | 0.318 | 0.597 | 0.803 |

Best-matching g = 0.62 (least squares on the three values): model 0.35 / 0.58 / 0.80. All five predictions passed; the 27-task dial is
within 0.022 of the 29-task one, and g = 1 reproduces the Fig. 5 networks within 0.003.

**Story.** Adding noise moves TI-only and TD-only together toward 0.5, so it cannot give FEF's strong transfer and strong reversal at
once. Moving pursuit's answer partly off the shared eye ring lowers transfer while TD-only stays reversed, and at g ≈ 0.6 the model
lands on all three FEF values. A partly shared output is enough; a fully shared one (Fig. 5) overshoots transfer.

**S7 g.** `paper_figures/figure_s7.ipynb` panel g now has three plots: mouse-like noise, monkey-like noise, and the dial
(`ed_compute.panel_g_dial` → `ed_cache/g_dial.pkl`). Checks pass (no clipped text, columns / rows aligned, 351 pairs). Panels a–f and h
and their numbers are unchanged; the only change in Supplementary Table 1 is 16 new ED Fig. 7 g rows (15 per-g groups + best g)
plus the panel-g location label. TRAP: the notebook must be run with `nice` only. Under `taskpolicy -b` the kernel's PDF save fails
with `TimeoutError: [Errno 60]`, which looks like background I/O throttling; the same save works from a plain script.
