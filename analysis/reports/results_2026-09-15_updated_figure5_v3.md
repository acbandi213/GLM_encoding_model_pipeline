# Updated Figure 5 (v3) — the same neurons across two task types: invariance is a trait, dependence is a state

> **In one paragraph.** In nine same-day pairs (3 mice) of a short unisensory session and a conflict
> session, 698 neurons that are choice neurons in both sessions were classed TI / TD **in the
> unisensory session only** (Figure 4's snCCGP recipe and global cuts) and tested **in the conflict
> session only**. (1) The TI label transfers across task types and the TD label largely does not:
> the fraction of each label retained is 0.55 for TI against a within-task ceiling of 0.74, and 0.36
> for TD against 0.48; a priming-TI neuron is TI again in conflict 69% of the time, a priming-TD
> neuron is TD again 30% of the time. (2) After a covert rule switch the mice follow the old rule
> (0.44 correct on incongruent trials in the first 10) and only 43% of blocks ever reach the 65%
> criterion. (3) Priming-TI neurons decode the choice across rule blocks at 0.90 vs 0.65 for matched
> priming-TD neurons (p = 0.004, all three mice); the TI code is at 0.90 in the first 10 trials after
> a covert switch while the animal is at 0.44; on error trials it follows the choice (0.91) and not the
> rule-relevant cue (0.09). (4) TD neurons are scrambled: on incongruent trials they follow the choice
> (23%), a cue (32%, mostly the modality they preferred in priming) or nothing (31%), and their
> across-rule index falls to chance (0.57 → 0.51) once only rule-following trials are used, where a
> cue-bound neuron must reverse (cue followers 0.39–0.42); the TI index does not move (0.70 → 0.69).
> (5) The conflict task recruits many new choice neurons (64% of its choice class was not a choice
> neuron in priming), but the rule is not encoded: rule-gated choice tuning is at the false-call rate
> (2% shared, 3% conflict-only, null 2%), and rule-block decoding (0.65) is drift, since a held-out
> block is decoded *below* chance (0.43). (6) The dial holds in the second task type: % TI defined in
> priming predicts across-rule generalization in conflict (+0.051 per 10 points, r = 0.84, p =
> 0.004, n = 9), matching Figure 4's unisensory slope (+0.052); it does not predict rule adoption
> (r = −0.45, n.s.).

2026-09-15 · notebook `analysis/notebooks/Updated_Figure_5.ipynb` (builder
`analysis/build_updated_figure5_notebook.py`; Akhil's histogram and behaviour cells are included verbatim
from `analysis/fig5_cells/`; ~3 min) · figures and tables `figures/updated_figure_5/` (v2 panels in
`_v2_superseded/`) · cache `{BASE_DATA_PATH}/_updated_figure5_v2_cache/` · rules registered in
`NHP_FEF/FEF_v2/THRESHOLDS.json` (`figure5_v3_points`) · Extended Data (unisensory and FEF switch
dynamics, TD mechanism plane): `ED_Figure_5_switch_mechanism.ipynb`.

## The arc

| figure | one sentence |
|---|---|
| 1 | Mice and monkeys switch between two tasks that share a motor output but differ in the instructing cue, so the same choice can be asked within or across task. |
| 2 | A population choice axis learned in one task transfers only partly to the other, well in mouse PPC and poorly in macaque FEF. |
| 3 | A single-neuron encoding model sorts every neuron into a functional class; the choice and direction classes carry the transferring axis. |
| 4 | Within that class a per-neuron generalization index splits task-invariant from task-dependent neurons, and the share of invariant neurons is the dial that sets how far the population generalizes and how well the animal performs, in both species. |
| **5** | **Tracking the same neurons into a second task type shows that invariance is a stable property of a neuron that carries the choice across a covert rule switch before the animal adapts, whereas dependence is tied to the specific cue that was manipulated and dissolves when that cue is always present.** |

## 0. Design and data

| | |
|---|---|
| pairs | 12 same-day priming / conflict pairs, **9 usable** (priming needs ≥ 12 trials per context; three KO-5-1L pairs have one context only) |
| neuron set | choice class (Figure 3 GLM rule) in **both** sessions, matched by ROI index: **698** (TI 323, Int 241, TD 134 by Figure 4's cuts 0.644 / 0.500 on the priming index); the priming-only set (1,361) is a printed robustness check |
| priming index | snCCGP across visual / audio, all priming trials (~25 per context). Short, so the TD label is weak evidence: a non-selective neuron falls below the TD cut about half the time. All tests are out of session, so this costs power, not validity |
| conflict session | 186–250 incongruent trials, 2–5 rule blocks, 21 covert switches; incongruent accuracy 0.30–0.84 per session |
| switch criterion | not recoverable from the data (last-30-trial accuracy before a switch 0.37–0.97); the 65% line is descriptive |

## 1. The same neurons in two task types

![hist_prim](../../figures/updated_figure_5/snccgp_hist_dual_choice_priming.svg)
![hist_conf](../../figures/updated_figure_5/snccgp_hist_dual_choice_conflict.svg)
![p1](../../figures/updated_figure_5/p1_retention_transition.svg)

Priming index vs conflict index Spearman ρ = 0.53 (698 neurons). Conflict-index median by priming
class: TI 0.700, Int 0.596, TD 0.567 (TI vs TD p = 7e-25; TI above TD in 9 of 9 pairs). Transition
(rows sum to 1): TI → TI 0.69 / Int 0.23 / TD 0.08; TD → TD 0.30 / Int 0.51 / TI 0.19.

**Retention** = how far a class stays from the population mean in conflict, as a fraction of its
distance in priming (1 = the label transfers fully, 0 = forgotten), with the same quantity between
two halves of a long unisensory session as the within-task ceiling:

| | across task types (session bootstrap 95% CI) | within-task ceiling |
|---|---|---|
| TI | **0.55** [0.36, 0.66] | 0.74 |
| TD | **0.36** [0.30, 0.40] | 0.48 |

Priming-only set: TI 0.48, TD 0.29; conflict-index medians 0.661 vs 0.546.

## 2. Behaviour at the covert rule switch

![b](../../figures/updated_figure_5/b_behavior_covert_switch_curve.svg)

First 10 incongruent trials after a switch 0.44 correct; last 30 before the next switch 0.64; 43% of
28 blocks ever cross 65%, at a median of 29 trials. Per mouse first-10 / last-30: IS-2-1L 0.62 / 0.78,
KO-5-1L 0.33 / 0.51, KO-6-00 0.20 / 0.60. Rule adoption is slow and incomplete.

## 3. What TI neurons do under conflict

![p3a](../../figures/updated_figure_5/p3_decoding_across_rules.svg)
![p3b](../../figures/updated_figure_5/p3_code_vs_behavior_after_switch.svg)
![p3c](../../figures/updated_figure_5/p3_error_trials.svg)

| choice decoding, conflict session (matched n, median 9 units) | within rule | across rules |
|---|---|---|
| priming TI | 0.901 ± 0.021 | **0.899 ± 0.022** |
| priming TD | 0.752 ± 0.021 | **0.651 ± 0.018** |
| random subset, same n | 0.867 | 0.864 |
| all 698 | 0.951 | 0.942 |

TI vs TD across rules p = 0.004 (9 pairs); per mouse TI / TD 0.92 / 0.63, 0.87 / 0.67, 0.91 / 0.64.
Trained on the previous rule block and scored trial by trial after the covert switch: TI 0.896 ±
0.030 in the first 10 incongruent trials (0.886 at 40+), TD 0.656 (0.696), while the animal is at
0.442. On error trials the TI decoder agrees with the choice on 0.906 ± 0.049 and with the
rule-relevant cue on 0.094 (p = 0.008, 615 error trials).

## 4. What TD neurons do under conflict

![p4a](../../figures/updated_figure_5/p4_binding_plane.svg)

What each neuron follows on incongruent trials, choice measured within fixed cue side and cue within
fixed choice, sign from priming, calls replicated on odd / even trials (false-call rates 5–6%):

| priming class | choice | visual cue | audio cue | mixed | none |
|---|---|---|---|---|---|
| TI (323) | **52%** | 5% | 2% | 33% | 8% |
| Int (241) | 38% | 11% | 6% | 23% | 22% |
| TD (134) | 23% | **19%** | **13%** | 15% | **31%** |

Visual-preferring TD neurons follow the visual cue 30% vs the audio cue 10%; audio-preferring 7% vs
15%.

![p4b](../../figures/updated_figure_5/p4_index_conditioned_on_behavior.svg)

**The test of "a TD neuron is a cue neuron".** On rule-following trials the choice equals the
rule-relevant cue, so a cue-bound neuron must reverse across rules; on rule-violating trials it
reverses too. Across-rule index (median; fraction below 0.5):

| | all incongruent trials | rule-following only | rule-violating only |
|---|---|---|---|
| TI (269 with enough trials) | 0.700 (8%) | **0.690 (16%)** | 0.673 (19%) |
| Int (211) | 0.596 (20%) | 0.572 (32%) | 0.599 (28%) |
| TD (119) | 0.567 (30%) | **0.509 (48%)** | 0.497 (53%) |

TD, all vs following: median drop +0.027, p = 2e-7; by what they follow: choice-bound TD stay at
0.62, visual-cue-bound fall to 0.39, audio-cue-bound to 0.42, "none" sit at 0.50. Per pair, the TD
class's mean index falls as the animal follows the rule more (r = −0.53), the TI class's does not
(r = −0.20). TD neurons' apparent invariance is a function of the animal's strategy; TI neurons' is
not.

## 5. The rule

![p5a](../../figures/updated_figure_5/p5_rule_gated_by_origin.svg)
![p5b](../../figures/updated_figure_5/p5_rule_vs_drift.svg)

**Who the conflict task recruits.** 12,641 neurons in the 9 pairs: responsive in both sessions
2,445, priming only 1,195, conflict only 2,017. Choice class in both 698, priming only 663,
conflict only 1,232, i.e. **64% of the conflict session's choice neurons were not choice neurons in
priming**. The new ones are weaker and less invariant than the shared ones (across-rule index median
0.571 vs 0.632, p = 1e-29; within-rule accuracy 0.58 vs 0.65; TD 25% vs 16%).

**Rule-gated choice tuning** (selective under one rule, flat under the other, on both odd and even
trials): shared 2%, conflict-only 3%, false-call rate under shuffled labels 2%. There is no
population of rule × choice conjunction neurons. The 16 shared neurons that meet the gate are a mix of
priming classes (TI 44%, Int 44%, TD 12%).

**Rule decoding.** Within-session 5-fold rule decoding is above the within-block drift benchmark
(shared 0.65 vs 0.54, p = 0.012; conflict-only 0.63 vs 0.51), but a held-out block is decoded
**below chance** (shared 0.43, conflict-only 0.38, all 0.39; 4 sessions with ≥ 2 blocks per rule):
the decoder learns slow drift between blocks, and a block held out is more like its temporal
neighbours of the other rule than like the distant block of its own rule. This reproduces the
earlier Figure 6 finding (rule not abstract, 0 / 12). **The rule is not encoded in PPC in the
choice window; it changes behaviour and recruits neurons, but the recruited neurons are choice and
cue neurons, not rule neurons.**

## 6. The dial in the second task type

![p6](../../figures/updated_figure_5/p6_dial_and_behavior.svg)

| task type | x | y | slope / 10 pct | r | p | n |
|---|---|---|---|---|---|---|
| unisensory (Figure 4) | % TI, own session | across-cue accuracy, N = 15 | +0.052 ± 0.006 | 0.83 | 3e-10 | 37 |
| conflict | % TI **defined in priming** | across-rule accuracy in conflict, N = 15 of the same neurons | **+0.051 ± 0.012** | **0.84** | 0.004 | 9 |

Per mouse r: IS-2-1L +0.96 (4), KO-5-1L +0.47 (4). Priming-only set: r = 0.68. % TI does not
predict rule adoption (incongruent accuracy r = −0.45, fraction of blocks crossing r = −0.42, both
n.s.), consistent with §5: the invariant pool sets how far the choice code generalizes, not whether
the animal discovers the rule.

## 7. Example neurons

![p7](../../figures/updated_figure_5/p7_example_neurons.svg)

A TI neuron (IS-2-1L 04-22 n337): right-preferring in both priming blocks and under both rules,
no cue dependence. A TD neuron that follows a cue (04-22 n1074): left-preferring in the visual block
only; under conflict it follows the visual cue side under both rules. A TD neuron that follows
nothing (04-15 n221). A conflict-only neuron that meets the rule-gated criterion (04-22 n382,
AUC +0.02 under the visual rule, +0.41 under the audio rule) turns out to follow the visual cue
under the audio rule, i.e. a cue follower, which is what the 2% null rate predicts.

## Things to know

1. **The priming TD label is weak evidence** (~25 trials per context; a non-selective neuron is
   called TD half the time). The TD numbers are read as "no demonstrable cross-context code in
   priming". Three pairs dropped.
2. **The behaviour curve cannot be pushed above 65% in the forward direction**; the forward curve
   is dominated by failing blocks, and the backward alignment shows the climb legitimately.
3. **The binding plane conditions each axis on the other** (v2's unconditional version called a
   third of TI neurons "mixed" because the animals follow one cue under both rules).
4. **Rule decoding within a session is drift.** The within-block benchmark under-estimates
   between-block drift; the held-out-block decoder below chance is the decisive control.
5. **Akhil's cells** (`analysis/fig5_cells/`) rebind `N` and `M` in a loop; the builder keeps its
   own neuron table under `NEUR` after them.


## Addendum (later on 2026-09-15): the switch on the recovered blocks

Three cells were added after the review of the time course (Akhil's cells unchanged):

* `p3_code_vs_behavior_timecourse.svg` — the TI / TD decoders trained on the ending block's rule on Akhil's behaviour axis (−30 to +60): TI 0.91 → 0.91 across the switch, TD 0.71 → 0.63 (p = 0.04), behaviour 0.64 → 0.44.
* `b_behavior_by_block_type.svg` — why the forward curve never recovers: 12 of the 21 post-switch blocks were later left by a switch (rule adopted: first 10 trials 0.66, last 15 before the next switch 0.73); 9 end the session unrecovered (0.46 → 0.36, up to 179 trials) and are all that remains at +60. IS-2-1L 8 recovered blocks, KO-5-1L 4, KO-6-00 none.
* `p3_recovered_blocks_three_segments.svg` — the 12 recovered blocks only, three segments from the same blocks (end of the previous block | first 20 after the switch | last 20 before the next switch): behaviour 0.67 → 0.65 → 0.73; TI 0.89 → 0.91 → 0.90; TD 0.70 → 0.64 → 0.68 (old-rule decoder throughout; 6 sessions).
* Trial-level test (not yet a cell): the old-rule TD decoder is better on rule-following trials before the switch (0.73 vs 0.65, n.s.) and worse on them after it (0.57 vs 0.72, p = 0.02); TI shows no dependence either side. TD decoding tracks cue–choice agreement, not rule adoption.
* Conflict-only choice neurons (not yet a cell): 71% were unclassified in the priming fit (priming FDE median 0.037 vs 0.169 in conflict; 49 vs ~200 trials), i.e. mostly a detection effect; as a population (N = 15) they decode choice at 0.78 within / 0.75 across rules vs 0.88 / 0.87 for shared neurons — weaker, but transferable, and not rule neurons.
