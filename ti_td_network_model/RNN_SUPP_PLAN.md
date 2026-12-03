# RNN modelling: where it stands, and the plan for the supplementary figure (2026-10-17)

## 1. Where we are

There are two RNN projects in the repo. Only the second one fits the paper.

### 1a. `RNN_modeling/`: PPC recurrence / coupling model (paused since 2026-07-17, recommend leaving it out)

- **Question:** does a recurrent network reproduce the coupling result? That result is that context-invariant (CI) neurons couple more to the population than context-dependent (CD) ones (GLM ΔFDE slope vs |CPI| = −0.27).
- **Outcome:** it failed, and the failure is measured. CI > CD held in 0 of 11 seeded runs, with slope +0.32 ± 0.04, about 16 SEM from the target. Every architecture we tried (Kong-style, two-population, two-axis encoding × context) gave the wrong sign at N = 256. The root cause is that the RNN is about 10× too low-dimensional. Its participation ratio (PR) is about 6 at N = 256 versus about 61 in PPC, and its PR does not grow with N.
- **Why leave it out:** it uses the old CI/CD (CPI) framing, which has since been replaced by snCCGP TI/TD. The coupling claim now lives in Fig 6 as noise correlations, and fixing the RNN would mean solving the dimensionality problem first.

### 1b. `ti_td_network_model/`: constrained vs unconstrained networks (the project to use)

Rate RNNs (N = 200, 10 seeds per type) were trained on a mouse-like task pair (visual or auditory cue → same left/right turn) and a monkey-like pair (saccade or pursuit → same direction). The networks were read out with the **paper's own pipeline**, imported from `analysis/`: snCCGP per unit, within / across / XOR decoding, and removal. Six network types were trained per species:

- unconstrained;
- TI-only, where every unit is pinned to transfer its choice code;
- TD-only, where every unit is pinned to reverse;
- mix 50/50;
- mix 75/25;
- graded, a continuum of per-unit targets.

The constraint is fixed at λ = 1. Every stage was pre-registered in `PREDICTIONS.md`.

**What worked (the strong results):**

| | model | data |
|---|---|---|
| mouse unconstrained: % units with index < 0.5 | 19 % (one broad peak) | 18 % |
| macaque unconstrained (shared eye-direction output): across-task decoding | 0.650 | 0.647 |
| macaque unconstrained: % < 0.5 | 40 % (bimodal) | 38 % |
| macaque forward / backward-step transfer | 0.73 / 0.54 | 0.75 / 0.52 |
| mix: −TI lowers across-task decoding (mouse / macaque) | −0.09 / −0.19 | −0.10 / −0.20 |
| mix: −TD raises across-task decoding and lowers XOR decoding | yes / yes | yes / yes |

- **Emergence:** an optimised network with no constraint ends up at the species' TI/TD mixture by itself.
- **Shared effector:** the macaque network matches FEF only when both tasks drive a **shared eye-direction output**. With separate saccade and pursuit outputs it reverses (across-task decoding 0.41). So whether the code transfers depends on whether the two tasks share an effector.

**What did not work (the original hypothesis):** "the unconstrained, data-like network does better on new tasks" is **not supported as stated**.

| test (frozen weights, new readout or input) | best | unconstrained | worst |
|---|---|---|---|
| Base task accuracy | all ≈ 0.87–0.89 | = | = |
| Pro/anti remap, trained cells (released) | all equal 0.87–0.88 | = | = |
| Transfer of the anti rule to the **untrained** task | **TI-only** 0.64 / 0.45 | 0.49 / 0.20 | TD-only 0.25 / 0.20 |
| Shattering dimensionality (35 dichotomies) | **unconstrained** 0.75 / 0.82 | best | TD-only 0.66 / 0.72 |
| Speed to learn a task-bound XOR (frozen / constrained) | **unconstrained** 6,400 trials | best | TI-only up to 166,400 |
| Robustness to silencing 10–20 % of random units | **unconstrained** (monkey 0.84 vs 0.72–0.77 at 20 %) | best | TD-only (mouse) |
| Feedback-inferred rule switch (Stage 3) | not learnable by any network at 1 M trials | — | — |

Numbers are given as mouse-like / monkey-like. Once constrained networks may rewire ("released"), every type reaches the same asymptote.

**The honest reading:** no single format wins everything.

- The **task-general (TI) format** is best at carrying a newly learned rule to the other task.
- The **free, data-like network** has the richest representation, learns new conjunctions fastest while its weights are restricted, and is the most robust to random silencing.
- **TD-only** is worst or near-worst on almost every test.

So the data-like mixture is a **generalist**: it is never the worst and often the best, whereas each pure format wins one test and loses others.

**One new result found while preparing this update:** the existing tables already contain a causal test that the data cannot run. In the **unconstrained** networks, silencing the units labelled TI hurts behaviour more than silencing the same number of random units. Silencing the units labelled TD hurts **less** than random in the mouse:

| | silence TI-labelled | random (same n) | silence TD-labelled | random (same n) |
|---|---|---|---|---|
| mouse-like | **0.575** | 0.688 | **0.745** | 0.699 |
| monkey-like | **0.783** | 0.814 | 0.829 | 0.802 |

This lines up with Fig S4 c / i (%TI predicts task accuracy).

### What has to change before anything goes in the paper

1. **Classification.** The network code still labels TI/TD as the **top / bottom quartile**, because `PROP_TI = PROP_TD = 0.25` is imported from `setup_population.py`. The paper now uses the **top / bottom 20 %** of the cross-task generalisation index. Every network table must be relabelled at 20 %. This is a re-decode only; no retraining.
2. The network "choice-neuron group" is `sn_within ≥ 0.55`, because a network has no GLM lesion. Keep it, and say so in the Methods.
3. Uncommitted `results_v2/tables/*` changes from 2026-10-07 need checking and committing before any figure is built from them.

## 2. The question the supplement should answer

> **Is the graded TI/TD mixture we record what a network optimised for these two tasks converges to, and what does that mixture buy compared with networks forced to be all task-general or all task-specific?**

There are two parts, and each maps onto main-text claims:

- **(i) Emergence:** the same index, decoding and removal analyses as Figs 4–5, run on networks. Does the data's pattern appear without being imposed? What sets the species difference? (Answer: whether the tasks share an effector.)
- **(ii) Function:** a multi-test comparison of the constrained types against the free network, ordered by how much of each network is TI (TI fraction). The claim is a **trade-off**, not "unconstrained wins".

### What is new compared with the literature (web scan, 2026-10-17)

**Already known; cite it, don't claim it:**

- Training on several tasks produces task-general ("abstract") codes, and these codes carry new rules to other tasks:
  - Johnston & Fusi 2023, *Nat Commun*
  - Ito et al. 2022, NeurIPS
  - Riveland & Pouget 2024, *Nat Neurosci*
  - Driscoll, Shenoy & Sussillo 2024, *Nat Neurosci*
  - Goudar et al. 2023, *Nat Neurosci*
- Units cluster by shared sensory or motor demands (Yang et al. 2019, *Nat Neurosci*).
- Mixed selectivity gives high shattering dimensionality and fast conjunction learning:
  - Rigotti et al. 2013
  - Bernardi et al. 2020, *Cell*
  - Flesch et al. 2022, *Neuron* (rich vs lazy)
- Real populations are graded rather than categorical (Posani et al., bioRxiv).

**New here: no prior example found.**

1. **Single-unit constraints as a causal test.** No study pins individual RNN units to be task-general, task-specific or mixed and then asks what each mixture buys. Prior work either lets structure emerge or imposes whole modules, e.g. Masse et al. 2018, *PNAS* (context gating) and Márton et al. 2022 (modules).
2. **A shared effector decides the sign of the code.** In the macaque-like network, a shared eye-direction output turns a reversed code (across-task 0.41) into the FEF-like mixture (0.65, with forward / backward transfer 0.73 / 0.54 vs data 0.75 / 0.52). Others report shared motor subspaces (Tafazoli et al. 2025/26, *Nature*; Yang 2019) but not that the effector decides between transfer and reversal.
3. **Causal silencing of TI vs TD units, measured on behaviour.** Nobody has silenced task-general units against task-specific ones; prior lesions target clusters or modules (Yang 2019; Driscoll 2024).
4. **The observed mixture as a generalist.** Each pure format wins one test and loses others, and the data-like network sits near the best on all of them. Put this way, the results are new even though the individual pieces echo Rigotti, Bernardi and Flesch.

Relevant to the discussion: Guyoton et al. 2025, *Nat Commun* (mouse area RL needed for cross-modal rule transfer); Johnston & Fusi 2024, bioRxiv (when modular codes emerge); Dorrell et al. 2025, ICLR (range independence → modularity). One hit, Korte et al. 2026 (ICML workshop, arXiv 2606.17889, partitioned vs shared networks), was reported by the search but should be checked before citing.

## 3. Proposed Figure S-RNN (next free supplementary number) — "Optimised networks reproduce the TI/TD mixture, and the mixture is a generalist"

| panel | content | mirrors | status |
|---|---|---|---|
| a | Schematic: the two task pairs, the RNN, and the six network types (pins on the per-unit choice code) | Fig 1 | draw |
| b | Index distribution, unconstrained network vs data, both species, 20 % tails shaded | Fig 4 c / f | re-decode at 20 % |
| c | Within / across / XOR per network type, with a data band | Fig 2 f / j, 5 g / k | re-decode at 20 % |
| d | Shared vs separate eye output (macaque): across-task decoding 0.43 → 0.65; forward / backward transfer vs data | Fig 2 j | exists (v2.1 vs v2.2) |
| e | Unconstrained networks: matched subsets TD-only / random / TI-only | Fig 5 d / h | new run on existing nets |
| f | Unconstrained networks: removal Δ (within / across / XOR) | Fig 5 g / k | re-decode at 20 % |
| g | **Causal silencing**: behaviour after silencing TI-labelled / TD-labelled / random units | Fig S4 c / i (cannot be done in data) | exists; re-label at 20 % |
| h | **Trade-off panel:** network types on x, ordered by TI fraction (TD-only → mix 50 → graded → mix 75 → TI-only, plus unconstrained). One row per test: rule transfer to the untrained task, shattering dimensionality, trials to learn a conjunction, robustness to 20 % silencing, base accuracy | new framing | exists, re-collect |
| i (optional) | Noise correlations and **recurrent weights** between TI-same / TI-opp / TD-same / TD-opp units in the unconstrained network | Fig 6 | new, cheap (no training) |
| j (optional) | Rule-switch stability: in Stage 2 conflict networks, train a choice decoder under one rule and test it under the other, TI vs TD units | Fig S5 e | new, cheap (no training) |

Style follows the paper: `paper_style.py` colours, the `plot_ablation` look for Δ panels, one notebook `paper_figures/figure_s_rnn.ipynb` with one cell per panel, and SVGs in `figures/figure_s_rnn/`.

## 4. Work plan

| step | what | cost |
|---|---|---|
| 1 | Add a `prop` switch to `ti_td_network_model/analysis.py` (default 0.20); re-decode the v2 / v3 Stage 1 networks and the Stage 2 frozen networks | ~1–2 h CPU, no training |
| 2 | Re-make the per-type tables (within / across / XOR, removal, silencing, matched subsets) at 20 % | minutes |
| 3 | Optional i, j: noise correlations + weight analysis, and the rule-switch decoder | ~1 h each |
| 4 | Optional: add a mix 25/75 (TI fraction 0.25) so the dial has five evenly spaced points | ~6 min per species on MPS + decode |
| 5 | Build `paper_figures/figure_s_rnn.ipynb`; write the legend + a Methods paragraph | half a day |

Not proposed: more Stage 3 (feedback-inferred rule) attempts, or any revival of the coupling RNN.

## 5. Results, first full build (2026-10-17)

Notebook `paper_figures/figure_s_rnn.ipynb`, SVGs in `paper_figures/figures/figure_s_rnn/`. Everything is at the paper's 20 % tails;
nothing was retrained. Code:

- `tails20.py`: re-labels and re-decodes 160 Stage 1 networks into `results_tails20/`;
- `coupling.py`, `rule_switch.py`: two new analyses;
- `data_tails20/`: data references, sandbox full setting, hash 447cc4c5.

| panel | result (mouse-like / monkey-like) | data | verdict |
|---|---|---|---|
| b index by type | TD-only 0.20 / 0.18, TI-only 0.80 / 0.82, mixes bimodal, free 0.68 / 0.54 (median) | 0.61 / 0.56 | the constraint works; the free net is a continuum like the data |
| c free vs data | 19 % / 40 % of units below 0.5 | 15 % / 37 % (same group rule) | match |
| d decoding by type | across: TD-only 0.14 / 0.11, mix 50/50 0.50 / 0.55, free 0.84 / **0.65**; XOR: TI-only 0.52 / 0.52, free 0.86 / 0.88 | across 0.87 / 0.65, XOR 0.64 / 0.77 | only TI-weighted mixes and the free net are "both high"; the model's XOR is too high |
| e shared effector | separate outputs: across 0.43; shared output: 0.65; forward / backward 0.73 / 0.54 | 0.65; 0.75 / 0.52 | strong match |
| f matched subsets (free) | TI 0.86 / 0.87, random 0.83 / 0.64, TD 0.27 / 0.22 | 0.91 / 0.80, 0.79 / 0.60, 0.54 / 0.32 | ordering matches; the model's TD units reverse instead of losing tuning |
| g removal (free) | −TI across −0.018 / −0.163; −TD across +0.016 / +0.129; −TD XOR −0.002 / +0.009 | −0.080 / −0.198; +0.012 / +0.093; −0.019 / −0.051 | macaque match; the mouse effect is 4× too small; the XOR side fails |
| h causal silencing (free) | TI −0.27 vs random −0.13 (p < .01); TD −0.08 vs −0.13 (TD *less* than random) / macaque n.s. | not measurable in data | a new prediction (mouse) |
| i trade-off (frozen Stage 2) | free: best mean rank in both species (2.0 / 2.25), best at robustness + shattering, **worst at rule transfer in the macaque** (0.20); TI-only best at transfer (0.64 / 0.45); TD-only worst overall; graded second | — | a generalist on average, with a transfer cost where its code only partly transfers |
| j coupling (free) | noise r, TI targets: TI-same 0.77 / 0.51 ≫ TI-opp −0.29 / −0.22, control 0.12 / 0.07; TD targets couple most with TD-same. Weights (mouse): TI-same +0.021, TI-opp −0.026; TD targets have no weight structure | Fig 6 ordering | ordering matches; correlation magnitude is ~10× the data's (one noise source) |
| k rule switch (free) | TI 0.84 → 0.84 / 0.90 → 0.71; TD 0.87 → 0.17 / 0.87 → 0.15 | mouse TI 0.90 → 0.89, TD 0.71 → 0.60 | direction matches; TD reverses rather than degrades |

**Known mismatches, to state in the legend or Methods:**

1. Model TD units reverse where mouse TD units lose tuning.
2. Model XOR is above the data, and removing TD does not lower it.
3. The mouse removal effect is small: the free mouse network spreads its transferring code beyond its top 20 %.
4. The scale of the noise correlations is not comparable to the data.

Not done (optional): a mix 25/75 type to even out the TI-fraction axis.

## 6. Fixes and the 8-panel mock-up (2026-10-19)

**Rule-transfer check.** The free macaque-like network is the worst at rule transfer under all three protocols (frozen 0.20, constrained 0.18, released 0.18), and TI-only is the best in both species under all three. The mouse free network's 0.49 holds only for the frozen protocol; it is 0.14 under the other two.

**Modality-biased input (`modal.py`, `model.modal_bias`). Did NOT fix the TD reversal.** Each unit's weights from the other modality's cue channels were scaled by 1 − bias, at bias 0.5, 0.8 and 1.0 (10 free mouse-like networks each). Even at 1.0, 92 % of TD-tail units flip their preference sign, and TD-only across-task decoding is 0.23 (vs 0.27 without bias). The reversal is made by the recurrence, not by the input wiring.

**Actual cause: reliability.** Single TD-tail units reverse about as much in model and data (index 0.42 vs 0.44). But data TD neurons are barely tuned (within-task accuracy 0.55 vs 0.64 in the model), and all model units were far more reliable than real neurons (median single-unit within-task accuracy 0.70 vs 0.59 / 0.56).

**Fix: read the networks like the data (`trialmatch.py` → `results_measured/`).**

- Data trial counts: 50 trials per task × choice cell for mouse-like networks, 150 for monkey-like.
- Independent measurement noise on every unit, with SD = 1.94 (mouse) / 3.25 (macaque) × that unit's trial-to-trial SD.
- The noise was calibrated only to the data's median single-unit within-task accuracy, never on a decoding result.
- Trial counts alone changed little (`results_trialmatch/`).

| free network | noise-free, 200 trials / cell | **measured** | data |
|---|---|---|---|
| mouse TD-only subset, across | 0.27 | **0.51** | 0.54 |
| mouse −TD Δ XOR | −0.002 | **−0.052** | −0.019 |
| macaque −TD Δ XOR | +0.009 | **−0.022** | −0.051 |
| noise correlation, TI-same (mouse / macaque) | 0.77 / 0.51 | **0.14 / 0.04** | data scale ≈ 0.03–0.06 |
| recurrent weight onto TI units, TI-same vs TI-opp (mouse / macaque) | +0.021 / −0.002 vs −0.026 / −0.015 | **+0.020 / +0.006 vs −0.025 / −0.020** | — |
| rule switch, mouse TD (same rule → other rule) | 0.87 → 0.17 | **0.84 → 0.40** | 0.71 → 0.60 |
| index below 0.5 (mouse / macaque) | 19 / 40 % | 19 / 42 % | 15 / 37 % |
| macaque −TI Δ across | −0.163 | −0.085 | −0.198 (now too weak) |
| macaque TD-only subset | 0.22 | 0.41 | 0.32 (now too little reversal) |
| silencing TI vs random (mouse / macaque) | −0.27 vs −0.13 / n.s. | −0.21 vs −0.12 (**) / −0.12 vs −0.04 (p = 0.06) | — |

The macaque data falls between the noise-free and the measured read-out. The measured read-out is the one used in the figure.

**Mix 25/75 added (`mix25.py`).** This is f_TI = 0.25, giving seven network types across Stage 1 and Stage 2 (frozen). In the trade-off, the free network has the best mean rank in both species (2.25 / 2.25, ranked across 7 types on 4 tests), graded is second (3.25 / 2.75), and TD-only is last.

**Mock-up:** `paper_figures/figures/figure_s_rnn/figSrnn_MOCKUP.pdf`, built by the last cells of `figure_s_rnn.ipynb`.

| panel | content |
|---|---|
| a | schematic |
| b | free network vs data index distribution |
| c | across-task and XOR decoding by type |
| d | shared effector |
| e | TD / random / TI subsets |
| f | causal silencing |
| g | noise correlation + recurrent weights onto TI units |
| h | rank matrix + rule transfer / shattering |

**Still open:**

- The model's XOR is above the data in both species.
- The mouse −TI removal effect is small (−0.023 vs −0.080).

## 7. Analyses borrowed from Yang et al. 2019 (2026-10-19)

**Fractional task variance (`ftv.py`, notebook panel l).** The gain-free choice FTV is (d′₁² − d′₂²) / (d′₁² + d′₂²), with each d′² bias-corrected for trial count. It is computed on the measured read-out and on the data, using the Figure 4 trials and window. The raw-variance version gives the same picture, so this is not a gain artefact.

Model vs data:

| | % tuned mostly in one task | % tuned in both tasks, opposite sign | mean FTV_d (+ = task 1 dominates) |
|---|---|---|---|
| mouse TI | 36 vs 34 | 0 vs 0 | +0.02 vs +0.07 |
| mouse Int | 67 vs 72 | 0 vs 1 | — |
| mouse TD | 88 vs 87 | 12 vs 11 | — |
| macaque TI | 75 vs 89 | 0 vs 0 | +0.48 vs +0.71 |
| macaque Int | 83 vs 83 | 5 vs 6 | — |
| macaque TD | 86 vs 85 | 14 vs 15 | +0.47 vs +0.60 |

**What this says:**

- **In both species most TD neurons carry their choice selectivity in ONE task.** Only 11–15 % are tuned in both tasks with opposite preference.
- **The species differ in which task dominates, not in TD type.** FEF neurons are saccade-dominated, TI included; mouse neurons are balanced.
- **The TD label mostly picks out one-task units.** Units the measured read-out labels TD have reversed weak-task tuning only ~50–59 % of the time when the same units are read noise-free. Whether a TD population looks reversed or at chance therefore depends on whether that residual weak-task tuning is genuinely opposite. FEF TD subsets, at 0.32, suggest more genuine reversal than the model shows.

**Circuit dissection (`dissect.py`, notebook panel m; free networks).** Preference and dominant task come from the unit's noise-free tuning.

| | TI | TD | TI vs TD |
|---|---|---|---|
| other task's cue input, aligned to preferred side (mouse / monkey) | +0.09 / +0.17 | −0.22 / −0.15 | p < .01 both |
| recurrent input from same-preference units (mouse / monkey) | +0.015 / +0.005 | −0.006 / −0.002 | p < .01 |
| context input (mouse) | +0.11 | +0.20 | p < .05 |

- **Reading:** TI units sit in a same-preference excitatory loop (the choice attractor) and get same-sign drive from both cues. TD units are fed the other task's cue with the opposite sign and are inhibited by the loop.
- **Recurrent input from opposite-preference units** is inhibitory for every class.
- **Output weights aligned to preference:** small everywhere; TI is highest in the monkey-like networks (0.022 vs 0.010, p = 0.06).

**Mock-up v2:** `figSrnn_MOCKUP_v2.pdf`. FTV (e) and wiring (g) replace the TD/random/TI subsets and the noise-correlation panel. The page is 12.4 in tall and needs one row cut.
