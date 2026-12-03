# Reversal test: Tseng et al. 2022 (DANDI 000579), mouse PPC

## Multi-session run (27 sessions, 8 mice), `multi.py` → `Multi_Tseng2022_reversal.ipynb`
Sessions: `select_sessions.py` → `results/selected_sessions.csv`. The mouse follows both rules at ≥ 60 %, every cue × choice cell has
≥ 10 trials, ≥ 200 neurons, at most 4 sessions per mouse. Same read-out as the pilot, but TI / TD bins are pooled over sessions, as in
the paper. Reference numbers are read from the paper's sandbox cache (`066f0f72` labels, `ed8664c1` three-point), read-only.

**The index histogram is bimodal** (`figures/multi/index_hist_vs_paper.svg`, `index_fine_bins_and_cue.svg`, `index_hist_per_mouse.svg`).
There are 7,128 choice neurons: a main peak at about 0.6 and a separate peak at about 0.42, with almost nothing at 0.48–0.52 (1.3 %). The low
peak is the cue-colour neurons (cue index 0.57 vs 0.49). It holds in every mouse (10–22 % of choice neurons below 0.5) and in all four
conditions. Our mouse PPC (vis / aud) and FEF are unimodal. Likely reason: here the stimulus is shared by the two rules, so a stimulus
neuron is informative in both and flips. In our task each task has its own modality, so a stimulus neuron is informative in only one
and lands at about 0.5.

**But the flipping group is a minority, and TI outnumber TD.**

| | Tseng PPC | paper mouse PPC | paper FEF |
|---|---|---|---|
| median index | 0.608 | 0.555 | 0.515 |
| choice neurons below 0.5 | 16 % | 31 % | 42 % |
| share ≤ paper TD cut / ≥ TI cut | 14 % / 29 % (TI > TD, p = 1e-4) | 18 % / 18 % | — |
| TD-only across (sessions) | 0.54 (8/26 below 0.5) | 0.50 (17/35) | 0.32 (14/15) |
| TI-only across | 0.94 | 0.85 | 0.80 |

TD-only across, by condition: 0.54 / 0.49 / 0.50 / 0.47 (−2 to −1 s and −3 to −2 s, each with all trials / without the 20 trials after a
switch). None is reliably below 0.5. The flip deepens with rule following (Spearman −0.42, p = 0.03). The pooled TD class (bottom 20 %,
cut 0.546) is larger than the flipping peak (16 %), so it mixes cue neurons with low-end side-keepers.

**Against the RNN prediction:** a reversed mapping does produce a distinct flipping, cue-referenced group of choice neurons, but it does
**not** make TD outnumber TI in PPC, and size-matched TD-only populations do not decode reliably below chance. The single pilot
session (below) was not typical.

---

# Pilot: one PPC session

Self-contained pilot (2026-11-05). Nothing in the paper code or analyses was changed. The only paper code used is
`analysis/sn_ccgp.py` (imported read-only), plus a read of the paper's current label table
(`analysis/sandbox/cache/066f0f72/labels.csv`, window `pre_2_1`) for the reference histograms and cuts.

| file | what |
|---|---|
| `pilot.py` | loading, trial features, snCCGP index, gate, TI/TD classes, held-out size-matched decoder (paper sandbox defaults, re-implemented) |
| `build_notebook.py` → `Pilot_Tseng2022_reversal.ipynb` | the analysis and all figure code (executed) |
| `scan_sessions.py` → `results/session_scan.csv` | trial counts / accuracy / neurons for all 115 PPC sessions (streamed from DANDI) |
| `data/session.nwb` | the session used (git-ignored; source in `data/SOURCE.txt`) |
| `figures/*.svg`, `results/*.csv` | outputs |

## Question
The multitask RNN predicts that when two tasks use **reversed** stimulus → response mappings, task-dependent (TD) choice units
outnumber task-invariant (TI) ones, and TD-only populations transfer **below** chance because their preferred side flips.
Does a real cortical population recorded under both mappings show this?

## How
- **Data.** Session sub-8, 2017-08-08, visA L2/3, chosen from the scan for balanced rules and enough trials in every cue × choice
  cell. 688 PPC neurons (CCF area A 675, MM 13). 415 trials after dropping visually-guided trials and 24 trials with no frame in the
  window. Rule A: black → left, white → right. Rule B: the reverse. The rule switches without a signal 3 times. Accuracy is
  0.62 (rule A) and 0.76 (rule B), so about a third of trials are errors and cue and choice are only partly correlated within a rule
  (r = +0.19 rule A, −0.52 rule B).
- **Window.** Mean deconvolved activity −2 to −1 s before the choice point (the end of the arm), the analogue of the paper's `pre_2_1`
  (−2 to −1 s before turn onset). The stem ends at about −3 to −2 s, and the mice turn the ball toward their choice from about −6 s,
  so movement is part of the choice signal here, as in our task.
- **Read-out (paper sandbox defaults).** Per-neuron snCCGP with the nearest-centroid threshold decoder, all trials, unweighted. TI / TD
  = top / bottom 2 of 10 equal-count snCCGP bins, labelled on one half of the trials and decoded on the other (interleaved halves
  balanced in rule × choice, 10 splits × 2 directions). Population decoder: per-rule z-score, mean-difference axis, midpoint threshold,
  size-matched TI-only / TD-only / random populations (k ≈ 48–57), 5 draws each.
- **No GLM.** The DANDI files contain no GLM output. Choice neurons = label-shuffle gate on the better rule's within-rule choice
  accuracy (p < 0.05, 200 shuffles): 364 of 688 PPC neurons pass.

## Results

**1. TD neurons here are cue-colour neurons** (`figures/example_neurons.svg`). The TD example fires for "rule A, left" and "rule B,
right", which are both black-cue trials. Over classes, the cue-labelled snCCGP is 0.57 for TD and 0.43 for TI: TD neurons keep their
cue preference across rules, while TI neurons keep their side preference.

**2. The snCCGP distribution looks like our mouse PPC in the middle, but the tails lean towards TD** (`figures/snccgp_hist.svg`).

| | n | median | below 0.5 | ≤ paper TD cut (0.456) | ≥ paper TI cut (0.649) |
|---|---|---|---|---|---|
| Tseng PPC, gated | 364 | 0.567 | 26 % | **24 %** | **13 %** |
| Tseng PPC, all neurons | 688 | 0.534 | 30 % | 21 % | 7 % |
| paper mouse PPC (GLM choice neurons) | 8,187 | 0.555 | 31 % | 18 % | 19 % |
| paper monkey FEF | 1,123 | 0.515 | 42 % | 22 % | 10 % |

Using the paper's mouse cuts, TD outnumber TI about 1.9 : 1 here, against about 1 : 1 in our mouse PPC and 2.3 : 1 in FEF. This
direction matches the RNN. But the gate, the trial counts and the imaging noise all differ from the paper data, and these change the
width of the distribution, so this is suggestive, not a matched comparison.

**3. Held-out TD-only populations flip slightly; the whole population still transfers** (`figures/decoding_by_class.svg`).

| population (k ≈ 52) | within rule | across rules |
|---|---|---|
| TI only | 0.94 | 0.91 |
| random gated | 0.89 | 0.83 |
| TD only | 0.72 | **0.47** |
| all gated (364) | 0.93 | 0.89 |

The visual area AM in the same field of view gives the same picture (TD-only across 0.49, TI-only 0.88).

**4. The flip grows when the trials right after each switch are dropped** (`results/robustness.csv`). Without the first 20 trials after
each switch, TD-only across is 0.41 (−4 to −3 s), 0.43 (−3 to −2 s), 0.43 (−2 to −1 s) and 0.54 (−1 to 0 s). With all trials it
is 0.51, 0.53, 0.47 and 0.56, so without dropping trials the flip appears only in the main window. Right after an unsignalled
switch the mouse is still on the old rule, which blurs the reversal. In the last second, the turn itself dominates and the flip
disappears.

## Story
In a task where the response mapping truly reverses, PPC choice neurons split into side-keeping neurons (TI), which carry
almost all of the across-rule transfer, and cue-colour neurons (TD), which flip their preferred side with the rule. The TD tail is
larger than the TI tail when judged by our paper's cuts, and TD-only populations decode below chance across rules (about 0.43 once
post-switch trials are removed). That is the direction the RNN predicts, but much weaker than in the RNN (TD-only around 0.2–0.37) or
FEF (0.32). Our task-pair mouse PPC sits at 0.50 (current paper cache `ed8664c1`; an earlier version of this README said 0.54).

## Caveats
- **One session**, about 200 trials per rule. Splits reuse the same trials, so the SEMs are Monte-Carlo precision, not inference.
- **The flip is capped by behaviour.** A pure cue neuron predicts choice only as well as the mouse follows the rule (r = 0.19 in rule
  A here), so how far below 0.5 TD-only can go depends on accuracy. Sessions with better rule following should flip more.
- **TD neurons are weaker choice coders** (within 0.72 vs 0.94). That is the familiar point that the index partly tracks signal
  strength.
- **Movement.** Ball turning differs by choice from about −6 s. TI neurons here may be partly movement neurons. No running regression
  was done.
- **Gate.** The gate is a shuffle test, not the paper's GLM choice class. A GLM choice-lesion gate would remove pure cue neurons, which
  in a reversal task are exactly the neurons the RNN calls TD.

## Next, if this is worth pursuing
1. Run all 115 PPC sessions (plus V1 / AM / PM / RSC) with the same code; test TD-only across < 0.5 across sessions (Wilcoxon) and
   ask whether the flip scales with rule-following accuracy.
2. Noise-matched comparison with our PPC (match trials per class and gate) before comparing % TI / % TD.
3. Optional GLM refit (their `GLM_Tensorflow_2`) with separate cue and per-rule choice terms, to say what TD neurons are made of.
