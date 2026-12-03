# Do TD neurons labelled in the unisensory tasks carry XOR in the conflict task?

Mouse PPC, 9 priming + conflict session pairs, 3 mice. Run 2026-10-08.
Notebook: `analysis/notebooks/TI_TD_XOR_conflict.ipynb`. Tables: `results/` (tests in `results/tests_*.csv`). Figures: `figures/` (SVG, PDF, PNG).

## Result

1. **The conflict "XOR" is the stimulus configuration, not a rule × choice conjunction.** With rule, stimulus and choice balanced against each other (4 pairs), rule × choice is at chance (0.53) and the stimulus configuration (visual-left/audio-right vs visual-right/audio-left) is decoded at 0.81. The 0.61 obtained for rule × choice with only rule and choice balanced (9 pairs) is the stimulus leaking in.
2. **The unisensory XOR axis carries over as a stimulus code.** The XOR rule fitted on the unisensory trials, applied unchanged to conflict trials, reads the stimulus configuration at 0.65 (8 of 9 pairs above 0.5, p = 0.008), on error trials as well (0.63), and does not read rule × choice (0.54, n.s.).
3. **TD neurons carry more of that stimulus code than TI or random neurons at equal number, but removing them changes little.** Size-matched subsets: stimulus accuracy TD 0.75, TI 0.67, random 0.70 (TD vs TI p = 0.04, TD vs random p = 0.04); transfer of the unisensory XOR rule TD 0.65, TI 0.56, random 0.58 (p = 0.03, 0.02). Removing every TD neuron lowers stimulus decoding by 0.017 against random removal (n.s.) and rule × choice by 0.011 (8 of 9 pairs, p = 0.10). Removing TI lowers choice across rules by 0.09 (9 of 9) and tends to raise stimulus decoding.
4. **No evidence that TD matter more in conflict than in the unisensory tasks.** With the same labels and the same number of trials, removing TD lowers unisensory XOR by 0.016 and the conflict stimulus code by 0.020; the difference is −0.004 (p = 0.82).

9 session pairs from 3 mice; a Wilcoxon test on 9 pairs cannot go below p = 0.004. Labels rest on about 25 unisensory trials per modality. Code: `analysis/xor_conflict/`. Results doc: `analysis/xor_conflict/README.md`.

![removal](figures/removal_conflict_both.png)
![cube](figures/cube_both.png)
![frozen](figures/frozen_both.png)
![subsets](figures/subsets_conflict_both.png)
![matched](figures/matched_uni_vs_conflict_both.png)
![raw](figures/fig0_raw_tuning_both.png)

## Method

**Question.** In the unisensory tasks removing TD neurons lowers choice × task XOR. Do the same TD neurons, labelled in the visual-only and audio-only trials, contribute more than TI or random neurons to XOR in the conflict task, and more than they do in the unisensory tasks?

**Data.** The 9 usable priming + conflict pairs of Fig. 6 (same day, same ROIs). Neurons: Choice class in both recordings (698; primary) or in the priming recording only (1,361; robustness). Labels: snCCGP on the priming trials with the Fig. 4 cuts (TI 323, Int 241, TD 134), exactly as in Fig. 6. Response window: `fig3f`, as for the labels.

**Which XOR.** On incongruent trials the audio cue is opposite to the visual cue. Two readouts are kept side by side:
- **rule × choice**: {visual rule-L, audio rule-R} vs {visual rule-R, audio rule-L}, the literal analogue of choice × task;
- **stimulus configuration**: {visual-L + audio-R} vs {visual-R + audio-L}, the two unisensory XOR classes presented together.

Outcome = (rule × choice == stimulus) on every trial, so the two coincide on correct trials and are opposite on error trials.

**Decoding.** The paper's coding-direction rule on balanced cells, 5-fold, 50 trial draws, as in the unisensory XOR analysis. Rule × choice is read with rule and choice balanced; the stimulus with stimulus and choice balanced; the cube balances all three (4 pairs with ≥ 5 trials per corner). Removals are compared with removing the same number of random neurons. Session pair is the unit; marker shape is the mouse.

## Interpretation

**Do TD neurons contribute more to XOR in conflict?** In direction, yes for the stimulus code; in size, barely. At equal number TD neurons decode the stimulus configuration better than TI or random neurons and carry the unisensory XOR axis into the conflict task better. Removing them from the whole group lowers the stimulus code by 0.02 or less, not significantly in the primary set (significant with outcome balanced in the larger set: −0.023, 8 of 9 pairs). The stimulus code is spread over the group: Int and TI subsets decode it at 0.71 and 0.67.

**There is no rule × choice XOR to contribute to.** Rule × choice is at chance once the stimulus is balanced, the unisensory XOR rule does not transfer to it, and single neurons show no rule × choice tuning in any class. This agrees with the earlier null for rule × choice conjunction neurons.

**Not more than in the unisensory tasks.** The removal effect is the same size in the two recordings on equal terms (−0.016 and −0.020) and the same size as in the 39 long sessions (−0.013).

**TI neurons.** Removing TI lowers choice within and across rules in 9 of 9 pairs and tends to raise stimulus decoding, as in the unisensory data.

**Limits.**
- 9 pairs, 3 mice; KO-6-00 has one pair and the largest effects. Most tests are near the floor of what 9 pairs can show.
- Labels come from about 25 trials per modality; a non-selective neuron is called TD about half the time, which dilutes any TD effect.
- The unisensory XOR axis also separates congruent-left from congruent-right trials (0.59, n.s.; TD subsets 0.63), so part of it is the side of a single cue rather than a true XOR.
- The cube rests on 4 pairs from 2 mice and is descriptive.
- Rule is blocked in time, so rule decoding (0.62) is confounded with drift.

## Traps

- A stimulus × (rule × choice) design leaves choice unbalanced, and choice is decoded at 0.94: rule × choice then reads 0.65 instead of 0.53. Read rule × choice with rule and choice balanced, the stimulus with stimulus and choice balanced, and use the cube for the clean statement.
- Priming accuracy is 0.5 to 0.6 in six of the nine pairs, so unisensory "choice" is not the cue side there.
- The class difference in unisensory XOR tuning (TD 0.32 vs TI 0.06) is circular: the labels come from the same trials.

## Reproduce

```
python -m analysis.xor_conflict.run              # 40 s
python -m analysis.xor_conflict.summarize
python -m analysis.xor_conflict.build_notebook   # then execute the notebook in place
```

Input: `_ti_td_snccgp_conflict_cache/pairs_epochs.pkl` on the data volume (the Fig. 6 cache). `lib.gate` asserts the Fig. 6 neuron and class counts.
