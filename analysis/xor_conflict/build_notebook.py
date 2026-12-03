"""Writes analysis/notebooks/TI_TD_XOR_conflict.ipynb (plots and tables only; the numbers come from run.py and summarize.py).

    python -m analysis.xor_conflict.build_notebook      # then execute the notebook in place
"""
import os

import nbformat as nbf

CELLS = [
('md', '''# Do TD neurons labelled in the unisensory tasks carry XOR in the conflict task?

**Summary**

1. **The conflict "XOR" is the stimulus configuration, not a rule × choice conjunction.** With rule, stimulus and choice balanced against each other (4 pairs), rule × choice is at chance (0.53) and the stimulus configuration (visual-left/audio-right vs visual-right/audio-left) is decoded at 0.81. The 0.61 obtained for rule × choice with only rule and choice balanced (9 pairs) is the stimulus leaking in.
2. **The unisensory XOR axis carries over as a stimulus code.** The XOR rule fitted on the unisensory trials, applied unchanged to conflict trials, reads the stimulus configuration at 0.65 (8 of 9 pairs above 0.5, p = 0.008), on error trials as well (0.63), and does not read rule × choice (0.54, n.s.).
3. **TD neurons carry more of that stimulus code than TI or random neurons at equal number, but removing them changes little.** Size-matched subsets: stimulus accuracy TD 0.75, TI 0.67, random 0.70 (TD vs TI p = 0.04, TD vs random p = 0.04); transfer of the unisensory XOR rule TD 0.65, TI 0.56, random 0.58 (p = 0.03, 0.02). Removing every TD neuron lowers stimulus decoding by 0.017 against random removal (n.s.) and rule × choice by 0.011 (8 of 9 pairs, p = 0.10). Removing TI lowers choice across rules by 0.09 (9 of 9) and tends to raise stimulus decoding.
4. **No evidence that TD matter more in conflict than in the unisensory tasks.** With the same labels and the same number of trials, removing TD lowers unisensory XOR by 0.016 and the conflict stimulus code by 0.020; the difference is −0.004 (p = 0.82).

9 session pairs from 3 mice; a Wilcoxon test on 9 pairs cannot go below p = 0.004. Labels rest on about 25 unisensory trials per modality. Code: `analysis/xor_conflict/`. Results doc: `analysis/xor_conflict/README.md`.'''),
('md', '''## Question and method

**Question.** In the unisensory tasks removing TD neurons lowers choice × task XOR. Do the same TD neurons, labelled in the visual-only and audio-only trials, contribute more than TI or random neurons to XOR in the conflict task, and more than they do in the unisensory tasks?

**Data.** The 9 usable priming + conflict pairs of Fig. 6 (same day, same ROIs). Neurons: Choice class in both recordings (698; primary) or in the priming recording only (1,361; robustness). Labels: snCCGP on the priming trials with the Fig. 4 cuts (TI 323, Int 241, TD 134), exactly as in Fig. 6. Response window: `fig3f`, as for the labels.

**Which XOR.** On incongruent trials the audio cue is opposite to the visual cue. Two readouts are kept side by side:
- **rule × choice**: {visual rule-L, audio rule-R} vs {visual rule-R, audio rule-L}, the literal analogue of choice × task;
- **stimulus configuration**: {visual-L + audio-R} vs {visual-R + audio-L}, the two unisensory XOR classes presented together.

Outcome = (rule × choice == stimulus) on every trial, so the two coincide on correct trials and are opposite on error trials.

**Decoding.** The paper's coding-direction rule on balanced cells, 5-fold, 50 trial draws, as in the unisensory XOR analysis. Rule × choice is read with rule and choice balanced; the stimulus with stimulus and choice balanced; the cube balances all three (4 pairs with ≥ 5 trials per corner). Removals are compared with removing the same number of random neurons. Session pair is the unit; marker shape is the mouse.'''),
('code', '''import os, sys, warnings
warnings.filterwarnings('ignore')
ROOT = os.path.abspath(os.path.join(os.getcwd(), '..', '..'))
if ROOT not in sys.path: sys.path.insert(0, ROOT)
from analysis.xor_conflict import lib as L, plots as PL
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from IPython.display import display
PL.style(); PL.SAVED.clear(); R = PL.R
fig_dir = L.FIGURES + '/'          # analysis/xor_conflict/figures/ (SVG, PDF, PNG)
pd.set_option('display.width', 250); pd.set_option('display.max_colwidth', 120); pd.set_option('display.max_rows', 200); pd.set_option('display.float_format', lambda v: f'{v:.4g}')
T = ['name', 'test', 'n', 'mean_a', 'mean_b', 'effect', 'sem', 'p', 'sessions_below', 'per_mouse']
print('reproduction of Fig. 6 (labels: 698 neurons, TI 323, Int 241, TD 134, asserted in run.py); conflict choice decoding of matched subsets:'); display(R('gate'))
print('trials and neurons per pair:'); display(R('trials'))'''),
('md', '''## The raw picture first

**Scatter, left to right.** Each dot is a neuron, coloured by its class. (1) Choice tuning (d′) in the visual-only against the audio-only task: these are the trials the labels come from, so TI on the diagonal and TD off it is by construction. (2) Choice tuning under the visual rule against the audio rule in the conflict task, independent trials: TI neurons keep the same choice tuning under both rules. (3) Stimulus-configuration tuning against rule × choice tuning in conflict. (4) Tuning strength by class, cross-validated so that an untuned neuron gives 0: one marker per pair, stars compare TD with TI.

**Examples.** Two TI and two TD neurons picked by a rule on the unisensory trials only. Mean ± SEM response when the mouse chose left (blue) or right (red), split by task, by rule, and by stimulus configuration.'''),
('code', '''PL.fig_raw('both'); plt.show(); PL.fig_examples('both'); plt.show()
display(R('tests_neurons').query("group == 'both'")[['quantity', 'test', 'n', 'mean_a', 'mean_b', 'effect', 'p', 'sessions_below']])'''),
('md', '''## What the conflict XOR is

**Cube.** Whole group, the 4 pairs in which every corner of rule × stimulus × choice has at least 5 trials. Each dichotomy is decoded with the other variables balanced. If the population carried a rule × choice conjunction it would be above 0.5 here.

**Table.** Whole group, all 9 pairs, each readout against 0.5.'''),
('code', '''PL.fig_cube('both'); plt.show()
display(R('tests_full_vs_chance').query("group == 'both'")[['name', 'n', 'mean', 'sem', 'p', 'sessions_below_0.5', 'per_mouse']])'''),
('md', '''## Removal in the conflict task

Same layout as the Cosyne Fig 3 cells. **Left:** accuracy of the whole group for choice within a rule (open), choice across rules, rule × choice XOR and stimulus configuration. **Right:** change after removing random (gold), TI (blue), Int (grey; as many random Int neurons as the pair has TD neurons) or TD (black) neurons. Stars test each removal against its size-matched random removal. The y-axis is cut at ±0.2.'''),
('code', '''PL.fig_removal('both'); plt.show()
RT = R('tests_removal'); display(RT[(RT.group == 'both') & RT.quantity.isin(['within', 'across', 'rcx', 'stim', 'stim_ob']) & RT.test.isin(['-TD vs -rTD', '-TI vs -rTI', '-IntTD vs -rTD', '-TD vs -TI'])][T])'''),
('md', '''## Size-matched subsets and the graded version

**Subsets.** Accuracy of n = min(n_TI, n_TD) TI, Int, TD or random neurons (median n = 9).

**Terciles.** Every neuron of the lowest, middle and highest third of the pair's priming snCCGP removed in turn, against the same number of random neurons.'''),
('code', '''PL.fig_subsets('both'); plt.show(); PL.fig_terciles('both'); plt.show()
ST = R('tests_subsets'); display(ST[(ST.group == 'both') & ST.quantity.isin(['across', 'rcx', 'stim', 'stim_ob'])][T])
display(RT[(RT.group == 'both') & RT.quantity.isin(['across', 'rcx', 'stim']) & RT.test.str.contains('-T[123] ')][T])'''),
('md', '''## Frozen unisensory XOR decoder

The XOR rule ({visual-L, audio-R} vs {visual-R, audio-L}) is fitted on all unisensory trials and applied unchanged to the conflict recording (each recording z-scored on its own).

**Left, whole group.** Accuracy against the stimulus configuration on all, correct and error incongruent trials; against rule × choice; against the cue side on congruent trials (both cues on one side: one cue from each XOR class, so a pure XOR code predicts 0.5); and the unisensory choice rule on conflict choice as a positive control. Stars: against 0.5.

**Middle and right.** Transfer to the stimulus configuration for size-matched subsets, and the reverse direction (stimulus rule fitted in conflict, tested on unisensory XOR).'''),
('code', '''PL.fig_frozen('both'); plt.show()
display(R('tests_frozen_vs_chance').query("group == 'both' and set == 'full'")[['quantity', 'n', 'mean', 'sem', 'p', 'sessions_below_0.5']])
FT = R('tests_frozen'); display(FT[(FT.group == 'both') & FT.quantity.isin(['uni_xor_to_stim', 'uni_xor_to_rcx', 'uni_xor_to_congruent_side', 'conf_stim_to_uni_xor'])][['quantity', 'test', 'n', 'mean_a', 'mean_b', 'effect', 'p', 'sessions_below']])'''),
('md', '''## More in conflict than in the unisensory tasks?

The two recordings are put on equal terms: labels from one half of the priming trials, unisensory XOR decoded on the other half, and the conflict readouts decoded on the same number of trials per cell (about 5) with the same leave-one-out folds; 20 splits, both directions. Each dot is the change against random removal in one pair; lines join a pair. The last rows of the table test the difference between the conflict and the unisensory effect.

Reference from the 39 long unisensory sessions: removing TD lowers XOR by 0.013.'''),
('code', '''PL.fig_matched('both'); plt.show()
display(R('tests_matched').query("group == 'both'")[['removed', 'test', 'n', 'mean_a', 'mean_b', 'effect', 'p', 'sessions_below']])'''),
('md', '''## Robustness: priming-only choice neurons (1,361), and the pooled population

The same figures and tests for every Choice-class neuron of the priming recording (TI 468, Int 542, TD 351), whether or not it is Choice-class in conflict. The last table pools all pairs into one pseudo-population (5 trials per cell, trials paired at random across pairs; change from the whole population, mean and SD over 50 draws). It is descriptive: the SD over draws is as large as the effects.'''),
('code', '''PL.fig_removal('prim'); plt.show(); PL.fig_subsets('prim'); plt.show(); PL.fig_frozen('prim'); plt.show(); PL.fig_matched('prim'); plt.show()
display(RT[(RT.group == 'prim') & RT.quantity.isin(['across', 'rcx', 'stim', 'stim_ob']) & RT.test.isin(['-TD vs -rTD', '-TI vs -rTI', '-IntTD vs -rTD'])][T])
display(ST[(ST.group == 'prim') & ST.quantity.isin(['rcx', 'stim', 'stim_ob'])][T])
display(R('tests_matched').query("group == 'prim'")[['removed', 'test', 'n', 'effect', 'p', 'sessions_below']])
P = R('pooled'); display(P.pivot(index=['group', 'set'], columns='quantity', values='change_from_full')); display(P.pivot(index=['group', 'set'], columns='quantity', values='sd_change'))'''),
('md', '''## Interpretation

**Do TD neurons contribute more to XOR in conflict?** In direction, yes for the stimulus code; in size, barely. At equal number TD neurons decode the stimulus configuration better than TI or random neurons and carry the unisensory XOR axis into the conflict task better. Removing them from the whole group lowers the stimulus code by 0.02 or less, not significantly in the primary set (significant with outcome balanced in the larger set: −0.023, 8 of 9 pairs). The stimulus code is spread over the group: Int and TI subsets decode it at 0.71 and 0.67.

**There is no rule × choice XOR to contribute to.** Rule × choice is at chance once the stimulus is balanced, the unisensory XOR rule does not transfer to it, and single neurons show no rule × choice tuning in any class. This agrees with the earlier null for rule × choice conjunction neurons.

**Not more than in the unisensory tasks.** The removal effect is the same size in the two recordings on equal terms (−0.016 and −0.020) and the same size as in the 39 long sessions (−0.013).

**TI neurons.** Removing TI lowers choice within and across rules in 9 of 9 pairs and tends to raise stimulus decoding, as in the unisensory data.

**Limits.**
- 9 pairs, 3 mice; KO-6-00 has one pair and the largest effects. Most tests are near the floor of what 9 pairs can show.
- Labels come from about 25 trials per modality; a non-selective neuron is called TD about half the time, which dilutes any TD effect.
- The unisensory XOR axis also separates congruent-left from congruent-right trials (0.59, n.s.; TD subsets 0.63), so part of it is the side of a single cue rather than a true XOR.
- The cube rests on 4 pairs from 2 mice and is descriptive.
- Rule is blocked in time, so rule decoding (0.62) is confounded with drift.'''),
('code', '''print('figures written by this notebook (SVG, PDF, PNG):'); [print('  analysis/xor_conflict/figures/' + f) for f in PL.SAVED];'''),
]

if __name__ == '__main__':
    nb = nbf.v4.new_notebook()
    nb.cells = [nbf.v4.new_markdown_cell(s) if k == 'md' else nbf.v4.new_code_cell(s) for k, s in CELLS]
    nb.metadata['kernelspec'] = dict(display_name='Python 3 (ipykernel)', language='python', name='python3')
    f = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'notebooks', 'TI_TD_XOR_conflict.ipynb'))
    nbf.write(nb, f); print(f)
