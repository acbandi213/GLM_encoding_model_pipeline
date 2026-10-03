"""Write the two notebooks of Items 1-2 into analysis/notebooks/ (then execute them in place with nbconvert).

    python -m analysis.ti_td_profile.build_notebooks

The notebooks read the tables written by run_item1.py / run_item2.py and redraw the figures; they compute nothing heavy.
"""
from __future__ import annotations

import os

import nbformat as nbf

HERE = os.path.dirname(os.path.abspath(__file__))
NB_DIR = os.path.abspath(os.path.join(HERE, '..', 'notebooks'))

SETUP = '''import os, sys, warnings
warnings.filterwarnings('ignore')
ROOT = os.path.abspath(os.path.join(os.getcwd(), '..', '..'))
if ROOT not in sys.path: sys.path.insert(0, ROOT)
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display
from analysis.ti_td_profile.lib import paths as P, plots as PL, profile as PR
PL.style(); PL.SAVED.clear()
pd.set_option('display.width', 250); pd.set_option('display.max_colwidth', 110); pd.set_option('display.float_format', lambda v: f'{v:.4g}')
R = lambda name: pd.read_csv(os.path.join(P.RESULTS, name + '.csv'))'''

# ═══ Item 1 ══════════════════════════════════════════════════════════════════════════════════════════════════════════
ITEM1 = [
('md', '''# What else do TI and TD neurons encode? Item 1 — lesion profile along the snCCGP continuum

**Summary**

1. **Mouse PPC, task / context:** the context lesion share rises as invariance falls (within-session Spearman with snCCGP ρ = −0.13 [−0.17, −0.08], negative in 36 of 39 sessions; TD 0.039 vs TI 0.024 of the full-model FDE, paired Wilcoxon p = 2.5e-8, all 7 mice). It survives without the normalisation (ρ = −0.07 [−0.12, −0.02]) and is carried mostly by the auditory context predictor.
2. **Mouse PPC, stimulus:** the stimulus share rises only weakly (ρ = −0.06 [−0.10, −0.01]; TD 0.031 vs TI 0.025, Wilcoxon p = 9e-4 but the hierarchical-bootstrap CI of the difference includes 0), and the un-normalised ΔFDE shows no relation (ρ = −0.01 [−0.05, +0.03]). The share effect is consistent with the lower FDE of low-snCCGP neurons, not with more cue-related deviance.
3. **Macaque FEF:** no monotonic relation. Target-onset share ρ = −0.05 [−0.12, +0.03]; context share ρ = −0.07 [−0.13, +0.00]; neither differs between TD and TI (p = 0.11, 0.24). Both shares peak near snCCGP = 0.5 and fall towards both tails. The FEF `target` predictor codes target onset only, so it cannot carry cue identity.
4. **Which dominates:** context over stimulus in both species, but both are small next to the choice / direction share (mouse 0.28–0.35, FEF about 0.21) and next to outcome and kinematics in the mouse (0.07–0.09 each).
5. **Shape:** in the mouse the context share falls smoothly with snCCGP above the TD cut and is flat below it; no knee at the cut is established for either share. The stimulus share is a conservative estimate (see Interpretation).'''),
('md', '''## Question

Along the snCCGP continuum of the choice-class (mouse) and direction-class (FEF) neurons, which other task variables account for a neuron's activity in the encoding model, and does cue drive or context rise as task invariance falls?

## Method

Every choice-class (mouse, n = 8,187, 39 sessions, 7 mice) or direction-class (FEF, n = 1,123, 26 sessions, 2 monkeys) neuron has a finite all-trial snCCGP. For each neuron the stored lesion result of the encoding model was used: the full-model fraction of deviance explained (FDE, held-out) and, for each predictor group, ΔFDE = FDE of the full model minus FDE of the model refitted without that group. Nothing was refitted. The **lesion contribution share** of a group is ΔFDE / FDE. Groups were summed into simplified labels (table below); for sums and for all plots and tests each group's ΔFDE was clipped at 0 before summing (the rule the paper uses for its merged lesion classes), and the raw values are kept in `results/item1_neurons_<species>.csv`.

TI and TD are the top and bottom quartiles of the all-trial snCCGP (mouse TI ≥ 0.644, TD ≤ 0.500; FEF TI ≥ 0.570, TD ≤ 0.464); they are tails of a continuous distribution. Item 1 involves no decoder, so the label / decode trial halves do not apply here.

Statistics: session is the unit. The Spearman correlation between snCCGP and a share was computed within each session with at least 10 neurons and summarised across sessions (mean, hierarchical-bootstrap 95% CI resampling animals then sessions, Wilcoxon signed-rank against 0). For the macaque, with two animals, sessions are resampled within monkey. TI and TD session means (sessions with at least 3 neurons in each tail) were compared with a paired Wilcoxon test. Binned means use 20 snCCGP-quantile bins with a hierarchical-bootstrap CI. The choice / direction share is the largest for 99% of neurons by construction of the class and is reported only for reference.

| label | mouse GLM groups | FEF GLM groups |
|---|---|---|
| stimulus | `visual_stim` + `audio_stim` (signed by stimulus identity / side) | `target` (target-onset kernels; no location) |
| task / context | `visual_context` + `audio_context` (modality on, position-locked) | `context` (task indicator: constant, × target onset, × movement onset) |
| outcome | `outcome` | `reward` |
| kinematics | `velocity` + `position_only` | `eye_position` + `eye_velocity` |
| events | — (`turn_onset` is choice-specific and belongs to the choice class) | `movement` + `go` + `catchup_saccade` |
| choice / direction | `choice_spatial` + `turn_onset` | `direction_shared` + `direction_diff` + `sustained_direction` + `catchup_direction` |'''),
('code', SETUP + '''
DD = {t: R(f'item1_neurons_{t}') for t in P.SPECIES}
RHO, TT, TTS, KNEE, SEC, SECT, MOD, MODC, CNT = (R('item1_' + k) for k in ('spearman', 'ti_td_tests', 'ti_td_sessions', 'knee', 'second_largest', 'second_largest_tests', 'modality', 'modality_classes', 'counts'))
display(CNT)'''),
('md', '''## Lesion share against snCCGP

Light points are neurons; filled points are means in 20 snCCGP-quantile bins with 95% CIs; the line is a LOWESS fit. The grey vertical line is chance (0.5); dashed lines are the TD cut (black) and the TI cut (blue). In the mouse the TD cut is at chance. ρ in each title is the mean within-session Spearman correlation with its hierarchical-bootstrap CI. Kinematics is the supplementary panel.'''),
('code', '''fig, _ = PL.fig_share_grid(DD, RHO); plt.show()'''),
('code', '''fig, _ = PL.fig_share_grid(DD, RHO, labels=['stimulus'], name='item1_stimulus_share_vs_snccgp'); plt.show()'''),
('md', '''### Un-normalised ΔFDE against snCCGP

Mouse: ΔFDE of the visual and audio groups summed (`visual_stim` + `visual_context` + `audio_stim` + `audio_context`, the paper's Visual + Audio lesion classes). FEF: ΔFDE of the `context` group. Not divided by the full-model FDE.'''),
('code', '''fig, _ = PL.fig_dfde(DD, RHO); plt.show()'''),
('md', '''### Within-session Spearman correlation, snCCGP vs share

`rho_mean`, CI and `p` refer to the share. `abs_*` is the same correlation computed on the un-normalised ΔFDE, and the row `fde` is the correlation of snCCGP with the full-model FDE itself: full-model FDE rises with snCCGP, so a share can rise at low snCCGP because its denominator is smaller. `per_animal` gives the mean within-session ρ of each animal.'''),
('code', '''cols = ['tag', 'label', 'n_sessions', 'n_neurons', 'rho_mean', 'ci_lo', 'ci_hi', 'p', 'frac_sessions_pos', 'rho_pooled_demeaned', 'abs_rho_mean', 'abs_ci_lo', 'abs_ci_hi', 'abs_p', 'per_animal']
display(RHO[cols])'''),
('md', '''## TI vs TD

Bars are the mean over sessions of the session mean share (TI blue, TD black), red error bars are hierarchical-bootstrap 95% CIs, grey lines are sessions, p is the paired Wilcoxon test across sessions.'''),
('code', '''fig, _ = PL.fig_ti_td_bars(TTS, TT); plt.show()
display(TT[['tag', 'label', 'n', 'mean_a', 'mean_b', 'mean_Int', 'effect', 'ci_lo', 'ci_hi', 'p', 'frac_sessions', 'n_animals', 'per_animal']].rename(columns={'mean_a': 'TD', 'mean_b': 'TI', 'effect': 'TD − TI', 'frac_sessions': 'frac sessions TD > TI'}))'''),
('md', '''## Largest share after choice

For each neuron, the label with the largest clipped share other than choice / direction. The table tests, across sessions, whether the fraction of neurons with a given second label differs between TD and TI.'''),
('code', '''fig, _ = PL.fig_second_largest(SEC); plt.show()
display(SEC); display(SECT[['tag', 'second', 'n', 'mean_a', 'mean_b', 'effect', 'ci_lo', 'ci_hi', 'p']].rename(columns={'mean_a': 'TD', 'mean_b': 'TI'}))'''),
('md', '''## Shape: smooth or a knee at the TD cut?

Continuous two-segment regression of the share on snCCGP with the knot at the TD cut and session fixed effects; slopes below and above the knot with hierarchical-bootstrap CIs. A knee appears as different slopes on the two sides; a smooth relation as equal slopes.'''),
('code', '''display(KNEE)'''),
('md', '''## Mouse: stimulus share by modality

Left: visual against auditory stimulus share, one point per neuron. Right: for neurons with a stimulus share above 0.02, the fraction of that share held by the larger modality (0.5 = evenly split, 1 = one modality only).'''),
('code', '''fig, _ = PL.fig_modality(DD['mouse']); plt.show()
display(MOD[['quantity', 'n', 'mean_a', 'mean_b', 'mean_Int', 'effect', 'ci_lo', 'ci_hi', 'p']].rename(columns={'mean_a': 'TD', 'mean_b': 'TI'})); display(MODC)'''),
('md', '''## Interpretation

**Does cue drive (stimulus share) rise as invariance falls?** Weakly in the mouse and not robustly. The share correlates with snCCGP at ρ = −0.06 [−0.10, −0.01] and is 0.031 in TD against 0.025 in TI neurons (higher in TD in 73% of sessions, Wilcoxon p = 9e-4), but the animal-level bootstrap CI of the difference includes 0 (two of seven mice show no difference), and the un-normalised ΔFDE is unrelated to snCCGP (ρ = −0.01). Because full-model FDE rises with snCCGP (ρ = +0.26), the share result is consistent with the same absolute stimulus-related deviance over a smaller total. In FEF the `target` predictor codes target onset only, so its share is not a measure of cue identity; it shows no monotonic relation (ρ = −0.05 [−0.12, +0.03]) and no TI–TD difference.

**Does the context share?** Yes in the mouse: ρ = −0.13 [−0.17, −0.08], negative in 36 of 39 sessions and in all seven mice; TD 0.039 vs TI 0.024 (higher in TD in 92% of sessions); present in the un-normalised ΔFDE as well (ρ = −0.07 [−0.12, −0.02]). The auditory context predictor carries most of it (ρ = −0.11) and the visual one little (ρ = −0.04). Context is also the largest non-choice label for 17% of TD against 8% of TI neurons. In the mouse GLM the context predictors are active whenever a stimulus of that modality is on, so this term is equally "task" and "a cue of this modality is present, whatever its identity". In FEF the context share is not monotonic in snCCGP (ρ = −0.07 [−0.13, +0.00]; TD 0.050 vs TI 0.045, p = 0.24) and is highest for intermediate neurons (0.062).

**Which dominates?** Context over stimulus in both species (mouse TD 0.039 vs 0.031; FEF 0.050 vs 0.012), and only context shows a relation with snCCGP that survives the checks. Both are small: the choice share is 0.28–0.35 in the mouse, and outcome and kinematics are each 0.07–0.09 and do not rise towards TD.

**Conservative estimate.** On correct trials stimulus and choice are the same vector in the mouse task, so the deviance they share is assigned to neither by a lesion; a ΔFDE counts only what the group explains uniquely (in effect, on error trials for stimulus against choice). The stimulus share is therefore a lower bound on cue-related activity, and a null for it does not rule out cue drive.

**Smooth or a knee?** Mouse context: the share falls with snCCGP above the TD cut (slope −0.065 [−0.12, −0.05]) and is flat below it (−0.02 [−0.09, +0.04]); the difference in slopes is not distinguishable from 0, so this is a graded rise across the continuum that saturates at chance, not a step at the cut. Mouse stimulus: the slope is steeper below the cut (−0.12 [−0.20, −0.01]) than above (−0.02 [−0.04, +0.01]), but the CI of the difference includes 0, and few neurons lie far below chance. FEF: slopes have opposite signs on the two sides of the TD cut (context +0.13 below, −0.10 above), which describes a peak near chance, where direction tuning in at least one task is weakest, and not a knee.

**Mouse modality.** Among neurons with a stimulus share above 0.02, about 89% of the share sits in one modality, in TI (0.88), intermediate (0.89) and TD (0.89) neurons alike (p = 0.81). The stimulus share is concentrated in one modality for most neurons, and TD neurons are not different in this respect. A larger fraction of TD neurons has a stimulus share above 0.02 (41% vs 31% of TI).'''),
('code', '''print('figures written by this notebook:'); [print('  ' + os.path.relpath(f, ROOT)) for f in PL.SAVED];'''),
]

# ═══ Item 2 ══════════════════════════════════════════════════════════════════════════════════════════════════════════
ITEM2 = [
('md', '''# What else do TI and TD neurons encode? Item 2 — task identity from small groups of neurons

**Summary**

1. **Mouse, pre-stimulus window (primary):** task identity is decodable from 10 neurons of any group at 0.56–0.58 (chance 0.5). TD groups (0.578) do not differ from tuning-matched neurons (0.572; Δ = +0.006 [−0.002, +0.017], p = 0.14); TI groups are slightly lower (0.562; TI vs TD Δ = −0.016 [−0.029, −0.001], p = 0.003).
2. **Mouse, decode window (cue on):** TD groups carry more task information than tuning-matched neurons (n = 10: 0.674 vs 0.641, Δ = +0.033 [+0.017, +0.047], p < 1e-6, 32 of 35 sessions) and TI groups less than random (0.612 vs 0.651). The TD advantage is five times larger with the cue on than before it.
3. **Macaque FEF:** task is strongly decodable from every group in both windows (n = 10: 0.72–0.77 pre-stimulus, 0.82–0.89 around movement). TD groups do not exceed tuning-matched neurons (pre-stimulus Δ = +0.017, p = 0.23; movement window Δ = −0.047, p = 0.05). Only 12 sessions, all Monkey S, have 10 TI and 10 TD neurons.
4. **TI groups are not task-blind** in either species or window, but they carry less task information than neurons matched in tuning strength (mouse pre-stimulus −0.017, decode −0.091; FEF −0.052, −0.046).
5. **Continuum:** single-neuron task accuracy falls with snCCGP in the mouse (ρ = −0.07 decode, −0.04 pre-stimulus, both p ≤ 0.001) and is unrelated to it in FEF. **The drift control for blocked tasks is pending**; pre-stimulus task decoding cannot yet be separated from time in session.'''),
('md', '''## Question

Do small groups of TD neurons carry more information about task identity than tuning-matched neurons, do TI groups carry any, and does the answer differ before the cue and with the cue on?

## Method

Per session and for each of the paper's 10 interleaved trial splits, in both directions, snCCGP, the TI / TD labels (pooled quartiles of that half) and tuning strength (mean over the two tasks of |d′| for choice) were computed on the label half; every decoder was trained and tested on the other half. n = 5 and n = 10 neurons were drawn 100 times per split and direction from each of: TI, TD, random (whole choice / direction class), and tuning-matched random (for each drawn TI or TD neuron its nearest neighbour in label-half tuning strength among class neurons outside that tail, without replacement). Because nearest-neighbour matching cannot match the strongly tuned TI neurons, a caliper version (pairs within 0.1 d′) is reported in the tables.

Task identity (mouse: visual vs audio; FEF: saccade vs pursuit) was decoded with the pipeline's linear decoder (difference of class means, unit norm, midpoint threshold; no regularisation), 5-fold stratified cross-validation, features z-scored over all decode-half trials. For each neuron draw, trials were subsampled to the same number in each task × choice cell, so choice cannot contribute. Accuracy is averaged over draws, splits and directions per session; session is the unit of every test (paired Wilcoxon; hierarchical-bootstrap CI of the mean difference).

Windows: the **decode window** (mouse: the pipeline's `fig3f` window, trial frames 0–60 and 75–120, cue on; FEF: ±50 ms around movement onset) and the **pre-stimulus window** (mouse: trial start to stimulus onset, raw dF/F, median 0.67 s; FEF: −100 to 0 ms before target onset). The pre-stimulus window is the primary mouse result. A mouse sensitivity window (−1 to 0 s before stimulus onset) is in the tables.

Sessions enter when the label half holds at least n TI and n TD neurons and the decode half at least 8 trials per task × choice cell: mouse 35 sessions at both sizes; FEF 18 (n = 5) and 12 (n = 10).

The label-free version uses the same rule with one neuron as the only feature, for every class neuron (20 balanced trial draws per split and direction).

**Pending:** the drift control for blocked tasks (task vs time in session) is not run here. The number of task blocks per session is in `results/block_structure.csv` and in `item2_sessions.csv`: 20 of 39 mouse sessions and 2 of 26 FEF sessions have at least two blocks of each task; the other FEF sessions are one saccade block followed by one pursuit block.'''),
('code', SETUP + '''
M, T, MQ, RHO, CLS, BL = (R(k) for k in ('item2_sessions', 'item2_tests', 'item2_match_quality', 'item2_spearman', 'item2_single_neuron_classes', 'block_structure'))
NN = pd.concat([R(f'item2_neurons_{t}') for t in P.SPECIES], ignore_index=True)
SETS = ['TI', 'matchTI', 'random', 'matchTD', 'TD']
display(M[M.set.isin(SETS)].groupby(['tag', 'window', 'n', 'set']).acc_task.mean().unstack('set')[SETS].round(3))'''),
('md', '''## Task accuracy by group

Points are means over sessions with hierarchical-bootstrap 95% CIs; grey lines are sessions; the dotted line is chance.'''),
('code', '''fig, _ = PL.fig_groups_show(M); plt.show()'''),
('code', '''fig, _ = PL.fig_groups(M); plt.show()'''),
('md', '''### Results table

`mean_a` and `mean_b` are the session means of the first and second group of each test; `effect` is their mean paired difference with its hierarchical-bootstrap CI; `p` is the paired Wilcoxon test; `per_animal` gives the mean difference per animal.'''),
('code', '''main = ['TD vs tuning-matched', 'TI vs tuning-matched', 'TI vs TD']
cols = ['tag', 'window', 'size', 'test', 'n', 'mean_a', 'mean_b', 'effect', 'ci_lo', 'ci_hi', 'p', 'frac_sessions', 'n_animals', 'per_animal']
display(T[T.test.isin(main) & T.window.isin(['prestim', 'decode'])][cols])
print('secondary: caliper-matched pairs, comparisons with random, and the mouse −1..0 s window')
display(T[~T.test.isin(main) & ~T.test.str.contains('chance') | ((T.window == 'prestim_1s') & T.test.isin(main))][cols[:-1]])
print('tuning match quality (standardised difference in label-half tuning strength)'); display(MQ)'''),
('md', '''## Single-neuron task accuracy along the snCCGP continuum

Task accuracy of each class neuron on the decode half (mean over splits and directions) against its all-trial snCCGP; layout as in Item 1. ρ is the within-session Spearman correlation between label-half snCCGP and decode-half task accuracy, computed per split and direction and averaged per session. `rho_partial_strength` partials out label-half tuning strength.'''),
('code', '''fig, _ = PL.fig_single_neuron(NN, RHO); plt.show()
display(RHO); display(CLS[['tag', 'window', 'n', 'mean_a', 'mean_b', 'mean_Int', 'effect', 'ci_lo', 'ci_hi', 'p', 'per_animal']].rename(columns={'mean_a': 'TD', 'mean_b': 'TI'}))'''),
('code', '''display(BL.groupby('tag').agg(sessions=('sid', 'size'), sessions_with_repeated_blocks=('repeated_blocks', 'sum'), median_task_blocks=('n_task_blocks', 'median')))'''),
('md', '''## Interpretation

**Do small TD groups carry more task information than tuning-matched neurons?** In the mouse with the cue on, yes: 0.674 vs 0.641 at n = 10 (Δ = +0.033 [+0.017, +0.047], p < 1e-6) and 0.627 vs 0.602 at n = 5, with the same result for caliper-matched pairs. Before the cue the difference is +0.006 [−0.002, +0.017] (p = 0.14) at n = 10 and +0.005 (p = 0.13) at n = 5: not established. In FEF, TD groups do not exceed tuning-matched neurons in either window (pre-stimulus +0.017 [−0.005, +0.041], p = 0.23; movement window −0.047 [−0.086, −0.011], p = 0.05, the opposite sign).

**Do TI groups carry any?** Yes. TI groups are above chance in every species, window and size (mouse pre-stimulus 0.562, decode 0.612; FEF 0.717 and 0.842 at n = 10), in line with the earlier finding that task is decodable from TI subsets. They carry less than neurons matched in tuning strength (mouse −0.017 pre-stimulus and −0.091 decode; FEF −0.052 and −0.046), also with caliper-matched pairs, and in the mouse less than random class neurons. Nearest-neighbour matching leaves TI neurons more strongly tuned than their controls (standardised difference about 1), so the caliper rows are the fairer TI comparison.

**Do the two windows differ, and what does that mean?** In the mouse the TD advantage over matched neurons is about five times larger with the cue on (+0.033) than before it (+0.006), and the single-neuron relation with snCCGP is also stronger (ρ = −0.07 vs −0.04). With the cue on, task identity and cue modality are the same variable, so the additional task information in TD neurons in the decode window is consistent with a modality-specific cue response and cannot be attributed to context. The small pre-stimulus effect is the only part that could reflect context held before the cue, and it is not established here. In FEF the two windows agree in showing no TD advantage; task information is high in all groups before the target appears.

**Continuum.** In the mouse, single-neuron task accuracy falls with snCCGP in both windows (ρ = −0.07 [−0.09, −0.03] decode; −0.04 [−0.06, −0.01] pre-stimulus) and the relation holds when tuning strength is partialled out. In FEF it is unrelated to snCCGP (decode +0.06 [+0.00, +0.11], which vanishes when tuning strength is partialled out; pre-stimulus 0.00).

**Caveats.** The drift control is pending: tasks are blocked, so any slow change over the session decodes as "task". This applies with most force to the pre-stimulus results (raw dF/F in the mouse; one saccade block followed by one pursuit block in 24 of 26 FEF sessions) and to the high FEF accuracies in general. FEF at n = 10 rests on 12 sessions from Monkey S only. In the mouse pre-stimulus window, upcoming choice is decodable slightly above chance from the same tensors (0.53–0.55), which indicates carry-over from the previous trial in that window; trials are balanced for choice within task, so this does not enter the task accuracies.'''),
('code', '''print('figures written by this notebook:'); [print('  ' + os.path.relpath(f, ROOT)) for f in PL.SAVED];'''),
]


def write(name, cells):
    nb = nbf.v4.new_notebook()
    nb.cells = [nbf.v4.new_markdown_cell(s) if k == 'md' else nbf.v4.new_code_cell(s) for k, s in cells]
    nb.metadata['kernelspec'] = dict(display_name='Python 3 (ipykernel)', language='python', name='python3')
    f = os.path.join(NB_DIR, name)
    nbf.write(nb, f)
    return f


if __name__ == '__main__':
    print(write('TI_TD_lesion_profile.ipynb', ITEM1))
    print(write('TI_TD_task_decoding.ipynb', ITEM2))
