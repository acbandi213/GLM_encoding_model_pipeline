"""Write analysis/notebooks/TI_TD_error_trials.ipynb (reads results/, redraws the figures).   python -m analysis.error_trials.build_notebook"""
from __future__ import annotations

import os

import nbformat as nbf

SETUP = '''import os, sys, warnings
warnings.filterwarnings('ignore')
ROOT = os.path.abspath(os.path.join(os.getcwd(), '..', '..'))
if ROOT not in sys.path: sys.path.insert(0, ROOT)
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from IPython.display import display
from analysis.error_trials.lib import paths as P, plots as PL
PL.style(); PL.SAVED.clear()
pd.set_option('display.width', 250); pd.set_option('display.max_colwidth', 150); pd.set_option('display.float_format', lambda v: f'{v:.4g}')
R = lambda name: pd.read_csv(os.path.join(P.RESULTS, name + '.csv'))
A = R('accuracies'); MAIN = ['TI: error vs correct accuracy', 'TD: error vs correct accuracy', 'TD: error accuracy vs 0.5', 'TI: error accuracy vs 0.5',
    'TD vs matched-to-TD, error accuracy', 'TI vs matched-to-TI, error accuracy', 'TI vs TD, error accuracy', 'TI vs TD, action index (per session)', 'TD vs matched-to-TD, action index (per session)']
TC = ['task', 'test', 'n', 'mean_a', 'mean_b', 'effect', 'ci_lo', 'ci_hi', 'p', 'frac_sessions', 'n_animals', 'per_animal']
tt = lambda T: T[T.test.isin(MAIN)][TC]'''

CELLS = [
('md', '''# Do TI neurons encode the action and TD neurons the cue? Train on correct trials, test on error trials

**Summary**

1. **TI neurons follow the turn.** A turn decoder trained on correct trials reads TI neurons at 0.933 on held-out correct trials and 0.868 on error trials (action index 0.85 [0.71, 0.94], 28 sessions, mean of tasks); above 0.5 in every session. Per neuron, the action index is +0.80 in the TI tail.
2. **TD neurons follow neither the turn nor the cue.** The TD reader falls from 0.718 on correct trials to 0.558 on error trials (action index 0.27 [−0.08, 0.50]): 0.490 in the visual task (p = 0.82 against 0.5) and 0.587 in the audio task (p = 0.04; CI includes 0.5). It is never reliably below 0.5, so a purely cue-driven account is not supported. Per neuron the TD tail sits at 0 (−0.01; visual −0.14, audio +0.04).
3. **The TD loss is larger than weak tuning explains.** Tuning-matched neurons keep 0.641 on error trials (index 0.56); TD is lower in 28 of 28 sessions (−0.082 [−0.105, −0.055]). TD activity therefore carries a cue-side component that matched neurons lack, mixed with a turn component of about equal weight.
4. **Lapse cannot be fully excluded.** TI accuracy is 0.065 lower on error than on correct trials (p = 2e-4), and every reader drops. The test is somewhat weaker than planned, but TI keeps 85% of its margin while TD keeps 27%.
5. **FEF analog:** trained on saccades and tested on pursuit, TI readers keep 0.37 of their margin, TD readers go below chance (pursuit accuracy 0.368, retained −0.33), and tuning-matched-to-TD neurons keep 0.28. Disagreement between TI and TD readers predicts errors, but no more than with the tuning-matched reader. Mice run faster on error trials; with speed-matched correct trials the accuracies are unchanged on the 15 sessions that can be matched.'''),
('md', '''## Question

On error trials the cue side and the turn differ. Does activity in TI neurons follow the turn, and does activity in TD neurons follow the cue side, the turn, or neither?

## Methods

**Trials and labels.** Mouse PPC, 39 sessions, 7 mice. Per trial: task (visual / audio), turn (left / right), outcome; cue side equals the turn on correct trials and the opposite side on error trials (no timeouts among pipeline trials). TI and TD are the top and bottom quartiles of snCCGP; snCCGP, the classes and tuning strength are computed on the label half of each of the paper's 10 interleaved trial splits, in both directions, and every decoder is trained and tested on the other half. Decode window: the pipeline's `fig3f` window (the one that produced the labels).

**Readers.** TI, TD, random choice-class neurons, tuning-matched random to TI and to TD (nearest neighbour without replacement on label-half mean |d′|), all with n = min(n_TI, n_TD) ≥ 6 neurons per session, 50 draws; and all choice neurons.

**Phase 2, within task.** For task X, correct trials of the decode half were subsampled to equal numbers of left and right turns (20 subsamples per draw). Correct-trial accuracy: 5-fold cross-validation inside the subsample. Error-trial accuracy: the decoder fitted on the whole subsample applied to every error trial of X, scored against the turn; accuracy against the cue is 1 − this value. Decoder: the pipeline's coding-direction rule (difference of class means, midpoint threshold, no regularisation), features z-scored within task. Each trial's predictions were pooled over splits and directions, and a session × task accuracy is the mean of the two turn sides (balanced). A session × task enters with at least 5 error trials on each turn side: 17 sessions (visual), 21 (audio), 28 with at least one task. Action index = (accuracy on error trials − 0.5) / (accuracy on correct trials − 0.5); reported as the index of the session means with a hierarchical-bootstrap CI (mice, then sessions), next to both accuracies.

**Phase 3, across task.** The decoder fitted on correct trials of task X applied to the correct and the error trials of task Y.

**Phase 4, per neuron.** In each decode half and task, turn selectivity (mean right − mean left, z-scored activity) on correct and on error trials; index = selectivity on errors × sign(selectivity on correct) / |selectivity on correct|, clipped to [−2, 2], for halves with at least 3 error trials per turn side.

**Phase 5, FEF.** Direction (hemifield) reader trained on saccade-task trials, tested on held-out saccade trials and on pursuit trials; retained fraction = (pursuit − 0.5) / (saccade − 0.5).

**Statistics.** Session is the unit; paired Wilcoxon signed-rank tests; hierarchical-bootstrap 95% CIs; per-mouse means in every table (`per_animal`).'''),
('code', SETUP + '''
inv = R('inventory_trials'); display(inv.groupby('task').agg(sessions=('sid', 'size'), median_errors=('n_error', 'median'), lt20_errors=('flag_lt20_errors', 'sum'), enter=('enters', 'sum')))'''),
('md', '''## Phase 2 — within task: correct vs error trials

(a) Turn accuracy of each reader on held-out correct trials (open) and on error trials (filled); grey lines are sessions, error bars hierarchical-bootstrap 95% CIs, dotted line chance. TI and TD are shown side by side in every panel (lapse control).'''),
('code', '''PL.fig_acc(A); plt.show()'''),
('md', '''(b) Action index per reader (+1: follows the turn; −1: follows the cue; 0: neither). Large points: index of the session means with its CI; small points: sessions.'''),
('code', '''I = R('index_within'); PL.fig_index(I, A); plt.show(); display(I)'''),
('code', '''display(tt(R('tests_within')))'''),
('md', '''## Phase 3 — across task

Decoder trained on correct trials of one task, tested on correct (open) and error (filled) trials of the other; `task` is the task of the test trials.'''),
('code', '''PL.fig_acc(A, 'across', ('visual', 'audio', 'mean'), 'c_across_task'); plt.show()
display(R('index_across')); display(tt(R('tests_across')))'''),
('md', '''## Phase 4 — per neuron, along the snCCGP continuum

(d) Per-neuron action index against the all-trial snCCGP: 20 quantile bins with 95% CIs and a LOWESS line; dashed lines are the TD (black) and TI (blue) cuts. ρ is the within-session Spearman correlation between label-half snCCGP and the decode-half index.'''),
('code', '''PL.fig_neuron(R('neurons'), R('neuron_spearman')); plt.show()
display(R('neuron_spearman')); display(R('neuron_class_tests')[['task', 'test', 'n', 'mean_a', 'mean_b', 'effect', 'ci_lo', 'ci_hi', 'p', 'per_animal']])'''),
('md', '''## Controls

**1. Lapse.** Shown in (a): all readers fall on error trials; TI by 0.065, TD by 0.160.

**2. Trials since the last task switch.** Error and correct trials do not differ in trials-since-switch (34.2 vs 32.6, p = 0.18). Correct trials resampled to the error trials' distribution (10 bins): fewer sessions pass (15), same pattern.

**3. Running speed.** Mean speed in the decode window is higher on error than on correct trials (69.8 vs 66.4, +3.4 [+1.8, +5.5], p < 1e-4, 31 of 39 sessions), so Phase 2 was repeated with correct trials resampled to the error trials' speed distribution (10 bins). Only 15 sessions can be matched (5 visual, 13 audio). On those sessions the speed-matched accuracies on error trials (TI 0.825, TD 0.590, matched-to-TD 0.636) equal the unmatched ones (0.831, 0.595, 0.657). TD stays below matched-to-TD in accuracy (−0.046, p = 1e-4), but in this mostly-audio subset the action indices of TD and matched-to-TD no longer differ (0.56 vs 0.67, p = 0.68; unmatched 0.44 vs 0.62, p = 0.11).

**4. Labels from correct trials only** (same numeric cuts).'''),
('code', '''print('control 2: correct trials matched to the error trials in trials since switch'); display(R('index_within_switch').query("task == 'mean'")); display(tt(R('tests_within_switch')).query("task == 'mean'"))
print('control 3: speed-matched correct trials (15 sessions)'); display(R('speed_test').drop(columns='per_animal')); display(R('index_within_speed').query("task == 'mean'")); display(tt(R('tests_within_speed')).query("task == 'mean'"))
print('         the same sessions without speed matching'); display(R('index_within_speed_subset_unmatched').query("task == 'mean'"))
print('control 4: TI / TD defined on correct trials of the label half'); display(R('index_within_correct_labels').query("task == 'mean'")); display(tt(R('tests_within_correct_labels')).query("task == 'mean'"))'''),
('md', '''**5. Does disagreement between the TI and TD readers predict an error?** (e) Left: P(error) on trials where the two readers agree or disagree, with the TD reader (black) and with the tuning-matched-to-TD reader in its place (grey). Right: mean difference with TD predictions shuffled within session and task. The logistic regression uses session fixed effects (not a random effect).'''),
('code', '''PL.fig_disagree(R('disagreement_sessions'), R('disagreement'), np.load(os.path.join(P.RESULTS, 'disagreement_null.npy'))); plt.show()
display(R('disagreement').drop(columns='per_animal').T)'''),
('md', '''## Phase 5 — FEF analog

(f) Direction reader trained on saccade trials: accuracy on held-out saccade trials (open) and on pursuit trials (filled), and the retained fraction. 17 sessions (15 Monkey S, 2 Monkey Y).'''),
('code', '''PL.fig_fef(R('fef_sessions'), R('fef_index')); plt.show()
display(R('fef_index')); display(R('fef_tests')[['test', 'n', 'mean_a', 'mean_b', 'effect', 'ci_lo', 'ci_hi', 'p', 'per_animal']])'''),
('md', '''## Interpretation

**Do TI neurons encode the action?** Yes, with a caveat. On error trials the TI reader predicts the turn at 0.868 (0.845 visual, 0.863 audio), above 0.5 in every session, and keeps 85% of its correct-trial margin (index 0.85 [0.71, 0.94]). It also follows the turn across tasks (0.876 on error trials of the other task; index 0.90). The TI tail of the per-neuron index is +0.80. The caveat: TI accuracy is lower on error than on correct trials (−0.065 [−0.124, −0.026], p = 2e-4, 6 of 7 mice), so part of every reader's loss on error trials may reflect lapses, and the lapse account cannot be excluded; the test is weaker than planned by that amount.

**Which TD account?** Reported with TI: on error trials TI = 0.868, TD = 0.558 (mean of tasks).
- *Cue-driven* predicts TD below 0.5 in both tasks. Not observed: 0.490 in the visual task (CI [0.43, 0.55]) and 0.587 in the audio task; the TD tail of the per-neuron index is −0.14 in the visual task (p = 0.001) and +0.04 in the audio task.
- *Modality-gated action* predicts above 0.5 in one task and about 0.5 in the other. The sign pattern matches (audio above, visual at chance), but the audio effect is small and its hierarchical CI includes 0.5 ([0.47, 0.67], Wilcoxon p = 0.04); on the mean of tasks 2 of 7 mice are below 0.5.
- *Weak / absent* predicts 0.5 with tuning-matched neurons behaving the same. Not the case: matched-to-TD neurons keep 0.641 on error trials and TD is lower in every session (−0.082 [−0.105, −0.055]; index 0.27 vs 0.56).

The data are therefore most consistent with a **mixture**: TD activity on error trials sits halfway between the turn and the cue side, with a cue-side component beyond what weak tuning gives, stronger in the visual task. They do not support a purely cue-driven TD population, and the evidence for a gated-action account is weak. With correct-only labels the TD reader is at 0.593 (index 0.41) and the conclusions hold.

**Across task** the TD reader is near chance already on correct trials (0.553), so its error-trial value (0.544) carries little information about cue against turn.

**Disagreement.** P(error) is 0.55 when the TI and TD readers disagree and 0.24 when they agree (all sessions; above the shuffle null, p = 0.001), but the tuning-matched-to-TD reader gives the same (0.59 vs 0.26). Disagreement with a weak reader predicts errors; this is not specific to TD neurons.

**FEF.** Trained on saccades, the TI reader keeps 0.37 of its margin on pursuit, the TD reader goes below chance (0.368; retained −0.33) while tuning-matched-to-TD neurons keep 0.28. Neurons matched to TI in tuning strength but outside the TI tail also go below chance (−0.20), i.e. strongly tuned non-TI neurons include many whose preference reverses between tasks.

**Limits.** Error trials are few: 17 and 21 of 39 sessions enter per task, and 10 enter both. The speed- and switch-matched controls keep only 15 sessions, mostly in the audio task, where the TD-specific loss is smaller.'''),
('code', '''print('figures written by this notebook:'); [print('  ' + os.path.relpath(f, ROOT)) for f in PL.SAVED];'''),
]

if __name__ == '__main__':
    nb = nbf.v4.new_notebook()
    nb.cells = [nbf.v4.new_markdown_cell(s) if k == 'md' else nbf.v4.new_code_cell(s) for k, s in CELLS]
    nb.metadata['kernelspec'] = dict(display_name='Python 3 (ipykernel)', language='python', name='python3')
    f = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'notebooks', 'TI_TD_error_trials.ipynb'))
    nbf.write(nb, f); print(f)
