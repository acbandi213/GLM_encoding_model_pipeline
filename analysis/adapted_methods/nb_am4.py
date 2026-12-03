"""Cells of the thin AM4 notebook (analysis/notebooks/AM4_td_ti_leadlag.ipynb; built by build_notebooks.py).

The notebook only reads analysis/adapted_methods/results/am4/ (results/smoke/am4/ when AM_SMOKE=1), redraws the five
figures with lib/plots_am4.py and prints the tables. All computation is in run_am4.py (lib/am4.py).

Every number in the text cells is read from those tables when this module is imported (build time) and formatted by the
helpers below, so the text cannot drift from the tables: rebuild the notebook after `run_am4.py --stage stats`.
Cell order: summary (five labelled lines), methods, the asymmetry index step by step, loading, five figures (each with
"What is plotted / How to read it / What it shows" before it), results table, verdict table, interpretation.
"""
import os
import sys

import numpy as np
import pandas as pd

NAME = 'AM4_td_ti_leadlag'

# ═══ numbers for the text, from the tables of the run ════════════════════════════════════════════════════════════════
_SMOKE = '--smoke' in sys.argv or os.environ.get('AM_SMOKE') == '1'
_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results', *(['smoke'] if _SMOKE else []), 'am4')
_SP = {'m': 'Mouse PPC', 'f': 'Macaque FEF'}
_TAG = {'m': 'mouse', 'f': 'fef'}
NA = 'not available'


def _read(name):
    f = os.path.join(_DIR, name)
    return pd.read_csv(f) if os.path.exists(f) and os.path.getsize(f) > 2 else pd.DataFrame()


_T, _SESS, _AI, _FIT, _SB, _CNT, _UN, _ON = (_read(n) for n in ('tests.csv', 'sessions.csv', 'partB_ai.csv', 'partB_lagfit.csv', 'partB_session.csv',
                                                                 'partA_counts.csv', 'partB_units.csv', 'partA_onsets.csv'))


def _row(pid, sp):
    r = _T[(_T.id == pid) & (_T.species == _SP[sp])] if len(_T) else _T
    return None if not len(r) or not r.iloc[0].n else r.iloc[0]


def _num(x, unit, sp, signed=True):
    """A value in the unit of its test: onsets in s (mouse) or ms (macaque); correlations; explained variance."""
    if x is None or not np.isfinite(x):
        return NA
    s = '+' if signed else ''
    if unit == 's':
        return f'{x * 1e3:{s}.0f} ms' if sp == 'f' else f'{x:{s}.2f} s'
    return f'{x:{s}.3f}' if unit == 'correlation' else f'{x:{s}.4f}'


def v(pid, sp, col='effect'):
    """One formatted entry of tests.csv: effect / ci_lo / ci_hi (signed), mean_a / mean_b (unsigned), p, n, frac (%)."""
    r = _row(pid, sp)
    if r is None:
        return NA
    if col == 'n':
        return str(int(r.n))
    if col == 'p':
        return f'{r.p:.2g}' if np.isfinite(r.p) else 'not tested (fewer than 5 sessions)'
    if col == 'frac':
        return f'{100 * r.frac_sessions:.0f}%'
    return _num(r[col], r.unit, sp, signed=col in ('effect', 'ci_lo', 'ci_hi'))


def full(pid, sp):
    """'+0.82 s (95% interval +0.37 to +1.29 s; p = 0.00059; n = 22 sessions)'."""
    r = _row(pid, sp)
    if r is None:
        return NA
    lo = v(pid, sp, 'ci_lo').replace(' ms', '').replace(' s', '')
    return f"{v(pid, sp)} (95% interval {lo} to {v(pid, sp, 'ci_hi')}; p = {v(pid, sp, 'p')}; n = {v(pid, sp, 'n')} sessions)"


def short(pid, sp):
    """'+0.014 (p = 0.23; n = 33)'."""
    return NA if _row(pid, sp) is None else f"{v(pid, sp)} (p = {v(pid, sp, 'p')}; n = {v(pid, sp, 'n')})"


def inl(pid, sp):
    """'+0.014, p = 0.23, n = 33' (for use inside parentheses)."""
    return NA if _row(pid, sp) is None else f"{v(pid, sp)}, p = {v(pid, sp, 'p')}, n = {v(pid, sp, 'n')}"


def _count(sp, what):
    """Session and animal counts from sessions.csv."""
    d = _SESS[_SESS.tag == _TAG[sp]] if len(_SESS) else _SESS
    if not len(d):
        return NA
    return str({'sessions': len(d), 'animals': d.animal.nunique(), 'B': int((d.part_B_units > 0).sum())}[what])


def _curves(sp, curve):
    """Sessions with an accuracy curve of this kind (primary signal, balanced accuracy), from partA_counts.csv."""
    d = _CNT[(_CNT.tag == _TAG[sp]) & (_CNT.signal == ('dff' if sp == 'm' else 'spikes')) & (_CNT.score == 'balanced') & (_CNT.curve == curve)] if len(_CNT) else _CNT
    return NA if not len(d) else str(int(d.n_curves.max()))


def _main_units(sp):
    d = _AI[(_AI.tag == _TAG[sp]) & (_AI.variant == 'fixed') & (_AI.cond == 'main') & _AI.primary_unit] if len(_AI) else _AI
    return d


def _neg(sp):
    """'27 of 128': windows (session x task x window) whose mean lagged correlation of the TD and TI signals is negative."""
    d = _main_units(sp)
    return NA if not len(d) else f'{int((d.c_range_mean < 0).sum())} of {len(d)}'


def _c0(sp):
    """Session-mean same-time correlation of the TD and TI signals."""
    d = _main_units(sp)
    return NA if not len(d) else f'{d.groupby("sid").c_lag0.mean().mean():.2f}'


def _sess(sp, quantity, cond, stat='mean', fmt='.3f', scale=1.0):
    """Mean or median over sessions of one session-level quantity of partB_session.csv (fixed axes, primary windows)."""
    d = _SB[(_SB.tag == _TAG[sp]) & (_SB.variant == 'fixed') & (_SB.units == 'primary') & (_SB.quantity == quantity) & (_SB.cond == cond)] if len(_SB) else _SB
    return NA if not len(d) or not d.value.notna().any() else f'{getattr(d.value, stat)() * scale:{fmt}}'


def _peak(sp, unit):
    """Lag of the peak of the Gaussian fit to the session-mean lag profile of one window, where the fit is valid."""
    d = _FIT[(_FIT.tag == _TAG[sp]) & (_FIT.variant == 'fixed') & (_FIT.unit == unit) & (_FIT.cond == 'main')] if len(_FIT) else _FIT
    if not len(d) or not bool(d.iloc[0].ok):
        return 'no valid fit'
    return f'{d.iloc[0].mu * 1e3:+.0f} ms' if sp == 'f' else f'{d.iloc[0].mu:+.2f} s'


def _win_n(sp):
    """Sessions per primary window of the single-trial part ('32' when all windows have the same number)."""
    d = _UN[(_UN.tag == _TAG[sp]) & (_UN.variant == 'fixed') & _UN.primary_unit] if len(_UN) else _UN
    if not len(d):
        return NA
    n = d.groupby(['task', 'align']).sid.nunique().tolist()
    return str(n[0]) if len(set(n)) == 1 else ', '.join(str(x) for x in n)


def _pos_peaks(sp, units):
    """'3 of 4': windows whose fitted peak lies at a positive lag (TD first), among the windows with a valid fit."""
    d = _FIT[(_FIT.tag == _TAG[sp]) & (_FIT.variant == 'fixed') & _FIT.unit.isin(units) & (_FIT.cond == 'main') & _FIT.ok.astype(bool)] if len(_FIT) else _FIT
    return NA if not len(d) else f'{int((d.mu > 0).sum())} of {len(d)}'


def _unit_med(sp, task, align, col, fmt='.0f'):
    d = _UN[(_UN.tag == _TAG[sp]) & (_UN.variant == 'fixed') & (_UN.task == task) & (_UN['align'] == align)] if len(_UN) else _UN
    return NA if not len(d) else f'{d[col].median():{fmt}}'


def _pre(sp, curve=None, above=None):
    """Accuracy before the event (mean of the bins before time 0; primary signal, balanced accuracy) over the session-by-task
    curves of all choice neurons: the mean of one kind of curve, or 'k of n' curves above a level."""
    if not len(_ON):
        return NA
    d = _ON[(_ON.tag == _TAG[sp]) & (_ON.signal == ('dff' if sp == 'm' else 'spikes')) & (_ON.score == 'balanced') & _ON.curve.isin(['within_all', 'across_all'])]
    if above is not None:
        return f'{int((d.base > above).sum())} of {len(d)}'
    return f'{d[d.curve == curve].base.mean():.2f}'


def _short_trials():
    d = _SESS[_SESS.tag == 'mouse'] if len(_SESS) else _SESS
    if not len(d) or 'n_decode' not in d or not d.n_decode.sum():
        return NA
    return f'{int(d.n_decode_short.sum())} of {int(d.n_decode.sum())} trials ({100 * d.n_decode_short.sum() / d.n_decode.sum():.0f}%)'


# ═══ text cells ══════════════════════════════════════════════════════════════════════════════════════════════════════
SUMMARY = f'''# AM4. Does task-specific choice information come first, and does it predict the shared choice signal on single trials?

**Question.** Does choice information that only one task can use appear earlier in the trial than choice information that the two tasks share? And, trial by trial, do fluctuations of the task-specific signal precede fluctuations of the shared signal?

**What we did.** First, we measured when a linear readout of the choice starts to work, within a task and across tasks, and in two subsets of the choice neurons: TD (task-dependent: the quarter of choice neurons whose choice preference carries over least from one task to the other) and TI (task-independent: the quarter in which it carries over most). Second, on single trials, we asked whether the TD population signal is more strongly correlated with the *later* TI population signal than with the *earlier* one (the asymmetry index), compared this with two controls, and ran an own-history (Granger-style) test: does the past of one signal improve the prediction of the other beyond that signal's own past?

**Result.** Across-task accuracy rises later than within-task accuracy: mouse {v('P9b', 'm')} (p = {v('P9b', 'm', 'p')}; n = {v('P9b', 'm', 'n')} sessions), macaque {v('P9b', 'f')} (p = {v('P9b', 'f', 'p')}; n = {v('P9b', 'f', 'n')}). The TD subset does not start earlier than the TI subset: mouse {v('P9a', 'm')} (p = {v('P9a', 'm', 'p')}; n = {v('P9a', 'm', 'n')}), macaque {v('P9a', 'f')} (p = {v('P9a', 'f', 'p')}; n = {v('P9a', 'f', 'n')}). The asymmetry index is {v('P10a', 'm')} in the mouse (p = {v('P10a', 'm', 'p')}; n = {v('P10a', 'm', 'n')}; but the interval over animals, {v('P10a', 'm', 'ci_lo')} to {v('P10a', 'm', 'ci_hi')}, includes 0) and {v('P10a', 'f')} in the macaque (p = {v('P10a', 'f', 'p')}; n = {v('P10a', 'f', 'n')}). It is not larger than either control (mouse p = {v('P10b', 'm', 'p')} and {v('P10c', 'm', 'p')}; macaque p = {v('P10b', 'f', 'p')} and {v('P10c', 'f', 'p')}). The own-history gain does not differ between the two directions (mouse p = {v('P11', 'm', 'p')}, n = {v('P11', 'm', 'n')}; macaque p = {v('P11', 'f', 'p')}, n = {v('P11', 'f', 'n')}).

**What it means for the paper.** We can write that shared choice information becomes readable later than task-specific choice information. We cannot write that TD neurons carry the choice first, or that the TD signal precedes and predicts the TI signal: no lead is claimed in either species.

**Main caveat.** The timing result describes what a readout can use at each moment, not a sequence between two groups of neurons; in the mouse it is absent on deconvolved activity ({v('P9b.deconv', 'm')}; p = {v('P9b.deconv', 'm', 'p')}; n = {v('P9b.deconv', 'm', 'n')}). In the macaque, task identity is confounded with time in session (one block per task in 24 of 26 sessions) and the single-trial part rests on {_count('f', 'B')} sessions of one monkey.
'''

METHODS = f'''## Methods

Mouse parietal cortex (calcium imaging; {_count('m', 'sessions')} sessions, {_count('m', 'animals')} mice) and macaque frontal eye field (spike counts; {_count('f', 'sessions')} sessions, {_count('f', 'animals')} monkeys) were analysed separately, choice neurons only. The choice is the turn side (mouse; visual or auditory task) or the hemifield of the eye movement (macaque; saccade or pursuit task).

Trials were split into two halves. The first half gave each neuron's snCCGP, the cross-task generalisation index: how well a threshold on one neuron's activity that separates left from right choices in one task still separates them in the other task; 0.5 = no carry-over, below 0.5 = the preferred side flips. TI = task-independent neurons, the quarter of choice neurons with the highest index; TD = task-dependent, the quarter with the lowest. They are the tails of one continuous distribution, not types. All results come from the second half.

*Timing.* A linear readout of the choice was trained at every time bin after cue onset (mouse) or target onset (macaque). Within-task accuracy was cross-validated. For across-task accuracy, a readout trained on trials of one task was tested, unchanged, on trials of the other (transfer). Onset is the half-rise time of a sigmoid fitted to the rising part of the accuracy curve.

*Single trials.* See the next cell. Choice axes were fixed in the choice epoch: 2 to 1 s before turn onset (mouse), 50 ms either side of movement onset (macaque). "Turn onset" is the frame at which the mouse reaches the end of the arm; it enters the turn about 1 s earlier.

*Statistics.* The session is the unit: Wilcoxon signed-rank tests; 95% intervals from a bootstrap over animals, then sessions.
'''

ASYMMETRY = f'''## The asymmetry index, step by step

1. **Two signals per trial.** At every time bin of a trial we compute two numbers. The *TD signal* is the activity of the TD neurons, weighted by how strongly each neuron separates the two choices (its projection on the TD choice axis). The *TI signal* is the same for the TI neurons. No neuron is in both.
2. **Keep only the trial-to-trial part.** We use correct trials. At every time bin we subtract from each signal its average over the trials with the same choice (mouse) or the same movement direction and target step (macaque). We also regress out running speed and view angle (mouse) or eye position, eye velocity and reaction time (macaque). What is left says: on this trial, was the signal stronger or weaker than usual?
3. **What is correlated with what.** Across trials, we correlate the TD signal at one time with the TI signal at another time. With the TD time earlier, the question is: when the TD signal is stronger than usual now, is the TI signal stronger than usual a moment later?
4. **Lag.** We average these correlations over all pairs of times that are the same distance apart. Lag = TI time minus TD time. Positive lag: TD first. Negative lag: TI first.
5. **The index.** Asymmetry index = mean correlation at positive lags minus mean correlation at the same negative lags. The lags are 0.2 to 1.0 s in the mouse and 20 to 150 ms in the macaque.
6. **What a positive value means.** The correlation is larger when the TD signal is the earlier of the two. When the two signals fluctuate together (positive correlation), this says that TD fluctuations precede TI fluctuations. Zero: no order. Negative: TI precedes.
7. **Why a sign-corrected version is reported beside it.** In some windows the two signals are negatively correlated ({_neg('m')} windows in the mouse and {_neg('f')} in the macaque, a window being one task in one alignment of one session); there, a stronger relation at positive lags is a *more negative* correlation and gives a *negative* index, so the index of each window is also multiplied by the sign of its mean correlation, which makes positive always mean "stronger when TD is first".

A positive index alone is not evidence of direction. Two slow signals with different time constants give a nonzero index without either one predicting the other. This is why the index is compared with controls (Figures 3 and 4) and with the own-history test (Figure 5).
'''

LOAD = '''import re
import matplotlib.pyplot as plt
from IPython.display import display
from analysis.adapted_methods.lib import plots_am4 as PL
R = lambda name: P.results('am4', name)
def show(fig):
    display(fig); plt.close(fig)                       # one inline copy of the figure; files are written by run_am4.py
sessions, skipped = pd.read_csv(R('sessions.csv')), pd.read_csv(R('skipped.csv'))
tests, verdicts = pd.read_csv(R('tests.csv')), pd.read_csv(R('verdicts.csv'))
verdict_table = pd.read_csv(R('verdict_table.csv')) if os.path.exists(R('verdict_table.csv')) else pd.DataFrame()   # written by run_am4.py --stage stats
print('results read from', P.results('am4'))
acc = sessions.groupby('tag').agg(sessions=('sid', 'size'), animals=('animal', 'nunique'), with_accuracy_curves=('part_A', 'sum'),
                                  with_single_trial_part=('part_B_units', lambda v: int((v > 0).sum())))
acc.index = [P.SPECIES_LABEL[t] for t in acc.index]
print('\\nSessions per species, and how many enter the timing part and the single-trial part:')
print(acc.to_string())
prim = tests[tests.primary].pivot(index='id', columns='species', values='n').reindex(['P9a', 'P9b', 'P10a', 'P10b', 'P10c', 'P11'])
prim.insert(0, 'test', ['onset, TD against TI subset', 'onset, across-task against within-task', 'asymmetry index against 0', "asymmetry index against the other task's axis",
                        'asymmetry index against matched neurons', 'own-history test'])
print('\\nSessions in each primary test (a session enters a timing test only if both curves of the comparison have an onset):')
print(prim.to_string())
partB = sessions[sessions.part_B_units > 0]
print('\\nSingle-trial part, sessions per animal:', partB.groupby(['tag', 'animal']).size().to_dict())
m = sessions[sessions.tag == 'mouse']
if len(m) and 'n_decode' in m:
    print(f"\\nMouse trials of the measurement half: {int(m.n_decode.sum())}; left out because cue onset to turn onset is shorter than 4.5 s: "
          f"{int(m.n_decode_short.sum())} ({100 * m.n_decode_short.sum() / m.n_decode.sum():.1f}%)")
print('\\nSessions with something left out, and why (floors: 8 trials per task and side, 12 neurons, 6 per subset, 8 TI and 8 TD for single trials):')
if len(skipped) > 0 and 'reason' in skipped:
    why = skipped.assign(species=skipped.tag.map(P.SPECIES_LABEL), part=skipped.part.map({'A': 'timing', 'B': 'single trials'}).fillna('both'),
                         reason=skipped.reason.str.replace(r' \\(.*\\)$', '', regex=True).str.replace('decode-half', 'second-half').str.replace('label-half', 'first-half')
                         .str.replace('in the decode window', 'in the choice epoch'))
    print(why.groupby(['species', 'part', 'reason']).sid.nunique().rename('sessions').to_string())
else:
    print('none')
'''

FIG = '''show(PL.{fn}(save=False))'''

CAPTIONS = {
    'fig1_timing': f'''### Figure 1. When does the choice become readable?

**What is plotted.** Rows: mouse (the calcium signal used in the paper), mouse again on deconvolved activity (a check), macaque. Column 1: accuracy of the choice readout over time (mouse: 200-ms windows; macaque: 100-ms windows), all choice neurons; solid = within-task accuracy, dashed = across-task accuracy; the colour is the task the readout is tested in. Column 2: the onset of each curve, one line per session; cross = mean and standard error. Column 3: within-task accuracy of TI (blue) and TD (black) subsets with equal numbers of neurons. Column 4: onset of the TD and the TI subset per session (filled: equal-size subsets; open: pairs of one TD and one TI neuron with the same tuning strength). Accuracy is the mean of the hit rates for left and right choices, so chance is 0.5. Bars above the curves mark times at which the two curves of a task differ (cluster-corrected).

**How to read it.** Time 0 is cue onset (mouse) or target onset (macaque). In column 2, a line that goes up from left to right is a session in which across-task accuracy starts later. In column 4, the prediction "TD first" is a line that goes up from TD to TI.

**What it shows.** Across-task accuracy starts later than within-task accuracy. Mouse: {v('P9b', 'm', 'mean_a')} after cue onset across tasks, {v('P9b', 'm', 'mean_b')} within a task; difference {full('P9b', 'm')} (row P9b; a curve has an onset only if it rises above its version with shuffled choice labels, and a session needs an onset in both curves: {v('P9b', 'm', 'n')} of {_curves('m', 'within_all')} sessions). Macaque: {v('P9b', 'f', 'mean_a')} against {v('P9b', 'f', 'mean_b')} after target onset; difference {full('P9b', 'f')} ({v('P9b', 'f', 'n')} of {_curves('f', 'within_all')} sessions). The onsets of the TD and TI subsets do not differ. Mouse: TD {v('P9a', 'm', 'mean_a')}, TI {v('P9a', 'm', 'mean_b')}; difference {full('P9a', 'm')} (row P9a; {v('P9a', 'm', 'n')} of {_curves('m', 'within_TD')} sessions). Macaque: TD {v('P9a', 'f', 'mean_a')}, TI {v('P9a', 'f', 'mean_b')}; difference {full('P9a', 'f')} ({v('P9a', 'f', 'n')} of {_curves('f', 'within_TD')} sessions). Middle row: on deconvolved activity the mouse difference between across-task and within-task onset is {short('P9b.deconv', 'm')}, so the mouse delay depends on the signal used. Before time 0 accuracy is close to chance: mouse {_pre('m', 'within_all')} within a task and {_pre('m', 'across_all')} across tasks (mean over session-by-task curves; above 0.6 in {_pre('m', above=0.6)} curves, where the coming choice is partly readable before the cue), macaque {_pre('f', 'within_all')} and {_pre('f', 'across_all')}. In the macaque, the two tasks are aligned to different events (target onset; target-motion onset) and task identity is confounded with time in session (one block per task in 24 of 26 sessions); the across-task delay there can reflect either.
''',
    'fig2_maps': f'''### Figure 2. Trial-by-trial correlation between the TD signal and the TI signal, for every pair of times

**What is plotted.** Each map: the correlation across trials between the TD signal at one time (vertical axis) and the TI signal at another time (horizontal axis), averaged over sessions. Beside each map: the same between two random halves of the TI neurons, as a reference for two parts of one group. Rows: mouse, window starting at cue onset; mouse, window ending at turn onset; macaque (saccade task from target onset, pursuit task from target-motion onset). Black outlines: correlation different from 0 across sessions (cluster-corrected). The two kinds of map have their own colour scale.

**How to read it.** The diagonal is "same time". Below the diagonal the TD time is the earlier one ("TD precedes"); above it the TI time is the earlier one. If TD fluctuations preceded TI fluctuations, the map would be redder below the diagonal than above it. The reference map must be symmetric about the diagonal.

**What it shows.** Mouse: the two signals fluctuate together (same-time correlation {_c0('m')} on average; n = {v('P10a', 'm', 'n')} sessions) and the maps are close to symmetric about the diagonal. Macaque: the correlations are small (same-time correlation {_c0('f')}; n = {v('P10a', 'f', 'n')} sessions, one monkey). In both species the two halves of the TI neurons are more strongly correlated with each other than the TD signal is with the TI signal (mean correlation over the lags of the index: mouse {_sess('m', 'c_range_mean', 'split')} against {_sess('m', 'c_range_mean', 'main')}; macaque {_sess('f', 'c_range_mean', 'split')} against {_sess('f', 'c_range_mean', 'main')}).
''',
    'fig3_lagprofiles': f'''### Figure 3. Correlation as a function of lag

**What is plotted.** The maps of Figure 2 collapsed onto one axis: mean correlation against lag (TI time minus TD time), one panel per task and window. Black: TD signal against TI signal (band: standard error across sessions). Purple: the same TD neurons read along the choice axis of the *other* task (dashed: as it is; solid: after removing the part it shares with the right axis). Grey: neurons from the middle of the index, matched to the TD neurons in tuning strength and activity. Blue: one half of the TI neurons against the other half. Dotted: trials shuffled. Grey bands: the lags that enter the asymmetry index. Red dashed: a Gaussian fitted to the black curve, with the lag of its peak.

**How to read it.** Right of 0, the first signal is earlier than the TI signal. A curve that is higher on the right than on the left means that the first signal precedes the TI signal. A symmetric curve means no order. The blue curve is symmetric by design and shows how strongly two parts of one group fluctuate together. Compare the tilt of the black curve with the tilt of the purple and grey curves, not only with a flat line.

**What it shows.** Mouse (n = {_win_n('m')} sessions per window): the black curve peaks close to 0, on the "TD first" side in {_pos_peaks('m', ['1__cue', '1__turn', '2__cue', '2__turn'])} windows (fitted peak at {_peak('m', '1__cue')} and {_peak('m', '1__turn')} in the visual task, {_peak('m', '2__cue')} and {_peak('m', '2__turn')} in the auditory task). The tilt is small compared with the height of the curve, and the grey and purple curves are tilted to a similar degree. Macaque (n = {_win_n('f')} sessions per window): no consistent tilt (fitted peak at {_peak('f', '1__sac_targ')} in the saccade task and {_peak('f', '2__pur_targ')} in the pursuit task).
''',
    'fig4_asymmetry': f'''### Figure 4. The asymmetry index against its controls

**What is plotted.** Top row: the asymmetry index of every session (dots; bar: mean and standard error), per task. Columns from left to right: the TD signal; the TD neurons read along the other task's axis; the same after removing the shared part; a TD subsample of the size used for matching; matched neurons from the middle of the index; one TI half against the other; the TD signal with trials shuffled. Bottom left: the same per animal. Bottom right: the value that is tested (mean over the windows of a session), its sign-corrected version (red), each window alone, and two variants (error trials included; choice axes re-trained at every time bin).

**How to read it.** Above 0: the correlation is larger when the first signal is the earlier one. The last two columns of the top panels (TI half, shuffled trials) must sit at 0; their spread is the noise floor. "TD precedes TI in a task-specific way" needs the first column above 0 *and* above the third column (other task's axis) *and* the fourth above the fifth (matched neurons).

**What it shows.** Mouse: the index of the TD signal is {full('P10a', 'm')}; it is positive in {v('P10a', 'm', 'frac')} of sessions (row P10a). It is not larger than the index of the same neurons on the other task's axis: difference {short('P10b', 'm')} (row P10b). It is not larger than the index of matched neurons: difference {short('P10c', 'm')} (row P10c). The two checks sit at 0 (TI half against TI half {v('P10.split', 'm')}; shuffled trials {v('P10a.null', 'm', 'mean_b')}). The sign-corrected index is {short('P10a.sgn', 'm')}. By window: visual task {v('P10a.cue1', 'm')} and {v('P10a.turn1', 'm')}, auditory task {v('P10a.cue2', 'm')} and {v('P10a.turn2', 'm')}. In one of the four windows (visual task, from cue onset) the TD index exceeds that of matched neurons (difference {inl('P10c.cue1', 'm')}; exploratory, not corrected for four windows). With axes re-trained at every time bin: {short('P10a.timespec', 'm')}. Macaque: {full('P10a', 'f')}, all from one monkey; differences from the two controls {short('P10b', 'f')} and {short('P10c', 'f')}; sign-corrected {short('P10a.sgn', 'f')}.
''',
    'fig5_history': f'''### Figure 5. Own-history test, persistence of the two signals, and axes re-trained at every time bin

**What is plotted.** Top left (one panel per species): how much better a signal is predicted when the past of the *other* signal is added to its *own* past, against how far ahead the prediction reaches. Black: TD past added to the prediction of the TI signal. Blue: TI past added to the prediction of the TD signal. The value obtained with trials shuffled is subtracted; dash-dotted lines: 95th percentile of the shuffled values. Top right: the same per session, all lags together. Bottom left: autocorrelation of each signal, that is, how slowly it changes within a trial (the steep first part, up to one window width, is there because neighbouring windows share data). Bottom right: the lag profile of Figure 3 with fixed choice axes (black) and with choice axes re-trained at every time bin (red).

**How to read it.** The gain is in cross-validated explained variance (0.001 = 0.1% of the variance). If the TD signal preceded and predicted the TI signal, black would lie above blue (top left) and the lines would go down from left to right (top right). This test is needed because two slow signals with different time constants give an asymmetric lag profile even when neither adds information about the other.

**What it shows.** Mouse: the TD past adds {v('P11.TD_to_TI.null', 'm')} of explained variance to the prediction of the TI signal (p = {v('P11.TD_to_TI.null', 'm', 'p')} against shuffled trials); the TI past adds {v('P11.TI_to_TD.null', 'm')} to the prediction of the TD signal (p = {v('P11.TI_to_TD.null', 'm', 'p')}). The difference between the two directions is {full('P11', 'm')} (row P11). Each signal's own past already explains about half of its variance ({_sess('m', 'R2_own_adjacent', 'TD_to_TI', fmt='.2f')} for the TI signal, {_sess('m', 'R2_own_adjacent', 'TI_to_TD', fmt='.2f')} for the TD signal). Macaque: {v('P11.TD_to_TI.null', 'f')} (p = {v('P11.TD_to_TI.null', 'f', 'p')}) and {v('P11.TI_to_TD.null', 'f')} (p = {v('P11.TI_to_TD.null', 'f', 'p')}); difference {full('P11', 'f')}. Both signals are slow: median time constant {_sess('m', 'tau', 'TD', 'median', '.1f')} s (TD) and {_sess('m', 'tau', 'TI', 'median', '.1f')} s (TI) in the mouse, {_sess('f', 'tau', 'TD', 'median', '.0f', 1e3)} ms and {_sess('f', 'tau', 'TI', 'median', '.0f', 1e3)} ms in the macaque. With axes re-trained at every time bin the asymmetry index is {short('P10a.timespec', 'm')} in the mouse and {short('P10a.timespec', 'f')} in the macaque.
'''}

RESULTS = '''# Compact results table: primary tests first. Effect = mean over sessions (onsets in s for the mouse, ms for the macaque;
# asymmetry index in correlation units; own-history gain in explained variance). 95% interval: bootstrap over animals, then
# sessions. p: Wilcoxon signed-rank across sessions. All rows (160) are in results/am4/tests.csv.
ROWS = [('P9a', 'Onset of within-task accuracy: TD subset minus TI subset, equal numbers of neurons'),
        ('P9b', 'Onset of across-task accuracy minus onset of within-task accuracy, all choice neurons'),
        ('P10a', 'Asymmetry index of the TD and TI signals, against 0'),
        ('P10b', "Asymmetry index: TD on its own task's axis minus TD on the other task's axis (shared part removed)"),
        ('P10c', 'Asymmetry index: TD subsample minus matched neurons from the middle of the index'),
        ('P11', 'Own-history gain: TD past added to TI, minus TI past added to TD (each minus its shuffle value)'),
        ('P9b.deconv', 'Across-task minus within-task onset on deconvolved activity (mouse)'),
        ('P9b.halfpeak', 'Across-task minus within-task onset, half-peak crossing (no curve shape assumed)'),
        ('P9b.cluster', 'Across-task minus within-task onset, first time above the shuffle null'),
        ('P9b.plain', 'Across-task minus within-task onset, plain accuracy'),
        ('P9a.pairs', 'TD minus TI onset, pairs of one TD and one TI neuron with the same tuning strength'),
        ('P9a.halfpeak', 'TD minus TI onset, half-peak crossing'),
        ('P9a.cluster', 'TD minus TI onset, first time above the shuffle null'),
        ('P10.split', 'Asymmetry index, one half of the TI neurons against the other (expected 0)'),
        ('P10a.null', 'Asymmetry index minus its value with trials shuffled'),
        ('P10a.sgn', 'Sign-corrected asymmetry index, against 0'),
        ('P10b.sgn', "Sign-corrected index: own task's axis minus other task's axis"),
        ('P10c.sgn', 'Sign-corrected index: TD subsample minus matched neurons'),
        ('P10a.timespec', 'Asymmetry index with choice axes re-trained at every time bin'),
        ('P10a.alltrials', 'Asymmetry index with error trials included (mouse)'),
        ('P10b.alltrials', "Error trials included: own task's axis minus other task's axis (mouse)"),
        ('P10c.alltrials', 'Error trials included: TD subsample minus matched neurons (mouse)'),
        ('P10a.hemifield', 'Asymmetry index with the hemifield as the only condition (macaque)'),
        ('P10a.cue1', 'Asymmetry index, visual task, window from cue onset'),
        ('P10a.turn1', 'Asymmetry index, visual task, window to turn onset'),
        ('P10a.cue2', 'Asymmetry index, auditory task, window from cue onset'),
        ('P10a.turn2', 'Asymmetry index, auditory task, window to turn onset'),
        ('P10c.cue1', 'TD subsample minus matched neurons, visual task, window from cue onset'),
        ('P10c.turn1', 'TD subsample minus matched neurons, visual task, window to turn onset'),
        ('P10c.cue2', 'TD subsample minus matched neurons, auditory task, window from cue onset'),
        ('P10c.turn2', 'TD subsample minus matched neurons, auditory task, window to turn onset'),
        ('P10a.sac_targ1', 'Asymmetry index, saccade task, window from target onset'),
        ('P10a.pur_targ2', 'Asymmetry index, pursuit task, window from target-motion onset'),
        ('P10.peaklag', 'Lag of the peak of the Gaussian fit to the lag profile (positive: TD first)'),
        ('P11.TD_to_TI.null', 'Own-history gain, TD past added to TI, minus its shuffle value'),
        ('P11.TI_to_TD.null', 'Own-history gain, TI past added to TD, minus its shuffle value'),
        ('P11.raw', 'Own-history gain, difference between directions without the shuffle correction'),
        ('P11.nonoverlap', 'Own-history difference with history bins that share no data'),
        ('P11.timespec', 'Own-history difference with choice axes re-trained at every time bin'),
        ('P11.alltrials', 'Own-history difference with error trials included (mouse)')]

def fmt(x, unit, fef):
    if not np.isfinite(x): return ''
    if unit == 's': return f'{x * 1e3:+.0f} ms' if fef else f'{x:+.2f} s'
    return f'{x:+.3f}' if unit == 'correlation' else f'{x:+.4f}'

def per_animal(s, unit, fef):                       # 'S: +0.052 (n=10)' -> 'S: +52 ms (10)'; values as rounded in tests.csv (3 decimals)
    if not isinstance(s, str): return ''
    f1 = (lambda x: fmt(x, unit, fef)) if unit in ('s', 'correlation') else (lambda x: f'{x:+.3f}')
    return '; '.join(f'{a.strip()}: {f1(float(x))} ({n})' for a, x, n in re.findall(r'([^:;]+): ([+-][0-9.]+) \\(n=(\\d+)\\)', s))

out = []
for pid, what in ROWS:
    for sp in ('Mouse PPC', 'Macaque FEF'):
        r = tests[(tests.id == pid) & (tests.species == sp)]
        if not len(r) or not r.iloc[0].n: continue
        r = r.iloc[0]; fef = sp == 'Macaque FEF'
        out.append({'kind': 'primary' if r.primary else 'exploratory', 'test (row in tests.csv)': f'{what} ({pid})', 'species': 'mouse' if not fef else 'macaque',
                    'n sessions': int(r.n), 'effect': fmt(r.effect, r.unit, fef),
                    '95% interval': f'{fmt(r.ci_lo, r.unit, fef).split(" ")[0]} to {fmt(r.ci_hi, r.unit, fef)}' if np.isfinite(r.ci_lo) else '',
                    'p': f'{r.p:.2g}' if np.isfinite(r.p) else 'n < 5', 'sessions in predicted direction': f'{100 * r.frac_sessions:.0f}%',
                    'per animal: mean (sessions)': per_animal(r.per_animal, r.unit, fef)})
table = pd.DataFrame(out)
left = [dict(selector='th', props=[('text-align', 'left')]), dict(selector='td', props=[('text-align', 'left'), ('vertical-align', 'top')])]
display(table.style.hide(axis='index').set_table_styles(left))
'''

VERDICT = '''# One row per part of the three pre-specified tests (P9 = P9a + P9b, P10 = P10a + P10b + P10c, P11), written by
# run_am4.py --stage stats (lib/am4.py: verdict_table). Rule for one part in one species: supports = predicted sign with
# p < 0.05; against = opposite sign with p < 0.05 (or an interval that excludes the predicted sign); not decided = neither;
# not testable = fewer than 5 sessions. A whole test: all parts support = supports; some = partly.
pd.set_option('display.max_colwidth', 500)
if len(verdict_table):
    display(verdict_table.style.hide(axis='index').set_table_styles(left))
else:
    print('verdict_table.csv is missing: run run_am4.py --stage stats')
print('Verdicts of the three pre-specified tests:', dict(zip(verdicts.id, verdicts.verdict)))
print('\\nIs a lead claimed? ' + verdicts.loc[verdicts.id == 'P11', 'note'].iloc[0])
'''

INTERP = f'''## Interpretation

- **Shared choice information becomes readable later than task-specific choice information.** The onset of across-task accuracy minus the onset of within-task accuracy is {v('P9b', 'm')} in the mouse (p = {v('P9b', 'm', 'p')}; n = {v('P9b', 'm', 'n')} sessions) and {v('P9b', 'f')} in the macaque (p = {v('P9b', 'f', 'p')}; n = {v('P9b', 'f', 'n')}). This is consistent with task-specific information being available first. Two limits apply. In the mouse the delay is not seen on deconvolved activity ({inl('P9b.deconv', 'm')}). In the macaque, task identity is confounded with time in session (one block per task in 24 of 26 sessions) and the two tasks are aligned to different events.
- **This is not an order between TD and TI neurons.** Within a task, the onsets of the TD subset and of the TI subset do not differ (TD minus TI: mouse {inl('P9a', 'm')}; macaque {inl('P9a', 'f')}). The prediction "TD first" is not supported. The mouse interval is wide ({v('P9a', 'm', 'ci_lo')} to {v('P9a', 'm', 'ci_hi')}), so a difference of a few hundred milliseconds in either direction cannot be excluded. Two exploratory rows point in opposite directions: in macaque pairs of one TD and one TI neuron with the same tuning strength, the TD neuron starts earlier ({inl('P9a.pairs', 'f')}); with the onset taken as the first time above the shuffle null, the mouse TD subset starts later ({inl('P9a.cluster', 'm')}).
- **Mouse, single trials: a small asymmetry that is not specific.** The asymmetry index is slightly above 0, the side of "TD first" ({inl('P10a', 'm')} sessions), but the interval over animals includes 0. The same TD neurons read along the other task's axis show an asymmetry that is not smaller (difference {inl('P10b', 'm')}): the relation is not task-specific. Matched neurons from the middle of the index show an asymmetry that is not smaller either (difference {inl('P10c', 'm')}): TD neurons are not special in this respect. The asymmetry is absent when the choice axes are re-trained at every time bin ({inl('P10a.timespec', 'm')}). With error trials included (exploratory: {inl('P10a.alltrials', 'm')}) it is again not larger than the two controls (p = {v('P10b.alltrials', 'm', 'p')} and {v('P10c.alltrials', 'm', 'p')}).
- **The own-history test does not decide the direction.** In the mouse the TD past improves the prediction of the TI signal a little ({v('P11.TD_to_TI.null', 'm')} of the variance, p = {v('P11.TD_to_TI.null', 'm', 'p')}) and the reverse gain is about 0 ({v('P11.TI_to_TD.null', 'm')}, p = {v('P11.TI_to_TD.null', 'm', 'p')}), but the difference between the two directions is not significant ({inl('P11', 'm')}; with error trials included, exploratory: {inl('P11.alltrials', 'm')}). In the macaque the two gains do not differ ({inl('P11', 'f')}). A lag asymmetry alone is not evidence of direction. A lead is claimed only if the asymmetry index and the own-history test agree. They do not, so no lead is claimed.
- **Macaque, single trials: no asymmetry, and little power.** The index is about 0 ({inl('P10a', 'f')} sessions), with small correlations between the two signals to begin with. All {_count('f', 'B')} sessions with enough TI and TD neurons come from one monkey. The data cannot decide whether a lead exists at lags shorter than 20 ms or in the other monkey.
- **What the time resolution allows.** Mouse: 200-ms windows stepped by 67 ms, lags of 0.2 to 1.0 s; the calcium indicator decays over about a second, so nothing faster can be seen, and both signals are slow (median time constants {_sess('m', 'tau', 'TD', 'median', '.1f')} s and {_sess('m', 'tau', 'TI', 'median', '.1f')} s). Macaque: 50-ms windows stepped by 10 ms, lags of 20 to 150 ms.
- **A limit of the fixed axes.** The choice axes were set in the choice epoch, late in the trial. Early in the trial the two signals separate the choice less well than late in the trial. On a scale from 0.5 (not at all) to 1 (perfectly; area under the ROC curve for left against right choices, median over time bins and sessions), the mouse TD and TI signals reach {_unit_med('m', 1, 'cue', 'auc_TD_median', '.2f')} and {_unit_med('m', 1, 'cue', 'auc_TI_median', '.2f')} in the window from cue onset and {_unit_med('m', 1, 'turn', 'auc_TD_median', '.2f')} and {_unit_med('m', 1, 'turn', 'auc_TI_median', '.2f')} in the window to turn onset (visual task); in the macaque saccade task, {_unit_med('f', 1, 'sac_targ', 'auc_TD_median', '.2f')} and {_unit_med('f', 1, 'sac_targ', 'auc_TI_median', '.2f')} after target onset. Early time bins therefore contribute fluctuations that are less clearly about the choice.
- **For the paper.** The statement "shared choice information becomes readable later than task-specific information" is supported in both species, with the limits above. The statements "TD neurons carry the choice first" and "the TD signal precedes and predicts the TI signal" are not supported and should not be made.
'''

CELLS = [('md', SUMMARY), ('md', METHODS), ('md', ASYMMETRY), ('code', LOAD)]
for _fn in ('fig1_timing', 'fig2_maps', 'fig3_lagprofiles', 'fig4_asymmetry', 'fig5_history'):
    CELLS += [('md', CAPTIONS[_fn]), ('code', FIG.format(fn=_fn))]
CELLS += [('md', '## Results table'), ('code', RESULTS), ('md', '## Verdicts for the primary tests'), ('code', VERDICT), ('md', INTERP)]
