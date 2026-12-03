"""Cells of the thin AM2 notebook (built by build_notebooks.py, which prepends the setup cell: repository root on the path,
inline backend, numpy as np, pandas as pd, lib.paths as P, lib.style as ST). The notebook only reads results/am2/
(results/smoke/am2/ when AM_SMOKE=1) and redraws the figures with lib/plots_am2.py (save=False: no figure file is
rewritten); nothing is computed in it.

Numbers in the text cells. The prose was written for the full run of 2026-10-11. Every number in it is read from the
run's own tables when this module is imported by the builder (results/am2/tests.csv and clusters.csv, and
results/am2_entry/tests.csv for the turn-entry sensitivity run), through the small formatters below, so the text cannot
drift from the tables. The words around a number ("not different from 0.5", "supports") are not generated: re-read them
if a rerun changes the tables. A row that is missing (a smoke build) prints as 'n/a'.
"""
import os
import re
import sys

import pandas as pd

NAME = 'AM2_crosstemporal_crosstask'

_SMOKE = '--smoke' in sys.argv or os.environ.get('AM_SMOKE') == '1'
_RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results', *(('smoke',) if _SMOKE else ()))


def _read(run, name):
    try:
        return pd.read_csv(os.path.join(_RES, run, name + '.csv'))
    except (FileNotFoundError, pd.errors.EmptyDataError):
        return pd.DataFrame()


def _tests(run):
    T = _read(run, 'tests')
    return T.set_index('id') if len(T) else T


_T, _E, _C, _W = _tests('am2'), _tests('am2_entry'), _read('am2', 'clusters'), _read('am2', 'targeted_windows')


def _f(x, fmt):
    return 'n/a' if x != x else format(x, fmt).replace('-', '−')


def _col(i, col, T=None):
    T = _T if T is None else T
    return T.loc[i, col] if len(T) and i in T.index else float('nan')


def v(i, T=None):
    """Session mean of the quantity (accuracy, or the first of two conditions)."""
    return _f(_col(i, 'mean_a', T), '.3f')


def v2(i, T=None):
    """Session mean of the second condition of a paired row."""
    return _f(_col(i, 'mean_b', T), '.3f')


def d(i, T=None):
    """Signed effect: difference from 0.5 (one-sample rows) or between the two conditions (paired rows)."""
    return _f(_col(i, 'effect', T), '+.3f')


def n(i, T=None):
    x = _col(i, 'n', T)
    return 'n = n/a' if x != x else f'n = {int(x)}'


def k(i, T=None):
    """Number of sessions of a row, as a bare number."""
    return n(i, T)[4:]


def p(i, T=None):
    x = _col(i, 'p', T)
    return 'p n/a' if x != x else 'p < 0.001' if x < 0.001 else f'p = {x:.3f}' if x < 0.1 else f'p = {x:.2f}'


def ci(i, T=None):
    return f"95% CI {_f(_col(i, 'ci_lo', T), '+.3f')} to {_f(_col(i, 'ci_hi', T), '+.3f')}"


def lo(i, base=0.5):
    """Lower end of the confidence interval as an accuracy (base + lower bound of the effect)."""
    return _f(base + _col(i, 'ci_lo'), '.3f')


def per(i, animal, T=None):
    """Effect in one animal, from the per-animal column: '+0.012 (2 sessions)'."""
    m = re.search(rf'{re.escape(animal)}: ([+-][0-9.]+) \(n=(\d+)\)', str(_col(i, 'per_animal', T)))
    return 'n/a' if not m else f"{m.group(1).replace('-', '−')} ({m.group(2)} sessions)"


def n_animals_negative(i, T=None):
    """'6 of 7': animals whose mean effect is negative."""
    e = re.findall(r': ([+-][0-9.]+) \(n=', str(_col(i, 'per_animal', T)))
    return f"{sum(x.startswith('-') for x in e)} of {len(e)}" if e else 'n/a'


def cl(file, key, sign):
    """p value of the largest cluster of one sign in a map (clusters.csv)."""
    r = _C[(_C.file == file) & (_C.key == key) & (_C.sign == sign)] if len(_C) else _C
    return 'n/a' if not len(r) else f'{r.p.min():.3f}'


def cstart(file, key):
    """How long before the event the largest cluster of a map begins on the train axis, in s ('0.63')."""
    r = _C[(_C.file == file) & (_C.key == key)].sort_values('p') if len(_C) else _C
    return 'n/a' if not len(r) else f'{-r.train_from_s.iloc[0]:.2f}'


def p4_trials():
    """Median number of trials per session behind the target-position test (sessions that enter it)."""
    if not len(_W):
        return 'n/a'
    w = _W[(_W.test == 'T1') & (_W.step == 'backward') & (_W.lat == 'above120') & (_W.set == 'full')].dropna(subset=['acc_hemifield'])
    return f'{w.n_trials.median():.0f}' if len(w) else 'n/a'


_FM, _MM = 'maps_fef_sac_move-pur_move', 'maps_mouse_turn-turn'

SUMMARY = f"""# AM2. When in the trial does a choice readout carry over to the other task?

**Question.** At which times in a trial does a readout of the choice, trained in one task, still work in the other task? In the macaque: is the reversed transfer of TD neurons a response to where the target appears, and is the part that transfers already present before the movement?

**What we did.** We trained a linear readout of the choice at one time in one task. We tested it at every time in the same task and, unchanged, in the other task (mouse: {k('P6')} of 39 sessions; macaque: {k('P5a')} of 26 sessions). In the macaque we also trained readouts in three fixed windows of saccade trials (visual response, delay, movement) and applied them to pursuit trials.

**Result.** Mouse ({n('P6')} sessions): across-task accuracy is {v('mouse.full.across.early_cue')} in the first second after cue onset and {v('mouse.full.across.dec')} in the choice epoch; within-task accuracy is {v('mouse.full.within.early_cue')} and {v('mouse.full.within.dec')}. Macaque: the readout of the saccade visual response, applied to pursuit trials before the eye moves, gives {v('P4a')} for all choice neurons ({n('P4a')}, {p('P4a')}, not different from 0.5) and {v('T1.backward.above120.TD')} for TD neurons ({n('T1.backward.above120.TD')}); TI minus TD is {d('P4b')} ({n('P4b')}). On the same kind of trials (the target steps away from the movement), the readout from saccade onset, TD neurons only, applied at pursuit onset gives {v('T3.backward.any.TD')} ({n('T3.backward.any.TD')}). The readout of the saccade delay period applied at pursuit onset gives {v('P5a')} ({n('P5a')}, {p('P5a')}); TI {v('T2.all.any.TI')}, TD {v('T2.all.any.TD')} ({n('P5b')}).

**What it means for the paper.** In the mouse a choice readout transfers between tasks from the first second after the cue, and most in the choice epoch, the window the paper uses. In the macaque the reversed transfer of TD neurons is not explained by the visual response to the target. A small part of the shared choice signal is present in the delay, before any movement, and TI neurons carry it. This is consistent with a shared direction plan.

**Main caveat.** The target-position test is weak: it has a median of {p4_trials()} trials per session, and the TD and TI sets come from {k('P4b')} sessions of one monkey, so a small effect is not excluded. The side on which the target appears still matters at pursuit onset: TD transfer is {v('T3.backward.any.TD')} when the target steps away from the movement and {v('T3.forward.any.TD')} when it steps toward it. In the macaque, task is confounded with time in session (one block per task in 24 of 26 sessions).
"""

METHODS = """## Methods

**Data.** Mouse parietal cortex: 39 sessions, 7 mice, calcium imaging. Macaque frontal eye field: 26 sessions, 2 monkeys, spike counts. Only choice neurons were used. The choice is the turn side (mouse) or the side of the eye movement (macaque).

**Neuron sets.** snCCGP is the cross-task generalisation index of one neuron: how well a threshold on its activity that separates left from right choices in one task still separates them in the other task (0.5 = no carry-over; below 0.5 = the preferred side flips). TI = task-independent neurons, the quarter of choice neurons with the highest index. TD = task-dependent, the quarter with the lowest. They are the tails of one continuous distribution, not types. The index came from one half of the trials. Every readout used the other half.

**Readout.** A linear readout of the choice was trained on trials of one task at one time. It was tested on held-out trials of the same task (within-task accuracy) and, unchanged, on trials of the other task (across-task accuracy, or transfer). Activity was z-scored within each task. Accuracy is averaged over left and right trials, so chance is 0.5.

**Time.** Mouse: 200 ms windows. Turn onset is the frame the animal arrives at the end of the arm (the paper's convention); the animal enters the turn about 1 s earlier. The choice epoch is 2 to 1 s before turn onset. Macaque: 100 ms windows.

**Statistics.** The session is the unit. Tests are Wilcoxon signed-rank tests with bootstrap 95% confidence intervals over animals and sessions. Maps use a sign-flip cluster test. Floors: 8 trials per task and side, 12 choice neurons, 6 neurons per tail.
"""

FIG1 = f"""### Figure 1. Macaque: at which times does the choice readout work, within a task and across tasks?

**What is plotted.** Macaque frontal eye field, all choice neurons, {n('fef.dw.sac_move-pur_move.ztask.full.across')} sessions. Each map is the accuracy of the choice readout. The vertical axis is the time at which the readout was trained. The horizontal axis is the time at which it was tested. Columns 1 and 2: within the saccade task and within the pursuit task. Columns 3 and 4: transfer, saccade to pursuit and pursuit to saccade. Columns 5 and 6: the same transfer without z-scoring within each task (one fixed scale per neuron). Column 7: columns 5 and 6 minus columns 3 and 4, where training time equals testing time. Rows: three pairs of events (target onset with target-motion onset; saccade onset with pursuit onset; target onset with pursuit onset).

**How to read it.** Red is above 0.5: the readout names the choice correctly. White is 0.5, chance. Blue is below 0.5: it names the opposite side. Black contours enclose regions that differ from 0.5 across sessions (cluster-corrected, p < 0.05). On the diagonal the readout is trained and tested at the same time. Red away from the diagonal means that a readout from one time still works at another time.

**What it shows.** At movement onset within-task accuracy is {v('fef.dw.sac_move-pur_move.ztask.full.within')} and across-task accuracy is {v('fef.dw.sac_move-pur_move.ztask.full.across')} ({n('fef.dw.sac_move-pur_move.ztask.full.across')} sessions; both {p('fef.dw.sac_move-pur_move.ztask.full.across')} against 0.5). Transfer is significant in both directions and for all three pairs of events. It is weaker than the within-task readout everywhere. Before target onset all maps are at 0.5, as they should be. Without the z-score within each task, across-task accuracy at movement onset is {v('fef.dw.sac_move-pur_move.zfixed.full.across')}, a change of {d('fef.dw.sac_move-pur_move.full.across.zfixed-ztask')} ({p('fef.dw.sac_move-pur_move.full.across.zfixed-ztask')}). This part of the transfer gap disappears when each task's mean is subtracted, so it is a baseline or drift effect. Each task is one block in 24 of 26 sessions, so a difference between tasks cannot be told from a slow change over the session.
"""

FIG2 = f"""### Figure 2. Macaque: three readouts from fixed saccade windows, applied to pursuit trials

**What is plotted.** Three readouts were trained on saccade trials, each in one fixed window. Target-position test: the visual response, 50 to 200 ms after target onset. Direction-plan test: the delay, the last 300 ms before the go cue. Movement test: 50 ms before to 50 ms after saccade onset. Each readout was then applied to pursuit trials at every time. Curves show its accuracy against the side of the pursuit movement (mean ± SEM across sessions) for all choice neurons, TI, TD, a random set, and a set matched to TD in tuning strength and activity. Top row: backward-step trials, in which the target first steps to the side opposite to the pursuit. Second row: forward-step trials, in which it steps to the same side (one monkey only). Third row: all pursuit trials. Bottom row: the values in the grey test windows, one dot per session.

**How to read it.** On backward-step trials a readout that follows where the target is falls below 0.5. A readout that follows where the eye will move rises above 0.5. On forward-step trials both rise above 0.5, so only the top row separates them. The grey band is the test window. Green dashed lines mark the median pursuit onset of each monkey (S, Y). "n = a | b" gives the sessions behind the all-neuron curve and behind the subset curves. Bars at the bottom mark times that differ from 0.5 (cluster-corrected). All subset curves come from Monkey S.

**What it shows.** Target-position test (second column, top row; pursuit starts later than 120 ms, so the eye has not moved in the test window): accuracy 50 to 120 ms after target-motion onset is {v('P4a')} for all choice neurons ({n('P4a')} sessions, {p('P4a')}) and {v('T1.backward.above120.TD')} for TD ({n('T1.backward.above120.TD')}, {p('T1.backward.above120.TD')}). TI minus TD is {d('P4b')} ({n('P4b')}, {p('P4b')}). None differs from 0.5 or from zero. With trials of any latency the value for all choice neurons is {v('T1.backward.any.full')} ({n('T1.backward.any.full')}, {p('T1.backward.any.full')}); in Monkey S pursuit then starts inside the test window on most trials, so that number mixes the visual response with activity at pursuit onset. Movement test (last two columns): at pursuit onset on backward-step trials TD gives {v('T3.backward.any.TD')} ({n('T3.backward.any.TD')}, {p('T3.backward.any.TD')}) and TI gives {v('T3.backward.any.TI')}. On forward-step trials TD gives {v('T3.forward.any.TD')} and TI gives {v('T3.forward.any.TI')}. Direction-plan test (third column): at pursuit onset on all pursuit trials the delay readout gives {v('P5a')} ({n('P5a')}, {p('P5a')}), TI {v('T2.all.any.TI')} and TD {v('T2.all.any.TD')} (TI minus TD {d('P5b')}, {n('P5b')}, {p('P5b')}). On backward-step trials alone it gives {v('T2.backward.any.full')} ({n('T2.backward.any.full')}, {p('T2.backward.any.full')}).
"""

FIG3 = f"""### Figure 3. Mouse: the same maps, and the first second after the cue against the choice epoch

**What is plotted.** Mouse parietal cortex, all choice neurons, {n('P6')} sessions. Top row: the maps of Figure 1 with time measured from turn onset. Middle row: time measured from cue onset. Bottom row: one readout per window, in the first second after cue onset (early cue window) and in the choice epoch (2 to 1 s before turn onset). Panels 1 and 2: within-task and across-task accuracy, one grey line per session, black = mean. Panel 3: across-task against within-task accuracy, one dot per session. Panels 4 and 5: the same for TI, TD and random sets of equal size ({n('mouse.TI.across.dec')} sessions).

**How to read it.** Maps as in Figure 1. In panels 3 and 5 a point on the diagonal means that the readout works as well in the other task as in its own. A point on the horizontal line means that nothing transfers. Open symbols are the early cue window. Filled symbols are the choice epoch.

**What it shows.** The choice can be read out, within and across tasks, from cue onset to turn onset (contours), and accuracy grows toward the turn. The contour of the within-visual map already begins {cstart('maps_mouse_cue-cue', 'ztask__full__w1')} s before cue onset: a small choice signal is present before the cue (its size is printed in the control line under the results table). In the first second after cue onset across-task accuracy is {v('mouse.full.across.early_cue')} and within-task accuracy is {v('mouse.full.within.early_cue')}. In the choice epoch they are {v('mouse.full.across.dec')} and {v('mouse.full.within.dec')} ({n('P6')} sessions). Early minus choice epoch, across-task accuracy differs by {d('P6')} ({ci('P6')}, {p('P6')}; negative in {n_animals_negative('P6')} mice). The gap between within-task and across-task accuracy is the same in the two windows: {v('mouse.full.gap.early_cue')} and {v('mouse.full.gap.dec')} (difference {d('mouse.full.gap.early-dec')}, {p('mouse.full.gap.early-dec')}). The share of the within-task signal that transfers is {_f(_col('mouse.full.fraction.early-dec', 'mean_a'), '.2f')} early and {_f(_col('mouse.full.fraction.early-dec', 'mean_b'), '.2f')} in the choice epoch; the confidence interval of the difference includes zero ({ci('mouse.full.fraction.early-dec')}). TI and TD sets: in the choice epoch TI transfers with {v('mouse.TI.across.dec')} and TD with {v('mouse.TD.across.dec')} (difference {d('mouse.TI-TD.across.dec')}, {n('mouse.TI-TD.across.dec')}, {p('mouse.TI-TD.across.dec')}). In the first second they give {v('mouse.TI.across.early_cue')} and {v('mouse.TD.across.early_cue')} (difference {d('mouse.TI-TD.across.early_cue')}, {p('mouse.TI-TD.across.early_cue')}).
"""

FIG4 = f"""### Figure 4. Transfer by the TI and TD tails

**What is plotted.** Transfer for a set of TI neurons and a set of TD neurons of equal size (mouse: {n('mouse.dw.turn-turn.ztask.TI.across')} sessions; macaque: {n('fef.dw.sac_move-pur_move.ztask.TI.across')} sessions, one monkey). Each row is one direction of transfer. Columns 1 and 2: across-task accuracy maps for TI and for TD. Column 3: TI minus TD. Column 4: accuracy when the readout is tested in the choice epoch (mouse) or at movement onset (macaque) of the other task, as a function of the time at which it was trained.

**How to read it.** Maps as in Figure 1. In column 3 red means that TI transfers better than TD. In column 4 the grey band marks the same window in the training task. Bars at the bottom mark training times at which a curve differs from 0.5, or at which TI differs from TD (brown).

**What it shows.** Mouse, trained and tested in the choice epoch: TI gives {v('mouse.dw.turn-turn.ztask.TI.across')} and TD gives {v('mouse.dw.turn-turn.ztask.TD.across')} (difference {d('mouse.dw.turn-turn.ztask.TI-TD.across')}, {n('mouse.dw.turn-turn.ztask.TI-TD.across')}, {p('mouse.dw.turn-turn.ztask.TI-TD.across')}). TD stays above 0.5 before turn onset. A TD readout trained before turn onset and tested after it, or the reverse, falls below 0.5 (blue regions; cluster p = {cl(_MM, 'ztask__TD__a12', -1)} and {cl(_MM, 'ztask__TD__a21', -1)}, close to the 0.05 threshold). Macaque, at movement onset: TI gives {v('fef.dw.sac_move-pur_move.ztask.TI.across')}, a random set {v('fef.dw.sac_move-pur_move.ztask.random.across')} and TD {v('fef.dw.sac_move-pur_move.ztask.TD.across')} ({n('fef.dw.sac_move-pur_move.ztask.TD.across')}; TI minus TD {d('fef.dw.sac_move-pur_move.ztask.TI-TD.across')}, {p('fef.dw.sac_move-pur_move.ztask.TI-TD.across')}). The TD value is below 0.5 ({p('fef.dw.sac_move-pur_move.ztask.TD.across')}): the preferred side is reversed. It is confined to readouts trained and tested within about 150 ms of movement onset. The macaque TD maps carry no contour because, tested over the whole map, this region does not reach significance (cluster p = {cl(_FM, 'ztask__TD__a12', -1)} and {cl(_FM, 'ztask__TD__a21', -1)}); the curves in column 4 and the single value at movement onset do. The macaque rows compare two blocks recorded at different times in the session (one block per task in 24 of 26 sessions).
"""

RESULTS = r"""# Results table. Every number is read from results/am2/tests.csv (one row per test). The last column is the row id in that file.
from scipy.stats import wilcoxon
T, S, K, W = PL.table('tests').set_index('id'), PL.table('sessions'), PL.table('skipped'), PL.table('targeted_windows')
pd.set_option('display.max_colwidth', None); pd.set_option('display.max_rows', 200)
pv = lambda p: '' if p != p else '< 0.001' if p < 0.001 else f'{p:.3f}'

def row(text, i, kind, tab=None):
    # kind: 'acc' = an accuracy tested against 0.5; 'diff' = first minus second condition; 'zero' = a quantity tested against 0
    r = (T if tab is None else tab).loc[i]
    est = f'{r.mean_a:.3f} vs {r.mean_b:.3f}' if kind == 'diff' else f'{r.mean_a:.3f}'
    return {'test': text, 'n sessions': int(r.n), 'estimate': est, 'effect': f'{r.effect:+.3f}', '95% CI of the effect': f'[{r.ci_lo:+.3f}, {r.ci_hi:+.3f}]',
            'p (Wilcoxon)': pv(r.p), 'per animal: effect (n sessions)': r.per_animal, 'row id': i}

def show(title, rows, tab=None):
    R = pd.DataFrame([row(*x, tab=tab) for x in rows if x[1] in (T if tab is None else tab).index])
    print(title); display(R.set_index('test'))

print('effect = accuracy minus 0.5 (accuracy rows), first minus second condition (difference rows), or the value itself (rows tested against 0).\n'
      'CI = bootstrap over animals, then sessions (macaque: sessions within monkey). p = Wilcoxon signed-rank across sessions. Animals: 7 mice; monkeys S and Y.\n')
show('PRIMARY TESTS (pre-specified)', [
    ('Macaque, target-position test: readout of the saccade visual response, applied 50 to 120 ms after target-motion onset; backward-step trials with pursuit latency > 120 ms; all choice neurons; accuracy', 'P4a', 'acc'),
    ('Macaque, target-position test: TI minus TD', 'P4b', 'diff'),
    ('Macaque, direction-plan test: readout of the saccade delay period, applied at pursuit onset (-50 to 50 ms); all pursuit trials; all choice neurons; accuracy', 'P5a', 'acc'),
    ('Macaque, direction-plan test: TI minus TD', 'P5b', 'diff'),
    ('Mouse: across-task accuracy, first second after cue onset minus choice epoch; all choice neurons', 'P6', 'diff')])
show('SUPPORTING NUMBERS, MACAQUE (exploratory; accuracy against the side of the pursuit movement)', [
    ('Target-position test, TD', 'T1.backward.above120.TD', 'acc'), ('Target-position test, TI', 'T1.backward.above120.TI', 'acc'),
    ('Target-position test, all choice neurons, backward-step trials of any latency', 'T1.backward.any.full', 'acc'),
    ('Target-position test, all choice neurons, forward-step trials (target on the movement side), latency > 120 ms', 'T1.forward.above120.full', 'acc'),
    ('Movement test (readout from saccade onset, applied at pursuit onset), backward-step trials, TD', 'T3.backward.any.TD', 'acc'),
    ('Movement test, backward-step trials, TI', 'T3.backward.any.TI', 'acc'),
    ('Movement test, forward-step trials, TD', 'T3.forward.any.TD', 'acc'), ('Movement test, forward-step trials, TI', 'T3.forward.any.TI', 'acc'),
    ('Movement test, forward-step minus backward-step trials, TD', 'T3.forward-backward.any.TD', 'diff'),
    ('Movement test, forward-step minus backward-step trials, TI', 'T3.forward-backward.any.TI', 'diff'),
    ('Movement test, TI minus TD, backward-step trials', 'T3.backward.any.TI-TD', 'diff'), ('Movement test, TI minus TD, forward-step trials', 'T3.forward.any.TI-TD', 'diff'),
    ('Direction-plan test, TI', 'T2.all.any.TI', 'acc'), ('Direction-plan test, TD', 'T2.all.any.TD', 'acc'),
    ('Direction-plan test, all choice neurons, backward-step trials only', 'T2.backward.any.full', 'acc'),
    ('Direction-plan test, all choice neurons, forward-step trials only', 'T2.forward.any.full', 'acc'),
    ('Direction-plan test, TI, backward-step trials only', 'T2.backward.any.TI', 'acc'),
    ('Maps at movement onset: within-task accuracy, all choice neurons', 'fef.dw.sac_move-pur_move.ztask.full.within', 'acc'),
    ('Maps at movement onset: across-task accuracy, all choice neurons', 'fef.dw.sac_move-pur_move.ztask.full.across', 'acc'),
    ('Maps at movement onset: across-task accuracy, TI', 'fef.dw.sac_move-pur_move.ztask.TI.across', 'acc'),
    ('Maps at movement onset: across-task accuracy, TD', 'fef.dw.sac_move-pur_move.ztask.TD.across', 'acc'),
    ('Maps at movement onset: across-task accuracy, random set', 'fef.dw.sac_move-pur_move.ztask.random.across', 'acc'),
    ('Maps at movement onset: across-task accuracy without the z-score within each task, minus with it', 'fef.dw.sac_move-pur_move.full.across.zfixed-ztask', 'diff')])
show('SUPPORTING NUMBERS, MOUSE (exploratory)', [
    ('Across-task accuracy, first second after cue onset', 'mouse.full.across.early_cue', 'acc'), ('Across-task accuracy, choice epoch', 'mouse.full.across.dec', 'acc'),
    ('Within-task accuracy, first second after cue onset', 'mouse.full.within.early_cue', 'acc'), ('Within-task accuracy, choice epoch', 'mouse.full.within.dec', 'acc'),
    ('Within-task minus across-task accuracy, first second', 'mouse.full.gap.early_cue', 'zero'), ('Within-task minus across-task accuracy, choice epoch', 'mouse.full.gap.dec', 'zero'),
    ('Within-task minus across-task accuracy: first second minus choice epoch', 'mouse.full.gap.early-dec', 'diff'),
    ('Share of the within-task signal that transfers, (across - 0.5) / (within - 0.5) of the session means: first second vs choice epoch (no per-session test)', 'mouse.full.fraction.early-dec', 'diff'),
    ('Across-task accuracy, TI minus TD, first second', 'mouse.TI-TD.across.early_cue', 'diff'), ('Across-task accuracy, TI minus TD, choice epoch', 'mouse.TI-TD.across.dec', 'diff'),
    ('Maps, trained and tested in the choice epoch: across-task accuracy, TI minus TD', 'mouse.dw.turn-turn.ztask.TI-TD.across', 'diff'),
    ('Maps, choice epoch: across-task accuracy without the z-score within each task, minus with it', 'mouse.dw.turn-turn.full.across.zfixed-ztask', 'diff')])
entry = os.path.join(os.path.dirname(P.results('am2', 'tests.csv')) + '_entry', 'tests.csv')        # the turn-entry sensitivity run
if os.path.exists(entry):
    E = pd.read_csv(entry).set_index('id')
    show('SENSITIVITY, MOUSE: the late window placed 2 to 1 s before the animal enters the turn (instead of before it reaches the end of the arm)', [
        ('Across-task accuracy, first second after cue onset minus late window', 'P6', 'diff'), ('Across-task accuracy, TI minus TD, late window', 'mouse.TI-TD.across.dec', 'diff')], tab=E)

# which sessions entered each test
m, f, MS = S[S.tag == 'mouse'], S[S.tag == 'fef'], PL.table('mouse_summary')
p4 = W[(W.test == 'T1') & (W.step == 'backward') & (W.lat == 'above120') & (W.set == 'full')] if len(W) else W
if len(MS):
    print(f"SESSIONS. Mouse: {len(m)} recorded; {MS.sid.nunique()} enter the maps and the early-cue test (the others have fewer than 8 trials on one side of a task "
          f"once trials shorter than 4.5 s are left out); {MS[MS.set == 'TI'].sid.nunique()} of them have at least 6 TI and 6 TD neurons.")
if len(p4):
    e = p4.dropna(subset=['acc_hemifield'])
    print(f"Macaque: {len(f)} recorded; {int(f.has_full.sum())} with at least 12 choice neurons (monkey S {int((f.has_full & (f.animal == 'S')).sum())}, monkey Y {int((f.has_full & (f.animal == 'Y')).sum())}); "
          f"{int(f.has_sub.sum())} with at least 6 TI and 6 TD neurons (all monkey {', '.join(sorted(f[f.has_sub].animal.unique()))}).\n"
          f"Target-position test: {len(e)} sessions have at least 8 backward-step trials per side with pursuit latency > 120 ms (monkey S {int((e.animal == 'S').sum())}, monkey Y {int((e.animal == 'Y').sum())}); "
          f"trials per session: median {e.n_trials.median():.0f}, range {e.n_trials.min()} to {e.n_trials.max()}; monkey S alone: median {e[e.animal == 'S'].n_trials.median():.0f}.")
if len(K):                                                         # sessions left out, by reason (results/am2/skipped.csv)
    who = lambda tag, part: sorted(K[(K.tag == tag) & K.part.str.startswith(part)].sid.unique())
    line = lambda text, ids: print(f'  {text}: {len(ids)}' + (f" ({', '.join(ids)})" if ids else ''))
    print('SESSIONS LEFT OUT, BY REASON')
    line('Mouse, fewer than 8 trials on one side of a task once trials shorter than 4.5 s are left out (no maps, no early-cue test)', who('mouse', 'maps turn-turn'))
    line('Mouse, fewer than 6 neurons in the TI or the TD tail (no TI and TD sets)', who('mouse', 'TI / TD'))
    line('Macaque, fewer than 12 choice neurons (not analysed)', who('fef', 'all choice neurons'))
    line('Macaque, fewer than 6 neurons in the TI or the TD tail (no TI and TD sets)', who('fef', 'TI / TD'))
    line('Macaque, target-position test: fewer than 8 backward-step trials per side with pursuit latency > 120 ms', who('fef', 'T1 test window, backward-step trials, pursuit latency > 120 ms'))
    print('  Monkey Y has no forward-step trials, so its sessions are absent from every forward-step row.')

# control: accuracy before the cue (mouse) or before the target (macaque), read from the saved maps; it should be 0.5
for name, label, half in (('maps_mouse_cue-cue', 'Mouse, last second before cue onset', 0.1), ('maps_fef_sac_targ-pur_targ', 'Macaque, last 190 ms before target onset', 0.05)):
    z = PL.npz(name)
    if z is None:
        continue
    b1, b2 = (np.flatnonzero(t + half <= 1e-9) for t in (z['t1'], z['t2']))          # windows that end at or before the event
    g = lambda k, r, c: np.nanmean(z[f'sess__ztask__full__{k}'].astype(float)[:, r, c], 1)
    wi, ac = 0.5 * (g('w1', b1, b1) + g('w2', b2, b2)), 0.5 * (g('a12', b1, b2) + g('a21', b2, b1))
    print(f'CONTROL. {label}, all choice neurons, {len(wi)} sessions: within-task accuracy {wi.mean():.3f} (p = {wilcoxon(wi - 0.5).pvalue:.3f} against 0.5), '
          f'across-task accuracy {ac.mean():.3f} (p = {wilcoxon(ac - 0.5).pvalue:.3f}).')
print(f'The full table ({len(T)} rows: all neuron sets, step types and windows) is results/am2/tests.csv; clusters are in results/am2/clusters.csv.')
"""

VERDICTS = r"""# Verdict table: one row per pre-specified test. Numbers from results/am2/tests.csv, verdicts from results/am2/verdicts.csv.
V = PL.table('verdicts').set_index('id')
a = lambda i: f'{T.loc[i].mean_a:.3f} (n = {int(T.loc[i].n)}, p {"< 0.001" if T.loc[i].p < 0.001 else "= %.3f" % T.loc[i].p})' if i in T.index else 'no eligible session'
dd = lambda i: (f'{T.loc[i].effect:+.3f} (95% CI {T.loc[i].ci_lo:+.3f} to {T.loc[i].ci_hi:+.3f}, n = {int(T.loc[i].n)}, p {"< 0.001" if T.loc[i].p < 0.001 else "= %.3f" % T.loc[i].p})'
                if i in T.index else 'no eligible session')
vd = lambda i: V.loc[i, 'verdict'] if i in V.index else 'not testable'
rows = [
    {'test': 'Target position (macaque)',
     'what was tested': 'A readout of the saccade visual response was applied to pursuit trials 50 to 120 ms after the target started to move, before the eye moved. '
                        'Only trials in which the target first stepped to the side opposite to the pursuit were used.',
     'prediction': 'If the reversed transfer of TD neurons is a response to where the target is: accuracy against the movement side below 0.5, and lower for TD than for TI.',
     'observed in the mouse': 'not tested (macaque only)',
     'observed in the macaque': f'all choice neurons {a("P4a")}; TD {a("T1.backward.above120.TD")}; TI minus TD {dd("P4b")}. For comparison, TD at pursuit onset with the readout from saccade onset: {a("T3.backward.any.TD")}.',
     'verdict': vd('P4'), 'deciding number': f'all choice neurons {a("P4a")}'},
    {'test': 'Direction plan (macaque)',
     'what was tested': 'A readout of the saccade delay period (last 300 ms before the go cue) was applied to pursuit trials at pursuit onset.',
     'prediction': 'If the shared choice signal is a plan for the movement direction: accuracy above 0.5, and higher for TI than for TD.',
     'observed in the mouse': 'not tested (macaque only)',
     'observed in the macaque': f'all choice neurons {a("P5a")}; TI {a("T2.all.any.TI")}; TD {a("T2.all.any.TD")}; TI minus TD {dd("P5b")}.',
     'verdict': vd('P5'), 'deciding number': f'all choice neurons {a("P5a")}; TI minus TD {dd("P5b")}'},
    {'test': 'Early against late transfer (mouse)',
     'what was tested': 'Across-task accuracy of the choice readout in the first second after cue onset, compared with the choice epoch (2 to 1 s before turn onset).',
     'prediction': 'Across-task accuracy is lower in the first second than in the choice epoch.',
     'observed in the mouse': f'first second {a("mouse.full.across.early_cue")}; choice epoch {a("mouse.full.across.dec")}; difference {dd("P6")}. '
                              f'Within-task accuracy: {a("mouse.full.within.early_cue")} and {a("mouse.full.within.dec")}.',
     'observed in the macaque': 'not tested (mouse only)',
     'verdict': vd('P6'), 'deciding number': f'difference {dd("P6")}'}]
display(pd.DataFrame(rows).set_index('test'))
print('Verdict rule, fixed before the full run: "supports" = every part of the prediction has the predicted sign with p < 0.05 across sessions; "partly" = some parts do;\n'
      '"against" = no part does and at least one has the opposite sign with p < 0.05; "not decided" = no part is significant in either direction; "not testable" = fewer than 6 sessions.')
"""

INTERPRETATION = f"""## Interpretation

- **Mouse: transfer is present from the first second after the cue and grows toward the turn.** Across-task accuracy is {v('mouse.full.across.early_cue')} in the first second and {v('mouse.full.across.dec')} in the choice epoch ({n('P6')} sessions, 7 mice; difference {d('P6')}, {p('P6')}). The prediction "lower early" is supported.
- **The data do not show that the early choice signal is more task-specific.** Within-task accuracy is also low early ({v('mouse.full.within.early_cue')}). The gap between within-task and across-task accuracy is the same early and late ({v('mouse.full.gap.early_cue')} and {v('mouse.full.gap.dec')}). The share that transfers is lower early, but its confidence interval includes zero. What is early is a weak choice signal, not a larger transfer gap. Part of that signal is present before the cue (control line under the results table), so it is not all a response to the cue. Whether the gap itself is early cannot be decided from these data.
- **In the mouse the TI and TD tails separate in the choice epoch, not detectably in the first second.** Choice epoch: TI {v('mouse.TI.across.dec')}, TD {v('mouse.TD.across.dec')} ({n('mouse.TI-TD.across.dec')}, {p('mouse.TI-TD.across.dec')}). First second: {v('mouse.TI.across.early_cue')} and {v('mouse.TD.across.early_cue')} ({p('mouse.TI-TD.across.early_cue')}).
- **Macaque, target position: not decided.** The readout of the visual target response is near 0.5 ({v('P4a')}, {n('P4a')}; TD {v('T1.backward.above120.TD')}, {n('T1.backward.above120.TD')}), while TD-only transfer at pursuit onset is below 0.5 ({v('T3.backward.any.TD')}, {n('T3.backward.any.TD')}). The reversal is therefore not explained by the visual target response. This is a weak negative result. The test has a median of {p4_trials()} trials per session, and {k('P4b')} sessions of one monkey for TD and TI. Its confidence interval still allows an accuracy as low as {lo('P4a')} for all choice neurons and {lo('T1.backward.above120.TD')} for TD. It excludes an effect as large as the reversal at pursuit onset. With trials of any latency the value is {v('T1.backward.any.full')} ({n('T1.backward.any.full')}, {p('T1.backward.any.full')}), but in Monkey S pursuit then starts inside the test window on most trials, so that number does not isolate the visual response.
- **The side of the target still matters at pursuit onset, equally for TI and TD.** With the readout from saccade onset, TD gives {v('T3.backward.any.TD')} when the target steps away from the movement and {v('T3.forward.any.TD')} when it steps toward it. TI gives {v('T3.backward.any.TI')} and {v('T3.forward.any.TI')}. The shift is the same for both tails ({d('T3.forward-backward.any.TD')} and {d('T3.forward-backward.any.TI')}, {n('T3.forward-backward.any.TD')}). The difference between the tails is also the same for both step types ({d('T3.backward.any.TI-TD')} and {d('T3.forward.any.TI-TD')}). So where the target appears changes transfer for the whole population, and it does not account for the difference between TI and TD. This comparison is exploratory and comes from one monkey.
- **Macaque, direction plan: supported, and small.** The delay readout applied at pursuit onset gives {v('P5a')} ({n('P5a')}, {p('P5a')}), and TI carries more of it than TD ({v('T2.all.any.TI')} against {v('T2.all.any.TD')}, {n('P5b')}, {p('P5b')}). This is consistent with a shared direction plan. Two limits. On backward-step trials alone the value is {v('T2.backward.any.full')} ({p('T2.backward.any.full')}), and in Monkey Y, which has only such trials, accuracy minus 0.5 is {per('P5a', 'Y')}. In the saccade task the remembered target location and the planned direction are the same, so this readout cannot tell a movement plan from a memory of where the target was.
- **Macaque across-task numbers compare two blocks.** Each task is one block in 24 of 26 sessions, so task is confounded with time in session. Subtracting each task's mean removes a shift in baseline; without it across-task accuracy at movement onset changes by {d('fef.dw.sac_move-pur_move.full.across.zfixed-ztask')}, and that part is a baseline or drift effect. The remaining gap ({v('fef.dw.sac_move-pur_move.ztask.full.across')} across against {v('fef.dw.sac_move-pur_move.ztask.full.within')} within) could still include slow changes in tuning over the session. These data cannot separate that from a difference between tasks.
- **The mouse result holds, with a smaller difference, when turn onset is defined differently.** With the late window placed 2 to 1 s before the animal enters the turn, across-task accuracy is still lower in the first second ({v('P6', _E)} against {v2('P6', _E)}, difference {d('P6', _E)}, {n('P6', _E)}, {p('P6', _E)}). The difference is smaller because that window lies about 1 s earlier in the trial.
"""

CELLS = [('md', SUMMARY), ('md', METHODS),
         ('md', FIG1), ('code', "from analysis.adapted_methods.lib import plots_am2 as PL\n_ = PL.fig1_fef_matrices(save=False)"),
         ('md', FIG2), ('code', '_ = PL.fig2_fef_targeted(save=False)'),
         ('md', FIG3), ('code', '_ = PL.fig3_mouse_matrices(save=False)'),
         ('md', FIG4), ('code', '_ = PL.fig4_ti_td(save=False)'),
         ('code', RESULTS), ('code', VERDICTS), ('md', INTERPRETATION)]
