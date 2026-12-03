"""Cells of the thin notebook AM3_readout_weights.ipynb (built by build_notebooks.py; a setup cell is prepended there).

The notebook only reads analysis/adapted_methods/results/am3/ (results/smoke/am3/ when AM_SMOKE=1), redraws the five
figures with lib/plots_am3.py and prints the tables. All computation is in run_am3.py.

Every number in the text cells is read from the results files (tests.csv, accuracy.csv, time_clusters.csv, sessions.csv,
meta.json, time_fef.npz) when the builder imports this module, so the prose cannot drift from the tables: rebuild the
notebook after a rerun. The wording was written for the full run of 2026-10-11; if a rerun changes a sign or a verdict,
the sentences around the numbers have to be read again.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

NAME = 'AM3_readout_weights'

# ═══ numbers for the text, from the results files ════════════════════════════════════════════════════════════════════
_SMOKE = '--smoke' in sys.argv or os.environ.get('AM_SMOKE') == '1'
_RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results', *(('smoke',) if _SMOKE else ()), 'am3')
_NA = 'n/a'
_WIN = {'mouse': ('dec', 'fig3f'), 'fef': ('move',)}                       # primary window first
_Q = {'rho': 'Spearman rho(|weight|, snCCGP)', 'prho': 'partial rho(|weight|, snCCGP | tuning strength, activity)',
      'rho_int': 'rho(|weight|, snCCGP), intermediate neurons only', 'match': 'mean normalised |weight|, TD - tuning-matched to TD',
      'sw_TD': 'mean signed weight, TD', 'sw1_TD': 'mean weight signed by the task-1 preferred side, TD',
      'sw2_TD': 'mean weight signed by the task-2 preferred side, TD', 'TI': 'share of |weight| / share of neurons, TI',
      'Int': 'share of |weight| / share of neurons, Int', 'TD': 'share of |weight| / share of neurons, TD',
      'r_w1': 'Pearson r across neurons between |weight| and |weight| of the task-1 choice readout',
      'r_w2': 'Pearson r across neurons between |weight| and |weight| of the task-2 choice readout'}


def _read(name):
    f = os.path.join(_RES, name)
    try:
        return pd.read_csv(f) if os.path.exists(f) else pd.DataFrame()
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


_T, _ACC, _CL, _S = (_read(n) for n in ('tests.csv', 'accuracy.csv', 'time_clusters.csv', 'sessions.csv'))
_M = json.load(open(os.path.join(_RES, 'meta.json'))) if os.path.exists(os.path.join(_RES, 'meta.json')) else {}


def _num(x, signed=True, digits=2):
    """'+0.21' / '−0.05'; one more decimal when the value would otherwise print as 0.00."""
    if x is None or not np.isfinite(x):
        return _NA
    d = digits if abs(x) >= 0.95 * 10 ** -digits else digits + 1
    return (f'{x:+.{d}f}' if signed else f'{x:.{d}f}').replace('-', '−')


class _R:
    """One row of tests.csv (species, readout, quantity, kind; second=True: the mouse window the index comes from)
    with the strings the text needs. Everything is 'n/a' when the row is absent (e.g. in a smoke test)."""

    def __init__(self, tag, readout, q, kind='logit', second=False):
        self.r = None
        if len(_T) and (not second or len(_WIN[tag]) > 1):
            d = _T[(_T.species == tag) & (_T.window == _WIN[tag][1 if second else 0]) & (_T.readout == readout) & (_T.kind == kind) & (_T.quantity == _Q[q])]
            self.r = d.iloc[0] if len(d) else None

    def _g(self, c):
        return None if self.r is None else float(self.r[c])

    e = property(lambda s: _num(s._g('effect')))                              # mean difference from the reference, signed
    ci = property(lambda s: f"{_num(s._g('ci_lo'))} to {_num(s._g('ci_hi'))}")   # hierarchical-bootstrap 95% CI of the effect
    m = property(lambda s: _num(s._g('mean'), signed=False))                  # mean value
    mb = property(lambda s: _num(s._g('mean_b_or_reference'), signed=False))  # mean of the second member of a pair
    n = property(lambda s: _NA if s.r is None else str(int(s.r.n)))

    @property
    def p(self):
        v = self._g('p_wilcoxon')
        return _NA if v is None or not np.isfinite(v) else ('p < 0.001' if v < 0.001 else f'p = {v:.3f}' if v < 0.1 else f'p = {v:.2f}')

    def _k(self, above):
        if self.r is None:
            return _NA
        k = int(round(self.r.frac_sessions_positive * self.r.n))
        return f'{k if above else int(self.r.n) - k} of {int(self.r.n)}'

    up = property(lambda s: s._k(True))                                        # sessions above the reference
    down = property(lambda s: s._k(False))


def _span(tag, readout, kinds, q='rho'):
    """'+0.19 to +0.30': smallest and largest mean over several readout types."""
    v = [x for x in (_R(tag, readout, q, k)._g('effect') for k in kinds) if x is not None]
    return f'{_num(min(v))} to {_num(max(v))}' if v else _NA


def _acc(tag, readout, col='acc'):
    if not len(_ACC):
        return _NA
    d = _ACC[(_ACC.tag == tag) & (_ACC.window == _WIN[tag][0]) & (_ACC.readout == readout) & (_ACC.kind == 'logit')]
    return _NA if not len(d) else (f'{int(d[col].iloc[0])} of {int(d.n.iloc[0])}' if col == 'n_above_null' else _num(float(d[col].iloc[0]), signed=False))


def _cluster(tag, readout, part, sign):
    """The largest cluster with p < 0.05 of one part of the index against 1: dict(t0, t1, p, n) or None."""
    if not len(_CL):
        return None
    d = _CL[(_CL.tag == tag) & (_CL.readout == readout) & (_CL.kind == 'logit') & _CL.quantity.str.endswith(f'- 1, {part}') & (_CL['sign'] == sign) & (_CL.p < 0.05)]
    return None if not len(d) else d.loc[d['size'].idxmax()]


def _when(t, digits=1):
    return _NA if t is None else f'{abs(t):.{digits}f} s {"before" if t < 0 else "after"}'


def _cl(tag, readout, part, sign, what, digits=1):
    c = _cluster(tag, readout, part, sign)
    if c is None:
        return _NA
    return {'t0': _when(c.t_start, digits), 't1': _when(c.t_end, digits), 'p': f'p = {c.p:.3f}', 'n': str(int(c.n_sessions))}[what]


def _who(part):
    """'14 sessions of Monkey S and 2 of Monkey Y': the macaque sessions behind one part of the index (primary window)."""
    g = _M.get('n_sessions_group', {}).get('fef', {}).get(_WIN['fef'][0], {}).get(part, {})
    s = ' and '.join(f'{v} of Monkey {k}' for k, v in g.items())
    return s.replace(' of ', ' sessions of ', 1) if g else _NA


def _opposite(tag):
    """'249 of 254 (98%)': TD neurons with opposite preferred sides in the two tasks, in the sessions of the signed-weight test."""
    if not len(_S):
        return _NA
    d = _S[(_S.tag == tag) & (_S.window == _WIN[tag][0]) & (_S.readout == 'pooled') & (_S.kind == 'logit') & _S.sw_TD.notna()]
    return f'{int(d.n_opp_TD.sum())} of {int(d.n_TD.sum())} ({d.n_opp_TD.sum() / d.n_TD.sum():.0%})' if len(d) and d.n_TD.sum() else _NA


def _match_ti():
    """'41%': share of the macaque tuning-matched neurons that lie in the TI tail (mean over sessions)."""
    v = _M.get('match_quality', {}).get('fef', {}).get('nonTD', {}).get('match_frac_TI')
    return _NA if v is None else f'{v:.0%}'


def _time_n(tag):
    return str(_M.get('n_sessions_eligible', {}).get(tag, {}).get('time', _NA))


def _pursuit_before_motion():
    """Mean accuracy of the both-task readout on pursuit trials in the bins at least 0.2 s before movement onset."""
    f = os.path.join(_RES, 'time_fef.npz')
    if not os.path.exists(f):
        return _NA
    z = np.load(f, allow_pickle=False)
    return _num(float(z['acc'][:, list(z['readouts']).index('pooled'), 0][:, z['t'] <= -0.2, 2].mean()), signed=False)


_nm, _nf = (str(_M.get('n_sessions_eligible', {}).get(t, {}).get(_WIN[t][0], _NA)) for t in ('mouse', 'fef'))
bm, bf = _R('mouse', 'pooled', 'rho'), _R('fef', 'pooled', 'rho')            # both-task readout, correlation with the index
xm, xf = _R('mouse', 'xor', 'rho'), _R('fef', 'xor', 'rho')                  # interaction readout
p8, p8b, p8bm = _R('fef', 'pooled', 'sw_TD'), _R('fef', 'pooled', 'match'), _R('mouse', 'pooled', 'match')
im, if_ = _R('mouse', 'pooled', 'rho_int'), _R('fef', 'pooled', 'rho_int')   # intermediate neurons only
pbm, pbf, pxm, pxf = _R('mouse', 'pooled', 'prho'), _R('fef', 'pooled', 'prho'), _R('mouse', 'xor', 'prho'), _R('fef', 'xor', 'prho')
sh = {(t, r, g): _R(t, r, g) for t in ('mouse', 'fef') for r in ('w1', 'pooled', 'xor') for g in ('TI', 'Int', 'TD')}   # share / size
mxm, mxf = _R('mouse', 'xor', 'match'), _R('fef', 'xor', 'match')
w1m, w2m, w1f, w2f = _R('mouse', 'w1', 'sw_TD'), _R('mouse', 'w2', 'sw_TD'), _R('fef', 'w1', 'sw_TD'), _R('fef', 'w2', 'sw_TD')
s1f, s2f = _R('fef', 'pooled', 'sw1_TD'), _R('fef', 'pooled', 'sw2_TD')
patbm, patbf, patxm, patxf = _R('mouse', 'pooled', 'rho', 'pat'), _R('fef', 'pooled', 'rho', 'pat'), _R('mouse', 'xor', 'rho', 'pat'), _R('fef', 'xor', 'rho', 'pat')
patzf, r1f, r2f = _R('fef', 'xor', 'rho', 'pat_zt'), _R('fef', 'xor', 'r_w1', 'pat'), _R('fef', 'xor', 'r_w2', 'pat')
b2m, x2m, m2m = _R('mouse', 'pooled', 'rho', second=True), _R('mouse', 'xor', 'rho', second=True), _R('mouse', 'pooled', 'match', second=True)
_ti_who, _td_who = _who('TI'), _who('TD')
_KINDS = ('logit', 'logit_lo', 'logit_hi', 'cd', 'pat')

# ═══ text cells ══════════════════════════════════════════════════════════════════════════════════════════════════════
SUMMARY = f"""# AM3. Which neurons does a readout rely on, along the generalisation index?

**Question.** A linear readout gives every neuron a weight. Does that weight depend on where the neuron sits on the generalisation index, and does this change with what the readout is for? (snCCGP, the cross-task generalisation index: how well a threshold on one neuron's activity that separates left from right choices in one task still separates them in the other task; 0.5 = no carry-over, below 0.5 = the preferred side flips.)

**What we did.** In every session we trained linear readouts on all choice neurons recorded together. One readout had to report the choice in both tasks. Another had to give opposite answers for the same choice in the two tasks (the task-by-choice interaction, also called XOR). We then compared each neuron's absolute weight with its index, which was measured on separate trials.

**Result.** The both-task readout puts more weight on neurons with a higher index: rank correlation {bm.e} in the mouse ({bm.n} sessions, 95% CI {bm.ci}) and {bf.e} in the macaque ({bf.n} sessions, CI {bf.ci}). The interaction readout does not prefer the low end of the index: {xm.e} (mouse, CI {xm.ci}) and {xf.e} (macaque, CI {xf.ci}). In the macaque, TD neurons get less weight in the both-task readout than other neurons with the same tuning strength: {p8b.m} against {p8b.mb} of the session-mean weight (difference {p8b.e}, CI {p8b.ci}, lower in {p8b.down} sessions). TD = task-dependent neurons, the quarter of choice neurons with the lowest index; TI = task-independent neurons, the quarter with the highest; they are the two tails of one continuous distribution, not types.

**What it means for the paper.** A readout that must work in both tasks relies on neurons in a graded way along the index. In the macaque it also gives TD neurons less weight than their tuning alone would earn. This is consistent with a continuum and with the removal results of Figure 4. The prediction that the interaction readout relies on low-index neurons is not supported by the pre-specified measure.

**Main caveat.** The positive result is partly expected by construction: a high index means that a neuron keeps its preferred side across tasks, and that is what a both-task readout needs. In the macaque, task identity is confounded with time in session (one block per task in 24 of 26 sessions), and the two tails of the index are sampled almost only in one monkey.
"""

METHODS = f"""## Methods

**Data.** Mouse posterior parietal cortex (two-photon imaging; {_nm} of 39 sessions, 7 mice) and macaque frontal eye field (Neuropixels; {_nf} of 26 sessions, 2 monkeys); choice neurons only. The choice is the turn side (mouse) or the hemifield of the eye movement (macaque). Tasks: visual and auditory (mouse), saccade and pursuit (macaque).

**Trial split.** Trials were split into two interleaved halves. The index and the TI and TD tails come from one half. All readouts were trained and tested on the other.

**Activity.** Mouse: mean fluorescence in the choice epoch, 2 to 1 s before turn onset. Turn onset is the frame at which the animal arrives at the end of the arm (the start of the inter-trial interval); the animal enters the turn about 1 s earlier. Macaque: spike count within 50 ms of movement onset.

**Readouts.** A linear readout of the choice (regularised logistic regression) was trained on trials of one task, or of both tasks together. The interaction readout separated task-1 left and task-2 right trials from task-1 right and task-2 left trials. Trial numbers were equalised across the four task-by-side groups. Accuracy is cross-validated.

**Measures.** Absolute weight divided by the session mean, and its Spearman rank correlation with the index in each session. Activation patterns (how strongly each neuron co-varies with the readout output) are shown beside the weights, because a weight can be large for a neuron that only cancels noise.

**Statistics.** The session is the unit. Wilcoxon signed-rank tests; confidence intervals from a bootstrap over animals and sessions. Sessions needed at least 12 choice neurons and 8 trials per task and side.
"""

LOAD = """from IPython.display import display
from analysis.adapted_methods.lib import plots_am3 as PL
show = lambda fig: (display(fig), PL.plt.close(fig))[0]

M = PL.meta()
print('smoke test (2 sessions per species)' if M.get('smoke') else 'full run')
print('Sessions that entered (single-window readouts, time-resolved readouts):',
      {PL.SPECIES_WORD[t]: (max(n for w, n in v.items() if w != 'time'), v['time']) for t, v in M.get('n_sessions_eligible', {}).items()})
print('\\nSessions left out, with the reason (part: dec = mouse choice epoch, fig3f = mouse window the index comes from, move = macaque movement window, time = time-resolved readouts):')
display(PL.table('skipped.csv'))
print('Sessions behind each part of the index (a part needs at least 6 such neurons in a session; all = every session that entered; matchTD = TD against tuning-matched neurons):')
display(PL.group_sessions())"""

FIG1 = f"""### Figure 1. Absolute weight against the index

**What is plotted.** The absolute weight of a neuron, divided by the session mean (1 = an average neuron), against its index. Columns: the choice readout of task 1, the choice readout of task 2, the both-task readout (panel title "Pooled choice, both tasks") and the interaction readout (panel title "XOR"). Top row: mouse, choice epoch. Bottom row: macaque, movement onset. Each dot is the mean of one twentieth of a session's neurons, ordered by index, averaged over sessions (bars: SEM). The solid line is a smooth fit of the weights and the dashed line that of the activation patterns. Vertical dashed lines mark the upper limit of the TD tail (black) and the lower limit of the TI tail (blue).

**How to read it.** A curve that rises to the right means that the readout relies more on neurons whose choice signal carries over between tasks. A curve that falls to the right means that it relies more on neurons whose preferred side changes between tasks. The number in each panel is the rank correlation between absolute weight and index, averaged over sessions.

**What it shows.** Both-task readout: the weight rises with the index ({bm.e}, {bm.n} mouse sessions; {bf.e}, {bf.n} macaque sessions). It also rises among the intermediate neurons alone ({im.e}, {im.n} mouse sessions; {if_.e}, {if_.n} macaque sessions), so the change is not confined to the tails. Interaction readout: no overall relation ({xm.e} in the mouse, {xf.e} in the macaque). In the macaque the curves are U-shaped. In the saccade readout, for example, the TI tail holds {sh[('fef', 'w1', 'TI')].m} times its share of the weight, the intermediate neurons {sh[('fef', 'w1', 'Int')].m} and the TD tail {sh[('fef', 'w1', 'TD')].m}. Neurons at both ends of the index are the strongly tuned ones, so a single correlation does not describe the whole curve.
"""

FIG2 = f"""### Figure 2. Share of the weight held by each part of the index

**What is plotted.** For each readout, the share of the total absolute weight held by the TI tail, the intermediate neurons and the TD tail, divided by their share of neurons. The fourth position ("matched to TD") shows neurons outside the TD tail that were matched one-to-one to the TD neurons on tuning strength (how well a neuron separates left from right choices, averaged over the two tasks) and on mean activity. Small dots are sessions. Filled circles are the mean and SEM for the weights, open diamonds for the activation patterns. Stars give a Wilcoxon test against 1. A group needs at least 6 neurons in a session, so the number of sessions is written under each group.

**How to read it.** A value of 1 means that a group gets weight in proportion to its size. Above 1, the readout relies on these neurons more than on an average neuron. Compare "TD" with "matched to TD" to see whether TD neurons get less weight than other neurons with the same tuning strength.

**What it shows.** Both-task readout, mouse: TI {sh[('mouse', 'pooled', 'TI')].m}, intermediate {sh[('mouse', 'pooled', 'Int')].m}, TD {sh[('mouse', 'pooled', 'TD')].m} times their share ({sh[('mouse', 'pooled', 'TI')].n}, {sh[('mouse', 'pooled', 'Int')].n} and {sh[('mouse', 'pooled', 'TD')].n} sessions). Macaque: TI {sh[('fef', 'pooled', 'TI')].m}, intermediate {sh[('fef', 'pooled', 'Int')].m}, TD {sh[('fef', 'pooled', 'TD')].m} ({sh[('fef', 'pooled', 'TI')].n}, {sh[('fef', 'pooled', 'Int')].n} and {sh[('fef', 'pooled', 'TD')].n} sessions). Macaque TD neurons get less weight than their matched neurons: difference {p8b.e} of the session-mean weight (CI {p8b.ci}, {p8b.n} sessions). In the mouse the same difference is {p8bm.e} (CI {p8bm.ci}, {p8bm.n} sessions), which is not decided. Interaction readout: the TD tail holds {sh[('fef', 'xor', 'TD')].m} times its share in the macaque (excess {sh[('fef', 'xor', 'TD')].e}, CI {sh[('fef', 'xor', 'TD')].ci}, {sh[('fef', 'xor', 'TD')].n} sessions) and {sh[('mouse', 'xor', 'TD')].m} times in the mouse (excess {sh[('mouse', 'xor', 'TD')].e}, CI {sh[('mouse', 'xor', 'TD')].ci}, {sh[('mouse', 'xor', 'TD')].n} sessions). The macaque TI tail comes from {_ti_who} and the TD tail from {_td_who}.
"""

FIG3 = f"""### Figure 3. Weight relative to each neuron's own preferred side

**What is plotted.** The same weights with a sign. A weight counts as positive when the readout uses the neuron in the direction of the neuron's own preferred side, which was measured on the other half of the trials. Columns: the choice readout of task 1, the choice readout of task 2 and the both-task readout; on the right, group means for the both-task readout. For the both-task readout the preferred side is the side the neuron prefers when the two tasks are added (grey). The pink and green lines use the preferred side in task 1 alone and in task 2 alone.

**How to read it.** Positive values mean that the readout agrees with the neuron's own tuning. For a neuron that prefers opposite sides in the two tasks, the pink and green lines are mirror images. They show which task the both-task readout sides with for such neurons.

**What it shows.** Inside each task, TD neurons are used on their own preferred side: macaque {w1f.e} (saccade readout) and {w2f.e} (pursuit readout), {w1f.n} sessions; mouse {w1m.e} and {w2m.e}, {w1m.n} sessions. Their preferred sides are therefore reproducible on independent trials. The pre-specified test (mean signed weight of macaque TD neurons in the both-task readout at or below 0; P8 in the tables) gives {p8.e} ({p8.n} sessions), but this value cannot be interpreted. {_opposite('fef')} macaque TD neurons prefer opposite sides in the two tasks. Their "own preferred side" is then simply the side of the task with the stronger tuning, and the value is positive by construction. Signed by one task at a time, the both-task weight of macaque TD neurons is close to 0: {s1f.e} (CI {s1f.ci}) for the saccade side and {s2f.e} (CI {s2f.ci}) for the pursuit side. The both-task readout does not consistently take the side of either task for these neurons.
"""

FIG4 = f"""### Figure 4. The same shares through the trial

**What is plotted.** Share of absolute weight divided by share of neurons at every time step, for the both-task readout (left) and the interaction readout (middle). TI tail in blue, intermediate neurons in grey, TD tail in black; mean and SEM over sessions. Horizontal bars mark the times at which the TI or the TD value differs from 1 (permutation test across sessions, corrected for the number of time steps). Right: cross-validated accuracy of the two readouts, separately for the trials of each task. Mouse: time from turn onset, 0.2 s windows. Macaque: time from movement onset, 0.1 s windows; saccade and pursuit trials are each aligned to their own movement.

**How to read it.** A curve away from 1 shows when a part of the index gets more or less weight than its size. The accuracy panel shows when a readout carries information at all; shares mean little where accuracy is at 0.5. In the macaque, the shaded period lies before the pursuit target starts to move. Pursuit trials carry no choice signal there (accuracy {_pursuit_before_motion()}), so both readouts read saccade trials only.

**What it shows.** Mouse ({_time_n('mouse')} sessions): in the both-task readout the TI share is above 1 from {_cl('mouse', 'pooled', 'TI', 1, 't0')} turn onset to the end of the window ({_cl('mouse', 'pooled', 'TI', 1, 'p')}, {_cl('mouse', 'pooled', 'TI', 1, 'n')} sessions), and the TD share is below 1 from {_cl('mouse', 'pooled', 'TD', -1, 't0')} ({_cl('mouse', 'pooled', 'TD', -1, 'p')}, {_cl('mouse', 'pooled', 'TD', -1, 'n')} sessions). In the interaction readout no part of the index differs from 1 at any time. Macaque ({_time_n('fef')} sessions): in the both-task readout the TI share is above 1 from {_cl('fef', 'pooled', 'TI', 1, 't0', 2)} to {_cl('fef', 'pooled', 'TI', 1, 't1', 2)} movement onset, the whole window ({_cl('fef', 'pooled', 'TI', 1, 'p')}, {_cl('fef', 'pooled', 'TI', 1, 'n')} sessions). In the interaction readout the TD share rises above 1 only around movement onset ({_cl('fef', 'xor', 'TD', 1, 't0', 2)} to {_cl('fef', 'xor', 'TD', 1, 't1', 2)}, {_cl('fef', 'xor', 'TD', 1, 'p')}, {_cl('fef', 'xor', 'TD', 1, 'n')} sessions), when pursuit trials begin to carry a choice signal.
"""

FIG5 = f"""### Figure 5. Robustness checks

**What is plotted.** The rank correlation between absolute weight and index, per session, for each readout (horizontal axis) under four checks (columns). First column: logistic weights, class-mean-difference weights and activation patterns. Second: the raw correlation, the correlation after tuning strength and mean activity are removed, and the correlation when each neuron's activity is standardised within each task separately instead of over both tasks together. Third: three strengths of regularisation. Fourth: all neurons against only the neurons whose weight is reliably different from 0 (the percentages on top say how many neurons that is). Small dots are sessions, markers are means, bars are 95% confidence intervals.

**How to read it.** A result is robust when the markers of one readout agree within a column. The dark circle is the main analysis and is the same in every column.

**What it shows.** Both-task readout: the correlation is positive under every check. Across weight types and regularisation strengths it ranges from {_span('mouse', 'pooled', _KINDS)} in the mouse ({bm.n} sessions) and from {_span('fef', 'pooled', _KINDS)} in the macaque ({bf.n} sessions). With tuning strength and mean activity removed it is smaller: {pbm.e} (mouse, CI {pbm.ci}) and {pbf.e} (macaque, CI {pbf.ci}). Interaction readout: for the weights it stays close to 0 under every regularisation strength ({_span('mouse', 'xor', ('logit', 'logit_lo', 'logit_hi'))} in the mouse, {_span('fef', 'xor', ('logit', 'logit_lo', 'logit_hi'))} in the macaque). With tuning strength removed it is negative in the macaque ({pxf.e}, CI {pxf.ci}, {pxf.n} sessions) and small in the mouse ({pxm.e}, CI {pxm.ci}, {pxm.n} sessions). For activation patterns it is positive in the macaque ({patxf.e}, CI {patxf.ci}); the Interpretation explains why. In the mouse, the window from which the index was computed gives {b2m.e} for the both-task readout and {x2m.e} for the interaction readout ({b2m.n} sessions).
"""

RESULTS_MD = """## Results table

One row per test and species, primary tests first. `mean` is the mean value over sessions (for a difference, the value of the first member of the pair). `effect` is the mean over sessions of the value minus its reference (0 for correlations and signed weights, 1 for shares, 0.5 for accuracy), or the mean paired difference. The interval is the 95% bootstrap confidence interval over animals and sessions. `p` is from a Wilcoxon signed-rank test across sessions. The last column gives the row identifier in `tests.csv`."""

RESULTS = """print('Primary tests (pre-specified)')
display(PL.show_table(PL.summary_table(primary=True)))
print('Per-animal values of the primary tests (number of sessions, mean, lowest and highest session); the mouse rows of the last two tests are exploratory')
display(PL.per_animal_primary().round(3))
print('Other tests quoted in the text (exploratory)')
display(PL.show_table(PL.summary_table(primary=False)))
acc = PL.table('accuracy.csv'); acc = acc[(acc.kind == 'logit') & acc.window.isin(['dec', 'move'])] if len(acc) else acc
print('Cross-validated accuracy of the four readouts (w1, w2 = choice in task 1, task 2; pooled = both tasks; xor = interaction), and the number of sessions above the level reached with shuffled choice labels')
display(acc[['tag', 'readout', 'n', 'acc', 'acc_task1', 'acc_task2', 'null_95th', 'n_above_null']].round(3).astype({'n_above_null': int}).astype(object).fillna('').reset_index(drop=True) if len(acc) else acc)"""

VERDICT_MD = """## Verdicts on the primary tests

The second test could not be tested as written, and a replacement was agreed before the full run. In two sentences: the original test (P8) asked whether the both-task readout uses macaque TD neurons against their own preferred side, but almost all of these neurons prefer opposite sides in the two tasks, so "their own preferred side" is just the side of the task with the stronger tuning and the answer is positive by construction. The replacement (P8b) asks whether the both-task readout gives TD neurons less absolute weight than other neurons with the same tuning strength and mean activity, which can come out either way.

Verdicts: supports, partly, against, not decided (the interval includes 0) or not testable. Brackets hold 95% confidence intervals."""

VERDICT = """display(PL.show_table(PL.verdict_table()))"""

INTERPRETATION = f"""## Interpretation

- **The both-task readout follows the index, and this is partly expected.** The rank correlation between absolute weight and index is {bm.e} in the mouse ({bm.n} sessions; positive in {bm.up}) and {bf.e} in the macaque ({bf.n} sessions; positive in {bf.up}). A high index means that a neuron keeps its preferred side across tasks, which is what a both-task readout needs, so this is partly expected by construction. Tuning strength accounts for part of it: with tuning strength and mean activity removed the correlation is {pbm.e} (CI {pbm.ci}) and {pbf.e} (CI {pbf.ci}).
- **The weight changes along the whole index, not only in the tails.** Among the intermediate neurons alone the correlation is {im.e} ({im.n} mouse sessions, CI {im.ci}) and {if_.e} ({if_.n} macaque sessions, CI {if_.ci}). This is consistent with a continuum. In the macaque the curve is not monotonic: the intermediate neurons get the least weight ({sh[('fef', 'pooled', 'Int')].m} times their share, against {sh[('fef', 'pooled', 'TD')].m} for the TD tail and {sh[('fef', 'pooled', 'TI')].m} for the TI tail), because the neurons at the two ends of the index are the strongly tuned ones.
- **The interaction readout does not prefer low-index neurons. This is a negative result.** The predicted negative correlation is not found: {xm.e} in the mouse (CI {xm.ci}, {xm.n} sessions) and {xf.e} in the macaque (CI {xf.ci}, {xf.n} sessions). Exploratory checks support a weaker statement for the macaque only. With tuning strength removed the correlation is {pxf.e} (CI {pxf.ci}). The TD tail holds {sh[('fef', 'xor', 'TD')].m} times its share of the interaction weight. TD neurons get more interaction weight than tuning-matched neurons ({mxf.e}, CI {mxf.ci}, {mxf.n} sessions). In the mouse the interaction readout itself is weak (accuracy {_acc('mouse', 'xor')}; above the level reached with shuffled labels in {_acc('mouse', 'xor', 'n_above_null')} sessions), and the same checks include 0 ({pxm.e}, CI {pxm.ci}; {mxm.e}, CI {mxm.ci}). The mouse data cannot decide.
- **Macaque TD neurons get less weight in the both-task readout than their tuning would earn.** The difference from tuning-matched neurons is {p8b.e} of the session-mean weight (CI {p8b.ci}; lower in {p8b.down} sessions; {p8b.p}). This is the expected outcome if the opposite preferred sides of TD neurons are real, because such a neuron gives conflicting evidence to a readout that has to work in both tasks. About {_match_ti()} of the matched neurons lie in the TI tail, because intermediate neurons alone do not reach the tuning strength of TD neurons; the comparison is therefore partly one between the two tails at equal tuning strength. The original test of the signed weight (P8) cannot be read, because its outcome is fixed by construction. In the mouse the same difference is {p8bm.e} (CI {p8bm.ci}, {p8bm.n} sessions) in the choice epoch, which is not decided, and {m2m.e} (CI {m2m.ci}) in the window from which the index was computed.
- **Weights and activation patterns.** For the both-task readout they agree (patterns: {patbm.e} in the mouse and {patbf.e} in the macaque). For the interaction readout in the macaque they disagree: weights {xf.e}, patterns {patxf.e} (CI {patxf.ci}). Patterns lead when the two disagree, so the macaque interaction readout cannot be said to favour low-index neurons. The positive pattern value does not come from the index. On a common scale the saccade response is the larger one, and the pattern of the interaction readout is close to the saccade-choice pattern (correlation of the absolute patterns {r1f.m} with the saccade readout and {r2f.m} with the pursuit readout). When activity is standardised within each task separately, the pattern correlation is {patzf.e} (CI {patzf.ci}).
- **What the data cannot decide.** In the macaque, task identity is confounded with time in session (one block per task in 24 of 26 sessions). The interaction readout reads the difference in choice tuning between the two tasks, and a slow change of tuning over the session would look the same. The macaque TI tail is sampled in {_ti_who} only, and the TD tail in {_td_who}. Weights describe a linear readout fitted to the recorded population. They do not show what downstream areas read.
"""

CELLS = [
    ('md', SUMMARY),
    ('md', METHODS),
    ('code', LOAD),
    ('md', FIG1), ('code', 'show(PL.fig1_weight_vs_index(save=False))'),
    ('md', FIG2), ('code', 'show(PL.fig2_group_share(save=False))'),
    ('md', FIG3), ('code', 'show(PL.fig3_signed_weight(save=False))'),
    ('md', FIG4), ('code', 'show(PL.fig4_time_share(save=False))'),
    ('md', FIG5), ('code', 'show(PL.fig5_controls(save=False))'),
    ('md', RESULTS_MD), ('code', RESULTS),
    ('md', VERDICT_MD), ('code', VERDICT),
    ('md', INTERPRETATION),
]
