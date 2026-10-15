"""
Behaviour metrics beyond percent correct, both species (supplementary behaviour figure).

Reads only the local caches written by extract_monkey.py / extract_mouse.py.
Returns tidy per-trial and per-session tables; all plotting lives in the notebook
(analysis/notebooks/scratch_FigS_behavior.ipynb).

Monkey (two tasks, same session): failure types, movement latency, direction error
of the launched movement, gain, and each metric per target direction.
Mouse (three contexts, same session): d-prime and side bias, choice history,
where in the maze the choice becomes visible in lateral running, running pace.
"""

from __future__ import annotations

import glob
import os

import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
CACHE = os.path.join(HERE, 'cache')
TI_TD_DIR = os.path.join(ROOT, 'analysis', 'ti_td_profile', 'results')

MOUSE_CTX = {0: 'Congruent', 1: 'Visual', 2: 'Audio'}
FRAME_HZ = 15.0                 # imaging frame rate used throughout the mouse pipeline
Y_BINS = np.arange(0, 525, 25)  # maze position bins (virtual units; stem ends near 500)
DP_AUC = 0.75                   # view-angle AUC that counts as "choice visible"
MIN_OPEN_LOOP_SPEED = 2.0       # deg/s; slower open-loop pursuit has no defined direction

RESULT_LABEL = {'CORRECT': 'Correct', 'BROKE_FIX': 'Broke fixation',
                'BROKE_TARG': 'Lost target', 'BROKE_PURSUIT': 'Lost pursuit',
                'NO_CHOICE': 'No movement', 'IGNORED': 'Ignored'}


# ============================================================== monkey
def load_monkey():
    df = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(CACHE, 'monkey', '*.csv')))],
                   ignore_index=True)
    df['task'] = df['task'].str.capitalize()
    df['abs_dir_err'] = df['dir_err'].abs()
    slow = (df.task == 'Pursuit') & ~(df['open_loop_speed'] >= MIN_OPEN_LOOP_SPEED)
    df.loc[slow, ['dir_err', 'abs_dir_err']] = np.nan
    return df


def monkey_analysis_trials(df):
    """Correct trials; pursuit restricted to backward-step (Noneman; Monkey Y has only these)."""
    c = df[df.result == 'CORRECT']
    return c[(c.task == 'Saccade') | (c.jump == -1)]


def monkey_failures(df):
    """Fraction of trials ending in each outcome, per session x task."""
    f = (df.assign(outcome=df.result.map(RESULT_LABEL).fillna('Other'))
           .groupby(['session', 'monkey', 'task']).outcome.value_counts(normalize=True)
           .rename('frac').reset_index())
    return f


def monkey_session_summary(df):
    c = monkey_analysis_trials(df)
    g = c.groupby(['session', 'monkey', 'task'])
    out = g.agg(latency=('latency_ms', 'median'),
                abs_dir_err=('abs_dir_err', 'median'),
                gain=('gain', 'median'),
                n_trials=('trial', 'size')).reset_index()
    iqr = g.latency_ms.agg(lambda s: (s.quantile(.75) - s.quantile(.25)) / s.median()).rename('latency_cv')
    out = out.merge(iqr.reset_index(), on=['session', 'monkey', 'task'])
    acc = (df.groupby(['session', 'task']).result.apply(lambda s: (s == 'CORRECT').mean())
             .rename('pct_correct').reset_index())
    acc['pct_correct'] *= 100
    return out.merge(acc, on=['session', 'task'])


def monkey_by_direction(df, jump=-1):
    """Per session x task x target direction medians. Pursuit trials restricted to one step
    type (default backward, the analysis set; +1 = forward step, Monkey S only)."""
    c = df[df.result == 'CORRECT']
    c = c[(c.task == 'Saccade') | (c.jump == jump)]
    return (c.groupby(['session', 'monkey', 'task', 'angle'])
             .agg(latency=('latency_ms', 'median'), abs_dir_err=('abs_dir_err', 'median'),
                  n=('trial', 'size')).reset_index())


def cross_task_profile_r(bydir, metric, pursuit_shift=0):
    """
    Per session: Spearman r across the 8 directions between saccade and pursuit values.
    `pursuit_shift` re-labels each pursuit direction by +shift deg before matching: 0 = match
    by MOTION direction; 180 on backward-step trials = match by where the target APPEARS.
    """
    rows = []
    for (s, mk), g in bydir.groupby(['session', 'monkey']):
        sac = g[g.task == 'Saccade'].set_index('angle')[metric]
        pur = g[g.task == 'Pursuit'].set_index('angle')[metric]
        pur.index = (pur.index + pursuit_shift) % 360
        w = pd.concat([sac, pur], axis=1, keys=['Saccade', 'Pursuit']).dropna()
        if len(w) >= 6:
            rows.append(dict(session=s, monkey=mk, r=stats.spearmanr(w.Saccade, w.Pursuit)[0]))
    return pd.DataFrame(rows)


# ============================================================== mouse
def load_mouse():
    """Per-trial table for every cached session, with derived side / previous-trial columns."""
    parts, kin = [], {}
    for d in sorted(glob.glob(os.path.join(CACHE, 'mouse', '*'))):
        sid = os.path.basename(d)
        t = pd.read_csv(os.path.join(d, 'task_df_pruned.csv'))
        sl = pd.read_csv(os.path.join(d, 'stim_locked_trials.csv'))[
            ['Trial', 'prev_outcome', 'prev_context', 'block_id', 'trial_in_block']]
        t = t.merge(sl, on='Trial', how='left')
        assert len(t) == len(sl)
        t['kin_row'] = np.arange(len(t))        # row in movement_windows.npz (same trial order)
        t.insert(0, 'sid', sid)
        t.insert(1, 'animal', sid.split('_')[0])
        parts.append(t)
        kin[sid] = dict(np.load(os.path.join(d, 'movement_windows.npz')))
    df = pd.concat(parts, ignore_index=True)
    df['ctx'] = df.context.map(MOUSE_CTX)
    # choice 1 = right arm (checked against arm-end x position). `outcome = (choice == side)`
    # exactly, so the rewarded side follows from choice and outcome; `stim_binary` is NOT used
    # (it is wrong on audio trials).
    df['side'] = np.where(df.outcome == 1, df.choice, 1 - df.choice)
    df['duration_s'] = df['iti start'] / FRAME_HZ
    return df, kin


def mouse_session_summary(df):
    rows = []
    for (sid, an, ctx), g in df.groupby(['sid', 'animal', 'ctx']):
        h = (((g.choice == 1) & (g.side == 1)).sum() + .5) / ((g.side == 1).sum() + 1)
        fa = (((g.choice == 1) & (g.side == 0)).sum() + .5) / ((g.side == 0).sum() + 1)
        rows.append(dict(sid=sid, animal=an, ctx=ctx, pct_correct=100 * g.outcome.mean(),
                         dprime=stats.norm.ppf(h) - stats.norm.ppf(fa),
                         criterion=-(stats.norm.ppf(h) + stats.norm.ppf(fa)) / 2,
                         p_repeat=_p_repeat(g), n_trials=len(g)))
    return pd.DataFrame(rows)


def _p_repeat(g):
    ok = g.prev_choice.notna() & (g.prev_context == g.context)
    return float((g.choice[ok] == g.prev_choice[ok]).mean()) if ok.sum() > 10 else np.nan


def mouse_history_weights(df, C=1.0):
    """
    Logistic regression per session x context (trials whose previous trial was in the
    same context): choice ~ side + previous choice + previous choice x previous outcome.
    All regressors coded +-1, so weights are comparable across terms.
    """
    from sklearn.linear_model import LogisticRegression
    rows = []
    for (sid, an, ctx), g in df.groupby(['sid', 'animal', 'ctx']):
        g = g[g.prev_choice.notna() & (g.prev_context == g.context) & g.prev_outcome.notna()]
        if len(g) < 40 or g.choice.nunique() < 2:
            continue
        pc = 2 * g.prev_choice.values - 1
        X = np.c_[2 * g.side.values - 1, pc, pc * (2 * g.prev_outcome.values - 1)]
        m = LogisticRegression(C=C).fit(X, g.choice.values)
        rows.append(dict(sid=sid, animal=an, ctx=ctx, w_stim=m.coef_[0, 0],
                         w_prev_choice=m.coef_[0, 1], w_win_stay=m.coef_[0, 2], n=len(g)))
    return pd.DataFrame(rows)


def kinematic_by_position(kin_sid, feat=3):
    """(trials, len(Y_BINS)-1) mean of one kinematic feature per maze-position bin, pooling the
    stimulus and choice windows (both are kinematics in imaging time; overlap is harmless when
    binning). Default feature 3 = lateral ball velocity: view angle is LOCKED (SD 0) in 15 of
    the 39 sessions and x position is clamped in the stem, but lateral velocity carries the
    upcoming choice in every session."""
    y = np.concatenate([kin_sid['stimulus'][:, 0], kin_sid['choice'][:, 0]], axis=1)
    v = np.concatenate([kin_sid['stimulus'][:, feat], kin_sid['choice'][:, feat]], axis=1)
    out = np.full((y.shape[0], len(Y_BINS) - 1), np.nan)
    idx = np.digitize(y, Y_BINS) - 1
    for b in range(len(Y_BINS) - 1):
        m = (idx == b) & np.isfinite(v)
        n = m.sum(1)
        out[:, b] = np.where(n > 0, np.where(m, v, 0).sum(1) / np.maximum(n, 1), np.nan)
    return out


def _auc(a, b):
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if len(a) < 5 or len(b) < 5:
        return np.nan
    u = stats.mannwhitneyu(a, b).statistic
    return u / (len(a) * len(b))


def mouse_decision_point(df, kin):
    """
    Per session x context: AUC of lateral ball velocity (right vs left choice) in each maze bin,
    and the decision point = first bin from which the folded AUC stays >= DP_AUC to the stem end.
    Bins before the cue (y < 50) can already be above chance: that is a pre-cue lean, not a
    stimulus-driven decision.
    """
    curves, dps = [], []
    for sid, g in df.groupby('sid'):
        va = kinematic_by_position(kin[sid])
        for ctx, gc in g.groupby('ctx'):
            v = va[gc.kin_row.values]
            ch = gc.choice.values
            auc = np.array([_auc(v[ch == 1, b], v[ch == 0, b]) for b in range(v.shape[1])])
            fold = 0.5 + np.abs(auc - 0.5)
            ok = fold >= DP_AUC
            dp = np.nan
            if ok[-1]:
                k = len(ok) - 1
                while k > 0 and ok[k - 1]:
                    k -= 1
                dp = Y_BINS[k]
            dps.append(dict(sid=sid, animal=g.animal.iloc[0], ctx=ctx, decision_point=dp))
            curves.append(dict(sid=sid, ctx=ctx, auc=fold))
    return pd.DataFrame(dps), curves


def mouse_running(df, kin):
    """Stem running speed (mean forward velocity while 50 <= y <= 450) per trial."""
    out = df[['sid', 'animal', 'ctx', 'outcome', 'duration_s']].copy()
    out['stem_speed'] = np.nan
    for sid, g in df.groupby('sid'):
        s = kin[sid]['stimulus'][g.kin_row.values]
        y, vy = s[:, 0], s[:, 2]
        v = np.where((y >= 50) & (y <= 450), vy, np.nan)
        n = np.isfinite(v).sum(1)
        out.loc[g.index, 'stem_speed'] = np.where(n > 0, np.nansum(v, 1) / np.maximum(n, 1), np.nan)
    return out


def mouse_trial_rate(df):
    """
    Trials per minute per session x context = n trials / their summed duration. A trial's
    `trial length` spans trial start through the end of its ITI (fixed ~75 frames = 5 s), so the
    sum is the time those trials occupied. 99 % of imaged trials pass the length filter; the
    ~4 % of trials that were never imaged are not counted.
    """
    g = df.groupby(['sid', 'animal', 'ctx'])
    out = g['trial length'].agg(n='size', frames='sum').reset_index()
    out['trials_per_min'] = 60.0 * out.n / (out.frames / FRAME_HZ)
    return out


# ============================================================== TI share
def ti_share(species):
    """Per session: fraction of choice-class neurons that are TI (pooled-quartile labels used
    in Fig. 4) and their mean snCCGP (the continuous version, no cut)."""
    tag = 'mouse' if species == 'mouse' else 'fef'
    d = pd.read_csv(os.path.join(TI_TD_DIR, f'item1_neurons_{tag}.csv'))
    return (d.groupby(['sid', 'animal'])
             .agg(pct_TI=('ti_td', lambda s: 100 * (s == 'TI').mean()),
                  pct_TD=('ti_td', lambda s: 100 * (s == 'TD').mean()),
                  mean_snccgp=('snCCGP', 'mean'), n_choice=('ti_td', 'size'))
             .reset_index())


def within_animal_spearman(x, y, animal):
    """Spearman r of animal-demeaned values (removes between-animal offsets)."""
    d = pd.DataFrame(dict(x=x, y=y, a=animal)).dropna()
    d['x'] -= d.groupby('a').x.transform('mean')
    d['y'] -= d.groupby('a').y.transform('mean')
    r, p = stats.spearmanr(d.x, d.y)
    return r, p, len(d)
