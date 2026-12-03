"""Stimulus readout against choice readout through the trial, for TI neurons and for TD neurons (Akhil, 2026-10-11).

Stimulus and choice can only be told apart on trials where they disagree:
    mouse     stimulus = cue side, choice = turn side; they disagree on error trials. Both tasks, decode-half trials.
    macaque   stimulus = side on which the pursuit target appears (step side), choice = side of the eye movement; they
              disagree when the target steps away from the movement. Pursuit task only, sessions with both step types
              (Monkey S), decode-half trials.
The trials of a task fall in four cells (stimulus left / right x choice left / right). Two readouts of the pipeline's
kind (difference of class means, unit norm, midpoint threshold) are trained at every time step on the same trials:
    stimulus readout   class mean = mean of the two CELL means with that stimulus side
    choice readout     class mean = mean of the two CELL means with that choice side
so each is balanced for the other variable. Accuracy is 5-fold cross-validated and averaged over the four cells with
equal weight; a readout that follows only the other variable scores 0.5.
Neuron sets: TI and TD, n = min(n_TI, n_TD) neurons each, N_DRAWS draws (labels from the label half).
A session and task enter with at least MIN_CELL trials in every cell.
Time: mouse turn-aligned (200-ms windows stepped 67 ms); macaque pursuit-onset-aligned (100-ms windows stepped 20 ms).
Seeds: subsets.rng_for(tag, sid, 8, 1) for the draws; folds 42 + draw index.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedKFold

from analysis.adapted_methods.lib import paths as P
from analysis.adapted_methods.lib import cache as CA, style as ST, subsets as SU

NAME = 'stim_vs_choice'
N_DRAWS, MIN_CELL = 20, 5
ALIGN = {'mouse': 'turn', 'fef': 'pur_move'}
TASKS = {'mouse': (1, 2), 'fef': (2,)}
WHICH = ('stimulus', 'choice')


def _rule(mu, which):
    """Readout from the four cell means mu (4, n, B); cell = 2 * stimulus + choice."""
    m1, m0 = ((mu[2] + mu[3]) / 2, (mu[0] + mu[1]) / 2) if which == 'stimulus' else ((mu[1] + mu[3]) / 2, (mu[0] + mu[2]) / 2)
    w = m1 - m0; nrm = np.linalg.norm(w, axis=0, keepdims=True); w = np.divide(w, nrm, out=np.zeros_like(w), where=nrm > 0)
    return w, 0.5 * ((w * m1).sum(0) + (w * m0).sum(0))                     # (n, B), (B,)


def _cv(Z, cell, seed):
    """Cell-balanced cross-validated accuracy of the two readouts at every time step: (2, B)."""
    k = int(min(5, np.bincount(cell, minlength=4).min()))
    acc = np.zeros((2, 4, Z.shape[2])); cnt = np.zeros(4)
    for tr, te in StratifiedKFold(k, shuffle=True, random_state=seed).split(cell, cell):
        mu = np.stack([Z[tr][cell[tr] == c].mean(0) for c in range(4)])
        for i, which in enumerate(WHICH):
            w, thr = _rule(mu, which)
            pred = (np.einsum('rnb,nb->rb', Z[te], w) - thr[None]) > 0
            lab = (cell[te] // 2) if which == 'stimulus' else (cell[te] % 2)
            hit = pred == (lab[:, None] == 1)
            for c in range(4):
                acc[i, c] += hit[cell[te] == c].sum(0)
        cnt += np.bincount(cell[te], minlength=4)
    return (acc / cnt[None, :, None]).mean(1)


def session(tag, sid):
    c = CA.load(tag, sid, memo=False)
    out = dict(tag=tag, sid=sid, animal=c['animal'], n=int(SU.n_matched(c)))
    sets, _ = SU.draw(c, SU.rng_for(tag, sid, 8, 1), N_DRAWS, kinds=('TI', 'TD'))
    if not sets:
        return dict(out, skipped='fewer than 6 TI or TD neurons')
    X, t, ix, _ = CA.aligned(c, ALIGN[tag])
    stim = (c['cue'] if tag == 'mouse' else c['target_side'])[ix].astype(int); y = c['y'][ix].astype(int)
    res = []
    for task in TASKS[tag]:
        m = (c['ctx'][ix] == task) & c['decode'][ix]
        if tag == 'fef':
            m &= np.isfinite(c['jump'][ix])
        cell = 2 * stim[m] + y[m]
        nc = np.bincount(cell, minlength=4)
        out[f'cells_task{task}'] = '/'.join(map(str, nc))
        if nc.min() < MIN_CELL:
            continue
        Xd = X[m].astype(float); sd = Xd.std(0, keepdims=True)
        Z = (Xd - Xd.mean(0, keepdims=True)) / np.where(sd == 0, 1.0, sd)
        res.append({g: np.mean([_cv(Z[:, sets[g][i]], cell, 42 + i) for i in range(N_DRAWS)], 0) for g in ('TI', 'TD')})
    if not res:
        return dict(out, skipped=f'fewer than {MIN_CELL} trials in a stimulus x choice cell')
    return dict(out, n_tasks=len(res), t=t, **{g: np.mean([r[g] for r in res], 0) for g in ('TI', 'TD')})     # (2 = stimulus, choice; B)


def compute(n_jobs=P.N_JOBS):
    jobs = [(t, s) for t in P.SPECIES for s in P.sessions(t)]
    R = Parallel(n_jobs=min(n_jobs, len(jobs)), backend='loky')(delayed(session)(t, s) for t, s in jobs)
    out = {}
    for tag in P.SPECIES:
        r = [x for x in R if x['tag'] == tag and 'TI' in x]
        if r:
            out[f'{tag}__t'] = r[0]['t']; out[f'{tag}__sid'] = np.array([x['sid'] for x in r]); out[f'{tag}__animal'] = np.array([x['animal'] for x in r])
            for g in ('TI', 'TD'):
                out[f'{tag}__{g}'] = np.stack([x[g] for x in r]).astype(np.float32)        # (sessions, 2, B)
    np.savez(P.results(NAME, 'curves.npz'), **out)
    S = pd.DataFrame([{k: v for k, v in x.items() if k not in ('t', 'TI', 'TD')} for x in R])
    S.to_csv(P.results(NAME, 'sessions.csv'), index=False)
    return S


def plot(lim=0.3):
    """Four heat maps, session means: rows = species, columns = TI neurons, TD neurons. x = time of the choice readout,
    y = time of the stimulus readout; colour = stimulus accuracy at the y time minus choice accuracy at the x time
    (orange: the stimulus is read out better; purple: the choice is). The diagonal compares the two at the same time."""
    from matplotlib.colors import TwoSlopeNorm
    ST.apply(); plt = ST.plt
    z = np.load(os.path.join(P.results(NAME), 'curves.npz'), allow_pickle=True)
    unit = {'mouse': (1.0, 's', 'turn onset'), 'fef': (1000.0, 'ms', 'eye-movement onset')}
    fig, axs = plt.subplots(2, 2, figsize=(5.2, 4.7))
    for i, tag in enumerate(P.SPECIES):
        sc, un, ev = unit[tag]; t = z[f'{tag}__t'] * sc
        for j, g in enumerate(('TI', 'TD')):
            ax = axs[i, j]; Y = z[f'{tag}__{g}'].astype(float).mean(0)       # (2, B): stimulus, choice
            D = Y[0][:, None] - Y[1][None, :]                                # rows: stimulus time (y), columns: choice time (x)
            im = ax.pcolormesh(t, t, D, cmap='PuOr_r', norm=TwoSlopeNorm(vmin=-lim, vcenter=0, vmax=lim), shading='nearest', rasterized=True)
            ax.plot([t[0], t[-1]], [t[0], t[-1]], color='k', lw=0.6, ls='--')
            ax.axvline(0, color='k', lw=0.4, ls=':'); ax.axhline(0, color='k', lw=0.4, ls=':'); ax.set_aspect('equal')
            ax.set_title(f'{P.SPECIES_LABEL[tag]}: {g} neurons\n(mean of {len(z[f"{tag}__sid"])} sessions)', fontsize=6.5)
            ax.set_xlabel(f'time of choice readout, from {ev} ({un})'); ax.set_ylabel(f'time of stimulus readout,\nfrom {ev} ({un})')
            cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03, extend='both'); cb.ax.tick_params(labelsize=5.5)
            cb.set_label('accuracy, stimulus − choice', fontsize=6)
    fig.tight_layout()
    return ST.save(fig, 'key', 'stim_vs_choice_time_map')


if __name__ == '__main__':
    S = compute()
    print(S.groupby('tag').apply(lambda d: pd.Series(dict(sessions=len(d), used=int(d.skipped.isna().sum()) if 'skipped' in d else len(d)))))
    print(plot())
