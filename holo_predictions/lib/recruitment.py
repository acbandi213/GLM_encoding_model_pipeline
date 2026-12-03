"""Statistics for the recruitment pilot (HYPOTHESES_recruitment_2026-10-29.md + addendum 1).

Pure functions on ``results/<out>/responses.parquet`` and ``ensembles.csv``; no
writes. The primary response is the raw rate change ``d_during`` (addendum 1);
``dz`` is the z-response with the SD floored at the 25th percentile of active
units' SDs in the same network, setting and task.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

LABELS = ('TI', 'Int', 'TD', 'non-choice')


def prepare(responses, ensembles, stim_tasks):
    """Active responders with relative preference and floored z.

    Relative preference uses the task where stimulation is delivered: the
    responder's sign there times the ensemble's sign there. The ensemble sign in
    the draw task is its kind (R +1, L -1); in the other task it is flipped when
    most of its units reverse preference (``frac_pref_agrees`` < 0.5).
    """
    draw_task, other_task = stim_tasks
    r = responses[responses.active & responses.label.isin(LABELS)].copy()
    for col in ('setting', 'stim_task', 'kind', 'label'):
        r[col] = r[col].astype(str)
    r['base'] = r.kind.str.rpartition('-')[0]                # TI, random, matched-random, ...
    r['ens_sign_draw'] = np.where(r.kind.str.endswith('-R'), 1, -1)
    agree = ensembles.set_index(['setting', 'kind', 'draw', 'seed']).frac_pref_agrees
    key = pd.MultiIndex.from_frame(r[['setting', 'kind', 'draw', 'seed']])
    r['ens_agrees'] = agree.reindex(key).to_numpy() >= 0.5
    in_draw = r.stim_task == draw_task
    r['ens_sign'] = np.where(in_draw | r.ens_agrees, r.ens_sign_draw, -r.ens_sign_draw)
    # run_recruitment stores the FIRST task of the pair (= the draw task) as ``pref_vis``
    # and the second as ``pref_aud``, whatever the pair; the names come from the T-maze pilot.
    own = np.where(in_draw, r.pref_vis, r.pref_aud)
    r['rel_pref'] = np.where(own == 0, 'none', np.where(own * r.ens_sign > 0, 'same', 'opposite'))
    floor = r.groupby(['setting', 'stim_task', 'seed']).sd_during.transform(lambda s: np.nanpercentile(s, 25))
    r['dz'] = r.d_during / np.fmax(r.sd_during.fillna(0), floor)
    return r


def grid(r, value='d_during'):
    """Per-network mean by (setting, task, dose, ensemble base, responder label, relative preference)."""
    keys = ['setting', 'stim_task', 'dose_sd', 'base', 'label', 'rel_pref', 'seed']
    return r.groupby(keys)[value].mean().rename('value').reset_index()


def summarise(per_net, by):
    """Mean, s.e.m., n and the number of networks above / below zero."""
    g = per_net.groupby(by).value
    out = g.agg(mean='mean', sem='sem', n='count')
    out['n_pos'] = g.apply(lambda v: int((v > 0).sum()))
    out['n_neg'] = g.apply(lambda v: int((v < 0).sum()))
    return out.reset_index()


def contrasts(per_net):
    """Pre-stated contrasts per network (H1 / H2 / H3)."""
    wide = per_net.pivot_table(index=['setting', 'stim_task', 'dose_sd', 'seed'],
                               columns=['base', 'label', 'rel_pref'], values='value')

    def col(base, label, rel):
        return wide.get((base, label, rel), pd.Series(np.nan, index=wide.index))

    out = pd.DataFrame({
        'TI_stim_TI_same': col('TI', 'TI', 'same'),
        'TI_stim_TI_opposite': col('TI', 'TI', 'opposite'),
        'TI_stim_TD_same': col('TI', 'TD', 'same'),
        'TI_same_minus_TD_same_TI_stim': col('TI', 'TI', 'same') - col('TI', 'TD', 'same'),
    })
    out['opp_over_same_abs'] = out.TI_stim_TI_opposite.abs() - out.TI_stim_TI_same.abs()
    controls = [c for c in ('random', 'matched-random', 'matched-TD') if c in wide.columns.get_level_values(0)]
    for c in controls:
        tag = '' if c == 'random' else f'_{c.replace("-", "_")}'
        out[f'TI_same_minus_TD_same_{c.replace("-", "_")}_stim'] = col(c, 'TI', 'same') - col(c, 'TD', 'same')
        out[f'TI_same_TI_stim_minus_{c.replace("-", "_")}_stim'] = col('TI', 'TI', 'same') - col(c, 'TI', 'same')
        out[f'specificity_diff_of_diff{tag}'] = (out.TI_same_minus_TD_same_TI_stim
                                                 - out[f'TI_same_minus_TD_same_{c.replace("-", "_")}_stim'])
    long = out.reset_index().melt(id_vars=['setting', 'stim_task', 'dose_sd', 'seed'], var_name='contrast')
    return long


def _r2(X, y):
    X = np.column_stack([np.ones(len(y)), X])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    return 1 - resid.var() / y.var() if y.var() > 0 else np.nan


def regression(r, value='d_during'):
    """Per network: R² of weights alone and the gain from noise correlation and from label × preference."""
    rows = []
    for key, g in r[r.rel_pref != 'none'].groupby(['setting', 'stim_task', 'dose_sd', 'seed']):
        g = g.dropna(subset=[value, 'w_from', 'noise_corr'])
        if len(g) < 50:
            continue
        y = g[value].to_numpy(float)
        w = g[['w_from']].to_numpy(float)
        nc = g[['noise_corr']].to_numpy(float)
        cat = pd.get_dummies(g.label + '|' + g.rel_pref, drop_first=True).to_numpy(float)
        r_w = _r2(w, y)
        rows.append(dict(zip(['setting', 'stim_task', 'dose_sd', 'seed'], key),
                         r2_weights=r_w, gain_noise_corr=_r2(np.column_stack([w, nc]), y) - r_w,
                         gain_label=_r2(np.column_stack([w, cat]), y) - r_w,
                         r2_noise_corr_alone=_r2(nc, y), n=len(g)))
    return pd.DataFrame(rows)


def task_gating(r, value='d_during', min_abs=1e-6):
    """Same ensemble, same responder: response with visual vs auditory stimulation, by responder label."""
    keys = ['setting', 'base', 'kind', 'draw', 'dose_sd', 'seed', 'unit']
    w = r.pivot_table(index=keys + ['label'], columns='stim_task', values=value, observed=True).dropna()
    tasks = list(w.columns)
    w = w.reset_index()
    x, y = w[tasks[0]], w[tasks[1]]
    w['flip'] = (np.sign(x) != np.sign(y)) & (x.abs() > min_abs) & (y.abs() > min_abs)
    w['both'] = (x.abs() > min_abs) & (y.abs() > min_abs)
    rows = []
    for key, g in w.groupby(['setting', 'base', 'dose_sd', 'seed', 'label']):
        both = g[g.both]
        rows.append(dict(zip(['setting', 'base', 'dose_sd', 'seed', 'label'], key),
                         flip_fraction=float(both.flip.mean()) if len(both) else np.nan,
                         corr=float(np.corrcoef(g[tasks[0]], g[tasks[1]])[0, 1]) if len(g) > 2 else np.nan,
                         n=len(g)))
    return pd.DataFrame(rows), w


def matched_contrasts(r):
    """Addendum 2 contrasts against influence-matched controls, per network.

    TI ensembles are restricted to the draws that found a matched control of that
    kind (same setting, network, preference side and draw number), so both sides
    of each contrast cover the same TI draws.
    """
    r = r[r.rel_pref != 'none'].copy()
    r['side'] = r.kind.str[-1]
    rows = []
    for control in ('matched-random', 'matched-TD'):
        c = r[r.base == control]
        if c.empty:
            continue
        keys = c[['setting', 'seed', 'side', 'draw']].drop_duplicates()
        ti = r[r.base == 'TI'].merge(keys, on=['setting', 'seed', 'side', 'draw'])
        for (setting, task, dose, seed), _ in c.groupby(['setting', 'stim_task', 'dose_sd', 'seed']):
            def mean(table, label, rel):
                t = table[(table.setting == setting) & (table.stim_task == task) & (table.dose_sd == dose)
                          & (table.seed == seed) & (table.label == label) & (table.rel_pref == rel)]
                return t.d_during.mean()
            ti_same, ti_td = mean(ti, 'TI', 'same'), mean(ti, 'TD', 'same')
            c_same, c_td = mean(c, 'TI', 'same'), mean(c, 'TD', 'same')
            n = len(keys[(keys.setting == setting) & (keys.seed == seed)])
            rows += [dict(setting=setting, stim_task=task, dose_sd=dose, seed=seed, control=control, n_matched_draws=n,
                          contrast='TI_same_TI_stim_minus_control_stim', value=ti_same - c_same),
                     dict(setting=setting, stim_task=task, dose_sd=dose, seed=seed, control=control, n_matched_draws=n,
                          contrast='specificity_diff_of_diff', value=(ti_same - ti_td) - (c_same - c_td))]
    return pd.DataFrame(rows)
