"""Results table and summary.json from the tables in results/ (nothing is recomputed).

    python -m analysis.xor_removal.summarize

results_table.csv: one row per headline test (species, quantity, n, values, effect with 95% CI, p, sessions, per animal).
removal_tests_by_monkey.csv: the FEF removal tests for each monkey separately.
"""
from __future__ import annotations

from analysis.xor_removal.lib import paths as P                             # first

import json
import os

import numpy as np
import pandas as pd

from analysis.xor_removal.lib import tables as TB

R = lambda name: pd.read_csv(os.path.join(P.RESULTS, name + '.csv'))
pf = lambda p: 'n/a' if not np.isfinite(p) else (f'{p:.1e}' if p < 1e-3 else f'{p:.3f}')


def _sub(rows, s, tag, metric, test, label, direction):
    t = s[(s.metric == metric) & (s.test == test)]
    if len(t):
        t = t.iloc[0]; k = int(round(t.frac_sessions * t.n))
        rows.append(dict(species=P.SPECIES_LABEL[tag], analysis='subsets', quantity=label, n=int(t.n), values=f'{t.mean_a:.3f} vs {t.mean_b:.3f}',
                         effect=f'{t.effect:+.3f}', ci95=f'[{t.ci_lo:+.3f}, {t.ci_hi:+.3f}]', p=pf(t.p), sessions=f'{k}/{int(t.n)} {direction}', per_animal=t.per_animal))


def _rem(rows, r, tag, col, label):
    if col in r.index:
        t = r.loc[col]; k = int(round(t.frac_below * t.n))
        rows.append(dict(species=P.SPECIES_LABEL[tag], analysis='removal', quantity=label, n=int(t.n), values='', effect=f'{t.effect:+.3f}',
                         ci95=f'[{t.ci_lo:+.3f}, {t.ci_hi:+.3f}]', p=pf(t.p), sessions=f'{k}/{int(t.n)} below 0', per_animal=t.per_animal))


def results_table(SUB, RT, trials='all'):
    rows = []
    for tag in ('mouse', 'fef'):
        s = SUB[(SUB.tag == tag) & (SUB.trials == trials)]; r = RT[(RT.tag == tag) & (RT.trials == trials)].set_index('column')
        _sub(rows, s, tag, 'XOR', 'TD vs tuning-matched', 'XOR accuracy, TD vs tuning-matched subsets', 'TD higher')
        _sub(rows, s, tag, 'XOR', 'TD vs random', 'XOR accuracy, TD vs random subsets', 'TD higher')
        _sub(rows, s, tag, 'XOR', 'TI vs chance', 'XOR accuracy, TI subsets vs 0.5', 'above 0.5')
        _sub(rows, s, tag, 'XOR', 'TI vs random', 'XOR accuracy, TI vs random subsets', 'TI lower')
        _sub(rows, s, tag, 'XOR', 'TI vs caliper-matched (|Δd′| ≤ 0.1)', 'XOR accuracy, TI vs caliper-matched partners', 'TI lower')
        _sub(rows, s, tag, 'Task', 'TD vs tuning-matched', 'Task accuracy, TD vs tuning-matched subsets', 'TD higher')
        _sub(rows, s, tag, 'Choice', 'TD vs TI', 'Choice accuracy, TD vs TI subsets', 'TD higher')
        for metric, lab in (('xor', 'XOR'), ('task', 'Task'), ('ccgp', 'CCGP(choice)')):
            for cls in ('TD', 'TI'):
                _rem(rows, r, tag, f'd{metric}_{cls}_rand', f'Δ {lab}, −{cls} vs random removal')
                _rem(rows, r, tag, f'd{metric}_{cls}_match', f'Δ {lab}, −{cls} vs tuning-matched removal')
        for cls in ('TD', 'TI'):
            _rem(rows, r, tag, f'dxor_{cls}_cal', f'Δ XOR, caliper-matched {cls} neurons vs their partners removed')
        for ctl, cl in (('rand', 'random'), ('match', 'tuning-matched')):
            _rem(rows, r, tag, f'dxor_TD_{ctl} - dxor_TI_{ctl}', f'Δ XOR, −TD minus −TI ({cl} removal as control)')
            _rem(rows, r, tag, f'asym_{ctl}', f'asymmetry [ΔXOR(−TD) − ΔXOR(−TI)] − [ΔCCGP(−TD) − ΔCCGP(−TI)] ({cl})')
    return pd.DataFrame(rows)


if __name__ == '__main__':
    S, SUB, REM, RT = R('sessions'), R('subset_tests'), R('removal_sessions'), R('removal_tests')
    T = results_table(SUB, RT); T.to_csv(os.path.join(P.RESULTS, 'results_table.csv'), index=False)
    BM = TB.by_group(REM[(REM.tag == 'fef') & (REM.trials == 'all')], TB.removal_tests, keys=('tag', 'trials', 'animal'))
    BM.to_csv(os.path.join(P.RESULTS, 'removal_tests_by_monkey.csv'), index=False)

    def rt(tag, col, trials='all', T_=RT):
        t = T_[(T_.tag == tag) & (T_.trials == trials) & (T_.column == col)].iloc[0]
        return dict(n=int(t.n), effect=round(float(t.effect), 4), ci95=[round(float(t.ci_lo), 4), round(float(t.ci_hi), 4)], p=float(t.p),
                    sessions_below_0=int(round(t.frac_below * t.n)), per_animal=t.per_animal)

    def sm(tag, st, col, trials='all'):
        return round(float(S[(S.tag == tag) & (S.trials == trials) & (S.set == st)][col].mean()), 4)

    out = dict(date='2026-10-05', question='Does removing TD neurons lower the choice x task interaction (XOR) while removing TI does not?',
               gate=json.load(open(os.path.join(P.RESULTS, 'gate_summary.json'))),
               three_point_own_50_draws=R('three_point_own_draws').round(4).to_dict('records'),
               conventions=dict(mouse_window='fig3f (trial frames 0:60 and 75:120)', fef_window='-50..+50 ms around movement onset', primary_trials='all pipeline trials (Fig. 4)',
                                subset_size='n = min(n_TI, n_TD) >= 6', draws=P.N_DRAWS, splits='10 interleaved label / decode splits x 2 directions',
                                zscore='pooled for XOR / Task / Choice; per task for CCGP(choice) (cd_decode)', seed=P.SEED),
               timing={k: ({a: b for a, b in v.items() if a != 'core_s_per_session'} if isinstance(v, dict) else v) for k, v in json.load(open(os.path.join(P.RESULTS, 'timing.json'))).items()})
    for tag in ('mouse', 'fef'):
        d = REM[(REM.tag == tag) & (REM.trials == 'all')]
        out[tag] = dict(
            n_sessions_subsets=int(S[(S.tag == tag) & (S.trials == 'all') & (S.set == 'TI')].sid.nunique()), n_sessions_removal=len(d),
            xor_subsets={k: sm(tag, k, 'acc_xor') for k in ('TI', 'matchTI', 'random', 'matchTD', 'TD', 'calTI', 'calmatchTI', 'full')},
            task_subsets={k: sm(tag, k, 'acc_task') for k in ('TI', 'matchTI', 'random', 'matchTD', 'TD', 'full')},
            choice_subsets={k: sm(tag, k, 'acc_choice') for k in ('TI', 'matchTI', 'random', 'matchTD', 'TD', 'full')},
            xor_full_and_removed={k: sm(tag, k, 'acc_xor') for k in ('full', '-TI', '-TD', '-rTI', '-rTD', '-mTI', '-mTD')},
            ccgp_full_and_removed={k: sm(tag, k, 'pipe_across') for k in ('full', '-TI', '-TD', '-rTI', '-rTD', '-mTI', '-mTD')},
            removal={c: rt(tag, c) for c in ('dxor_TD_rand', 'dxor_TD_match', 'dxor_TI_rand', 'dxor_TI_match', 'dtask_TD_rand', 'dtask_TI_rand', 'dccgp_TD_rand', 'dccgp_TD_match',
                                             'dccgp_TI_rand', 'dccgp_TI_match', 'dxor_TD_rand - dxor_TI_rand', 'dxor_TD_match - dxor_TI_match', 'asym_rand', 'asym_match')},
            sessions_TD_removal_xor_down_and_ccgp_up=int(((d.dxor_TD_rand < 0) & (d.dccgp_TD_rand > 0)).sum()),
            coupling_dccgp_dxor=R('removal_coupling').query("tag == @tag and trials == 'all'").drop(columns=['tag', 'trials']).round(3).to_dict('records'))
    out['mouse']['correct_trials_only'] = {c: rt('mouse', c, 'correct') for c in ('dxor_TD_rand', 'dxor_TD_match', 'dxor_TI_rand', 'dccgp_TI_rand', 'dccgp_TD_rand')}
    M = R('mouse_error_tests'); E = R('mouse_error_sessions')
    out['mouse']['error_trials'] = {f'min_{k}_errors_per_cell': {f'{r.dichotomy}/{r.test.split(":")[0]}': dict(n=int(r.n), acc_error=round(float(r.mean_a), 4), heldout_correct=round(float(r.heldout_correct), 4), p_vs_half=None if not np.isfinite(r.p) else float(r.p))
                                                                 for r in M[(M.min_errors_per_cell == k) & M.test.str.contains('vs 0.5')].itertuples()} for k in (10, 5)}
    PHI = R('fef_phi'); CT = R('fef_cross_tests'); ST_ = R('fef_step_tests'); FR = R('fef_confound_removal_tests'); SC = R('fef_step_ccgp_tests'); PU = R('fef_pursuit_tests')
    out['fef']['by_monkey'] = {a: {c: dict(n=int(t.n), effect=round(float(t.effect), 4), p=float(t.p)) for c, t in d.set_index('column').iterrows()
                                   if c in ('dxor_TD_rand', 'dxor_TI_rand', 'dxor_TD_match', 'dxor_TI_match', 'dccgp_TD_rand', 'dccgp_TI_rand')} for a, d in BM.groupby('animal')}
    out['fef']['target_side'] = dict(
        phi_xor_target={a: [round(float(d.phi_xor_target.min()), 3), round(float(d.phi_xor_target.max()), 3)] for a, d in PHI.groupby('animal')},
        frac_forward_step={a: sorted(set(d.frac_forward.round(2))) for a, d in PHI.groupby('animal')},
        xor_forward_vs_backward={r.set: dict(n=int(r.n), forward=round(float(r.mean_a), 4), backward=round(float(r.mean_b), 4), p=float(r.p)) for r in ST_[ST_.test.str.contains('forward- vs')].itertuples()
                                 if r.set in ('TI', 'TD', 'random', 'full')},
        cross_step_train_backward_test_forward={r.set: dict(n=int(r.n), acc=round(float(r.mean_a), 4), p_vs_half=float(r.p)) for r in CT[CT.test_trials == 'train backward, test forward'].itertuples()
                                                if r.set in ('TI', 'TD', 'random', 'matchTI', 'matchTD', 'full')},
        removal_by_variant={v: {r.column: dict(n=int(r.n), effect=round(float(r.effect), 4), p=float(r.p)) for r in d.itertuples() if r.column in ('dxor_TD_rand', 'dxor_TI_rand', 'dxor_TD_match', 'dxor_TI_match')}
                            for v, d in FR.groupby('variant')},
        ccgp_by_step={f'{r.variant}: {r.test}': dict(n=int(r.n), value=round(float(r.mean_a), 4), p=float(r.p)) for r in SC.itertuples()},
        pursuit_movement_vs_target={r.set: dict(n=int(r.n), target_side=round(float(r.mean_a), 4), movement=round(float(r.mean_b), 4), p=float(r.p)) for r in PU[PU.test.str.contains('target side vs')].itertuples()
                                    if r.set in ('TI', 'TD', 'random', 'full')})
    json.dump(out, open(os.path.join(HERE := P.HERE, 'summary.json'), 'w'), indent=1, ensure_ascii=False)
    pd.set_option('display.width', 250); pd.set_option('display.max_colwidth', 90); pd.set_option('display.max_rows', 200)
    print(T.drop(columns='per_animal').to_string(index=False))
    print('\n── FEF removal by monkey ──')
    print(BM[BM.column.isin(['dxor_TD_rand', 'dxor_TI_rand', 'dxor_TD_match', 'dxor_TI_match', 'dccgp_TD_rand', 'dccgp_TI_rand', 'dxor_TD_rand - dxor_TI_rand'])][
        ['animal', 'metric', 'removed', 'control', 'n', 'effect', 'ci_lo', 'ci_hi', 'p', 'frac_below']].round(4).to_string(index=False))
