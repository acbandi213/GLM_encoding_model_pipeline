"""Item 1 — lesion profile along the snCCGP continuum (stored ΔFDE values only; nothing is refitted, no trial data).

    python -m analysis.ti_td_profile.run_item1

Outputs (results/): item1_neurons_<tag>.csv (one row per neuron: raw ΔFDE per group, raw and clipped shares),
item1_spearman.csv / item1_spearman_sessions.csv, item1_ti_td_tests.csv / item1_ti_td_sessions.csv, item1_knee.csv,
item1_second_largest.csv / item1_second_largest_tests.csv, item1_modality.csv / item1_modality_classes.csv (mouse),
item1_counts.csv. Figures: figures/item1_*.pdf / .png. summary.json gets the key 'item1'.
"""
from __future__ import annotations

import json
import os
import time

import pandas as pd

from analysis.ti_td_profile.lib import paths as P
from analysis.ti_td_profile.lib import profile as PR


def compute():
    R = {k: [] for k in ('rho', 'rho_s', 'tt', 'tt_s', 'knee', 'sec', 'sec_t', 'counts')}
    DD = {}
    for tag in P.SPECIES:
        D = PR.shares(tag); DD[tag] = D
        a, b = PR.correlations(D, tag); R['rho'].append(a); R['rho_s'].append(b)
        a, b = PR.ti_td_tests(D, tag); R['tt'].append(a); R['tt_s'].append(b)
        R['knee'].append(PR.knees(D, tag))
        a, b = PR.second_largest(D, tag); R['sec'].append(a); R['sec_t'].append(b)
        R['counts'].append(dict(tag=tag, n_neurons=len(D), n_sessions=D.sid.nunique(), n_animals=D.animal.nunique(),
                                n_TI=int((D.ti_td == 'TI').sum()), n_Int=int((D.ti_td == 'Int').sum()), n_TD=int((D.ti_td == 'TD').sum()),
                                cut_TI=float(D[D.ti_td == 'TI'].snCCGP.min()), cut_TD=float(D[D.ti_td == 'TD'].snCCGP.max()),
                                median_fde=float(D.fde.median()), frac_choice_largest=float(D.choice_is_largest.mean()),
                                median_share_choice=float(D.share_choice.median())))
    out = {k: (pd.DataFrame(v) if k == 'counts' else pd.concat(v, ignore_index=True)) for k, v in R.items()}
    out['mod'], out['mod_c'], _ = PR.modality(DD['mouse'])
    return DD, out


def main():
    t0 = time.time()
    os.makedirs(P.RESULTS, exist_ok=True)
    DD, R = compute()
    for tag, D in DD.items():
        D.to_csv(os.path.join(P.RESULTS, f'item1_neurons_{tag}.csv'), index=False)
    names = dict(rho='item1_spearman', rho_s='item1_spearman_sessions', tt='item1_ti_td_tests', tt_s='item1_ti_td_sessions',
                 knee='item1_knee', sec='item1_second_largest', sec_t='item1_second_largest_tests', counts='item1_counts',
                 mod='item1_modality', mod_c='item1_modality_classes')
    for k, n in names.items():
        R[k].to_csv(os.path.join(P.RESULTS, n + '.csv'), index=False)

    import matplotlib
    matplotlib.use('Agg')
    from analysis.ti_td_profile.lib import plots as PL
    PL.style()
    PL.fig_share_grid(DD, R['rho'])
    PL.fig_share_grid(DD, R['rho'], labels=['stimulus'], name='item1_stimulus_share_vs_snccgp')
    PL.fig_dfde(DD, R['rho'])
    PL.fig_ti_td_bars(R['tt_s'], R['tt'])
    PL.fig_second_largest(R['sec'])
    PL.fig_modality(DD['mouse'])

    pd.set_option('display.width', 250); pd.set_option('display.max_colwidth', 60)
    print(R['counts'].round(3).to_string(index=False))
    print('\n── within-session Spearman, snCCGP vs share ──')
    print(R['rho'][['tag', 'label', 'n_sessions', 'n_neurons', 'rho_mean', 'ci_lo', 'ci_hi', 'p', 'frac_sessions_pos', 'rho_pooled_demeaned', 'abs_rho_mean', 'abs_ci_lo', 'abs_ci_hi', 'abs_p']].round(4).to_string(index=False))
    print('\n── TD vs TI, session means of each share ──')
    print(R['tt'][['tag', 'label', 'n', 'mean_a', 'mean_b', 'mean_Int', 'effect', 'ci_lo', 'ci_hi', 'p', 'frac_sessions']].rename(columns={'mean_a': 'TD', 'mean_b': 'TI'}).round(4).to_string(index=False))
    print('\n── two-segment fit, knot at the TD cut ──')
    print(R['knee'].round(4).to_string(index=False))
    print('\n── largest non-choice share ──')
    print(R['sec'].round(3).to_string(index=False))
    print(R['sec_t'][['tag', 'second', 'n', 'mean_a', 'mean_b', 'effect', 'ci_lo', 'ci_hi', 'p']].rename(columns={'mean_a': 'TD', 'mean_b': 'TI'}).round(4).to_string(index=False))
    print('\n── mouse: modality of the stimulus share ──')
    print(R['mod'][['quantity', 'n', 'mean_a', 'mean_b', 'mean_Int', 'effect', 'ci_lo', 'ci_hi', 'p']].rename(columns={'mean_a': 'TD', 'mean_b': 'TI'}).round(4).to_string(index=False))
    print(R['mod_c'].round(3).to_string(index=False))
    print('\nfigures:'); [print('  ' + f) for f in PL.SAVED]

    f = os.path.join(P.HERE, 'summary.json')
    S = json.load(open(f)) if os.path.exists(f) else {}
    S['item1'] = dict(wall_s=round(time.time() - t0, 1), rss_gb=round(P.rss_gb(), 2), counts=R['counts'].to_dict('records'),
                      spearman=R['rho'].drop(columns='per_animal').to_dict('records'),
                      ti_td=R['tt'].drop(columns='per_animal').to_dict('records'), knee=R['knee'].to_dict('records'))
    json.dump(S, open(f, 'w'), indent=1, default=float)
    print(f'\nItem 1: {time.time() - t0:.0f} s; RSS {P.rss_gb():.2f} GB')


if __name__ == '__main__':
    main()
