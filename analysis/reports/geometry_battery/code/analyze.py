"""Phase 2/3 analysis of the per-session battery: paired session-level statistics."""
import os, sys
import numpy as np, pandas as pd
from scipy.stats import wilcoxon, pearsonr, spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
d = pd.read_csv(os.path.join(HERE, 'battery_persession.csv'))
pd.set_option('display.width', 220)

# collapse draws within (session, epoch, design, subpop)
key = ['sid', 'epoch', 'design', 'subpop', 'shuffled']
MEAS = [c for c in d.columns if c.startswith(('sd', 'ccgp_', 'dec_', 'ps_'))] + ['n_neurons', 'n_per_cond']
m = d.groupby(key)[MEAS].mean().reset_index()

print('=' * 78)
print('COVERAGE')
print('=' * 78)
cov = d[~d.shuffled].groupby(['design'])['sid'].nunique()
print(cov.to_string(), '  (of 39 sessions)')
print('\nsessions per matched subpop (D8b):')
print(m[(m.design == 'D8b') & (~m.shuffled)].groupby('subpop')['sid'].nunique().to_string())


def paired(design, a, b, measures, epoch=None, label=''):
    sub = m[(m.design == design) & (~m.shuffled)]
    if epoch:
        sub = sub[sub.epoch == epoch]
    A = sub[sub.subpop == a].set_index(['sid', 'epoch'])
    B = sub[sub.subpop == b].set_index(['sid', 'epoch'])
    j = A.join(B, lsuffix='_A', rsuffix='_B', how='inner')
    rows = []
    for meas in measures:
        x, y = j[f'{meas}_A'], j[f'{meas}_B']
        ok = x.notna() & y.notna()
        if ok.sum() < 5:
            continue
        try:
            p = wilcoxon(x[ok], y[ok]).pvalue
        except Exception:
            p = np.nan
        rows.append(dict(measure=meas, n=int(ok.sum()),
                         A=x[ok].mean(), A_sem=x[ok].sem(),
                         B=y[ok].mean(), B_sem=y[ok].sem(),
                         delta=(x[ok] - y[ok]).mean(), frac_A_gt=(x[ok] > y[ok]).mean(), p=p))
    r = pd.DataFrame(rows)
    if len(r):
        print(f'\n--- {label or f"{a} vs {b}"} [{design}{"/"+epoch if epoch else ""}] ---')
        print(r.to_string(index=False, float_format='%.4f'))
    return r


CORE8 = ['sd', 'ccgp_choice', 'ccgp_context', 'ccgp_prev_choice', 'ps_choice', 'ccgp_nulldich']
CORE4 = ['sd', 'ccgp_choice', 'ccgp_context', 'ccgp_xor', 'ps_choice']

print('\n' + '=' * 78)
print('PHASE 2.2 — CI vs CD, n-matched and (n+FDE)-matched   [PRIMARY]')
print('=' * 78)
for ep in ['stim', 'choice']:
    paired('D8b', 'CI_nm', 'CD_nm', CORE8, ep, f'CI vs CD  n-matched  ({ep})')
for ep in ['stim', 'choice']:
    paired('D8b', 'CI_fm', 'CD_fm', CORE8, ep, f'CI vs CD  n+FDE-matched  ({ep})  <<< HEADLINE CONTROL')

print('\n' + '=' * 78)
print('PHASE 3 — non-sensory CD only (drop Visual/Audio encoding classes)')
print('=' * 78)
for ep in ['stim', 'choice']:
    paired('D8b', 'CI_ns', 'CD_ns', CORE8, ep, f'CI vs CD  non-sensory, n-matched  ({ep})')

print('\n' + '=' * 78)
print('PHASE 3 — random size-matched subpopulation (null for any subpop claim)')
print('=' * 78)
for ep in ['stim', 'choice']:
    paired('D8b', 'CI_nm', 'rand_nm', CORE8, ep, f'CI vs random  ({ep})')
    paired('D8b', 'CD_nm', 'rand_nm', CORE8, ep, f'CD vs random  ({ep})')

print('\n' + '=' * 78)
print('PHASE 3 — shuffle null')
print('=' * 78)
sh = d.groupby(['design', 'epoch', 'subpop', 'shuffled'])[['sd', 'ccgp_choice']].mean().reset_index()
print(sh[sh.subpop.isin(['all', 'CI_nm', 'CD_nm'])].to_string(index=False, float_format='%.4f'))

print('\n' + '=' * 78)
print('D8b_c CONTROL — correct trials only (removes the outcome nuisance)')
print('=' * 78)
for ep in ['stim', 'choice']:
    paired('D8b_c', 'CI_fm', 'CD_fm', CORE8, ep, f'CI vs CD  n+FDE-matched, correct-only  ({ep})')

print('\n' + '=' * 78)
print('D4 — 4-condition design (context x choice, correct only)')
print('=' * 78)
for ep in ['stim', 'choice']:
    paired('D4', 'CI_fm', 'CD_fm', CORE4, ep, f'CI vs CD  n+FDE-matched  ({ep})')

print('\n' + '=' * 78)
print('PHASE 2.5 — intermediate units (unmatched descriptive)')
print('=' * 78)
sub = m[(m.design == 'D8b') & (~m.shuffled) & (m.subpop.isin(['CI', 'CD', 'INT', 'all']))]
print(sub.groupby(['epoch', 'subpop'])[['sd', 'ccgp_choice', 'ps_choice', 'n_neurons']]
      .mean().to_string(float_format='%.4f'))

print('\n' + '=' * 78)
print('PHASE 2.4 — |CPI| decile trend, n-matched per bin')
print('=' * 78)
dec = m[(m.design == 'D8b') & (~m.shuffled) & m.subpop.str.startswith('dec')].copy()
dec['bin'] = dec.subpop.str[3:].astype(int)
for ep in ['stim', 'choice']:
    e = dec[dec.epoch == ep]
    tab = e.groupby('bin')[['sd', 'ccgp_choice', 'ps_choice', 'n_neurons']].agg(['mean', 'sem'])
    print(f'\n--- {ep} ---')
    print(tab.to_string(float_format='%.4f'))
    for meas in ['ccgp_choice', 'sd', 'ps_choice']:
        g = e.groupby(['sid', 'bin'])[meas].mean().reset_index().dropna()
        r, p = spearmanr(g['bin'], g[meas])
        print(f'  {meas:12s} Spearman rho vs decile = {r:+.3f}  p={p:.2g}  (n={len(g)} session-bins)')

print('\n' + '=' * 78)
print('PHASE 2.3 — CCGP vs CI fraction, per session')
print('=' * 78)
sp = pd.read_csv(os.path.join(HERE, 'phase0_session_subpop.csv')).set_index('sid')
sp['ci_frac'] = sp.n_CI / sp.n_resp
sp['cd_frac'] = sp.n_CD / sp.n_resp
allpop = m[(m.design == 'D8b') & (~m.shuffled) & (m.subpop == 'all')]
for ep in ['stim', 'choice']:
    a = allpop[allpop.epoch == ep].set_index('sid').join(sp[['ci_frac', 'cd_frac']])
    for frac in ['ci_frac', 'cd_frac']:
        for meas in ['ccgp_choice', 'sd']:
            ok = a[[frac, meas]].dropna()
            r, p = pearsonr(ok[frac], ok[meas])
            print(f'  {ep:6s} {meas:12s} vs {frac}: r={r:+.3f} p={p:.3g} (n={len(ok)})')

m.to_csv(os.path.join(HERE, 'battery_summary_bysession.csv'), index=False)
print(f"\nwrote battery_summary_bysession.csv")
