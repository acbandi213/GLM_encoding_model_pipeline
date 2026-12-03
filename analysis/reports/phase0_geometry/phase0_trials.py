"""Phase 0 audit: 8-cell condition trial counts per session (context x stimulus x choice)."""
import os, sys
import numpy as np, pandas as pd

sys.path.insert(0, '/Users/akhilbandi/Documents/Portfolio/code_projects/Context Paper Code/GLM_encoding_model')
from core.session_pipeline import BASE_DATA_PATH
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from phase0_cicd import PPC_AVC_39

rows, cellrows = [], []
consistency = []

for mouse, dates in PPC_AVC_39.items():
    for date in dates:
        p = os.path.join(BASE_DATA_PATH, mouse, date, 'task_df_pruned.csv')
        df = pd.read_csv(p)
        sid = f'{mouse}/{date}'

        # derive true stimulus (rewarded side) = choice XNOR outcome, in +-1 coding
        d = df[df['context'].isin([1, 2])].copy()
        d = d[d['choice'].isin([0, 1]) & d['outcome'].isin([0, 1])]
        d['ch'] = np.where(d['choice'] == 1, 1, -1)
        d['oc'] = np.where(d['outcome'] == 1, 1, -1)
        d['stim'] = d['ch'] * d['oc']

        # consistency check against the recorded stimulus columns
        vis = d[d['context'] == 1]
        if len(vis) and vis['Visual_Stim'].notna().any():
            ct = pd.crosstab(vis['Visual_Stim'], vis['stim'])
            # each Visual_Stim value should map to exactly one derived stim
            pur = (ct.max(axis=1) / ct.sum(axis=1)).min()
            consistency.append((sid, 'visual', float(pur), len(vis)))
        aud = d[d['context'] == 2]
        if len(aud) and aud['Audio_Stim'].notna().any():
            ct = pd.crosstab(aud['Audio_Stim'], aud['stim'])
            pur = (ct.max(axis=1) / ct.sum(axis=1)).min()
            consistency.append((sid, 'audio', float(pur), len(aud)))

        rec = {'sid': sid, 'mouse': mouse, 'date': date,
               'n_trials_all': len(df), 'n_ctx0_congruent': int((df['context'] == 0).sum())}
        cells = {}
        for ctx, cname in [(1, 'vis'), (2, 'aud')]:
            sub = d[d['context'] == ctx]
            rec[f'n_{cname}'] = len(sub)
            rec[f'acc_{cname}'] = float((sub['outcome'] == 1).mean()) if len(sub) else np.nan
            for st in (-1, 1):
                for ch in (-1, 1):
                    k = f'{cname}_S{"R" if st==1 else "L"}_C{"R" if ch==1 else "L"}'
                    n = int(((sub['stim'] == st) & (sub['ch'] == ch)).sum())
                    rec[k] = n
                    cells[k] = n
        rec['min_cell8'] = min(cells.values())
        # correct-only 4-cell version (context x choice, correct trials)
        c4 = {k: v for k, v in cells.items() if k.split('_')[1][1] == k.split('_')[2][1]}
        rec['min_cell4_correct'] = min(c4.values())
        # error cells only
        e4 = {k: v for k, v in cells.items() if k.split('_')[1][1] != k.split('_')[2][1]}
        rec['min_cell4_error'] = min(e4.values())
        rows.append(rec)

t = pd.DataFrame(rows).set_index('sid')
pd.set_option('display.width', 260); pd.set_option('display.max_columns', 60)

cellcols = [c for c in t.columns if c.startswith(('vis_S', 'aud_S'))]
print('===== 8-cell trial counts per session (context x stimulus x choice) =====')
print(t[['n_vis', 'n_aud', 'acc_vis', 'acc_aud'] + cellcols + ['min_cell8', 'min_cell4_correct', 'min_cell4_error']].to_string(float_format='%.2f'))

print('\n===== distribution of the min cell =====')
print(t[['min_cell8', 'min_cell4_correct', 'min_cell4_error', 'n_vis', 'n_aud']].describe().to_string(float_format='%.1f'))

print('\n===== feasibility at various min-cell thresholds =====')
for thr in [4, 5, 8, 10, 15, 20, 25, 30]:
    print(f'  min_cell8 >= {thr:2d}: {(t["min_cell8"]>=thr).sum():2d}/39 sessions | '
          f'min_cell4_correct >= {thr:2d}: {(t["min_cell4_correct"]>=thr).sum():2d}/39')

print('\n===== error-cell share =====')
tot_err = t[[c for c in cellcols if c.split('_')[1][1] != c.split('_')[2][1]]].sum().sum()
tot_cor = t[[c for c in cellcols if c.split('_')[1][1] == c.split('_')[2][1]]].sum().sum()
print(f'  correct trials (vis+aud, 39 sessions): {tot_cor:,}')
print(f'  error   trials: {tot_err:,}  ({tot_err/(tot_err+tot_cor)*100:.1f}%)')

print('\n===== derived-stimulus consistency vs recorded Visual_Stim / Audio_Stim =====')
cdf = pd.DataFrame(consistency, columns=['sid', 'ctx', 'purity', 'n'])
print(cdf.groupby('ctx')['purity'].describe().to_string(float_format='%.4f'))
bad = cdf[cdf['purity'] < 0.999]
print(f'  sessions/contexts with imperfect mapping: {len(bad)}')
if len(bad):
    print(bad.to_string())

out = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'phase0_trialcounts.csv')
t.to_csv(out)
print(f'\nwrote {out}')
