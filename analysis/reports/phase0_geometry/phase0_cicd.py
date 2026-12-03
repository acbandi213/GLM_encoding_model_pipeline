"""Phase 0 audit: reproduce CI/CD labels from GLM_uni_results, and per-session subpop sizes."""
import os, sys, pickle
import numpy as np, pandas as pd

GLM_DIR = '/Users/akhilbandi/Documents/Portfolio/code_projects/Context Paper Code/GLM_encoding_model'
sys.path.insert(0, GLM_DIR)
from core.session_pipeline import BASE_DATA_PATH

MERGE_GROUPS = {
    'Kinematics': ['position_only', 'velocity'],
    'Audio':      ['audio_context', 'audio_stim'],
    'Visual':     ['visual_context', 'visual_stim'],
    'Choice':     ['choice_spatial', 'turn_onset'],
    'Outcome':    ['outcome'],
}

PPC_AVC_40 = {
    'IS-2-1L': ['2025-03-10', '2025-03-11', '2025-03-12', '2025-03-13',
                '2025-03-20', '2025-03-26', '2025-04-02', '2025-04-04',
                '2025-04-08', '2025-04-09', '2025-05-05',
                '2025-05-28', '2025-05-30', '2025-11-20'],
    'IS-3-1R': ['2024-12-23', '2024-12-24'],
    'JP-2-1L': ['2025-08-19', '2025-08-26', '2025-09-16', '2025-09-17',
                '2025-09-19', '2025-09-22'],
    'KA-1-00': ['2025-12-16', '2026-01-08'],
    'KA-2-00': ['2026-01-08', '2026-01-13', '2026-01-14'],
    'KO-5-1L': ['2026-03-05', '2026-03-06', '2026-03-12', '2026-03-13',
                '2026-03-24', '2026-03-30', '2026-04-06', '2026-04-27'],
    'KO-6-00': ['2026-03-12', '2026-03-23', '2026-03-25', '2026-03-30', '2026-04-06'],
}
PPC_AVC_39 = {k: [d for d in v if not (k == 'KO-6-00' and d == '2026-04-06')]
              for k, v in PPC_AVC_40.items()}


def load_sessions(sessions_dict, model_dir, prefix, quiet=True):
    sessions = []
    for mouse_ID, dates in sessions_dict.items():
        for date in dates:
            res_dir = os.path.join(BASE_DATA_PATH, mouse_ID, date, model_dir)
            full_path = os.path.join(res_dir, f'{prefix}_full.pkl')
            lesion_path = os.path.join(res_dir, f'{prefix}_lesion_all.pkl')
            if not os.path.exists(full_path):
                print(f'  MISSING {mouse_ID}/{date}')
                continue
            with open(full_path, 'rb') as f:
                full_res = pickle.load(f)
            lesion_res = None
            if os.path.exists(lesion_path):
                with open(lesion_path, 'rb') as f:
                    lesion_res = pickle.load(f)
            sessions.append(dict(mouse_ID=mouse_ID, date=date,
                                 full_res=full_res, lesion_res=lesion_res))
            if not quiet:
                print(f'  {mouse_ID}/{date} n={full_res["test_frac_dev"].shape[0]}')
    print(f'Loaded {len(sessions)} sessions')
    return sessions


def build_neuron_df(sessions, resp_threshold=0.1, mixed_margin=0.9):
    rows = []
    for s in sessions:
        full_res, lesion_res = s['full_res'], s['lesion_res']
        n = len(full_res['test_frac_dev'])
        base = {
            'mouse_ID': [s['mouse_ID']]*n, 'date': [s['date']]*n,
            'neuron_idx': np.arange(n),
            'test_frac_dev': full_res['test_frac_dev'],
            'frac_dev_cg':     full_res['test_frac_dev_per_ctx'].get(0, np.zeros(n)),
            'frac_dev_visual': full_res['test_frac_dev_per_ctx'].get(1, np.zeros(n)),
            'frac_dev_audio':  full_res['test_frac_dev_per_ctx'].get(2, np.zeros(n)),
        }
        df_s = pd.DataFrame(base)
        if lesion_res is not None:
            for grp in lesion_res['groups']:
                df_s[f'delta_fd_{grp}'] = lesion_res['delta_frac_dev'].get(grp, np.full(n, np.nan))
        rows.append(df_s)
    df = pd.concat(rows, ignore_index=True)
    df['neuron_uid'] = df['mouse_ID'] + '_' + df['date'] + '_n' + df['neuron_idx'].astype(str)
    df = df.set_index('neuron_uid')
    df['is_responsive'] = df['test_frac_dev'] > resp_threshold

    delta_cols = [c for c in df.columns if c.startswith('delta_fd_')]
    if delta_cols:
        dc_raw = df[delta_cols].clip(lower=0)
        dc_merged = pd.DataFrame(index=df.index)
        for merged_name, src_groups in MERGE_GROUPS.items():
            src_cols = [f'delta_fd_{g}' for g in src_groups if f'delta_fd_{g}' in dc_raw.columns]
            dc_merged[merged_name] = dc_raw[src_cols].sum(axis=1) if src_cols else 0.0
        df['dominant_group'] = dc_merged.idxmax(axis=1)
        df['dominant_delta'] = dc_merged.max(axis=1)
        _dm = dc_merged.to_numpy().copy()
        _dm[np.arange(len(_dm)), dc_merged.values.argmax(axis=1)] = 0.0
        df['runner_up_delta'] = _dm.max(axis=1)
        with np.errstate(divide='ignore', invalid='ignore'):
            df['mixedness'] = np.where(df['dominant_delta'] > 0,
                                       df['runner_up_delta']/df['dominant_delta'], 0.0)
        df['is_mixed'] = df['mixedness'] >= mixed_margin
        df['neuron_class'] = np.where(
            ~df['is_responsive'] | (df['dominant_delta'] <= 0), 'unclassified',
            np.where(df['is_mixed'], 'Mixed', df['dominant_group']))

    df['vis_aud_ci'] = ((df['frac_dev_visual'] - df['frac_dev_audio']) /
                        (df['frac_dev_visual'] + df['frac_dev_audio'] + 1e-8))
    return df


def summarize(df, tag):
    resp = df['is_responsive']
    cpi = df['vis_aud_ci'].abs()
    ci = resp & (cpi < 0.1)
    cd = resp & (cpi >= 0.8)
    inter = resp & ~ci & ~cd
    print(f'\n===== {tag} =====')
    print(f'total neurons     {len(df):,}')
    print(f'responsive        {resp.sum():,}  ({resp.mean():.3f})')
    print(f'CI  |CPI|<0.1     {ci.sum():,}  ({ci.sum()/resp.sum()*100:.1f}% of responsive)')
    print(f'CD  |CPI|>=0.8    {cd.sum():,}  ({cd.sum()/resp.sum()*100:.1f}%)')
    print(f'intermediate      {inter.sum():,}  ({inter.sum()/resp.sum()*100:.1f}%)')
    print(f'CI:CD ratio       {ci.sum()/cd.sum():.2f}')
    print('\nEncoding classes (responsive):')
    print(df.loc[resp, 'neuron_class'].value_counts())
    return ci, cd, inter


if __name__ == '__main__':
    print('Loading GLM_uni (40-session registry)...')
    sess40 = load_sessions(PPC_AVC_40, 'GLM_uni_results', 'GLM_uni')
    df40 = build_neuron_df(sess40)
    summarize(df40, '40 sessions')

    keep = ~((df40['mouse_ID'] == 'KO-6-00') & (df40['date'] == '2026-04-06'))
    df39 = df40[keep].copy()
    ci39, cd39, int39 = summarize(df39, '39 sessions (paper set)')

    # per-session subpopulation sizes
    df39 = df39.copy()
    df39['sid'] = df39['mouse_ID'] + '/' + df39['date']
    df39['is_CI'] = ci39
    df39['is_CD'] = cd39
    df39['is_INT'] = int39
    g = df39.groupby('sid').agg(n_total=('test_frac_dev', 'size'),
                                n_resp=('is_responsive', 'sum'),
                                n_CI=('is_CI', 'sum'),
                                n_CD=('is_CD', 'sum'),
                                n_INT=('is_INT', 'sum'))
    g['CI_CD_ratio'] = g['n_CI'] / g['n_CD'].replace(0, np.nan)
    pd.set_option('display.width', 200)
    print('\n===== per-session subpopulation sizes (39) =====')
    print(g.to_string())
    print('\nsummary:')
    print(g[['n_total','n_resp','n_CI','n_CD','n_INT']].describe().loc[['min','25%','50%','mean','75%','max']].to_string())
    for thr in [20, 30, 40, 50, 75, 100]:
        both = ((g['n_CI'] >= thr) & (g['n_CD'] >= thr)).sum()
        print(f'  sessions with >= {thr} CI AND >= {thr} CD: {both}/39')

    outdir = os.path.dirname(os.path.abspath(__file__))
    g.to_csv(os.path.join(outdir, 'phase0_session_subpop.csv'))
    df39[['mouse_ID','date','neuron_idx','test_frac_dev','frac_dev_visual','frac_dev_audio',
          'vis_aud_ci','is_responsive','neuron_class','is_CI','is_CD','is_INT']].to_csv(
        os.path.join(outdir, 'phase0_neurons39.csv'))
    print('\nwrote phase0_session_subpop.csv and phase0_neurons39.csv')
