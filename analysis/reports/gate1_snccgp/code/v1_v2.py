"""Gate 1 acceptance criteria V1 and V2.

V1  Feed single_neuron_decode the WHOLE POPULATION as features and compare against
    GLMCodingDirectionAnalyzer on the same sessions and seed. Must agree to <= 1e-6.
    The analyzer class is loaded by exec-ing its notebook cell, so it cannot drift from the
    published source (imported, not forked).

V2  Fast nearest-centroid threshold vs LinearSVC on >= 2,000 real neurons.
    Pearson r >= 0.99 for sn_within and snCCGP; mean |difference| <= 0.01.
"""
import os, sys, json, time
import numpy as np, pandas as pd

REPO = '/Users/akhilbandi/Documents/Portfolio/code_projects/Context Paper Code/GLM_encoding_model'
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, 'analysis/notebooks'))
OUT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
CACHE = '/Volumes/Akhil Data/Akhil/ProcessedData/gate0_epoch_cache.pkl'

from analysis import sn_ccgp as S          # noqa: E402
from data_loading import DataLoader        # noqa: E402

NB3 = os.path.join(REPO, 'analysis/notebooks/Figure_3_analysis_plots.ipynb')


def load_analyzer_class():
    """exec the notebook cell that defines GLMCodingDirectionAnalyzer -- import, do not fork."""
    nb = json.load(open(NB3))
    src = None
    for c in nb['cells']:
        s = ''.join(c['source'])
        if 'class GLMCodingDirectionAnalyzer' in s:
            src = s
            break
    assert src is not None, 'GLMCodingDirectionAnalyzer not found in Figure_3 notebook'
    ns = {'np': np, 'pd': pd}
    exec(compile(src, '<Figure_3 cell>', 'exec'), ns)
    return ns['GLMCodingDirectionAnalyzer']


def build_session_dict(mouse, date, dl):
    """The dict shape GLMCodingDirectionAnalyzer expects, built the way the pkl was built."""
    task_df = dl.load_behavioral_data(mouse, date)
    na = dl.normalize_activity_previous_trial(dl.load_data_dff_only(mouse, date).astype(np.float32))
    return {'session_id': f'{mouse}_{date}', 'task_df': task_df, 'normalized_activity': na}


def v1(sessions, cache):
    GLMCDA = load_analyzer_class()
    dl = DataLoader()
    rows = []
    for sid in sessions:
        mouse, date = sid.split('/')
        sd = build_session_dict(mouse, date, dl)
        neu = cache[sid]['neurons']
        pop = np.flatnonzero((neu['test_frac_dev'].to_numpy() > 0.1)
                             & (neu['vis_aud_ci'].to_numpy().__abs__() < 0.1))
        if len(pop) < 10:
            continue
        key = f'{mouse}_{date}'

        # ---- the published analyzer, exactly as Fig 3f called it for the CI arm
        an = GLMCDA(data_list=[sd], neuron_indices={key: pop}, population_label='CI',
                    epochs=[(0, 60), (75, 105), (105, 150)], frame_range=(0, 105),
                    outcome_filter=True, min_neurons=10, data_type='normalized_activity',
                    n_splits=5, C=1.0)
        ref = an.decode_single_session(sd, contexts=[1, 2])

        # ---- sn_ccgp fed the same population as its feature matrix
        t, Xall = S.prepare_session(sd, 'fig3f')
        X = Xall[:, pop]
        keep = S.select_trials(t, 'correct')
        t2 = t.iloc[keep].reset_index(drop=True)
        mine = S.single_neuron_decode(X[keep], (t2['ch'].to_numpy() > 0).astype(int),
                                      t2['context'].to_numpy(), method='linearsvc',
                                      n_splits=5, seed=42)
        rows.append({'session': sid, 'n_neurons': len(pop),
                     'ref_within': ref['within_acc'], 'mine_within': mine['sn_within'],
                     'ref_across': ref['across_acc'], 'mine_across': mine['snCCGP'],
                     **{f'd_{k}': abs(ref['acc_matrix'][k] - mine['acc_matrix'][k])
                        for k in ('1_1', '1_2', '2_1', '2_2')}})
        print(f"  {sid}: within {ref['within_acc']:.9f} vs {mine['sn_within']:.9f} | "
              f"across {ref['across_acc']:.9f} vs {mine['snCCGP']:.9f}", flush=True)
        del sd
    D = pd.DataFrame(rows)
    D['max_abs_diff'] = D[[c for c in D.columns if c.startswith('d_')]].max(axis=1)
    return D


def v2(cache, min_neurons=2000):
    rows, tot = [], 0
    for sid, v in cache.items():
        t, X = S.prepare_session(v, 'fig3f')
        y = (t['ch'].to_numpy() > 0).astype(int)
        ctx = t['context'].to_numpy()
        t0 = time.time()
        fast = S._summarise(S._decode_matrix(X, y, ctx, method='fast', seed=42))
        t_fast = time.time() - t0
        t0 = time.time()
        svc = S._summarise(S._decode_matrix(X, y, ctx, method='linearsvc', seed=42))
        t_svc = time.time() - t0
        rows.append(pd.DataFrame({'session_id': sid, 'neuron': np.arange(X.shape[1]),
                                  'fast_within': fast['sn_within'], 'svc_within': svc['sn_within'],
                                  'fast_ccgp': fast['snCCGP'], 'svc_ccgp': svc['snCCGP']}))
        tot += X.shape[1]
        print(f"  {sid}: {X.shape[1]} neurons  fast {t_fast:.2f}s  svc {t_svc:.1f}s "
              f"({t_svc / max(t_fast, 1e-9):.0f}x)", flush=True)
        if tot >= min_neurons:
            break
    return pd.concat(rows, ignore_index=True)


if __name__ == '__main__':
    import pickle
    cache = pickle.load(open(CACHE, 'rb'))
    sess = list(cache)[:4]

    print('V1 — population-mode equivalence vs GLMCodingDirectionAnalyzer')
    D1 = v1(sess, cache)
    D1.to_csv(os.path.join(OUT, 'V1_equivalence.csv'), index=False)
    worst = D1['max_abs_diff'].max()
    print(f"\nV1: {len(D1)} sessions, max |difference| over all 2x2 cells = {worst:.3e}  "
          f"-> {'PASS' if worst <= 1e-6 else 'FAIL'} (criterion 1e-6)\n")

    print('V2 — fast threshold vs LinearSVC')
    D2 = v2(cache)
    D2.to_csv(os.path.join(OUT, 'V2_fast_vs_svc.csv'), index=False)
    res = {}
    for k in ('within', 'ccgp'):
        a, b = D2[f'fast_{k}'].to_numpy(), D2[f'svc_{k}'].to_numpy()
        ok = np.isfinite(a) & np.isfinite(b)
        res[k] = (float(np.corrcoef(a[ok], b[ok])[0, 1]), float(np.abs(a[ok] - b[ok]).mean()))
    print(f"\nV2: n = {len(D2)} neurons")
    for k, (r, md) in res.items():
        print(f"  sn_{k:7s}: Pearson r = {r:.4f}   mean|diff| = {md:.4f}   "
              f"-> {'PASS' if (r >= 0.99 and md <= 0.01) else 'FAIL'}")
