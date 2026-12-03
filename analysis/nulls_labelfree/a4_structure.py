"""Part A4 — structure beyond an unstructured population.  No refits: only stored coupling outputs and trial features.

(a) Coupling against a tuning-preserving LABEL null.  Statistic = for TI target neurons, the coupling from same-side
    TI sources minus that from same-side TD sources (session means, then the mean over sessions).  Fits stay fixed;
    only the TI / TD labels change, to the labels an N3 surrogate dataset produces (all-trial snCCGP quartiles of the
    surrogate; 200 draws).  Side (preferred hemifield / choice) is always the real one.
      FEF   — the stored task-split single-neuron coupling weights (edges_tasksplit.pkl, w_sum), side judged inside each
              task from the movement-locked d′ (as in Fig. 5 / S5).  Can be relabelled exactly.
      mouse — the stored per-block fits cannot be relabelled, so the proxy is the within-condition residual
              correlation of the trial features (conditions = task × choice), computed within each task, side judged
              within each task.  Validated against the stored ΔFDE (same-side TI block − same-side TD block) first.
(b) Clustering (ePAIRS): one selectivity vector per neuron spanning both tasks (mouse: choice d′ in 10 one-second bins
    per task; FEF: 8-direction movement tuning in each task + saccade-task visual tuning), PCA, angle to the k nearest
    neighbours vs a Gaussian with the same covariance.
(c) Space: FEF TI vs TD by depth along the probe (mixed-effects logistic regression, session random intercept);
    mouse pairwise ROI distance TI–TI vs TI–TD vs all group pairs within each field of view.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from analysis.nulls_labelfree import reuse, engine, surrogate as SG

OUT = os.path.join(reuse.SCRATCH, 'a4')
FEF_RES = '/Volumes/Akhil Data/Akhil/FEF_Data/model_results_v2/single_neuron_coupling'
DIAL = '/Volumes/Akhil Data/Akhil/ProcessedData/_ti_td_snccgp_dial_cache'
NCC = '/Volumes/Akhil Data/Akhil/ProcessedData/_ti_td_noise_corr_cache'


# ═══ labels ═════════════════════════════════════════════════════════════════════════════════════════════════════════
def quartile_labels(neur):
    """all-trial snCCGP -> TI / Int / TD with quartiles pooled over the sessions of a species (setup_population.classify
    rule on half='all'). `neur` has sid, col (reduced), snCCGP."""
    v = neur.snCCGP
    hi, lo = v.quantile(.75), v.quantile(.25)
    return np.where(v >= hi, 'TI', np.where(v <= lo, 'TD', 'Int'))


def real_labels(tag):
    """The paper's all-trial labels, recomputed in Phase 1 (scratch copy of {tag}_raw_index.csv), in reduced cols."""
    I = pd.read_csv(os.path.join(reuse.SCRATCH, 'cache', 'phase1', 'index', f'{tag}_raw_index.csv'), dtype={'sid': str, 'half': str})
    I = I[(I.half == 'all') & np.isfinite(I.snCCGP)].copy()
    S = engine.load_sessions(tag)
    back = {(s, int(o)): i for s, e in S.items() for i, o in enumerate(e['group_orig'])}
    I['col_red'] = [back[(s, int(c))] for s, c in zip(I.sid, I.col)]
    I['cls'] = quartile_labels(I)
    return I.rename(columns={'col': 'col_orig'}).rename(columns={'col_red': 'col'})[['sid', 'col', 'col_orig', 'snCCGP', 'sn_within', 'cls']]


def null_labels(tag, null='N3', replace_ctx=2):
    """Per surrogate k: the surrogate's all-trial quartile labels (reduced cols)."""
    from analysis.nulls_labelfree import nulls as NL
    N = NL.load(null, tag, replace_ctx, what='neur')
    out = {}
    for k, g in N.groupby('k'):
        g = g.copy(); g['cls'] = quartile_labels(g); out[int(k)] = g[['sid', 'col', 'cls']]
    return out


# ═══ (a) FEF coupling weights ═══════════════════════════════════════════════════════════════════════════════════════
def fef_edges():
    E = pd.read_pickle(os.path.join(FEF_RES, 'edges_tasksplit.pkl'))
    S = pd.read_csv(os.path.join(NCC, 'fef_side_movement_locked.csv'))
    L = S.melt(id_vars=['probe', 'neuron_idx'], value_vars=['d_sac', 'd_pur'], var_name='task', value_name='d'); L['task'] = L.task.str[2:]
    E = E.merge(L.rename(columns={'neuron_idx': 'target', 'd': 'd_t'}), on=['probe', 'target', 'task'], how='left')
    E = E.merge(L.rename(columns={'neuron_idx': 'source', 'd': 'd_s'}), on=['probe', 'source', 'task'], how='left')
    E['same'] = np.sign(E.d_t) == np.sign(E.d_s)
    E['session'] = E.probe.str.rsplit('_', n=1).str[0]
    return E


def fef_crosswalk():
    """(sid, reduced col) -> (probe, neuron_idx)."""
    C = pd.read_csv(os.path.join(DIAL, 'fef_probe_crosswalk_labels.csv'), dtype={'sid': str})
    S = engine.load_sessions('fef')
    back = {(s, int(o)): i for s, e in S.items() for i, o in enumerate(e['group_orig'])}
    C['col_red'] = [back[(s, int(c))] for s, c in zip(C.sid, C.col)]
    return C[['sid', 'col_red', 'probe', 'neuron_idx']].rename(columns={'col_red': 'col'})


def fef_stat(E, lab):
    """lab: DataFrame probe, neuron_idx, cls. Per session: mean over TI targets of [mean w_sum from same-side TI sources −
    mean w_sum from same-side TD sources]; also the TD-target analogue (same-side TD − same-side TI)."""
    m = dict(zip(zip(lab.probe, lab.neuron_idx), lab.cls))
    ct = np.array([m.get(k, 'CTL') for k in zip(E.probe, E.target)])
    cs = np.where(E.cls_s.to_numpy() == 'CTL', 'CTL', np.array([m.get(k, 'CTL') for k in zip(E.probe, E.source)]))
    D = pd.DataFrame(dict(session=E.session.to_numpy(), probe=E.probe.to_numpy(), target=E.target.to_numpy(), ct=ct, cs=cs,
                          same=E.same.to_numpy(), w=E.w_sum.to_numpy()))
    D = D[D.same & D.cs.isin(['TI', 'TD'])]
    P = D.groupby(['session', 'probe', 'target', 'ct', 'cs']).w.mean().unstack('cs')
    out = {}
    for cls, own, other in (('TI', 'TI', 'TD'), ('TD', 'TD', 'TI')):
        p = P.xs(cls, level='ct').dropna(subset=[own, other]) if cls in P.index.get_level_values('ct') else pd.DataFrame()
        s = (p[own] - p[other]).groupby(level='session').mean() if len(p) else pd.Series(dtype=float)
        out[cls] = s
    return out


# ═══ (a) residual-correlation proxy ════════════════════════════════════════════════════════════════════════════════
def residual_corr_by_task(e):
    """{task: (corr matrix of within-condition residuals, d′ in that task)} for one session (group columns)."""
    out = {}
    for c in (1, 2):
        m = e['ctx'] == c
        X = e['X'][m].astype(float); y = e['y'][m]
        R = X.copy()
        for k in (0, 1):
            R[y == k] -= X[y == k].mean(0)
        sd = R.std(0); sd[sd == 0] = np.inf
        Z = R / sd
        out[c] = (Z.T @ Z / len(Z), SG.task_stats(X, y, np.ones(len(y), bool))['d'])
    return out


def proxy_stat(RC, cls):
    """RC: {sid: residual_corr_by_task}, cls: {sid: array of labels (reduced cols)}. Per session and per target class:
    mean over targets of [mean r with same-side own-class − mean r with same-side other-class], tasks averaged."""
    res = {'TI': {}, 'TD': {}}
    per_target = []
    for sid, tasks in RC.items():
        lab = cls[sid]
        for tcls, other in (('TI', 'TD'), ('TD', 'TI')):
            vals = []
            for i in np.flatnonzero(lab == tcls):
                d_task = []
                for c, (C, d) in tasks.items():
                    same = np.sign(d) == np.sign(d[i])
                    own = (lab == tcls) & same; own[i] = False
                    oth = (lab == other) & same
                    if own.any() and oth.any():
                        d_task.append(C[i, own].mean() - C[i, oth].mean())
                if d_task:
                    vals.append(np.mean(d_task))
                    if tcls == 'TI':
                        per_target.append((sid, i, np.mean(d_task)))
            if vals:
                res[tcls][sid] = float(np.mean(vals))
    return {k: pd.Series(v) for k, v in res.items()}, pd.DataFrame(per_target, columns=['sid', 'col', 'proxy'])


def mouse_fde_table():
    """Stored ΔFDE of the mouse side-matched per-block fits: per TI target, fde_sTI − fde_sTD (reduced cols)."""
    rows = []
    S = engine.load_sessions('mouse')
    for sid, e in S.items():
        mouse, date = sid.split('_', 1)
        p = os.path.join('/Volumes/Akhil Data/Akhil/ProcessedData', mouse, date, 'GLM_ti_td_side_results', 'side_session.pkl')
        if not os.path.exists(p):
            continue
        M = pd.read_pickle(p)
        back = {int(o): i for i, o in enumerate(e['group_orig'])}
        for t, c, a, b in zip(M['target_idx'], M['target_cls'], M['fde_sTI'], M['fde_sTD']):
            if c == 'TI' and int(t) in back:
                rows.append((sid, back[int(t)], a - b))
    return pd.DataFrame(rows, columns=['sid', 'col', 'dfde']).groupby(['sid', 'col'], as_index=False).dfde.mean()


# ═══ (b) ePAIRS ═════════════════════════════════════════════════════════════════════════════════════════════════════
def epairs(V, k=3, n_ref=200, var_keep=0.8, max_pc=10, seed=0):
    """Nearest-neighbour angle of unit-normalised PC scores vs Gaussian references with the same covariance."""
    from sklearn.neighbors import NearestNeighbors
    V = V[np.isfinite(V).all(1)]
    V = V - V.mean(0)
    U, s, Wt = np.linalg.svd(V, full_matrices=False)
    ev = s ** 2 / (s ** 2).sum()
    n_pc = int(min(max_pc, np.searchsorted(np.cumsum(ev), var_keep) + 1))
    Z = V @ Wt[:n_pc].T

    def nn_angle(Z):
        Zn = Z / np.linalg.norm(Z, axis=1, keepdims=True)
        d, _ = NearestNeighbors(n_neighbors=k + 1).fit(Zn).kneighbors(Zn)
        chord = d[:, 1:]
        return np.rad2deg(2 * np.arcsin(np.clip(chord / 2, 0, 1))).mean(1)
    obs = nn_angle(Z)
    cov = np.cov(Z, rowvar=False); rng = np.random.default_rng(seed)
    ref = np.array([np.median(nn_angle(rng.multivariate_normal(np.zeros(n_pc), cov, len(Z)))) for _ in range(n_ref)])
    return dict(n=len(Z), n_pc=n_pc, var_explained=float(np.cumsum(ev)[n_pc - 1]), median_obs=float(np.median(obs)),
                median_ref=float(ref.mean()), sd_ref=float(ref.std()), z=float((ref.mean() - np.median(obs)) / ref.std()),
                p_clustered=float((ref <= np.median(obs)).mean()), obs_angles=obs)


def mouse_vectors():
    from analysis.nulls_labelfree import timecache as TC
    rows, meta = [], []
    for sid, e in engine.load_sessions('mouse').items():
        B = TC.load(sid)[:, :, e['group_orig']]
        v = []
        for c in (1, 2):
            m = e['ctx'] == c
            for b in range(B.shape[1]):
                v.append(SG.task_stats(B[:, b, :], e['y'], m)['d'])
        rows.append(np.stack(v, 1)); meta.append(pd.DataFrame(dict(sid=sid, col=np.arange(B.shape[2]))))
    return np.concatenate(rows), pd.concat(meta, ignore_index=True)


def fef_vectors(full):
    rows, meta = [], []
    for sid, f in full.items():
        blocks = []
        for key in ('R_sac', 'R_pur', 'R_vis'):
            R = f[key].T                                     # (units, 8)
            R = R - R.mean(1, keepdims=True)
            n = np.linalg.norm(R, axis=1, keepdims=True); n[n == 0] = 1
            blocks.append(R / n)
        rows.append(np.concatenate(blocks, 1)); meta.append(pd.DataFrame(dict(sid=sid, col=np.arange(f['X'].shape[1]))))
    return np.concatenate(rows), pd.concat(meta, ignore_index=True)


# ═══ (c) space ══════════════════════════════════════════════════════════════════════════════════════════════════════
def fef_depth_table(full, lab):
    rows = []
    for sid, f in full.items():
        U = f['units'].copy(); U['sid'] = sid; U['col'] = np.arange(len(U)); rows.append(U)
    D = pd.concat(rows, ignore_index=True).merge(lab[['sid', 'col', 'cls']], on=['sid', 'col'])
    D['depth_c'] = D.depth_um - D.groupby('probe').depth_um.transform('median')
    sd = D.groupby('probe').depth_um.transform('std').replace(0, np.nan)
    D['depth_z'] = (D.depth_um - D.groupby('probe').depth_um.transform('mean')) / sd
    return D


def depth_models(D):
    import statsmodels.formula.api as smf
    from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM
    d = D[D.cls.isin(['TI', 'TD']) & np.isfinite(D.depth_z)].copy(); d['ti'] = (d.cls == 'TI').astype(int)
    out = {}
    m = BinomialBayesMixedGLM.from_formula('ti ~ depth_z', {'session': '0 + C(sid)'}, d).fit_vb()
    i = list(m.model.exog_names).index('depth_z')
    out['mixed_vb'] = dict(coef=float(m.fe_mean[i]), sd=float(m.fe_sd[i]), n=len(d), n_sessions=d.sid.nunique())
    # check: fixed session effects, only sessions with >= 2 TI and >= 2 TD (others are perfectly separated)
    ok = d.groupby('sid').ti.agg(lambda v: (v.sum() >= 2) and ((1 - v).sum() >= 2))
    dd = d[d.sid.isin(ok[ok].index)]
    try:
        import statsmodels.api as sm
        g = smf.glm('ti ~ depth_z + C(sid)', dd, family=sm.families.Binomial()).fit()
        out['fixed_session_logit'] = dict(coef=float(g.params['depth_z']), p=float(g.pvalues['depth_z']), n=len(dd),
                                          n_sessions=dd.sid.nunique())
    except Exception as ex:                      # report, do not hide
        out['fixed_session_logit'] = dict(error=repr(ex), n=len(dd), n_sessions=dd.sid.nunique())
    return out


def mouse_distances(lab, n_perm=1000, seed=0):
    from analysis.ti_td_noise_corr import _mouse_positions        # read-only reuse
    from scipy.spatial.distance import pdist, squareform
    rng = np.random.default_rng(seed); rows = []
    for sid, e in engine.load_sessions('mouse').items():
        mouse, date = sid.split('_', 1)
        n_all = int(np.load(os.path.join('/Volumes/Akhil Data/Akhil/ProcessedData', mouse, date, 'suite2p', 'plane0', 'iscell.npy'))[:, 0].astype(bool).sum())
        pos = _mouse_positions(mouse, date, n_all)
        if pos is None:
            continue
        P = pos[e['group_orig']]; Dm = squareform(pdist(P)); iu = np.triu_indices(len(P), 1)
        c = lab.set_index(['sid', 'col']).loc[sid].sort_index().cls.to_numpy()

        def stat(c):
            ti, td = c == 'TI', c == 'TD'
            tt = Dm[np.ix_(ti, ti)][np.triu_indices(ti.sum(), 1)].mean()
            tx = Dm[np.ix_(ti, td)].mean()
            return tt, tx
        tt, tx = stat(c); allp = Dm[iu].mean()
        perm = np.array([stat(rng.permutation(c)) for _ in range(n_perm)])
        rows.append(dict(sid=sid, animal=e['animal'], TI_TI=tt, TI_TD=tx, all_pairs=allp,
                         z_TI_TI=(tt - perm[:, 0].mean()) / perm[:, 0].std(), z_TI_TD=(tx - perm[:, 1].mean()) / perm[:, 1].std()))
    return pd.DataFrame(rows)


# ═══ drivers ════════════════════════════════════════════════════════════════════════════════════════════════════════
def _fef_lab_df(lab_red, CW):
    m = lab_red.merge(CW, on=['sid', 'col'])
    return m[['probe', 'neuron_idx', 'cls']]


def _fef_null_one(k, g, E, CW):
    s = fef_stat(E, _fef_lab_df(g, CW))
    return k, float(s['TI'].mean()), float(s['TD'].mean())


def _proxy_null_one(k, g, RC):
    cls = {sid: gg.sort_values('col').cls.to_numpy() for sid, gg in g.groupby('sid')}
    s, _ = proxy_stat(RC, cls)
    return k, float(s['TI'].mean()), float(s['TD'].mean())


def run_coupling(n_jobs=20):
    from joblib import Parallel, delayed
    out = {}
    # FEF stored weights
    E, CW = fef_edges(), fef_crosswalk()
    lab = real_labels('fef')
    obs = fef_stat(E, _fef_lab_df(lab, CW))
    # the Fig S5 numbers for the same edges (per session mean weight of each source category, TI targets)
    m = dict(zip(zip(*[_fef_lab_df(lab, CW)[c] for c in ('probe', 'neuron_idx')]), _fef_lab_df(lab, CW).cls))
    e = E.assign(ct=[m.get(k, 'CTL') for k in zip(E.probe, E.target)])
    e = e[(e.ct == 'TI') & e.same & e.cls_s.isin(['TI', 'TD'])]
    figS5 = e.groupby(['session', 'probe', 'target', 'cls_s']).w_sum.mean().unstack('cls_s').groupby(level='session').mean()
    NLAB = null_labels('fef')
    null = Parallel(n_jobs=n_jobs)(delayed(_fef_null_one)(k, g, E, CW) for k, g in NLAB.items())
    out['fef_weights'] = dict(obs_TI=obs['TI'], obs_TD=obs['TD'], figS5_check=figS5,
                              null=pd.DataFrame(null, columns=['k', 'TI', 'TD']))
    # residual-correlation proxy, both species
    for tag in ('mouse', 'fef'):
        S = engine.load_sessions(tag)
        RC = {sid: residual_corr_by_task(e) for sid, e in S.items()}
        lab = real_labels(tag)
        cls = {sid: g.sort_values('col').cls.to_numpy() for sid, g in lab.groupby('sid')}
        obs_p, per_target = proxy_stat(RC, cls)
        NLAB = null_labels(tag)
        null = Parallel(n_jobs=min(n_jobs, 8))(delayed(_proxy_null_one)(k, g, RC) for k, g in NLAB.items())
        out[f'{tag}_proxy'] = dict(obs_TI=obs_p['TI'], obs_TD=obs_p['TD'], per_target=per_target,
                                   null=pd.DataFrame(null, columns=['k', 'TI', 'TD']))
    # validate the mouse proxy against the stored ΔFDE (same-side TI block − same-side TD block, TI targets)
    F = mouse_fde_table()
    v = out['mouse_proxy']['per_target'].merge(F, on=['sid', 'col'])
    r = v.groupby('sid')[['proxy', 'dfde']].rank(pct=True); r = r - r.groupby(v.sid).transform('mean')
    from scipy import stats
    sess = v.groupby('sid')[['proxy', 'dfde']].mean()
    out['mouse_proxy_validation'] = dict(n_targets=len(v), n_sessions=v.sid.nunique(),
                                         rho_within_session=float(stats.pearsonr(r.proxy, r.dfde)[0]),
                                         p_within=float(stats.pearsonr(r.proxy, r.dfde)[1]),
                                         r_session_means=float(stats.pearsonr(sess.proxy, sess.dfde)[0]),
                                         frac_sessions_both_positive=float(((sess.proxy > 0) & (sess.dfde > 0)).mean()))
    pd.to_pickle(out, os.path.join(OUT, 'coupling.pkl'))
    return out


def run_clustering_space():
    from analysis.nulls_labelfree import fef_dirs as FD
    out = {}
    Vm, Mm = mouse_vectors(); out['epairs_mouse'] = epairs(Vm)
    full = FD._full_with_tuning()
    Vf, Mf = fef_vectors(full); out['epairs_fef'] = epairs(Vf)
    D = fef_depth_table(full, real_labels('fef')); out['fef_depth_table'] = D; out['fef_depth_models'] = depth_models(D)
    from scipy import stats
    a, b = D[D.cls == 'TI'].depth_z.dropna(), D[D.cls == 'TD'].depth_z.dropna()
    out['fef_depth_ks'] = dict(ks=float(stats.ks_2samp(a, b).statistic), p=float(stats.ks_2samp(a, b).pvalue),
                               median_TI=float(a.median()), median_TD=float(b.median()), n_TI=len(a), n_TD=len(b))
    out['mouse_distances'] = mouse_distances(real_labels('mouse'))
    pd.to_pickle(out, os.path.join(OUT, 'clustering_space.pkl'))
    return out
