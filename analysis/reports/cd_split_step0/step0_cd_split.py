#!/usr/bin/env python
"""
Step 0 of the CD-visual / CD-auditory coupling split.

Mines the EXISTING pooled-CD subpopulation coupling model
(GLM_all_ctx_cpl_subpop_results: [behaviour | CI 5 PCs | CD 5 PCs]) with NO new
fits. CD targets are split by the SIGN of the base-model CPI:
    CDvis : CPI >= +0.8   (visual-context preferring)
    CDaud : CPI <= -0.8   (audio-context preferring)
and every quantity in Figure_4_analysis_plots.ipynb (fde_CI, fde_CD, gains) is
re-tabulated for the three target classes CI / CDvis / CDaud.

Also tests the premise for a split model: does the pooled CD PCA spend its
components on the CDvis-vs-CDaud (context-locked) axis? Done on a few example
sessions by re-running the PCA from the stacked data.

Outputs
    figures/figure_4_cd_split/step0/*.svg
    analysis/reports/cd_split_step0/*.csv
"""
import os, sys, pickle, json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib import rcParams
from scipy.stats import wilcoxon, pearsonr, spearmanr
from sklearn.decomposition import PCA

GLM_DIR = '/Users/akhilbandi/Documents/Portfolio/code_projects/Context Paper Code/GLM_encoding_model'
sys.path.insert(0, GLM_DIR)
from core.session_pipeline import BASE_DATA_PATH, open_glm_stacked_data
from config.session_registry import PPC_AVC

fig_dir = GLM_DIR + '/figures/figure_4_cd_split/step0/'
out_dir = GLM_DIR + '/analysis/reports/cd_split_step0/'

rcParams['font.family']       = 'Arial'
rcParams['axes.spines.right'] = False
rcParams['axes.spines.top']   = False
rcParams['axes.labelsize']    = 7
rcParams['xtick.labelsize']   = 7
rcParams['ytick.labelsize']   = 7
rcParams['figure.dpi']        = 800

RESP_THRESHOLD, INVARIANT_THRESH, CD_THRESH = 0.1, 0.1, 0.8
MIN_PER_CLASS = 5           # neurons per class per session to enter session-level stats
CLASS_ORDER  = ['CI', 'CDvis', 'CDaud']
CLASS_COLORS = {'CI': '#333333', 'CDvis': '#EC008C', 'CDaud': '#27AAE1', 'Intermediate': '#DDDDDD'}
CI_COLOR, CD_COLOR = '#333333', '#999999'   # source-block colours as in the Fig-4 notebook


def savefig(name):
    plt.savefig(fig_dir + name, bbox_inches='tight', facecolor='white', edgecolor='none')
    plt.savefig(fig_dir + 'png/' + name.replace('.svg', '.png'), dpi=200, bbox_inches='tight', facecolor='white')  # preview copy
    plt.close()


# ───────────────────────────────────────────────────────────────────────────
# 1. Load the three models (same pickles the Fig-4 notebook loads)
# ───────────────────────────────────────────────────────────────────────────
def load(mouse, date, model_dir, prefix):
    d = os.path.join(BASE_DATA_PATH, mouse, date, model_dir)
    fp, lp = os.path.join(d, f'{prefix}_full.pkl'), os.path.join(d, f'{prefix}_lesion_all.pkl')
    if not os.path.exists(fp):
        return None, None
    full = pickle.load(open(fp, 'rb'))
    les  = pickle.load(open(lp, 'rb')) if os.path.exists(lp) else None
    return full, les


rows = []
for mouse, dates in PPC_AVC.items():
    for date in dates:
        uni, _      = load(mouse, date, 'GLM_uni_results', 'GLM_uni')
        cpl, _      = load(mouse, date, 'GLM_uni_coupling_results', 'glm_uni_cpl')
        sp,  sp_les = load(mouse, date, 'GLM_all_ctx_cpl_subpop_results', 'glm_all_ctx_cpl_sp')
        if uni is None or sp is None or sp_les is None:
            print(f'  skip {mouse}/{date}: missing model'); continue
        n = len(uni['test_frac_dev'])
        fv, fa = uni['test_frac_dev_per_ctx'][1], uni['test_frac_dev_per_ctx'][2]
        df = pd.DataFrame({
            'mouse_ID': mouse, 'date': date, 'neuron_idx': np.arange(n),
            'fde_base': uni['test_frac_dev'], 'fde_base_vis': fv, 'fde_base_aud': fa,
            'fde_base_cg': uni['test_frac_dev_per_ctx'].get(0, np.full(n, np.nan)),
            'cpi': (fv - fa) / (fv + fa + 1e-8),
            'fde_net': sp['test_frac_dev'],
            'fde_net_vis': sp['test_frac_dev_per_ctx'][1],
            'fde_net_aud': sp['test_frac_dev_per_ctx'][2],
            'delta_ci_network': sp_les['delta_frac_dev']['ci_network'],
            'delta_cd_network': sp_les['delta_frac_dev']['cd_network'],
        })
        if cpl is not None:
            df['fde_basenet']     = cpl['test_frac_dev']
            df['fde_basenet_vis'] = cpl['test_frac_dev_per_ctx'][1]
            df['fde_basenet_aud'] = cpl['test_frac_dev_per_ctx'][2]
        rows.append(df)
df = pd.concat(rows, ignore_index=True)
df['session'] = df['mouse_ID'] + '/' + df['date']
df['is_resp'] = df['fde_base'] > RESP_THRESHOLD
df['cls'] = np.select(
    [df.is_resp & (df.cpi.abs() < INVARIANT_THRESH),
     df.is_resp & (df.cpi >= CD_THRESH),
     df.is_resp & (df.cpi <= -CD_THRESH)],
    ['CI', 'CDvis', 'CDaud'], default='Intermediate')
df.loc[~df.is_resp, 'cls'] = 'nonresp'

# Quantities exactly as in the Fig-4 notebook (cell 23 / 26)
df['fde_CI']  = (df.fde_net - df.delta_cd_network).clip(lower=0)   # model with CD block removed
df['fde_CD']  = (df.fde_net - df.delta_ci_network).clip(lower=0)   # model with CI block removed
df['gain_ci'] = df.fde_CI - df.fde_base       # "CI - base"
df['gain_cd'] = df.fde_CD - df.fde_base       # "CD - base"
df['gain_net'] = df.fde_net - df.fde_base     # both blocks
df['gain_net_vis'] = df.fde_net_vis - df.fde_base_vis
df['gain_net_aud'] = df.fde_net_aud - df.fde_base_aud
if 'fde_basenet' in df:
    df['gain_basenet']     = df.fde_basenet - df.fde_base
    df['gain_basenet_vis'] = df.fde_basenet_vis - df.fde_base_vis
    df['gain_basenet_aud'] = df.fde_basenet_aud - df.fde_base_aud

df.to_csv(out_dir + 'step0_neurons.csv', index=False)
n_sess = df.session.nunique()
counts = df[df.is_resp].groupby('cls').size()
print(f'{n_sess} sessions, {len(df):,} neurons, {int(df.is_resp.sum()):,} responsive')
print(counts)

# ───────────────────────────────────────────────────────────────────────────
# 2. Intuitive figures first: where the classes sit
# ───────────────────────────────────────────────────────────────────────────
r = df[df.is_resp]
fig, ax = plt.subplots(figsize=(2.6, 1.6))
bins = np.linspace(-1, 1, 41)
ax.hist(r.cpi, bins=bins, color='#CCCCCC', edgecolor='none')
for c, lo, hi in [('CI', -0.1, 0.1), ('CDvis', 0.8, 1.0), ('CDaud', -1.0, -0.8)]:
    ax.hist(r.cpi[r.cls == c], bins=bins, color=CLASS_COLORS[c], edgecolor='none',
            label=f'{c} (n={int((r.cls == c).sum()):,})')
ax.set_xlabel('CPI  (audio ←  0  → visual)'); ax.set_ylabel('neurons')
ax.legend(fontsize=5.5, frameon=False)
sns.despine(); plt.tight_layout(); savefig('step0_cpi_hist_classes.svg')

fig, ax = plt.subplots(figsize=(2.0, 2.0))
for c in ['Intermediate', 'CI', 'CDvis', 'CDaud']:
    s = r[r.cls == c]
    ax.scatter(s.fde_base_vis, s.fde_base_aud, s=2, alpha=0.4, color=CLASS_COLORS[c],
               edgecolor='none', label=c, rasterized=True)
ax.plot([0, 0.6], [0, 0.6], 'k--', lw=0.6)
ax.set_xlabel('FDE, visual context (base)'); ax.set_ylabel('FDE, audio context (base)')
ax.set_xlim(0, 0.6); ax.set_ylim(0, 0.6); ax.legend(fontsize=5.5, frameon=False, markerscale=3)
sns.despine(); plt.tight_layout(); savefig('step0_fde_vis_vs_aud_scatter.svg')

# raw: base vs network FDE per class
fig, axes = plt.subplots(1, 3, figsize=(5.4, 1.9), sharex=True, sharey=True)
for ax, c in zip(axes, CLASS_ORDER):
    s = r[r.cls == c]
    ax.scatter(s.fde_base, s.fde_net, s=2, alpha=0.35, color=CLASS_COLORS[c], edgecolor='none', rasterized=True)
    ax.plot([0, 0.8], [0, 0.8], 'k--', lw=0.6)
    ax.set_title(f'{c} targets (n={len(s):,})\nmedian gain {np.median(s.gain_net):+.3f}', fontsize=7)
    ax.set_xlabel('FDE base'); ax.set_xlim(0, 0.8); ax.set_ylim(0, 0.8)
axes[0].set_ylabel('FDE network (CI+CD blocks)')
sns.despine(); plt.tight_layout(); savefig('step0_base_vs_network_scatter.svg')

# ───────────────────────────────────────────────────────────────────────────
# 3. Session-level gains per target class (Fig-4 cell-26 logic, three classes)
# ───────────────────────────────────────────────────────────────────────────
gain_cols = ['gain_ci', 'gain_cd', 'gain_net', 'delta_ci_network', 'delta_cd_network',
             'gain_net_vis', 'gain_net_aud', 'fde_base', 'fde_base_vis', 'fde_base_aud']
if 'gain_basenet' in df:
    gain_cols += ['gain_basenet', 'gain_basenet_vis', 'gain_basenet_aud']
sess = (r[r.cls.isin(CLASS_ORDER)]
        .groupby(['mouse_ID', 'date', 'cls'])[gain_cols].agg(['mean', 'size']))
sess.columns = ['_'.join(c) if c[1] == 'mean' else 'n' for c in sess.columns]
sess = sess.loc[:, ~sess.columns.duplicated()]
sess = sess.rename(columns={c: c.replace('_mean', '') for c in sess.columns})
sess = sess[sess.n >= MIN_PER_CLASS].reset_index()
sess.to_csv(out_dir + 'step0_session_class_means.csv', index=False)

def paired(a_cls, b_cls, col):
    w = sess.pivot(index=['mouse_ID', 'date'], columns='cls', values=col)[[a_cls, b_cls]].dropna()
    st, p = wilcoxon(w[a_cls], w[b_cls])
    return w, p

summary = []
for c in CLASS_ORDER:
    s = sess[sess.cls == c]
    w_ci_cd = wilcoxon(s.gain_ci, s.gain_cd).pvalue
    summary.append(dict(target=c, n_sessions=len(s), n_neurons=int(counts[c]),
        gain_ci=s.gain_ci.mean(), gain_ci_sem=s.gain_ci.sem(),
        gain_cd=s.gain_cd.mean(), gain_cd_sem=s.gain_cd.sem(),
        p_ci_vs_cd=w_ci_cd, frac_sessions_ci_gt_cd=float((s.gain_ci > s.gain_cd).mean()),
        gain_net=s.gain_net.mean(), gain_net_sem=s.gain_net.sem(),
        delta_ci_network=s.delta_ci_network.mean(), delta_cd_network=s.delta_cd_network.mean(),
        gain_net_vis=s.gain_net_vis.mean(), gain_net_aud=s.gain_net_aud.mean(),
        fde_base=s.fde_base.mean(), fde_base_vis=s.fde_base_vis.mean(), fde_base_aud=s.fde_base_aud.mean()))
summary = pd.DataFrame(summary)
summary.to_csv(out_dir + 'step0_summary_by_target.csv', index=False)
print('\n=== session-level mean gains by target class ===')
print(summary.round(4).to_string())

# CDvis vs CDaud paired comparisons
pairs = {}
for col in ['gain_ci', 'gain_cd', 'gain_net', 'delta_ci_network', 'delta_cd_network', 'fde_base']:
    w, p = paired('CDvis', 'CDaud', col)
    pairs[col] = dict(n=len(w), CDvis=w['CDvis'].mean(), CDaud=w['CDaud'].mean(),
                      diff=(w['CDvis'] - w['CDaud']).mean(), p=p,
                      frac_vis_gt_aud=float((w['CDvis'] > w['CDaud']).mean()))
pairs = pd.DataFrame(pairs).T
pairs.to_csv(out_dir + 'step0_cdvis_vs_cdaud_paired.csv')
print('\n=== CDvis vs CDaud targets, paired over sessions ===')
print(pairs.round(4).to_string())

# per-mouse consistency
pm = (sess.pivot_table(index=['mouse_ID', 'date'], columns='cls', values=['gain_ci', 'gain_cd'])
      .dropna(subset=[('gain_ci', 'CDvis'), ('gain_ci', 'CDaud')]))
pm_out = pd.DataFrame({
    'gain_ci_CDvis-CDaud': (pm[('gain_ci', 'CDvis')] - pm[('gain_ci', 'CDaud')]),
    'gain_cd_CDvis-CDaud': (pm[('gain_cd', 'CDvis')] - pm[('gain_cd', 'CDaud')]),
}).groupby(level='mouse_ID').agg(['mean', 'size'])
pm_out.to_csv(out_dir + 'step0_per_mouse.csv')
print('\n=== per-mouse mean (CDvis - CDaud) session differences ===')
print(pm_out.round(4).to_string())

# ── Fig: gain bars by target class (3 panels, session dots) ─────────────────
fig, axes = plt.subplots(1, 3, figsize=(4.5, 1.6), sharey=True)
rng = np.random.default_rng(42)
for ax, c in zip(axes, CLASS_ORDER):
    s = sess[sess.cls == c]
    for xi, (col, color) in enumerate([('gain_ci', CI_COLOR), ('gain_cd', CD_COLOR)]):
        v = s[col].values
        ax.bar(xi, v.mean(), yerr=v.std() / np.sqrt(len(v)), width=0.55, color=color, alpha=0.85,
               error_kw=dict(elinewidth=1.0, capsize=3, ecolor='#333333'), zorder=2)
        ax.scatter(xi + rng.uniform(-0.12, 0.12, len(v)), v, color='#222222', s=6, alpha=0.5, zorder=3)
    p = wilcoxon(s.gain_ci, s.gain_cd).pvalue
    ax.plot([0, 0, 1, 1], [0.165, 0.168, 0.168, 0.165], lw=0.8, color='k')
    ax.text(0.5, 0.17, '***' if p < 1e-3 else f'p={p:.3f}', ha='center', va='bottom', fontsize=5.5)
    ax.axhline(0, color='#555555', lw=0.8, ls='--')
    ax.set_xticks([0, 1]); ax.set_xticklabels(['CI − base', 'CD − base'], fontsize=7)
    ax.set_title(f'{c} targets ({len(s)} sess.)', fontsize=7, color=CLASS_COLORS[c])
    ax.set_ylim(-0.02, 0.2); ax.set_yticks([0, 0.1, 0.2])
axes[0].set_ylabel('Mean ΔFDE')
sns.despine(); plt.tight_layout(); savefig('step0_gain_bars_by_target.svg')

# ── Fig: paired CDvis vs CDaud, per session, for each source block ──────────
fig, axes = plt.subplots(1, 2, figsize=(3.2, 1.7), sharey=True)
mouse_colors = dict(zip(sorted(df.mouse_ID.unique()), sns.color_palette('tab10', df.mouse_ID.nunique())))
for ax, (col, title) in zip(axes, [('gain_ci', 'CI block gain (CI − base)'), ('gain_cd', 'CD block gain (CD − base)')]):
    w, p = paired('CDvis', 'CDaud', col)
    for (m, d), row in w.iterrows():
        ax.plot([0, 1], [row['CDvis'], row['CDaud']], '-o', color=mouse_colors[m], lw=0.6, ms=2.5, alpha=0.7)
    ax.set_xticks([0, 1]); ax.set_xticklabels(['CDvis\ntargets', 'CDaud\ntargets'], fontsize=7)
    ax.set_title(f'{title}\np={p:.3g}', fontsize=7); ax.set_xlim(-0.4, 1.4)
axes[0].set_ylabel('Mean ΔFDE (session)')
sns.despine(); plt.tight_layout(); savefig('step0_gain_cdvis_vs_cdaud_paired.svg')

# ── Fig: network gain by EVALUATION context (visual vs audio frames) ────────
def ctx_fig(pref, title, fname):
    fig, axes = plt.subplots(1, 3, figsize=(4.5, 1.6), sharey=True)
    for ax, c in zip(axes, CLASS_ORDER):
        s = sess[sess.cls == c]
        for xi, (col, color) in enumerate([(f'{pref}_vis', '#EC008C'), (f'{pref}_aud', '#27AAE1')]):
            v = s[col].values
            ax.bar(xi, v.mean(), yerr=v.std() / np.sqrt(len(v)), width=0.55, color=color, alpha=0.85,
                   error_kw=dict(elinewidth=1.0, capsize=3, ecolor='#333333'), zorder=2)
            ax.scatter(xi + rng.uniform(-0.12, 0.12, len(v)), v, color='#222222', s=6, alpha=0.5, zorder=3)
        p = wilcoxon(s[f'{pref}_vis'], s[f'{pref}_aud']).pvalue
        ax.set_title(f'{c} targets\nvis vs aud p={p:.2g}', fontsize=7, color=CLASS_COLORS[c])
        ax.axhline(0, color='#555555', lw=0.8, ls='--')
        ax.set_xticks([0, 1]); ax.set_xticklabels(['visual ctx\nframes', 'audio ctx\nframes'], fontsize=6.5)
    axes[0].set_ylabel(f'ΔFDE ({title})')
    sns.despine(); plt.tight_layout(); savefig(fname)
ctx_fig('gain_net', 'CI+CD blocks − base', 'step0_gain_by_eval_context.svg')
if 'gain_basenet' in df:
    ctx_fig('gain_basenet', 'all-neuron coupling − base', 'step0_gain_by_eval_context_allneuron.svg')

# ── Fig: signed-CPI curves (cell 29) with CD windows shaded ─────────────────
sub = r[['cpi', 'gain_ci', 'gain_cd']].copy()
sub['bin'] = pd.cut(sub.cpi, bins=21)
fig, ax = plt.subplots(figsize=(2.6, 1.6))
for col, color, label in [('gain_ci', CI_COLOR, 'CI − base'), ('gain_cd', CD_COLOR, 'CD − base')]:
    b = sub.groupby('bin', observed=True)[col].agg(['mean', 'sem'])
    x = np.array([iv.mid for iv in b.index])
    ax.fill_between(x, b['mean'] - b['sem'], b['mean'] + b['sem'], alpha=0.2, color=color)
    ax.plot(x, b['mean'], color=color, lw=1.4, marker='o', ms=2.5, label=label)
ax.axvspan(0.8, 1, color=CLASS_COLORS['CDvis'], alpha=0.12, lw=0)
ax.axvspan(-1, -0.8, color=CLASS_COLORS['CDaud'], alpha=0.12, lw=0)
ax.axvspan(-0.1, 0.1, color='#999999', alpha=0.15, lw=0)
ax.axhline(0, color='#555555', lw=0.7, ls='--'); ax.set_xlim(-1, 1); ax.set_ylim(bottom=0)
ax.set_xlabel('CPI of target  (←audio | visual→)'); ax.set_ylabel('ΔFDE')
ax.legend(fontsize=6, frameon=False)
sns.despine(); plt.tight_layout(); savefig('step0_signed_cpi_curves.svg')

# ───────────────────────────────────────────────────────────────────────────
# 4. Premise test: what does the pooled CD PCA actually capture?  (3 sessions)
# ───────────────────────────────────────────────────────────────────────────
EXAMPLES = [('IS-2-1L', '2025-03-12'), ('JP-2-1L', '2025-08-19'), ('IS-3-1R', '2024-12-23')]
N_PCS = 5
pca_rows, load_panels = [], []
for mouse, date in EXAMPLES:
    X, Y, meta, _, _, _ = open_glm_stacked_data(mouse, date, print_summary=False)
    s = df[(df.mouse_ID == mouse) & (df.date == date)].set_index('neuron_idx')
    cd_idx  = s.index[s.cls.isin(['CDvis', 'CDaud'])].values
    sign    = np.where(s.loc[cd_idx, 'cls'] == 'CDvis', 1, -1)
    vis_idx = s.index[s.cls == 'CDvis'].values
    aud_idx = s.index[s.cls == 'CDaud'].values
    ctx = meta['context']

    Ycd = Y[:, cd_idx]
    pooled = PCA(n_components=N_PCS).fit(Ycd)
    L = pooled.components_                       # (5, n_cd) loadings
    ve = pooled.explained_variance_ratio_

    # raw activity per context (visual vs audio frames), z-scored per neuron
    Yz = (Ycd - Ycd.mean(0)) / (Ycd.std(0) + 1e-9)
    act_vis = Yz[ctx == 1].mean(0); act_aud = Yz[ctx == 2].mean(0)
    ctx_mod = act_vis - act_aud                  # per-neuron context modulation of mean rate

    # how much of each PC's loading pattern is the class (sign) axis?
    per_pc = []
    for k in range(N_PCS):
        rho_sign = pearsonr(L[k], sign)[0]
        rho_mod  = pearsonr(L[k], ctx_mod)[0]
        # PC score: fraction of variance explained by context (vis vs aud frames)
        sc = pooled.transform(Ycd)[:, k]
        m = np.isin(ctx, [1, 2])
        ctx_r2 = 1 - np.var(sc[m] - np.where(ctx[m] == 1, sc[ctx == 1].mean(), sc[ctx == 2].mean())) / np.var(sc[m])
        per_pc.append(dict(pc=k + 1, var_explained=ve[k], r_loading_vs_class=rho_sign,
                           r_loading_vs_ctxmod=rho_mod, score_var_explained_by_context=ctx_r2))
    per_pc = pd.DataFrame(per_pc)

    # variance of each CD half captured by pooled top-5 vs its OWN top-5
    def captured(Ysub, comps):
        Yc = Ysub - Ysub.mean(0)
        proj = Yc @ comps.T @ comps
        return 1 - np.sum((Yc - proj) ** 2) / np.sum(Yc ** 2)
    own_vis = PCA(n_components=min(N_PCS, len(vis_idx))).fit(Y[:, vis_idx]).components_
    own_aud = PCA(n_components=min(N_PCS, len(aud_idx))).fit(Y[:, aud_idx]).components_
    L_vis = L[:, sign == 1]; L_aud = L[:, sign == -1]       # pooled loadings restricted to each half
    # orthonormalise the restricted loadings so 'captured' is a proper projection
    Qv, _ = np.linalg.qr(L_vis.T); Qa, _ = np.linalg.qr(L_aud.T)
    cap = dict(
        CDvis_by_pooled5=captured(Y[:, vis_idx], Qv.T), CDvis_by_own5=captured(Y[:, vis_idx], own_vis),
        CDaud_by_pooled5=captured(Y[:, aud_idx], Qa.T), CDaud_by_own5=captured(Y[:, aud_idx], own_aud),
    )
    # cross-half correlation of the two halves' mean activity (the anti-correlation premise)
    mv = Yz[:, sign == 1].mean(1); ma = Yz[:, sign == -1].mean(1)
    r_halves = pearsonr(mv, ma)[0]
    r_halves_within_vis = pearsonr(mv[ctx == 1], ma[ctx == 1])[0]
    r_halves_within_aud = pearsonr(mv[ctx == 2], ma[ctx == 2])[0]
    pca_rows.append(dict(session=f'{mouse}/{date}', n_CDvis=len(vis_idx), n_CDaud=len(aud_idx),
                         mean_actz_vis_frames_CDvis=act_vis[sign == 1].mean(), mean_actz_aud_frames_CDvis=act_aud[sign == 1].mean(),
                         mean_actz_vis_frames_CDaud=act_vis[sign == -1].mean(), mean_actz_aud_frames_CDaud=act_aud[sign == -1].mean(),
                         r_halfmeans_all=r_halves, r_halfmeans_within_vis=r_halves_within_vis, r_halfmeans_within_aud=r_halves_within_aud,
                         **cap, **{f'pc{k+1}_ve': ve[k] for k in range(N_PCS)},
                         **{f'pc{k+1}_r_class': per_pc.r_loading_vs_class[k] for k in range(N_PCS)},
                         **{f'pc{k+1}_ctx_r2': per_pc.score_var_explained_by_context[k] for k in range(N_PCS)}))
    load_panels.append((f'{mouse}/{date}', L, sign, ve, per_pc, ctx_mod))
    print(f'\n[{mouse}/{date}] CDvis={len(vis_idx)} CDaud={len(aud_idx)}  r(half means)={r_halves:+.2f} '
          f'(within vis {r_halves_within_vis:+.2f}, within aud {r_halves_within_aud:+.2f})')
    print(per_pc.round(3).to_string()); print({k: round(v, 3) for k, v in cap.items()})
    del X, Y

pca_df = pd.DataFrame(pca_rows); pca_df.to_csv(out_dir + 'step0_cd_pca_premise.csv', index=False)

# Fig: loadings of pooled CD PCs coloured by half, for the example sessions
fig, axes = plt.subplots(len(EXAMPLES), N_PCS, figsize=(7.0, 1.3 * len(EXAMPLES)), sharey='row')
for i, (name, L, sign, ve, per_pc, ctx_mod) in enumerate(load_panels):
    order = np.argsort(ctx_mod)               # sort CD neurons by their context modulation
    for k in range(N_PCS):
        ax = axes[i, k]
        cols = np.where(sign[order] == 1, CLASS_COLORS['CDvis'], CLASS_COLORS['CDaud'])
        ax.bar(np.arange(len(order)), L[k, order], color=cols, width=1.0, lw=0)
        ax.axhline(0, color='k', lw=0.4)
        ax.set_title(f'PC{k+1}  {ve[k]*100:.0f}% var\nr(load,class)={per_pc.r_loading_vs_class[k]:+.2f}', fontsize=6)
        ax.set_xticks([])
        if k == 0: ax.set_ylabel(f'{name}\nloading', fontsize=6)
axes[-1, 0].set_xlabel('CD neurons sorted by context modulation (aud→vis)', fontsize=6)
sns.despine(); plt.tight_layout(); savefig('step0_cd_pca_loadings.svg')

# Fig: variance captured, pooled-5 vs own-5, per half
fig, ax = plt.subplots(figsize=(2.6, 1.6))
xs = np.arange(len(pca_df))
for j, (half, col_p, col_o, color) in enumerate([('CDvis', 'CDvis_by_pooled5', 'CDvis_by_own5', CLASS_COLORS['CDvis']),
                                                  ('CDaud', 'CDaud_by_pooled5', 'CDaud_by_own5', CLASS_COLORS['CDaud'])]):
    ax.bar(xs + j * 0.4 - 0.3, pca_df[col_p], width=0.18, color=color, alpha=0.5, label=f'{half}: pooled CD PCs')
    ax.bar(xs + j * 0.4 - 0.1, pca_df[col_o], width=0.18, color=color, alpha=1.0, label=f'{half}: own PCs')
ax.set_xticks(xs); ax.set_xticklabels([s.split('/')[0] + '\n' + s.split('/')[1] for s in pca_df.session], fontsize=5.5)
ax.set_ylabel('variance captured (5 PCs)'); ax.legend(fontsize=5, frameon=False, ncol=2)
sns.despine(); plt.tight_layout(); savefig('step0_cd_pca_variance_captured.svg')

print('\nDONE. Figures in', fig_dir)
