#!/usr/bin/env python
"""Build analysis/notebooks/Figure_4_cd_split_analysis_plots.ipynb (standalone analysis of the
split-source CD coupling model, models/unisensory/GLM_cd_split_coupling.py)."""
import nbformat as nbf

GLM_DIR = '/Users/akhilbandi/Documents/Portfolio/code_projects/Context Paper Code/GLM_encoding_model'
nb = nbf.v4.new_notebook()
C = []

C.append(nbf.v4.new_markdown_cell("""# Figure 4 extension: CD-visual vs CD-auditory split-source coupling

**Question.** Are CD-visual neurons coupled more to other CD-visual neurons than to CD-auditory
neurons, and vice versa?

**Model** (`models/unisensory/GLM_cd_split_coupling.py`, default no-CI variant; contexts visual +
audio only, labels from `GLM_uni`): per session the CDvis and CDaud populations are randomly halved;
fold 1 builds 5-PC lag-convolved coupling blocks from halves V1 / A1 and fits targets V2 ∪ A2; fold 2
swaps roles. **No target is ever inside a source PCA.** Two joint fits per fold on the same seeded
test trials:

| model | predictors |
|---|---|
| `cdvis` | behaviour + CDvis block |
| `cdaud` | behaviour + CDaud block |

Each stores held-out FDE overall and on visual-context / audio-context test frames.
`fde_base` is the behaviour-only `GLM_uni` model scored on the identical test trials (reference for
all gains). No CI block, no lesion / reduced refits (Akhil, 2026-09-14).

Conventions follow `Figure_4_analysis_plots.ipynb`; statistics are at the session level (paired
Wilcoxon), one dot per session, with ≥ 5 targets per class per session."""))

C.append(nbf.v4.new_code_cell(f"""import os, sys, pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib import rcParams
from scipy.stats import wilcoxon, pearsonr, spearmanr

GLM_DIR = '{GLM_DIR}'
if GLM_DIR not in sys.path:
    sys.path.insert(0, GLM_DIR)
from core.session_pipeline import BASE_DATA_PATH
from config.session_registry import PPC_AVC

fig_dir = '{GLM_DIR}/figures/figure_4_cd_split/'
os.makedirs(fig_dir, exist_ok=True)

rcParams['font.family']       = 'Arial'
rcParams['axes.spines.right'] = False
rcParams['axes.spines.top']   = False
rcParams['axes.labelsize']    = 7
rcParams['xtick.labelsize']   = 7
rcParams['ytick.labelsize']   = 7
rcParams['figure.dpi']        = 800

MODEL_DIR = 'GLM_cd_split_noci_results'
CLASS_COLORS = {{'CDvis': '#EC008C', 'CDaud': '#27AAE1', 'CI': '#333333'}}
BLOCK_COLORS = {{'cdvis': '#EC008C', 'cdaud': '#27AAE1', 'ci': '#333333'}}
CTX_COLORS   = {{'vis': '#EC008C', 'aud': '#27AAE1'}}
MIN_TARGETS  = 5      # per class per session for session-level statistics
print('Setup complete')"""))

C.append(nbf.v4.new_markdown_cell("## Load per-target results (one `cdsplit_session.pkl` per session)"))
C.append(nbf.v4.new_code_cell("""rows = []
for mouse, dates in PPC_AVC.items():
    for date in dates:
        p = os.path.join(BASE_DATA_PATH, mouse, date, MODEL_DIR, 'cdsplit_noci_session.pkl')
        if not os.path.exists(p):
            continue
        s = pickle.load(open(p, 'rb'))
        arr = {k: v for k, v in s.items() if isinstance(v, np.ndarray)}
        d = pd.DataFrame(arr)
        d['mouse_ID'], d['date'], d['n_ci'] = mouse, date, s['n_ci']
        rows.append(d)
df = pd.concat(rows, ignore_index=True)
df['session'] = df.mouse_ID + '/' + df.date
df['cls'] = df.target_cls

# own / other block relative to the target's class; all gains are over the behaviour-only base
is_vis = df.cls == 'CDvis'
for suf in ['', '_vis', '_aud']:
    df[f'fde_own{suf}']   = np.where(is_vis, df[f'fde_cdvis{suf}'], df[f'fde_cdaud{suf}'])
    df[f'fde_other{suf}'] = np.where(is_vis, df[f'fde_cdaud{suf}'], df[f'fde_cdvis{suf}'])
    df[f'gain_own{suf}']   = df[f'fde_own{suf}']   - df[f'fde_base{suf}']
    df[f'gain_other{suf}'] = df[f'fde_other{suf}'] - df[f'fde_base{suf}']
    df[f'gain_cdvis{suf}'] = df[f'fde_cdvis{suf}'] - df[f'fde_base{suf}']
    df[f'gain_cdaud{suf}'] = df[f'fde_cdaud{suf}'] - df[f'fde_base{suf}']
df['pref'] = df.gain_own - df.gain_other          # own-block preference per target
# on-context / off-context versions (on = the target's preferred context)
df['gain_own_on']    = np.where(is_vis, df.gain_own_vis,   df.gain_own_aud)
df['gain_own_off']   = np.where(is_vis, df.gain_own_aud,   df.gain_own_vis)
df['gain_other_on']  = np.where(is_vis, df.gain_other_vis, df.gain_other_aud)
df['gain_other_off'] = np.where(is_vis, df.gain_other_aud, df.gain_other_vis)
df['n_src_own']   = np.where(is_vis, df.n_src_cdvis, df.n_src_cdaud)
df['n_src_other'] = np.where(is_vis, df.n_src_cdaud, df.n_src_cdvis)

print(f'{df.session.nunique()} sessions | {len(df):,} CD targets  '
      f'(CDvis {int(is_vis.sum()):,}, CDaud {int((~is_vis).sum()):,})')
print(df.groupby('cls')[['n_src_cdvis', 'n_src_cdaud']].agg(['min', 'median', 'max']))"""))

C.append(nbf.v4.new_code_cell("""# session-level table: one row per (session, class), >= MIN_TARGETS targets
gcols = [c for c in df.columns if c.startswith(('gain_', 'uniq_', 'fde_'))] + ['pref', 'n_src_own', 'n_src_other']
sess = df.groupby(['mouse_ID', 'date', 'cls'])[gcols].mean()
sess['n'] = df.groupby(['mouse_ID', 'date', 'cls']).size()
sess = sess[sess.n >= MIN_TARGETS].reset_index()
sess['session'] = sess.mouse_ID + '/' + sess.date

def paired(col, a='CDvis', b='CDaud'):
    w = sess.pivot(index='session', columns='cls', values=col)[[a, b]].dropna()
    return w, wilcoxon(w[a], w[b]).pvalue

print(sess.groupby('cls')[['gain_cdvis', 'gain_cdaud', 'gain_own', 'gain_other', 'pref']]
      .agg(['mean', 'sem']).round(4).T)"""))

C.append(nbf.v4.new_markdown_cell("""## 1. Head-to-head: FDE with the CDvis block vs FDE with the CDaud block

Same target, same test trials, same behavioural predictors. Context-specific CD coupling predicts
CDvis targets **below** the diagonal and CDaud targets **above** it."""))
C.append(nbf.v4.new_code_cell("""def plot_fde_cdvis_vs_cdaud(df, figsize=(4.4, 2)):
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    for ax, cls in zip(axes, ['CDvis', 'CDaud']):
        sub = df[df.cls == cls]
        ax.scatter(sub.fde_cdvis, sub.fde_cdaud, color=CLASS_COLORS[cls], s=1.5, alpha=0.3, rasterized=True)
        ax.plot([0, 0.8], [0, 0.8], 'k--', lw=0.8)
        ax.set_xlim(0.1, 0.8); ax.set_ylim(0.1, 0.8); ax.set_aspect('equal')
        ax.set_xlabel('FDE$_{CDvis}$ (base + CDvis coupling)', fontsize=7)
        ax.set_ylabel('FDE$_{CDaud}$ (base + CDaud coupling)', fontsize=7)
        ax.set_title(f'{cls} neurons  (n={len(sub):,})', fontsize=7, color=CLASS_COLORS[cls])
        frac = (sub.fde_cdvis > sub.fde_cdaud).mean()
        p = wilcoxon(sub.fde_cdvis, sub.fde_cdaud).pvalue
        ax.text(0.97, 0.03, f'{frac*100:.0f}% below diag' + ('' if p < 1e-3 else f'\\np={p:.2e}'),
                ha='right', va='bottom', transform=ax.transAxes, fontsize=6)
        print(f'{cls}: {frac*100:.0f}% below diagonal, median(FDE_CDaud - FDE_CDvis) = '
              f'{np.median(sub.fde_cdaud - sub.fde_cdvis):+.4f}, p={p:.1e}')
    fig.tight_layout()
    return fig

fig = plot_fde_cdvis_vs_cdaud(df)
plt.savefig(fig_dir + 'fde_cdvis_vs_cdaud_scatter.svg', bbox_inches='tight', facecolor='white', edgecolor='none')
plt.show()"""))

C.append(nbf.v4.new_markdown_cell("""### 1b. Same comparison as coupling gains (ΔFDE over the behaviour-only base)

Subtracting the same base from both axes slides points along the diagonal; sides and distances from
the diagonal are unchanged, but the axes now show how much each CD block adds by itself."""))
C.append(nbf.v4.new_code_cell("""def plot_gain_cdvis_vs_cdaud(df, figsize=(4.4, 2), lim=(-0.05, 0.15)):
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    for ax, cls in zip(axes, ['CDvis', 'CDaud']):
        sub = df[df.cls == cls]
        ax.scatter(sub.gain_cdvis, sub.gain_cdaud, color=CLASS_COLORS[cls], s=1.5, alpha=0.3, rasterized=True)
        ax.plot(lim, lim, 'k--', lw=0.8); ax.axhline(0, color='#AAAAAA', lw=0.5); ax.axvline(0, color='#AAAAAA', lw=0.5)
        ax.set_xlim(*lim); ax.set_ylim(*lim); ax.set_aspect('equal')
        ax.set_xlabel('ΔFDE, CDvis coupling', fontsize=7); ax.set_ylabel('ΔFDE, CDaud coupling', fontsize=7)
        ax.set_title(f'{cls} neurons  (n={len(sub):,})', fontsize=7, color=CLASS_COLORS[cls])
        ax.text(0.97, 0.03, f'{(sub.gain_cdvis > sub.gain_cdaud).mean()*100:.0f}% below diag',
                ha='right', va='bottom', transform=ax.transAxes, fontsize=6)
    fig.tight_layout()
    return fig

fig = plot_gain_cdvis_vs_cdaud(df)
plt.savefig(fig_dir + 'gain_cdvis_vs_cdaud_scatter.svg', bbox_inches='tight', facecolor='white', edgecolor='none')
plt.show()"""))

C.append(nbf.v4.new_markdown_cell("""### 1c. Per CD type: scatter | neuron-level ΔFDE histogram | session-level ΔFDE histogram

ΔFDE = FDE(base + CDvis coupling) − FDE(base + CDaud coupling). Positive = better predicted by the
CDvis population. Right panel: one value per session (mean over that session's targets of this class)."""))
C.append(nbf.v4.new_code_cell("""def plot_cd_type_triplet(df, cls, stat='mean', figsize=(6.6, 2.1)):
    sub = df[df.cls == cls].copy()
    sub['delta'] = sub.fde_cdvis - sub.fde_cdaud
    color = CLASS_COLORS[cls]
    fig, axes = plt.subplots(1, 3, figsize=figsize)

    # left: scatter, axes 0-0.8
    ax = axes[0]
    ax.scatter(sub.fde_cdvis, sub.fde_cdaud, color=color, s=1.5, alpha=0.3, rasterized=True)
    ax.plot([0, 0.8], [0, 0.8], 'k--', lw=0.8)
    ax.set_xlim(0, 0.8); ax.set_ylim(0, 0.8); ax.set_aspect('equal')
    ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8]); ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8])
    ax.set_xlabel('FDE$_{CDvis}$ (base + CDvis coupling)', fontsize=7)
    ax.set_ylabel('FDE$_{CDaud}$ (base + CDaud coupling)', fontsize=7)
    ax.set_title(f'{cls} neurons (n={len(sub):,})', fontsize=7, color=color)
    ax.text(0.97, 0.03, f'{(sub.delta > 0).mean()*100:.0f}% below diag', ha='right', va='bottom',
            transform=ax.transAxes, fontsize=6)

    # middle: neuron-level delta histogram
    ax = axes[1]
    lim = np.percentile(np.abs(sub.delta), 99)
    bins = np.linspace(-lim, lim, 41)
    ax.hist(sub.delta.clip(-lim, lim), bins=bins, color=color, alpha=0.85, edgecolor='none')
    ax.axvline(0, color='k', lw=0.8, ls='--')
    med = sub.delta.median(); p = wilcoxon(sub.delta).pvalue
    ax.axvline(med, color='k', lw=1.0)
    ax.set_xlabel('FDE$_{CDvis}$ − FDE$_{CDaud}$ (per neuron)', fontsize=7); ax.set_ylabel('neurons')
    ax.set_title(f'median {med:+.4f}, p={p:.1e}', fontsize=7)

    # right: session-level delta histogram
    ax = axes[2]
    per = sub.groupby(['mouse_ID', 'date'])['delta'].agg([stat, 'size'])
    per = per[per['size'] >= MIN_TARGETS][stat]
    lim_s = max(np.abs(per).max() * 1.1, 1e-3)
    ax.hist(per, bins=np.linspace(-lim_s, lim_s, 21), color=color, alpha=0.85, edgecolor='none')
    ax.axvline(0, color='k', lw=0.8, ls='--')
    ps = wilcoxon(per).pvalue
    ax.set_xlabel(f'session {stat} of FDE$_{{CDvis}}$ − FDE$_{{CDaud}}$', fontsize=7); ax.set_ylabel('sessions')
    ax.set_title(f'{len(per)} sessions, {(per > 0).mean()*100:.0f}% > 0, p={ps:.1e}', fontsize=7)
    print(f'{cls}: neuron median Δ {med:+.4f} (p={p:.1e}); session {stat} Δ = {per.mean():+.4f} ± {per.sem():.4f}, '
          f'median of sessions {per.median():+.4f}, {(per > 0).mean()*100:.0f}% > 0, p={ps:.1e}')
    sns.despine(); fig.tight_layout()
    return fig

for cls in ['CDvis', 'CDaud']:
    fig = plot_cd_type_triplet(df, cls, stat='mean')
    plt.savefig(fig_dir + f'triplet_{cls}_scatter_hist_sessions.svg', bbox_inches='tight', facecolor='white', edgecolor='none')
    plt.show()"""))

C.append(nbf.v4.new_markdown_cell("""## 2. Gains by target class × source block (session level)

Bars: mean ΔFDE over sessions of adding each block to the behaviour-only base. The headline statistic is the
**interaction**: (CDvis-block gain − CDaud-block gain) for CDvis targets minus the same difference for
CDaud targets. Block size and PC quality cancel in the interaction."""))
C.append(nbf.v4.new_code_cell("""def plot_gain_bars_2x2(sess, figsize=(3.6, 1.7)):
    fig, axes = plt.subplots(1, 2, figsize=figsize, sharey=True)
    rng = np.random.default_rng(42)
    for ax, cls in zip(axes, ['CDvis', 'CDaud']):
        s = sess[sess.cls == cls]
        for xi, blk in enumerate(['cdvis', 'cdaud']):
            v = s[f'gain_{blk}'].values
            ax.bar(xi, v.mean(), yerr=v.std() / np.sqrt(len(v)), width=0.55, color=BLOCK_COLORS[blk], alpha=0.85,
                   error_kw=dict(elinewidth=1.0, capsize=3, ecolor='#333333'), zorder=2)
            ax.scatter(xi + rng.uniform(-0.12, 0.12, len(v)), v, color='#222222', s=6, alpha=0.5, zorder=3)
        p = wilcoxon(s.gain_cdvis, s.gain_cdaud).pvalue
        ax.set_title(f'{cls} targets ({len(s)} sess.)\\nCDvis vs CDaud block p={p:.2g}', fontsize=7, color=CLASS_COLORS[cls])
        ax.axhline(0, color='#555555', lw=0.8, ls='--')
        ax.set_xticks([0, 1]); ax.set_xticklabels(['+ CDvis\\nblock', '+ CDaud\\nblock'], fontsize=6.5)
    axes[0].set_ylabel('ΔFDE vs behaviour-only base')
    sns.despine(); fig.tight_layout()
    return fig

fig = plot_gain_bars_2x2(sess)
plt.savefig(fig_dir + 'gain_bars_target_x_block.svg', bbox_inches='tight', facecolor='white', edgecolor='none')
plt.show()

# interaction, paired over sessions that have both classes
w, p = paired('pref')
print(f'own-block preference (gain_own - gain_other): CDvis targets {w.CDvis.mean():+.4f}, '
      f'CDaud targets {w.CDaud.mean():+.4f}')
inter = w.CDvis + w.CDaud     # both preferences positive under context-specific coupling
print(f'interaction (sum of own-preferences) = {inter.mean():+.4f} ± {inter.sem():.4f}, '
      f'one-sample Wilcoxon p = {wilcoxon(inter).pvalue:.2e}, positive in {(inter > 0).mean()*100:.0f}% of {len(inter)} sessions')"""))

C.append(nbf.v4.new_markdown_cell("## 3. Paired per-session view of own vs other block"))
C.append(nbf.v4.new_code_cell("""mouse_colors = dict(zip(sorted(df.mouse_ID.unique()), sns.color_palette('tab10', df.mouse_ID.nunique())))

def plot_own_vs_other_paired(sess, figsize=(3.4, 1.7)):
    fig, axes = plt.subplots(1, 2, figsize=figsize, sharey=True)
    for ax, cls in zip(axes, ['CDvis', 'CDaud']):
        s = sess[sess.cls == cls]
        for _, r in s.iterrows():
            ax.plot([0, 1], [r.gain_own, r.gain_other], '-o', color=mouse_colors[r.mouse_ID], lw=0.6, ms=2.5, alpha=0.7)
        p = wilcoxon(s.gain_own, s.gain_other).pvalue
        ax.set_xticks([0, 1]); ax.set_xticklabels(['own-class\\nblock', 'other-class\\nblock'], fontsize=6.5)
        ax.set_title(f'{cls} targets\\np={p:.2g}, own>other in {(s.gain_own > s.gain_other).mean()*100:.0f}%', fontsize=7, color=CLASS_COLORS[cls])
        ax.axhline(0, color='#555555', lw=0.6, ls='--'); ax.set_xlim(-0.4, 1.4)
    axes[0].set_ylabel('ΔFDE vs base (session mean)')
    sns.despine(); fig.tight_layout()
    return fig

fig = plot_own_vs_other_paired(sess)
plt.savefig(fig_dir + 'own_vs_other_paired_sessions.svg', bbox_inches='tight', facecolor='white', edgecolor='none')
plt.show()"""))

C.append(nbf.v4.new_markdown_cell("""## 4. Where does the coupling live: on-context vs off-context test frames

If own-class coupling is present on the target's OFF-context frames (where the target is barely
behaviour-predictable), it is not shared unmodelled sensory drive."""))
C.append(nbf.v4.new_code_cell("""def plot_gain_by_context(sess, figsize=(4.6, 1.7)):
    fig, axes = plt.subplots(1, 2, figsize=figsize, sharey=True)
    rng = np.random.default_rng(42)
    for ax, cls in zip(axes, ['CDvis', 'CDaud']):
        s = sess[sess.cls == cls]
        on_ctx, off_ctx = ('vis', 'aud') if cls == 'CDvis' else ('aud', 'vis')
        bars = [('gain_own_on', BLOCK_COLORS['cdvis' if cls == 'CDvis' else 'cdaud'], 1.0, f'own, {on_ctx} frames'),
                ('gain_own_off', BLOCK_COLORS['cdvis' if cls == 'CDvis' else 'cdaud'], 0.4, f'own, {off_ctx} frames'),
                ('gain_other_on', BLOCK_COLORS['cdaud' if cls == 'CDvis' else 'cdvis'], 1.0, f'other, {on_ctx} frames'),
                ('gain_other_off', BLOCK_COLORS['cdaud' if cls == 'CDvis' else 'cdvis'], 0.4, f'other, {off_ctx} frames')]
        for xi, (col, color, alpha, lab) in enumerate(bars):
            v = s[col].values
            ax.bar(xi, v.mean(), yerr=v.std() / np.sqrt(len(v)), width=0.6, color=color, alpha=alpha,
                   error_kw=dict(elinewidth=1.0, capsize=3, ecolor='#333333'), zorder=2)
            ax.scatter(xi + rng.uniform(-0.12, 0.12, len(v)), v, color='#222222', s=5, alpha=0.5, zorder=3)
        p_on  = wilcoxon(s.gain_own_on,  s.gain_other_on).pvalue
        p_off = wilcoxon(s.gain_own_off, s.gain_other_off).pvalue
        ax.set_title(f'{cls} targets\\nown vs other: on-ctx p={p_on:.2g}, off-ctx p={p_off:.2g}', fontsize=7, color=CLASS_COLORS[cls])
        ax.set_xticks(range(4)); ax.set_xticklabels([b[3] for b in bars], fontsize=5.5, rotation=30, ha='right')
        ax.axhline(0, color='#555555', lw=0.8, ls='--')
    axes[0].set_ylabel('ΔFDE vs base\\n(per-context test frames)')
    sns.despine(); fig.tight_layout()
    return fig

fig = plot_gain_by_context(sess)
plt.savefig(fig_dir + 'gain_by_context_own_other.svg', bbox_inches='tight', facecolor='white', edgecolor='none')
plt.show()"""))

C.append(nbf.v4.new_markdown_cell("## 5. Consistency: per mouse, and dependence on source-block size"))
C.append(nbf.v4.new_code_cell("""fig, axes = plt.subplots(1, 2, figsize=(4.8, 1.8))
# per mouse: own-block preference by target class
pm = sess.groupby(['mouse_ID', 'cls'])['pref'].agg(['mean', 'sem', 'size']).reset_index()
ax = axes[0]
mice = sorted(pm.mouse_ID.unique())
for j, cls in enumerate(['CDvis', 'CDaud']):
    s = pm[pm.cls == cls].set_index('mouse_ID').reindex(mice)
    ax.bar(np.arange(len(mice)) + (j - 0.5) * 0.38, s['mean'], yerr=s['sem'], width=0.36, color=CLASS_COLORS[cls],
           alpha=0.85, label=f'{cls} targets', error_kw=dict(elinewidth=0.8, capsize=2))
ax.axhline(0, color='#555555', lw=0.8, ls='--')
ax.set_xticks(range(len(mice))); ax.set_xticklabels(mice, rotation=45, ha='right', fontsize=6)
ax.set_ylabel('own − other block ΔFDE'); ax.legend(fontsize=5.5, frameon=False)
# source size: does the own-block preference track n_src_own − n_src_other?
ax = axes[1]
for cls in ['CDvis', 'CDaud']:
    s = sess[sess.cls == cls]
    ax.scatter(s.n_src_own - s.n_src_other, s.pref, s=10, color=CLASS_COLORS[cls], alpha=0.7, label=cls)
r, p = spearmanr(sess.n_src_own - sess.n_src_other, sess.pref)
ax.axhline(0, color='#555555', lw=0.8, ls='--'); ax.axvline(0, color='#AAAAAA', lw=0.6, ls='--')
ax.set_xlabel('n own-block sources − n other-block sources'); ax.set_ylabel('own − other block ΔFDE')
ax.set_title(f'Spearman r={r:+.2f}, p={p:.2g}', fontsize=7); ax.legend(fontsize=5.5, frameon=False)
sns.despine(); fig.tight_layout()
plt.savefig(fig_dir + 'consistency_mouse_and_source_size.svg', bbox_inches='tight', facecolor='white', edgecolor='none')
plt.show()
print(pm.round(4).to_string())"""))

C.append(nbf.v4.new_markdown_cell("## 6. Export tables"))
C.append(nbf.v4.new_code_cell("""sess.to_csv(fig_dir + 'cd_split_noci_session_class_means.csv', index=False)
df.to_csv(fig_dir + 'cd_split_noci_targets.csv', index=False)
print('tables written')"""))

nb['cells'] = C
nb.metadata['kernelspec'] = {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}
out = f'{GLM_DIR}/analysis/notebooks/Figure_4_cd_split_analysis_plots.ipynb'
nbf.write(nb, out)
print('wrote', out)
