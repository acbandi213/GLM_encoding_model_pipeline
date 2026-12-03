"""Generate notebooks/03_snccgp_composition.ipynb.

    python build_nb3.py
    jupyter nbconvert --to notebook --execute --inplace \
        --ExecutePreprocessor.timeout=14400 notebooks/03_snccgp_composition.ipynb
"""
import json, os

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, 'notebooks', '03_snccgp_composition.ipynb')
cells = []
def md(s):   cells.append({'cell_type': 'markdown', 'metadata': {}, 'source': s.splitlines(keepends=True)})
def code(s): cells.append({'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [],
                           'source': s.splitlines(keepends=True)})

md(r"""# NB3 — single-neuron generalization, TI/TD classes, and composition

The core replication. NB2 established that human MFC carries a choice code that transfers across
**effector** (0.782) far better than across **task** (0.547, weakly but significantly above a
null of 0.499). The framework's claim is that the across-task residual is not spread evenly: a
minority of neurons generalizes and the rest does not, and the *composition* of a population in
those terms predicts how well it transfers.

**The split that makes this non-circular.** Classes are defined on **S** trials. The population
decoder trains on **T** and is evaluated on **E**. No trial that defined a neuron's class ever
trains or evaluates the population built from it. NB2 trained on S+T because it selected nothing;
NB3 cannot, and uses **T alone**.

**What is and is not constructible here.** Gate 0 found a median of 3 choice-coding neurons per
session, so the session-level dial of animal Figure 4c–h — `%TI` on the x-axis, one point per
session — is not estimable. It is attempted in §8 on the handful of qualifying sessions purely to
show the noise floor. The claim is carried instead by the **within-population composition sweep**,
which is better powered and is the animal Figure-4 headline anyway.

**The specificity test is built in from the start.** The circularity ladder in the mouse/FEF work
showed that the real exposure is not double-dipping but *specificity*: `%TI` predicted within-task
decoding as well as across-task, which would make it an index of signal strength rather than of
invariance. So every composition analysis here records **within and across together**, and §5 tests
the difference rather than the across-slope alone.""")

code(r"""import os, sys, json, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import rcParams
from scipy import stats

PROJ = '/Users/akhilbandi/Documents/Portfolio/code_projects/Context Paper Code/GLM_encoding_model/Human_MFC'
if os.path.join(PROJ, 'src') not in sys.path:
    sys.path.insert(0, os.path.join(PROJ, 'src'))
from minxha import io, preprocessing as pp, splits, decoding as dec, snccgp as sn

RAW     = os.path.join(PROJ, 'data', 'raw')
DERIVED = os.path.join(PROJ, 'data', 'derived')
QC_DIR  = os.path.join(PROJ, 'results', 'qc')
TABLES  = os.path.join(PROJ, 'results', 'tables')
fig_dir = '/Users/akhilbandi/Documents/Portfolio/code_projects/Context Paper Code/GLM_encoding_model/Human_MFC/results/figures/'

rcParams['font.family']       = 'Arial'
rcParams['axes.spines.right'] = False
rcParams['axes.spines.top']   = False
rcParams['axes.labelsize']    = 7
rcParams['xtick.labelsize']   = 7
rcParams['ytick.labelsize']   = 7
rcParams['figure.dpi']        = 800

CFG3 = dict(rotations=12, min_per_cell=5, window='reply_pre', n_perm=200, alpha=0.05,
            train_roles=['T'], eval_role='E', seed=0, n_draws=20, q_lo=0.25, q_hi=0.75)
REGIONS = ['all', 'MFC', 'dACC', 'preSMA', 'amygdala', 'hippocampus']
# animal Figure 4 palette: TD black, intermediate grey, TI light blue
CLS_COL = {'TI': '#1E86B5', 'TD': '#111111', 'Int': '#BBBBBB', 'Ineligible': '#EEEEEE'}
TAX_COL = {'Invariant': '#1E86B5', 'Remapping': '#D62728', 'Absent': '#BBBBBB',
           'Ambiguous': '#888888', 'NonCoding': '#EEEEEE'}
print(json.dumps(CFG3, indent=2))""")

code(r"""act      = np.load(os.path.join(DERIVED, 'activity.npz'))
trials   = pd.read_parquet(os.path.join(DERIVED, 'trials.parquet'))
neurons  = pd.read_parquet(os.path.join(DERIVED, 'neurons.parquet'))
roles_df = pd.read_parquet(os.path.join(DERIVED, 'roles_block.parquet')).reset_index(names='trial')
NB1CFG   = json.load(open(os.path.join(DERIVED, 'config.json')))

sessions = {}
for sid, tr in trials.groupby('sid', sort=False):
    tr = tr.reset_index(drop=True)
    sessions[sid] = dict(sid=sid, trials=tr, X={w: act[f'{sid}__{w}'] for w in NB1CFG['windows']},
                         n_trials=len(tr), n_neurons=act[f'{sid}__{CFG3["window"]}'].shape[1])
role_manifests = {int(rep): {sid: g.sort_values('trial').set_index('trial')['role']
                             for sid, g in d.groupby('sid')}
                  for rep, d in roles_df.groupby('repeat')}

def region_mask(nr, region):
    if region == 'all':
        return np.ones(len(nr), bool)
    if region == 'MFC':
        return nr.region.isin(pp.MFC_REGIONS).to_numpy()
    return (nr.region == region).to_numpy()

def aligned(rep, train=('T',), min_per_cell=None, trial_mask=None):
    return splits.aligned_train_eval(
        sessions, role_manifests[rep], neurons, ('task', 'response'), window=CFG3['window'],
        min_per_cell=CFG3['min_per_cell'] if min_per_cell is None else min_per_cell,
        seed=CFG3['seed'] + rep, trial_mask=trial_mask, train=train)

print('sessions %d | neurons %d | rotations %d' % (len(sessions), len(neurons), len(role_manifests)))""")

md(r"""## 1. Per-neuron snCCGP on S trials, and how reliable it is

`snCCGP_i = ½(BA_{cat→mem} + BA_{mem→cat})` from the mouse repository's own estimator, with the one
substitution Gate 0 forces: choice-balanced weights rather than the (degenerate) stimulus×choice
inverse-propensity weights.

Reliability decides what the rest of the notebook can claim. It is measured by splitting the S
trials in half, stratified by (task × truth × choice), scoring each half, and **pooling neurons
across sessions before correlating** — with 21 neurons in a median session a per-session correlation
is not estimable. Spearman–Brown corrected. The animal reference is **0.576**; `sn_ccgp.py`'s own
docstring puts the red line at **0.30**.""")

code(r"""def rotation_snccgp(rep):
    out = []
    for sid, s in sessions.items():
        rr = role_manifests[rep][sid]
        r = sn.session_snccgp(s, rr, window=CFG3['window'])
        if not r:
            continue
        nl = neurons[neurons.sid == sid]
        out.append(pd.DataFrame(dict(
            neuron_key=nl.neuron_key.to_numpy(), sid=sid, region=nl.region.to_numpy(),
            participant=nl.participant.to_numpy(),
            snCCGP=r['snCCGP'], sn_within=r['sn_within'],
            sn_within_cat=r['sn_within_1'], sn_within_mem=r['sn_within_2'], repeat=rep)))
    return pd.concat(out, ignore_index=True)

SN = pd.concat([rotation_snccgp(rep) for rep in range(CFG3['rotations'])], ignore_index=True)
print('per-neuron snCCGP rows: %d (= %d neurons x %d rotations)'
      % (len(SN), SN.neuron_key.nunique(), CFG3['rotations']))
display(SN.groupby('region')[['sn_within', 'sn_within_cat', 'sn_within_mem', 'snCCGP']]
        .mean().round(4))

# -- reliability, pooled across sessions, per rotation --------------------------------------------
rel_rows = []
for rep in range(CFG3['rotations']):
    A, B = [], []
    for sid, s in sessions.items():
        a, b = sn.split_half_reliability(s, role_manifests[rep][sid], window=CFG3['window'],
                                         n_repeats=10, seed=rep)
        if a:
            A.append(np.array(a)); B.append(np.array(b))
    if not A:
        continue
    n_rep = min(x.shape[0] for x in A)
    for k in range(n_rep):
        x = np.concatenate([a[k] for a in A]); y = np.concatenate([b[k] for b in B])
        ok = np.isfinite(x) & np.isfinite(y)
        if ok.sum() > 30:
            rel_rows.append(dict(repeat=rep, draw=k, r_half=np.corrcoef(x[ok], y[ok])[0, 1],
                                 n=int(ok.sum())))
REL = pd.DataFrame(rel_rows)
r_half = REL.r_half.mean()
print('\nsnCCGP split-half reliability (all neurons): r_half %.3f -> Spearman-Brown %.3f'
      % (r_half, sn.spearman_brown(r_half)))
print('animal reference 0.576 | sn_ccgp.py red line 0.30')""")

md(r"""## 2. Eligibility and the taxonomy

Two group definitions, reported side by side because they answer different questions.

**Taxonomy** (`sn_ccgp.classify_taxonomy`, unchanged from the animal pipeline). The within-task
profile is tested *first* and snCCGP only afterwards — that ordering is not cosmetic: classifying on
snCCGP first shatters the `Absent` class, because a neuron driven in only one task has an arbitrary
coding direction in the other and its snCCGP is a coin flip. Invariant / Remapping / Absent /
NonCoding.

**Quantiles** among eligible neurons (top 25% = TI, bottom 25% = TD), which is what the animal
Figure 4 uses. Cutoffs come from the **pooled** cohort, never per session — session-specific
quantiles would fix every session at 25% TI by construction.

The null permutes choice **within task**. It therefore tests choice information against chance and
cannot separate choice from category-match inside categorization (accuracy 0.966). Said plainly.""")

code(r"""def rotation_classes(rep):
    out = []
    for sid, s in sessions.items():
        rr = role_manifests[rep][sid]
        r = sn.session_snccgp(s, rr, window=CFG3['window'])
        if not r:
            continue
        nul = sn.session_null(s, rr, window=CFG3['window'], n_perm=CFG3['n_perm'], seed=1000 * rep)
        if not nul:
            continue
        p_w1 = sn.null_pvalues(r['sn_within_1'], nul['sn_within_1'], tail='greater')
        p_w2 = sn.null_pvalues(r['sn_within_2'], nul['sn_within_2'], tail='greater')
        p_hi = sn.null_pvalues(r['snCCGP'], nul['snCCGP'], tail='greater')
        p_lo = sn.null_pvalues(r['snCCGP'], nul['snCCGP'], tail='less')
        nl = neurons[neurons.sid == sid]
        out.append(pd.DataFrame(dict(
            neuron_key=nl.neuron_key.to_numpy(), sid=sid, region=nl.region.to_numpy(),
            participant=nl.participant.to_numpy(), repeat=rep,
            snCCGP=r['snCCGP'], sn_within=r['sn_within'],
            sn_within_cat=r['sn_within_1'], sn_within_mem=r['sn_within_2'],
            null_snCCGP=np.nanmean(nul['snCCGP'], axis=0),
            p_w1=p_w1, p_w2=p_w2, p_hi=p_hi, p_lo=p_lo,
            taxonomy=sn.classify_taxonomy(p_w1, p_w2, p_hi, p_lo, alpha=CFG3['alpha']))))
    T = pd.concat(out, ignore_index=True)
    a_side = 1 - (1 - CFG3['alpha']) ** 0.5
    T['eligible'] = (T.p_w1 < a_side) | (T.p_w2 < a_side)      # informative in at least one task
    T['cls'] = sn.quantile_classes(T.snCCGP.to_numpy(), T.eligible.to_numpy(),
                                   CFG3['q_lo'], CFG3['q_hi'])
    return T

CLS = pd.concat([rotation_classes(rep) for rep in range(CFG3['rotations'])], ignore_index=True)
CLS.to_parquet(os.path.join(DERIVED, 'nb3_classes.parquet'))

print('=== taxonomy (pooled over rotations) ===')
tax = CLS.taxonomy.value_counts(normalize=True).mul(100).round(1)
display(tax.to_frame('percent'))
print('\n=== taxonomy by region (percent) ===')
display((CLS.groupby('region').taxonomy.value_counts(normalize=True).mul(100)
         .unstack(fill_value=0).round(1)))
print('\neligible (choice-informative in >=1 task): %.1f%% of neurons; null snCCGP centre %.4f'
      % (100 * CLS.eligible.mean(), CLS.null_snCCGP.mean()))
print('quantile classes among eligible:',
      CLS[CLS.eligible].cls.value_counts().to_dict())""")

code(r"""# -- reliability among ELIGIBLE neurons: the number that decides whether §4 can work -------------
elig_keys = set(CLS[CLS.eligible].neuron_key)
rel_e = []
for rep in range(CFG3['rotations']):
    keys_rep = set(CLS[(CLS.repeat == rep) & CLS.eligible].neuron_key)
    A, B, K = [], [], []
    for sid, s in sessions.items():
        a, b = sn.split_half_reliability(s, role_manifests[rep][sid], window=CFG3['window'],
                                         n_repeats=10, seed=rep)
        if not a:
            continue
        A.append(np.array(a)); B.append(np.array(b))
        K.append(neurons[neurons.sid == sid].neuron_key.to_numpy())
    if not A:
        continue
    keys = np.concatenate(K)
    sel = np.isin(keys, list(keys_rep))
    n_rep = min(x.shape[0] for x in A)
    for k in range(n_rep):
        x = np.concatenate([a[k] for a in A])[sel]; y = np.concatenate([b[k] for b in B])[sel]
        ok = np.isfinite(x) & np.isfinite(y)
        if ok.sum() > 30:
            rel_e.append(np.corrcoef(x[ok], y[ok])[0, 1])
r_e = float(np.mean(rel_e))
print('snCCGP reliability | all neurons  Spearman-Brown %.3f' % sn.spearman_brown(r_half))
print('snCCGP reliability | ELIGIBLE     Spearman-Brown %.3f   (animal 0.576, red line 0.30)'
      % sn.spearman_brown(r_e))
print('\nAttenuation implied for any correlation using snCCGP among eligible neurons: x%.2f'
      % np.sqrt(max(sn.spearman_brown(r_e), 0)))""")

md(r"""## 3. Figure 4a–b — the snCCGP distribution

TD black, intermediate grey, TI light blue, as in the animal figure. The dashed line is the
**permutation null**, not 0.5: the animal work's hard rule is that snCCGP is never tested against
0.5, because a stimulus-preserving null does not sit there.""")

code(r"""one = CLS[CLS.repeat == 0]
fig, axes = plt.subplots(1, 3, figsize=(8.6, 2.3))
ax = axes[0]
bins = np.linspace(0.30, 0.70, 41)
ax.hist(one.snCCGP, bins=bins, color='#DDDDDD', lw=0, label='all neurons')
for c in ['TD', 'Int', 'TI']:
    ax.hist(one[one.cls == c].snCCGP, bins=bins, color=CLS_COL[c], lw=0, alpha=.9, label=c)
ax.axvline(one.null_snCCGP.mean(), color='#B2182B', lw=.8, ls='--')
ax.set_xlabel('snCCGP'); ax.set_ylabel('neurons')
ax.set_title('4a — quantile classes among eligible', fontsize=7)
ax.legend(frameon=False, fontsize=5.5)

ax = axes[1]
for t in ['Invariant', 'Remapping', 'Absent', 'NonCoding']:
    d = one[one.taxonomy == t]
    if len(d):
        ax.hist(d.snCCGP, bins=bins, color=TAX_COL[t], lw=0, alpha=.85, label='%s (%d)' % (t, len(d)))
ax.axvline(one.null_snCCGP.mean(), color='#B2182B', lw=.8, ls='--')
ax.set_xlabel('snCCGP'); ax.set_ylabel('neurons')
ax.set_title('4b — taxonomy (within-task profile first)', fontsize=7)
ax.legend(frameon=False, fontsize=5.5)

ax = axes[2]
sub = one[one.eligible]
ax.scatter(sub.sn_within, sub.snCCGP, s=5, c=[CLS_COL[c] for c in sub.cls], linewidths=0)
ax.axhline(one.null_snCCGP.mean(), color='#B2182B', lw=.6, ls='--')
ax.set_xlabel('within-task accuracy (S)'); ax.set_ylabel('snCCGP (S)')
r_sp = stats.spearmanr(sub.sn_within, sub.snCCGP, nan_policy='omit')
ax.set_title('do TI neurons just code better?  rho=%.2f' % r_sp.statistic, fontsize=7)
plt.tight_layout()
plt.savefig(fig_dir + 'nb3_snccgp_distribution.svg', bbox_inches='tight', facecolor='white', edgecolor='none')
plt.show()
print('snCCGP mean %.4f vs null %.4f | fraction below the null: %.3f'
      % (one.snCCGP.mean(), one.null_snCCGP.mean(), (one.snCCGP < one.null_snCCGP).mean()))
print('within-task accuracy vs snCCGP among eligible: Spearman rho=%.3f (p=%.2g) '
      '-- the confound §6 has to match away' % (r_sp.statistic, r_sp.pvalue))""")

md(r"""## 4. Composition — the headline

Classes from **S**, decoder trained on **T**, evaluated on **E**. Three questions, all at fixed
population size so that nothing is explained by neuron count:

* **three-point** — a population of only TI, only TD, or a size-matched random draw from eligible
* **sweep** — hold N fixed and slide the TI fraction from 0 to 1, filling the rest with TD
* **ablation** — remove TI from the eligible population, versus removing an equal number of TD

Each records **across-task and within-task** together. A composition effect that moves both equally
is an index of signal strength; the framework's claim is specifically about the across-task one.""")

code(r"""def composition_run(rep, region, n_draws=None):
    n_draws = n_draws or CFG3['n_draws']
    B = aligned(rep, train=tuple(CFG3['train_roles']))
    if B is None:
        return []
    m = region_mask(B['nr'], region)
    cmap = CLS[CLS.repeat == rep].set_index('neuron_key')['cls']
    cls = B['nr'].neuron_key.map(cmap).fillna('Ineligible').to_numpy()[m]
    Xtr, Xev = B['Xtr'][:, m], B['Xev'][:, m]
    ytr = (B['mtr'].response.astype(float) > 0).astype(int).to_numpy()
    yev = (B['mev'].response.astype(float) > 0).astype(int).to_numpy()
    ctr, cev = (B['mtr'].task == 'cat').to_numpy(), (B['mev'].task == 'cat').to_numpy()

    def score(cols, seed):
        return dec.bidirectional(Xtr[np.ix_(ctr, cols)], ytr[ctr], Xev[np.ix_(cev, cols)], yev[cev],
                                 Xtr[np.ix_(~ctr, cols)], ytr[~ctr], Xev[np.ix_(~cev, cols)],
                                 yev[~cev], seed=seed)
    idx = {c: np.flatnonzero(cls == c) for c in ('TI', 'TD', 'Int')}
    elig = np.flatnonzero(np.isin(cls, ['TI', 'TD', 'Int']))
    N = min(len(idx['TI']), len(idx['TD']))
    rows = []
    if N < 5:
        return rows
    rng = np.random.default_rng(rep)
    for d in range(n_draws):
        for label, pool in [('TI only', idx['TI']), ('TD only', idx['TD']),
                            ('Int only', idx['Int']), ('random eligible', elig)]:
            if len(pool) < N:
                continue
            cols = rng.choice(pool, N, replace=False)
            r = score(cols, seed=1000 * rep + d)
            rows.append(dict(analysis='three-point', group=label, frac_TI=np.nan, **_keep(r),
                             rep=rep, region=region, draw=d, N=N))
        for f in (0.0, 0.25, 0.5, 0.75, 1.0):                       # sweep
            k = int(round(f * N))
            cols = np.concatenate([rng.choice(idx['TI'], k, replace=False),
                                   rng.choice(idx['TD'], N - k, replace=False)]).astype(int)
            r = score(cols, seed=2000 * rep + d)
            rows.append(dict(analysis='sweep', group='%.0f%% TI' % (100 * f), frac_TI=f, **_keep(r),
                             rep=rep, region=region, draw=d, N=N))
        for label, drop in [('minus TI', idx['TI']), ('minus TD', idx['TD'])]:  # ablation
            keep_pool = np.setdiff1d(elig, rng.choice(drop, N, replace=False))
            r = score(keep_pool, seed=3000 * rep + d)
            rows.append(dict(analysis='ablation', group=label, frac_TI=np.nan, **_keep(r),
                             rep=rep, region=region, draw=d, N=len(keep_pool)))
    return rows

def _keep(r):
    return {k: r[k] for k in ('within', 'across', 'within_auc', 'across_auc', 'cosine')}

COMP = pd.DataFrame([r for rep in range(CFG3['rotations']) for reg in ['MFC', 'dACC', 'preSMA']
                     for r in composition_run(rep, reg)])
COMP.to_csv(os.path.join(TABLES, 'nb3_composition.csv'), index=False)
print('composition rows:', len(COMP), '| fixed population size N per region:',
      COMP.groupby('region').N.median().to_dict())
display(COMP[COMP.analysis == 'three-point'].groupby(['region', 'group'])
        [['within', 'across', 'within_auc', 'across_auc']].mean().round(3))""")

code(r"""fig, axes = plt.subplots(1, 3, figsize=(9.0, 2.5))
reg = 'MFC'
d3 = COMP[(COMP.analysis == 'three-point') & (COMP.region == reg)]
ax = axes[0]
groups = ['TD only', 'Int only', 'random eligible', 'TI only']
for i, g in enumerate(groups):
    v = d3[d3.group == g]
    if not len(v):
        continue
    ax.scatter(np.full(len(v), i) + np.random.uniform(-.12, .12, len(v)), v['across_auc'],
               s=4, color=CLS_COL.get(g.split()[0], '#777777'), alpha=.5, linewidths=0)
    ax.plot([i - .28, i + .28], [v['across_auc'].mean()] * 2, color='k', lw=1.2)
ax.axhline(.5, color='#B2182B', lw=.6, ls='--')
ax.set_xticks(range(len(groups))); ax.set_xticklabels(groups, rotation=30, ha='right')
ax.set_ylabel('across-task AUC'); ax.set_title('%s — three-point (N=%d)' % (reg, d3.N.median()), fontsize=7)

ax = axes[1]
sw = COMP[(COMP.analysis == 'sweep') & (COMP.region == reg)]
for metric, col, lab in [('across_auc', '#111111', 'across task'), ('within_auc', '#BBBBBB', 'within task')]:
    g = sw.groupby('frac_TI')[metric].agg(['mean', 'sem'])
    ax.errorbar(g.index * 100, g['mean'], yerr=g['sem'], color=col, lw=1, marker='o', ms=3,
                capsize=2, label=lab)
ax.axhline(.5, color='#B2182B', lw=.6, ls='--')
ax.set_xlabel('% TI in the population (N fixed)'); ax.set_ylabel('AUC')
ax.set_title('sweep — the specificity test', fontsize=7)
ax.legend(frameon=False, fontsize=6)

ax = axes[2]
ab = COMP[(COMP.analysis == 'ablation') & (COMP.region == reg)]
for i, g in enumerate(['minus TI', 'minus TD']):
    v = ab[ab.group == g]
    ax.scatter(np.full(len(v), i) + np.random.uniform(-.12, .12, len(v)), v['across_auc'],
               s=4, color='#777777', alpha=.5, linewidths=0)
    ax.plot([i - .28, i + .28], [v['across_auc'].mean()] * 2, color='k', lw=1.2)
ax.axhline(.5, color='#B2182B', lw=.6, ls='--')
ax.set_xticks([0, 1]); ax.set_xticklabels(['minus TI', 'minus TD'])
ax.set_ylabel('across-task AUC'); ax.set_title('ablation (equal numbers removed)', fontsize=7)
plt.tight_layout()
plt.savefig(fig_dir + 'nb3_composition.svg', bbox_inches='tight', facecolor='white', edgecolor='none')
plt.show()
for reg in ['MFC', 'dACC', 'preSMA']:
    d = COMP[(COMP.analysis == 'three-point') & (COMP.region == reg)]
    ti, td = d[d.group == 'TI only'], d[d.group == 'TD only']
    if len(ti) and len(td):
        print('%-8s TI-only across AUC %.3f vs TD-only %.3f  (difference %+.3f) | within %.3f vs %.3f'
              % (reg, ti.across_auc.mean(), td.across_auc.mean(),
                 ti.across_auc.mean() - td.across_auc.mean(),
                 ti.within_auc.mean(), td.within_auc.mean()))""")

md(r"""## 5. Specificity — does composition predict *across* more than *within*?

The decisive test, and the one the mouse/FEF circularity ladder says to run. If the TI fraction
raises within-task decoding as much as across-task decoding, then `%TI` is an index of how strongly
a neuron codes choice at all, not of whether its code generalizes. The framework's claim requires
the **across** slope to exceed the **within** slope.

Slopes are fitted per rotation across the sweep, so the comparison is paired.""")

code(r"""SPEC = []
for reg in COMP.region.unique():
    sw = COMP[(COMP.analysis == 'sweep') & (COMP.region == reg)]
    for rep, d in sw.groupby('rep'):
        g = d.groupby('frac_TI')[['across_auc', 'within_auc']].mean()
        if len(g) < 3:
            continue
        x = g.index.to_numpy(float)
        SPEC.append(dict(region=reg, rep=rep,
                         slope_across=np.polyfit(x, g.across_auc, 1)[0],
                         slope_within=np.polyfit(x, g.within_auc, 1)[0]))
SPEC = pd.DataFrame(SPEC)
SPEC['difference'] = SPEC.slope_across - SPEC.slope_within
rows = []
for reg, d in SPEC.groupby('region'):
    t = stats.wilcoxon(d.slope_across, d.slope_within) if len(d) > 5 else None
    rows.append(dict(region=reg, n_rot=len(d), slope_across=d.slope_across.mean(),
                     slope_within=d.slope_within.mean(), difference=d.difference.mean(),
                     wilcoxon_p=(t.pvalue if t else np.nan)))
SPECT = pd.DataFrame(rows).round(4)
display(SPECT)
SPEC.to_csv(os.path.join(TABLES, 'nb3_specificity.csv'), index=False)

fig, ax = plt.subplots(figsize=(3.0, 2.3))
for i, reg in enumerate(SPECT.region):
    d = SPEC[SPEC.region == reg]
    for _, r in d.iterrows():
        ax.plot([i - .16, i + .16], [r.slope_within, r.slope_across], color='#CCCCCC', lw=.5)
    ax.scatter([i - .16] * len(d), d.slope_within, s=8, color='#BBBBBB')
    ax.scatter([i + .16] * len(d), d.slope_across, s=8, color='#111111')
ax.axhline(0, color='#B2182B', lw=.6, ls='--')
ax.set_xticks(range(len(SPECT))); ax.set_xticklabels(SPECT.region, rotation=30, ha='right')
ax.set_ylabel('AUC change per unit %TI')
ax.set_title('grey: within · black: across', fontsize=7)
plt.savefig(fig_dir + 'nb3_specificity.svg', bbox_inches='tight', facecolor='white', edgecolor='none')
plt.show()
print('The framework requires the black points to sit above the grey ones.')""")

md(r"""### 4b. The inference: a class-label null

Both comparisons above are means over 12 rotations, and rotations are re-splits of the same
recordings — **not independent samples**. A Wilcoxon test across them measures Monte-Carlo precision,
not evidence. The valid null shuffles the thing whose effect is claimed: the **TI/TD labels** among
eligible neurons, preserving group sizes, then re-runs the identical three-point and sweep. Every
p-value the notebook reports for a composition claim comes from here.""")

code(r"""def composition_null(rep, region, n_perm=100):
    B = aligned(rep, train=tuple(CFG3['train_roles']))
    if B is None:
        return []
    m = region_mask(B['nr'], region)
    cmap = CLS[CLS.repeat == rep].set_index('neuron_key')['cls']
    cls = B['nr'].neuron_key.map(cmap).fillna('Ineligible').to_numpy()[m]
    Xtr, Xev = B['Xtr'][:, m], B['Xev'][:, m]
    ytr = (B['mtr'].response.astype(float) > 0).astype(int).to_numpy()
    yev = (B['mev'].response.astype(float) > 0).astype(int).to_numpy()
    ctr, cev = (B['mtr'].task == 'cat').to_numpy(), (B['mev'].task == 'cat').to_numpy()
    def score(cols, seed):
        return dec.bidirectional(Xtr[np.ix_(ctr, cols)], ytr[ctr], Xev[np.ix_(cev, cols)], yev[cev],
                                 Xtr[np.ix_(~ctr, cols)], ytr[~ctr], Xev[np.ix_(~cev, cols)],
                                 yev[~cev], seed=seed)
    elig = np.flatnonzero(np.isin(cls, ['TI', 'TD', 'Int']))
    n_ti = int((cls == 'TI').sum()); n_td = int((cls == 'TD').sum())
    N = min(n_ti, n_td)
    if N < 5:
        return []
    out = []
    rng = np.random.default_rng(5000 + rep)
    for p in range(n_perm):
        perm = rng.permutation(elig)
        fake_ti, fake_td = perm[:n_ti], perm[n_ti:n_ti + n_td]
        a = score(rng.choice(fake_ti, N, replace=False), seed=p)
        b = score(rng.choice(fake_td, N, replace=False), seed=p + 1)
        out.append(dict(rep=rep, region=region, perm=p,
                        d_across=a['across_auc'] - b['across_auc'],
                        d_within=a['within_auc'] - b['within_auc']))
    return out

CNULL = pd.DataFrame([r for rep in range(CFG3['rotations']) for reg in ['MFC', 'dACC', 'preSMA']
                      for r in composition_null(rep, reg)])
CNULL['d_specificity'] = CNULL.d_across - CNULL.d_within
CNULL.to_csv(os.path.join(TABLES, 'nb3_composition_null.csv'), index=False)

rows = []
for reg in COMP.region.unique():
    d = COMP[(COMP.analysis == 'three-point') & (COMP.region == reg)]
    ti, td = d[d.group == 'TI only'], d[d.group == 'TD only']
    if not len(ti) or not len(td):
        continue
    obs_a = ti.across_auc.mean() - td.across_auc.mean()
    obs_w = ti.within_auc.mean() - td.within_auc.mean()
    nl = CNULL[CNULL.region == reg]
    # each null draw is the same statistic under shuffled labels, averaged the same way
    nd_a = nl.groupby('perm').d_across.mean()
    nd_w = nl.groupby('perm').d_within.mean()
    nd_s = nl.groupby('perm').d_specificity.mean()
    rows.append(dict(region=reg,
                     TI_minus_TD_across=obs_a, p_across=dec.p_from_null(obs_a, nd_a),
                     TI_minus_TD_within=obs_w, p_within=dec.p_from_null(obs_w, nd_w),
                     specificity=obs_a - obs_w, p_specificity=dec.p_from_null(obs_a - obs_w, nd_s),
                     null_across_centre=float(nd_a.mean())))
CNULLT = pd.DataFrame(rows).round(4)
display(CNULLT)
print('`p_across`  : is a TI-selected population better ACROSS task than a TD-selected one?')
print('`p_within`  : ... and is it also better WITHIN task? If yes, selection tracks coding strength.')
print('`p_specificity`: is the across advantage LARGER than the within advantage? This is the')
print('                 claim the framework actually makes, and the one that must survive.')""")

md(r"""## 6. Matching away "TI neurons are simply better neurons"

§3 showed within-task accuracy and snCCGP are correlated among eligible neurons, so a TI group is
partly a group of more informative neurons. Here TI and TD are matched on `sn_within` measured in
**S** — the same trials that defined the classes, never the trials that train or evaluate — by
greedy nearest-neighbour pairing, and the three-point comparison is repeated on the matched sets.""")

code(r"""def matched_pairs(sub, tol=0.02, seed=0):
    '''Greedy nearest-neighbour pairing of TI and TD neurons on within-task accuracy.'''
    ti = sub[sub.cls == 'TI'].sort_values('sn_within')
    td = sub[sub.cls == 'TD'].sort_values('sn_within')
    used, pairs = set(), []
    td_vals = td.sn_within.to_numpy(); td_keys = td.neuron_key.to_numpy()
    for k, v in zip(ti.neuron_key, ti.sn_within):
        d = np.abs(td_vals - v)
        d[[i for i, kk in enumerate(td_keys) if kk in used]] = np.inf
        j = int(np.argmin(d))
        if np.isfinite(d[j]) and d[j] <= tol:
            used.add(td_keys[j]); pairs.append((k, td_keys[j]))
    return pairs

MATCHED = []
for rep in range(CFG3['rotations']):
    sub = CLS[(CLS.repeat == rep) & CLS.eligible]
    B = aligned(rep, train=tuple(CFG3['train_roles']))
    if B is None:
        continue
    for reg in ['MFC']:
        m = region_mask(B['nr'], reg)
        keys = B['nr'].neuron_key.to_numpy()[m]
        s2 = sub[sub.neuron_key.isin(keys)]
        pairs = matched_pairs(s2)
        if len(pairs) < 8:
            continue
        pos = {k: i for i, k in enumerate(keys)}
        ti_cols = np.array([pos[a] for a, _ in pairs]); td_cols = np.array([pos[b] for _, b in pairs])
        Xtr, Xev = B['Xtr'][:, m], B['Xev'][:, m]
        ytr = (B['mtr'].response.astype(float) > 0).astype(int).to_numpy()
        yev = (B['mev'].response.astype(float) > 0).astype(int).to_numpy()
        ctr, cev = (B['mtr'].task == 'cat').to_numpy(), (B['mev'].task == 'cat').to_numpy()
        for label, cols in [('TI (matched)', ti_cols), ('TD (matched)', td_cols)]:
            r = dec.bidirectional(Xtr[np.ix_(ctr, cols)], ytr[ctr], Xev[np.ix_(cev, cols)], yev[cev],
                                  Xtr[np.ix_(~ctr, cols)], ytr[~ctr], Xev[np.ix_(~cev, cols)],
                                  yev[~cev], seed=rep)
            MATCHED.append(dict(rep=rep, region=reg, group=label, n_pairs=len(pairs), **_keep(r),
                                mean_within_S=s2.set_index('neuron_key').loc[
                                    [a if 'TI' in label else b for a, b in pairs], 'sn_within'].mean()))
MATCHED = pd.DataFrame(MATCHED)
if len(MATCHED):
    display(MATCHED.groupby(['region', 'group'])[['n_pairs', 'mean_within_S', 'within', 'across',
                                                  'across_auc']].mean().round(3))
    a = MATCHED[MATCHED.group == 'TI (matched)'].across_auc
    b = MATCHED[MATCHED.group == 'TD (matched)'].across_auc
    aw = MATCHED[MATCHED.group == 'TI (matched)'].within_auc
    bw = MATCHED[MATCHED.group == 'TD (matched)'].within_auc
    print('\nmatched TI vs TD | across AUC %.3f vs %.3f (%+.3f) | within AUC %.3f vs %.3f (%+.3f)'
          % (a.mean(), b.mean(), a.mean() - b.mean(), aw.mean(), bw.mean(), aw.mean() - bw.mean()))
    print('Matching is on sn_within measured in S, which is itself noisy (reliability %.2f), so'
          % sn.spearman_brown(r_e))
    print('regression to the mean leaves some coding-strength difference behind. Read the WITHIN')
    print('column: if it still favours TI, the matching has not removed the confound.')
    MATCHED.to_csv(os.path.join(TABLES, 'nb3_matched.csv'), index=False)
else:
    print('no region supported >=8 matched TI/TD pairs')""")

md(r"""## 7. Supplements

**(a) The session dial that Gate 0 said is not constructible.** Shown so the noise floor is on the
record rather than asserted.

**(b) Correct→error transfer within memory.** The animal pipeline's discriminator between a choice
code and a stimulus code: train on correct trials, test on errors, label by *choice*. On an error
the stimulus implies the opposite choice, so a stimulus-driven population falls below 0.5 while a
choice-driven one stays above. Categorization has ~5 errors per session and cannot support it;
memory has ~45.""")

code(r"""# (a) dial attempt
elig_per_sess = (CLS[CLS.eligible].groupby(['repeat', 'sid']).size()
                 .groupby('sid').mean().sort_values(ascending=False))
print('eligible neurons per session: median %.1f | sessions with >=10: %d of %d'
      % (elig_per_sess.median(), (elig_per_sess >= 10).sum(), len(elig_per_sess)))
print(elig_per_sess.head(8).round(1).to_string())
print('\n-> %%TI per session rests on a median of %.0f neurons; the dial is not estimable.'
      % elig_per_sess.median())

# (b) correct -> error transfer, memory only
def correct_to_error(rep, region):
    s_ok = {sid: (s['trials'].correct.to_numpy() > 0) & (s['trials'].task == 'mem').to_numpy()
            for sid, s in sessions.items()}
    s_err = {sid: (s['trials'].correct.to_numpy() == 0) & (s['trials'].task == 'mem').to_numpy()
             for sid, s in sessions.items()}
    rr = role_manifests[rep]
    try:
        Xc, mc, nrc = splits.build_pseudopopulation(
            sessions, {k: v.map(lambda x: 'ALL') for k, v in rr.items()}, 'ALL', neurons,
            ('response',), window=CFG3['window'], min_per_cell=8, seed=rep, trial_mask=s_ok)
        Xe, me, nre = splits.build_pseudopopulation(
            sessions, {k: v.map(lambda x: 'ALL') for k, v in rr.items()}, 'ALL', neurons,
            ('response',), window=CFG3['window'], min_per_cell=4, seed=rep + 50, trial_mask=s_err)
    except ValueError:
        return None
    common = [s for s in nrc.sid.unique() if s in set(nre.sid.unique())]
    kc, ke = nrc.sid.isin(common).to_numpy(), nre.sid.isin(common).to_numpy()
    Xc, Xe, nrc = Xc[:, kc], Xe[:, ke], nrc[kc].reset_index(drop=True)
    m = region_mask(nrc, region)
    yc = (mc.response.astype(float) > 0).astype(int).to_numpy()
    ye = (me.response.astype(float) > 0).astype(int).to_numpy()
    ax = dec.fit_axis(Xc[:, m], yc)
    if not ax:
        return None
    return dict(rep=rep, region=region, n_neurons=int(m.sum()), n_err=len(ye),
                err_acc=dec.score_axis(ax, Xe[:, m], ye), err_auc=dec.score_auc(ax, Xe[:, m], ye))

CE = pd.DataFrame([r for rep in range(CFG3['rotations'])
                   for reg in ['MFC', 'amygdala', 'hippocampus']
                   for r in [correct_to_error(rep, reg)] if r is not None])
if len(CE):
    display(CE.groupby('region')[['n_neurons', 'n_err', 'err_acc', 'err_auc']].mean().round(3))
    print('\nAUC above 0.5 on error trials = the code follows the CHOICE, not the stimulus.')
    CE.to_csv(os.path.join(TABLES, 'nb3_correct_to_error.csv'), index=False)
else:
    print('correct->error transfer not constructible at these trial counts')""")

md(r"""## 8. Summary""")

code(r"""L = ['# NB3 summary (%s)' % pd.Timestamp.today().strftime('%Y-%m-%d'), '',
     'classes from S · decoder trained on T · evaluated on E · %d rotations, window %s'
     % (CFG3['rotations'], CFG3['window']), '',
     '## Gate', '',
     '- snCCGP split-half reliability: **%.3f** all neurons, **%.3f** eligible '
     '(animal 0.576, red line 0.30)' % (sn.spearman_brown(r_half), sn.spearman_brown(r_e)),
     '- eligible (choice-informative in >=1 task): %.1f%% of %d neurons'
     % (100 * CLS.eligible.mean(), CLS.neuron_key.nunique()),
     '- permutation null centre for snCCGP: %.4f (never tested against 0.5)' % CLS.null_snCCGP.mean(),
     '', '## Taxonomy (percent of all neurons)', '']
for k, v in CLS.taxonomy.value_counts(normalize=True).mul(100).round(1).items():
    L.append('- %s: %.1f%%' % (k, v))
L += ['', '## Composition (across-task AUC, fixed N)', '',
      '| region | N | TI only | TD only | random | minus TI | minus TD |',
      '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
for reg in COMP.region.unique():
    d = COMP[COMP.region == reg]
    g = lambda a, n: d[(d.analysis == a) & (d.group == n)].across_auc.mean()
    L.append('| %s | %d | %.3f | %.3f | %.3f | %.3f | %.3f |'
             % (reg, d.N.median(), g('three-point', 'TI only'), g('three-point', 'TD only'),
                g('three-point', 'random eligible'), g('ablation', 'minus TI'),
                g('ablation', 'minus TD')))
L += ['', '## Inference — class-label null (rotations are NOT independent samples)', '']
for _, r in CNULLT.iterrows():
    L.append('- %s: TI-TD across %+.3f (p=%.3f) | within %+.3f (p=%.3f) | **specificity %+.3f '
             '(p=%.3f)**' % (r.region, r.TI_minus_TD_across, r.p_across, r.TI_minus_TD_within,
                             r.p_within, r.specificity, r.p_specificity))
L += ['', '## Sweep slopes (descriptive; Monte-Carlo spread, not inference)', '']
for _, r in SPECT.iterrows():
    L.append('- %s: across %+.3f vs within %+.3f, difference %+.3f'
             % (r.region, r.slope_across, r.slope_within, r.difference))
L += ['', '## Not constructible', '',
      '- The session-level dial (animal Fig 4c-h): median %.0f eligible neurons per session.'
      % elig_per_sess.median(),
      '- A behavioural correlate of %TI, for the same reason.',
      '- Correct-only in categorization (~5 error trials per session).']
open(os.path.join(QC_DIR, 'nb3_summary.md'), 'w').write('\n'.join(L) + '\n')
print('\n'.join(L))""")

nb = {'cells': cells, 'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python',
      'name': 'python3'}, 'language_info': {'name': 'python'}}, 'nbformat': 4, 'nbformat_minor': 5}
with open(OUT, 'w') as f:
    json.dump(nb, f, indent=1)
print('wrote', OUT, '(%d cells)' % len(cells))
