"""Generate notebooks/02_population_choice_decoding.ipynb.

    python build_nb2.py
    jupyter nbconvert --to notebook --execute --inplace \
        --ExecutePreprocessor.timeout=14400 notebooks/02_population_choice_decoding.ipynb
"""
import json, os

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, 'notebooks', '02_population_choice_decoding.ipynb')
cells = []
def md(s):   cells.append({'cell_type': 'markdown', 'metadata': {}, 'source': s.splitlines(keepends=True)})
def code(s): cells.append({'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [],
                           'source': s.splitlines(keepends=True)})

md(r"""# NB2 — population choice decoding and transfer (Figure 2 counterparts)

Does a choice code read out of human medial frontal cortex transfer **across cognitive task**
(categorization ↔ recognition memory) and **across effector** (button ↔ saccade)?

Minxha et al. reported that their population choice code generalized across effectors but *not*
across tasks. That published negative is what makes this a real test rather than a reproduction: the
TI/TD framework predicts that a minority subpopulation transfers anyway. NB2 establishes the
population baseline both claims are measured against; the subpopulation question is NB3.

**The unit is a pseudopopulation, not a session.** Gate 0 found a median of 3 choice-coding neurons
per session, so a session-level population decoder is not constructible. Trials are matched across
sessions on condition cell and stacked. This destroys noise correlations and therefore *inflates*
decoding relative to a simultaneously recorded population — every number here carries that caveat,
and it applies equally to within- and across-condition scores, which is why the **contrast** between
them is the quantity of interest rather than either level.

**Three scores, always together.** A fixed inherited threshold cannot express reversal: if the
target projections shift wholly past it, every trial is predicted the same way and balanced accuracy
returns exactly 0.5 — identical to no signal at all. §1 demonstrates this on synthetic data. So each
transfer reports balanced accuracy (the manuscript's quantity), threshold-free **AUC** (which goes
below 0.5 when the axis reverses and is immune to offsets), and the **axis cosine**.""")

code(r"""import os, sys, json, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import rcParams
from scipy import stats

PROJ = '/Users/akhilbandi/Documents/Portfolio/code_projects/Context Paper Code/GLM_encoding_model/Human_MFC'
if os.path.join(PROJ, 'src') not in sys.path:
    sys.path.insert(0, os.path.join(PROJ, 'src'))
from minxha import io, preprocessing as pp, splits, decoding as dec

RAW     = os.path.join(PROJ, 'data', 'raw')
DERIVED = os.path.join(PROJ, 'data', 'derived')
QC_DIR  = os.path.join(PROJ, 'results', 'qc')
TABLES  = os.path.join(PROJ, 'results', 'tables')
fig_dir = '/Users/akhilbandi/Documents/Portfolio/code_projects/Context Paper Code/GLM_encoding_model/Human_MFC/results/figures/'
os.makedirs(TABLES, exist_ok=True)

rcParams['font.family']       = 'Arial'
rcParams['axes.spines.right'] = False
rcParams['axes.spines.top']   = False
rcParams['axes.labelsize']    = 7
rcParams['xtick.labelsize']   = 7
rcParams['ytick.labelsize']   = 7
rcParams['figure.dpi']        = 800

CFG2 = dict(
    rotations    = 12,
    min_per_cell = 6,           # keeps all 27 sessions for the task cells (NB1 §8)
    train_roles  = ['S', 'T'],  # NB2 performs no neuron selection, so S is free for training
    eval_role    = 'E',
    n_perm       = 200,
    seed         = 0,
    window       = 'reply_pre',
)
REGIONS = ['all', 'MFC', 'dACC', 'preSMA', 'amygdala', 'hippocampus']
REG_COL = {'all': '#111111', 'MFC': '#444444', 'dACC': '#1F78B4', 'preSMA': '#33A02C',
           'amygdala': '#E31A1C', 'hippocampus': '#FF7F00'}
C_WITHIN, C_ACROSS = '#111111', '#999999'
CHOICE_COL = {0: '#2166AC', 1: '#B2182B'}
print(json.dumps(CFG2, indent=2))""")

code(r"""# -- rebuild the NB1 state from derived outputs (no re-derivation of behaviour) ---------------
act      = np.load(os.path.join(DERIVED, 'activity.npz'))
trials   = pd.read_parquet(os.path.join(DERIVED, 'trials.parquet'))
neurons  = pd.read_parquet(os.path.join(DERIVED, 'neurons.parquet'))
roles_df = pd.read_parquet(os.path.join(DERIVED, 'roles_block.parquet')).reset_index(names='trial')
NB1CFG   = json.load(open(os.path.join(DERIVED, 'config.json')))

sessions = {}
for sid, tr in trials.groupby('sid', sort=False):
    X = {w: act[f'{sid}__{w}'] for w in NB1CFG['windows']}
    tr = tr.reset_index(drop=True)
    sessions[sid] = dict(sid=sid, trials=tr, X=X, n_trials=len(tr),
                         n_neurons=X[CFG2['window']].shape[1])

role_manifests = {}
for rep, d in roles_df.groupby('repeat'):
    role_manifests[int(rep)] = {sid: g.sort_values('trial').set_index('trial')['role']
                                for sid, g in d.groupby('sid')}

def merged_roles(rr, train=('S', 'T')):
    '''Collapse the training roles into one label; E is untouched.'''
    return {sid: r.map(lambda v: 'TRAIN' if v in train else v) for sid, r in rr.items()}

def build_aligned(rep, cell_keys, window=None, min_per_cell=None, trial_mask=None,
                  seed_offset=0):
    '''Thin wrapper over splits.aligned_train_eval, which both NB2 and NB3 use.'''
    return splits.aligned_train_eval(
        sessions, role_manifests[rep], neurons, cell_keys,
        window=window or CFG2['window'],
        min_per_cell=CFG2['min_per_cell'] if min_per_cell is None else min_per_cell,
        seed=CFG2['seed'] + rep + seed_offset, trial_mask=trial_mask,
        train=tuple(CFG2['train_roles']))


def region_mask(nr, region):
    if region == 'all':
        return np.ones(len(nr), bool)
    if region == 'MFC':
        return nr.region.isin(pp.MFC_REGIONS).to_numpy()
    return (nr.region == region).to_numpy()

print('sessions %d | neurons %d | rotations %d'
      % (len(sessions), len(neurons), len(role_manifests)))
print('neurons per region:', {r: int(region_mask(neurons, r).sum()) for r in REGIONS})
assert sum(s['n_neurons'] for s in sessions.values()) == len(neurons)""")

md(r"""## 1. The decoder, and what each score can and cannot see

Difference-of-means coding direction; scaling, threshold and polarity estimated on the **source
training** trials and applied to the target unchanged (plan §6.1). The synthetic cases below are the
plan §11 implementation tests, and they are the reason this notebook reports three numbers.

Read the table by column, not by row: `reversed` and `offset` are both invisible to balanced
accuracy (0.495, 0.500 — indistinguishable from `specific` and `noise`) and both are immediately
legible in AUC (0.000, 0.998) and cosine (−0.95, +0.90).""")

code(r"""rng = np.random.default_rng(0)
def synth(kind, n=200, p=40):
    yA, yB = rng.integers(0, 2, n), rng.integers(0, 2, n)
    a, b = rng.normal(0, 1, (n, p)), rng.normal(0, 1, (n, p))
    sig = np.zeros(p); sig[:10] = 1.5
    XA = a + yA[:, None] * sig
    XB = {'invariant (shared axis)':      b + yB[:, None] * sig,
          'reversed (axis flips)':        b - yB[:, None] * sig,
          'task-specific (new axis)':     b + yB[:, None] * np.roll(sig, 20),
          'no signal in target':          b,
          'shared axis + pure offset':    b + yB[:, None] * sig + 7.0}[kind]
    return XA, yA, XB, yB

rows = []
for kind in ['invariant (shared axis)', 'reversed (axis flips)', 'task-specific (new axis)',
             'no signal in target', 'shared axis + pure offset']:
    XA, yA, XB, yB = synth(kind); h = len(yA) // 2
    r = dec.bidirectional(XA[:h], yA[:h], XA[h:], yA[h:], XB[:h], yB[:h], XB[h:], yB[h:])
    rows.append(dict(case=kind, within=r['within'], across=r['across'],
                     across_auc=r['across_auc'], cosine=r['cosine'],
                     abs_shift=r['across_shift']))
IMPL = pd.DataFrame(rows).round(3)
display(IMPL)
print('source-fitted scaling never depends on target data; labels shuffled -> chance; '
      'nothing is folded to max(a, 1-a).')
IMPL.to_csv(os.path.join(TABLES, 'nb2_implementation_tests.csv'), index=False)""")

md(r"""## 2. Headline — does the choice code transfer across task?

For every rotation: train on S∪T of one task, evaluate on the held-out **E** block of the same task
(*within*) and of the other task (*across*), both directions, then average the directions. Repeated
over 12 rotations so every block serves as evaluation.

Spread across rotations is **Monte-Carlo precision, not a sample of subjects** — rotations re-split
the same recordings. Inference comes from the permutation null in §7.""")

code(r"""def task_transfer(rep, region, min_per_cell=None, trial_mask=None, window=None,
                  seed_offset=0, return_axes=False):
    '''One rotation of within/across task transfer for one region.'''
    B = build_aligned(rep, ('task', 'response'), window, min_per_cell, trial_mask, seed_offset)
    if B is None:
        return None
    m = region_mask(B['nr'], region)
    if m.sum() < 5:
        return None
    Xtr, Xev = B['Xtr'][:, m], B['Xev'][:, m]
    ytr = (B['mtr'].response.astype(float) > 0).astype(int).to_numpy()
    yev = (B['mev'].response.astype(float) > 0).astype(int).to_numpy()
    ctr, cev = (B['mtr'].task == 'cat').to_numpy(), (B['mev'].task == 'cat').to_numpy()
    out = dec.bidirectional(Xtr[ctr], ytr[ctr], Xev[cev], yev[cev],
                            Xtr[~ctr], ytr[~ctr], Xev[~cev], yev[~cev],
                            seed=CFG2['seed'] + rep)
    out.update(repeat=rep, region=region, n_neurons=int(m.sum()),
               n_sessions=len(B['sessions_used']),
               n_eval_cat=int(cev.sum()), n_eval_mem=int((~cev).sum()))
    if return_axes:
        out['_data'] = dict(Xtr=Xtr, ytr=ytr, ctr=ctr, Xev=Xev, yev=yev, cev=cev, nr=B['nr'][m],
                            ptr=B['ptr'], pev=B['pev'], mask=m)
    return out

TASK = pd.DataFrame([r for rep in range(CFG2['rotations']) for region in REGIONS
                     for r in [task_transfer(rep, region)] if r is not None])
TASK.to_csv(os.path.join(TABLES, 'nb2_task_transfer.csv'), index=False)
summ = (TASK.groupby('region')[['within', 'across', 'within_auc', 'across_auc', 'cosine',
                                'across_shift', 'n_neurons']]
        .agg(['mean', 'std']).round(3))
summ.columns = ['_'.join(c) for c in summ.columns]
display(summ.loc[[r for r in REGIONS if r in summ.index]]
        [['n_neurons_mean', 'within_mean', 'within_std', 'across_mean', 'across_std',
          'across_auc_mean', 'across_auc_std', 'cosine_mean', 'across_shift_mean']])""")

code(r"""order = [r for r in REGIONS if r in set(TASK.region)]
fig, axes = plt.subplots(1, 3, figsize=(8.4, 2.4))

ax = axes[0]                                        # 2g counterpart: paired within vs across
for i, reg in enumerate(order):
    d = TASK[TASK.region == reg]
    for _, r in d.iterrows():
        ax.plot([i - .16, i + .16], [r['within'], r['across']], color='#CCCCCC', lw=.4, zorder=1)
    ax.scatter([i - .16] * len(d), d['within'], s=7, color=C_WITHIN, zorder=3, label='within' if not i else '')
    ax.scatter([i + .16] * len(d), d['across'], s=7, color=C_ACROSS, zorder=3, label='across' if not i else '')
ax.axhline(.5, color='#B2182B', lw=.6, ls='--')
ax.set_xticks(range(len(order))); ax.set_xticklabels(order, rotation=35, ha='right')
ax.set_ylabel('balanced accuracy'); ax.set_title('within vs across task', fontsize=7)
ax.legend(frameon=False, fontsize=6)

ax = axes[1]                                        # threshold-free companion
for i, reg in enumerate(order):
    d = TASK[TASK.region == reg]
    ax.scatter([i] * len(d), d['across_auc'], s=7, color=REG_COL[reg])
    ax.plot([i - .22, i + .22], [d['across_auc'].mean()] * 2, color='k', lw=1)
ax.axhline(.5, color='#B2182B', lw=.6, ls='--')
ax.set_xticks(range(len(order))); ax.set_xticklabels(order, rotation=35, ha='right')
ax.set_ylabel('across-task AUC'); ax.set_title('threshold-free transfer', fontsize=7)

ax = axes[2]                                        # 2k format: across vs within scatter
for reg in order:
    d = TASK[TASK.region == reg]
    ax.scatter(d['within'], d['across'], s=9, color=REG_COL[reg], label=reg)
lims = [.35, 1.0]
ax.plot(lims, lims, color='#999999', lw=.6, ls='--')
ax.axhline(.5, color='#B2182B', lw=.6, ls='--')
ax.set_xlim(*lims); ax.set_ylim(*lims)
ax.set_xlabel('within-task accuracy'); ax.set_ylabel('across-task accuracy')
ax.set_title('across vs within', fontsize=7)
ax.legend(frameon=False, fontsize=5.5, loc='upper left')
plt.tight_layout()
plt.savefig(fig_dir + 'nb2_task_transfer.svg', bbox_inches='tight', facecolor='white', edgecolor='none')
plt.show()
for reg in order:
    d = TASK[TASK.region == reg]
    print('%-12s n=%4d  within %.3f  across %.3f  (gap %+.3f)  AUC %.3f  cos %+.3f'
          % (reg, d.n_neurons.mean(), d['within'].mean(), d['across'].mean(),
             d['across'].mean() - d['within'].mean(), d['across_auc'].mean(), d['cosine'].mean()))""")

md(r"""## 3. What the decoder is doing — weights, projections, histograms

Figure 2b / 2c–f counterparts, from one representative rotation. Projections are held-out **E**
trials passed through the source-trained axis; the dashed line is the inherited threshold, never
refitted on the target. If the two tasks' distributions sit on top of each other the threshold
transfers; if one is displaced, accuracy will fall even where the axis is preserved — the §1
`offset` case.""")

code(r"""R0 = task_transfer(0, 'MFC', return_axes=True)
D = R0['_data']
ax_cat = dec.fit_axis(D['Xtr'][D['ctr']], D['ytr'][D['ctr']])
ax_mem = dec.fit_axis(D['Xtr'][~D['ctr']], D['ytr'][~D['ctr']])

fig, axes = plt.subplots(1, 4, figsize=(9.2, 2.2))
ax = axes[0]
w = np.sort(ax_cat['w'])[::-1]
ax.plot(np.arange(len(w)), w, color='#111111', lw=.8)
ax.axhline(0, color='#999999', lw=.5)
ax.set_xlabel('neuron (sorted)'); ax.set_ylabel('choice-axis weight')
ax.set_title('2b — categorization axis (n=%d)' % len(w), fontsize=6.5)

for k, (src, axis, name) in enumerate([('cat', ax_cat, 'trained on categorization'),
                                       ('mem', ax_mem, 'trained on memory')]):
    a = axes[1 + k]
    for tgt, marker in [('cat', 'o'), ('mem', 's')]:
        sel = D['cev'] if tgt == 'cat' else ~D['cev']
        proj = dec.project(axis, D['Xev'][sel]); yy = D['yev'][sel]
        for c in (0, 1):
            a.scatter(np.full((yy == c).sum(), 0 if tgt == 'cat' else 1) +
                      np.random.uniform(-.16, .16, (yy == c).sum()),
                      proj[yy == c], s=6, marker=marker, color=CHOICE_COL[c],
                      alpha=.75, linewidths=0)
    a.axhline(axis['thr'], color='k', lw=.7, ls='--')
    a.set_xticks([0, 1]); a.set_xticklabels(['categorization', 'memory'], rotation=20, ha='right')
    a.set_ylabel('projection'); a.set_title('2c-d — %s' % name, fontsize=6.5)

a = axes[3]
proj_c = dec.project(ax_cat, D['Xev'][D['cev']]);  y_c = D['yev'][D['cev']]
proj_m = dec.project(ax_cat, D['Xev'][~D['cev']]); y_m = D['yev'][~D['cev']]
bins = np.linspace(min(proj_c.min(), proj_m.min()), max(proj_c.max(), proj_m.max()), 18)
for c in (0, 1):
    a.hist(proj_c[y_c == c], bins=bins, color=CHOICE_COL[c], alpha=.55, lw=0)
    a.hist(proj_m[y_m == c], bins=bins, histtype='step', color=CHOICE_COL[c], lw=1)
a.axvline(ax_cat['thr'], color='k', lw=.7, ls='--')
a.set_xlabel('projection on the categorization axis'); a.set_ylabel('trials')
a.set_title('2e-f — filled: within · outline: across', fontsize=6.5)
plt.tight_layout()
plt.savefig(fig_dir + 'nb2_axis_and_projections.svg', bbox_inches='tight', facecolor='white', edgecolor='none')
plt.show()
print('displacement of the memory projections from the categorization threshold: %+.2f source SD'
      % ((proj_m.mean() - ax_cat['thr']) / ax_cat['train_sd']))""")

md(r"""## 4. Axis geometry — cosine against a within-task reliability ceiling

Figure 2i counterpart. A cross-task cosine is only interpretable against how well a *within*-task
axis reproduces itself from independent trials, which is the ceiling set by noise and neuron count.
Both are estimated from matched, disjoint halves.""")

code(r"""def axis_pair_cosines(rep, region):
    r = task_transfer(rep, region, return_axes=True)
    if r is None:
        return None
    D = r['_data']; rng = np.random.default_rng(rep)
    out = {}
    for name, sel in [('cat', D['ctr']), ('mem', ~D['ctr'])]:
        idx = np.flatnonzero(sel); rng.shuffle(idx)
        h1, h2 = idx[:len(idx) // 2], idx[len(idx) // 2:]
        a1 = dec.fit_axis(D['Xtr'][h1], D['ytr'][h1]); a2 = dec.fit_axis(D['Xtr'][h2], D['ytr'][h2])
        out['within_' + name] = dec.cosine(a1['w'], a2['w']) if a1 and a2 else np.nan
    ac = dec.fit_axis(D['Xtr'][D['ctr']], D['ytr'][D['ctr']])
    am = dec.fit_axis(D['Xtr'][~D['ctr']], D['ytr'][~D['ctr']])
    out['cross'] = dec.cosine(ac['w'], am['w']) if ac and am else np.nan
    out['within'] = np.nanmean([out['within_cat'], out['within_mem']])
    out.update(repeat=rep, region=region)
    return out

COS = pd.DataFrame([c for rep in range(CFG2['rotations']) for reg in REGIONS
                    for c in [axis_pair_cosines(rep, reg)] if c is not None])
COS.to_csv(os.path.join(TABLES, 'nb2_axis_cosines.csv'), index=False)

fig, ax = plt.subplots(figsize=(3.2, 2.3))
order = [r for r in REGIONS if r in set(COS.region)]
for i, reg in enumerate(order):
    d = COS[COS.region == reg]
    ax.scatter([i - .16] * len(d), d['within'], s=7, color=C_WITHIN)
    ax.scatter([i + .16] * len(d), d['cross'], s=7, color=C_ACROSS)
    ax.plot([i - .3, i - .02], [d['within'].mean()] * 2, color='k', lw=1)
    ax.plot([i + .02, i + .3], [d['cross'].mean()] * 2, color='k', lw=1)
ax.axhline(0, color='#B2182B', lw=.6, ls='--')
ax.set_xticks(range(len(order))); ax.set_xticklabels(order, rotation=35, ha='right')
ax.set_ylabel('axis cosine')
ax.set_title('black: within-task split-half ceiling · grey: cat vs mem', fontsize=6.5)
plt.savefig(fig_dir + 'nb2_axis_cosine.svg', bbox_inches='tight', facecolor='white', edgecolor='none')
plt.show()
display(COS.groupby('region')[['within_cat', 'within_mem', 'within', 'cross']].mean().round(3)
        .loc[order])""")

md(r"""## 5. Time-resolved transfer

Two analyses that must not be conflated (plan §6.3), plotted separately:

* **fixed axis** — one axis, defined in the analysis window, projected across time. Asks *when* the
  decision axis is expressed.
* **refit per bin** — a new axis in every bin. Asks *when choice is decodable at all*.

Both use exactly the trials the scalar analysis used, via the stored picks.""")

code(r"""TW = dict(align='reply', t0=-2.0, t1=1.5, binsize=0.3, step=0.1)
raw_records = {ds: io.load_records(RAW, ds) for ds in NB1CFG['datasets']}
tensors, centres = {}, None
for sid in sessions:
    blocks = []
    for ds in NB1CFG['datasets']:
        recs = [c for c in raw_records[ds]
                if c['sessionID'] == sid and int(c['is_control']) == 0]
        for c in recs:
            r, centres = pp.psth(c, TW['align'], TW['t0'], TW['t1'], TW['binsize'], TW['step'])
            blocks.append(r[:, None, :])
    tensors[sid] = np.concatenate(blocks, axis=1) if blocks else None
print('time tensor per session: trials x neurons x %d bins (%.2f to %.2f s)'
      % (len(centres), centres[0], centres[-1]))
assert all(tensors[s].shape[1] == sessions[s]['n_neurons'] for s in sessions)""")

code(r"""def time_curves(rep, region):
    B = build_aligned(rep, ('task', 'response'))
    if B is None:
        return {}
    m = region_mask(B['nr'], region)
    Ttr = splits.apply_picks(sessions, B['ptr'], tensors)[:, m]
    Tev = splits.apply_picks(sessions, B['pev'], tensors)[:, m]
    Xs = B['Xtr'][:, m]
    ytr = (B['mtr'].response.astype(float) > 0).astype(int).to_numpy()
    yev = (B['mev'].response.astype(float) > 0).astype(int).to_numpy()
    ctr, cev = (B['mtr'].task == 'cat').to_numpy(), (B['mev'].task == 'cat').to_numpy()
    res = {}
    for name, s_tr, s_ev_w, s_ev_a in [('cat', ctr, cev, ~cev), ('mem', ~ctr, ~cev, cev)]:
        fixed = dec.fit_axis(Xs[s_tr], ytr[s_tr])
        for tag, s_ev in [('within', s_ev_w), ('across', s_ev_a)]:
            res[f'{name}_{tag}_fixed'] = dec.time_resolved(fixed, None, None, Tev[s_ev], yev[s_ev])
            res[f'{name}_{tag}_refit'] = dec.time_resolved(None, Ttr[s_tr], ytr[s_tr],
                                                           Tev[s_ev], yev[s_ev], refit=True)
    return res

TIME = {}
for reg in ['MFC', 'dACC', 'preSMA', 'amygdala', 'hippocampus']:
    acc = {}
    for rep in range(CFG2['rotations']):
        for k, v in time_curves(rep, reg).items():
            acc.setdefault(k, []).append(v)
    TIME[reg] = {k: np.nanmean(v, axis=0) for k, v in acc.items()}
    print('time curves done:', reg)

fig, axes = plt.subplots(2, 5, figsize=(12.0, 3.8), sharex=True, sharey=True)
for j, reg in enumerate(['MFC', 'dACC', 'preSMA', 'amygdala', 'hippocampus']):
    for i, mode in enumerate(['fixed', 'refit']):
        ax = axes[i, j]
        for tag, col in [('within', C_WITHIN), ('across', C_ACROSS)]:
            y = np.nanmean([TIME[reg][f'cat_{tag}_{mode}'], TIME[reg][f'mem_{tag}_{mode}']], axis=0)
            ax.plot(centres, y, color=col, lw=1, label=tag if (i == 0 and j == 0) else '')
        ax.axhline(.5, color='#B2182B', lw=.5, ls='--')
        ax.axvline(0, color='k', lw=.5, ls='--')
        ax.axvspan(-1.0, 0.5, color='#999999', alpha=.10, lw=0)
        if i == 0:
            ax.set_title(reg, fontsize=7)
        if j == 0:
            ax.set_ylabel('%s axis\nbalanced accuracy' % mode, fontsize=6.5)
        if i == 1:
            ax.set_xlabel('time from response (s)', fontsize=6.5)
axes[0, 0].legend(frameon=False, fontsize=6)
plt.tight_layout()
plt.savefig(fig_dir + 'nb2_time_resolved.svg', bbox_inches='tight', facecolor='white', edgecolor='none')
plt.show()
print('shaded = the analysis window; top row projects ONE axis across time, bottom row refits each bin')""")

md(r"""## 6. The second transformation — transfer across effector

The same question with task replaced by effector (button ↔ saccade), pooled over task. This is the
comparison the animal datasets cannot pose: here the two transformations are crossed within the same
sessions and the same neurons. Minxha et al. reported effector generalization succeeds where task
generalization fails; if that holds, the two transfer scores should dissociate.

Effector cells are **better resourced** than task cells (NB1 §8: smallest cell 13 vs 6), because
effector is interleaved within block and near-balanced while choice is skewed and task is blocked.""")

code(r"""def effector_transfer(rep, region, min_per_cell=10):
    B = build_aligned(rep, ('effector', 'response'), min_per_cell=min_per_cell)
    if B is None:
        return None
    m = region_mask(B['nr'], region)
    if m.sum() < 5:
        return None
    Xtr, Xev = B['Xtr'][:, m], B['Xev'][:, m]
    ytr = (B['mtr'].response.astype(float) > 0).astype(int).to_numpy()
    yev = (B['mev'].response.astype(float) > 0).astype(int).to_numpy()
    btr, bev = (B['mtr'].effector == 'button').to_numpy(), (B['mev'].effector == 'button').to_numpy()
    out = dec.bidirectional(Xtr[btr], ytr[btr], Xev[bev], yev[bev],
                            Xtr[~btr], ytr[~btr], Xev[~bev], yev[~bev], seed=rep)
    out.update(repeat=rep, region=region, n_neurons=int(m.sum()),
               n_sessions=len(B['sessions_used']))
    return out

EFF = pd.DataFrame([r for rep in range(CFG2['rotations']) for reg in REGIONS
                    for r in [effector_transfer(rep, reg)] if r is not None])
EFF.to_csv(os.path.join(TABLES, 'nb2_effector_transfer.csv'), index=False)

order = [r for r in REGIONS if r in set(EFF.region) and r in set(TASK.region)]
fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.4))
ax = axes[0]
for i, reg in enumerate(order):
    d = EFF[EFF.region == reg]
    for _, r in d.iterrows():
        ax.plot([i - .16, i + .16], [r['within'], r['across']], color='#CCCCCC', lw=.4, zorder=1)
    ax.scatter([i - .16] * len(d), d['within'], s=7, color=C_WITHIN, zorder=3)
    ax.scatter([i + .16] * len(d), d['across'], s=7, color=C_ACROSS, zorder=3)
ax.axhline(.5, color='#B2182B', lw=.6, ls='--')
ax.set_xticks(range(len(order))); ax.set_xticklabels(order, rotation=35, ha='right')
ax.set_ylabel('balanced accuracy'); ax.set_title('within vs across effector', fontsize=7)

ax = axes[1]
for reg in order:
    ax.scatter(TASK[TASK.region == reg]['across'].mean(),
               EFF[EFF.region == reg]['across'].mean(), s=22, color=REG_COL[reg], label=reg)
lims = [.35, .95]
ax.plot(lims, lims, color='#999999', lw=.6, ls='--')
ax.axhline(.5, color='#B2182B', lw=.5, ls='--'); ax.axvline(.5, color='#B2182B', lw=.5, ls='--')
ax.set_xlim(*lims); ax.set_ylim(*lims)
ax.set_xlabel('across-TASK accuracy'); ax.set_ylabel('across-EFFECTOR accuracy')
ax.set_title('do the two transformations dissociate?', fontsize=7)
ax.legend(frameon=False, fontsize=5.5, loc='upper left')
plt.tight_layout()
plt.savefig(fig_dir + 'nb2_effector_transfer.svg', bbox_inches='tight', facecolor='white', edgecolor='none')
plt.show()
for reg in order:
    a, b = TASK[TASK.region == reg], EFF[EFF.region == reg]
    print('%-12s across-task %.3f (AUC %.3f) | across-effector %.3f (AUC %.3f) | difference %+.3f'
          % (reg, a['across'].mean(), a['across_auc'].mean(),
             b['across'].mean(), b['across_auc'].mean(),
             b['across'].mean() - a['across'].mean()))""")

md(r"""## 7. Controls

**Permutation null** — training labels permuted within task, evaluation labels intact. This tests
information against chance. It does *not* control the stimulus confound: categorization accuracy is
0.966, so choice and "target category present" are collinear there and no permutation can separate
them (Gate 0). That limitation is reported, not permuted away.

**Correct-only** is a memory-side control only — categorization yields ~5 error trials per session.

**RT** is reported three ways, because they answer different questions. Trimming each task's own RT
tails does not equate RT *between* tasks and so cannot on its own show that transfer rides on RT;
the cross-task decile match does. Both cost trials, so a **random trim keeping the same fraction**
is run beside them — if the RT conditions look like the random one, the change is power, not RT.

**Region-matched N** — regions differ in neuron count (167 to 351), and decoding grows with N, so
the region comparison is repeated with every region subsampled to the smallest.""")

code(r"""# -- permutation null: the IDENTICAL pipeline with training labels permuted ---------------------
# The null must run the same estimator as the observation. An earlier version fitted one pooled-task
# axis while the observed values fit a separate axis per task, and the null landed at 0.45 rather
# than 0.5 -- a mis-specified null, not a biological offset. Here each permutation re-runs
# `bidirectional` exactly as §2 does, permuting choice WITHIN task so the task-specific choice base
# rates (0.258 vs 0.672) are preserved.
BUILDS = {rep: build_aligned(rep, ('task', 'response')) for rep in range(CFG2['rotations'])}
BUILDS = {k: v for k, v in BUILDS.items() if v is not None}

def _arrays(B, region):
    m = region_mask(B['nr'], region)
    return (B['Xtr'][:, m], B['Xev'][:, m],
            (B['mtr'].response.astype(float) > 0).astype(int).to_numpy(),
            (B['mev'].response.astype(float) > 0).astype(int).to_numpy(),
            (B['mtr'].task == 'cat').to_numpy(), (B['mev'].task == 'cat').to_numpy(), int(m.sum()))

def null_draws(region, n_perm):
    '''One null draw = the rotation-averaged statistic under a permutation, matching the observed.'''
    prepped = []
    for rep, B in BUILDS.items():
        a = _arrays(B, region)
        if a[-1] >= 5:
            prepped.append((rep, a))
    draws = []
    for p in range(n_perm):
        per_rot = []
        for rep, (Xtr, Xev, ytr, yev, ctr, cev, _) in prepped:
            rng = np.random.default_rng(10_000 * p + rep)
            yp = ytr.copy()
            for sel in (ctr, ~ctr):
                idx = np.flatnonzero(sel)
                yp[idx] = rng.permutation(ytr[idx])
            per_rot.append(dec.bidirectional(Xtr[ctr], yp[ctr], Xev[cev], yev[cev],
                                             Xtr[~ctr], yp[~ctr], Xev[~cev], yev[~cev], seed=rep))
        d = pd.DataFrame(per_rot)
        draws.append({k: d[k].mean() for k in ('within', 'across', 'within_auc', 'across_auc')})
    return pd.DataFrame(draws)

NULL = {}
for reg in ['MFC', 'dACC', 'preSMA', 'amygdala', 'hippocampus']:
    nd = null_draws(reg, CFG2['n_perm'])
    obs = TASK[TASK.region == reg]
    NULL[reg] = dict(
        across_obs=obs['across'].mean(), null_across=float(nd['across'].mean()),
        across_p=dec.p_from_null(obs['across'].mean(), nd['across']),
        across_auc_obs=obs['across_auc'].mean(), null_across_auc=float(nd['across_auc'].mean()),
        across_auc_p=dec.p_from_null(obs['across_auc'].mean(), nd['across_auc']),
        across_auc_p_lo=dec.p_from_null(obs['across_auc'].mean(), nd['across_auc'], tail='less'),
        within_p=dec.p_from_null(obs['within'].mean(), nd['within']),
        null_within=float(nd['within'].mean()))
    print('null done: %-12s null across %.3f  null AUC %.3f' % (reg, NULL[reg]['null_across'],
                                                                NULL[reg]['null_across_auc']))
NULLT = pd.DataFrame(NULL).T.round(4)
print('=== permutation null (%d permutations, labels shuffled within task) ===' % CFG2['n_perm'])
display(NULLT)
print('null centre: accuracy %.3f, AUC %.3f  (a correctly specified null sits at 0.5)'
      % (NULLT.null_across.mean(), NULLT.null_across_auc.mean()))
print('two-tailed reading: `across_auc_p` tests ABOVE chance, `across_auc_p_lo` tests BELOW '
      '(a reversed population).')""")

code(r"""# -- correct-only, RT controls, and the power control that interprets them ----------------------
correct_mask = {sid: (s['trials'].correct.to_numpy() > 0) for sid, s in sessions.items()}

# (a) within-task RT trim: drops the tails of each task's own RT distribution. It does NOT equate
#     RT between tasks, so it cannot by itself show that transfer rides on RT.
rt_trim = {}
for sid, s in sessions.items():
    t = s['trials']; keep = np.zeros(len(t), bool)
    for task in ('cat', 'mem'):
        m = (t.task == task).to_numpy()
        lo, hi = np.nanpercentile(t.rt.to_numpy()[m], [20, 80])
        keep |= m & (t.rt.to_numpy() >= lo) & (t.rt.to_numpy() <= hi)
    rt_trim[sid] = keep

# (b) cross-task RT match: restrict BOTH tasks to their shared RT range and match the marginal
#     distributions by decile, so the two tasks carry the same RT profile. This is the control the
#     plan asks for; (a) is reported beside it because the two answer different questions.
rt_match = {}
for sid, s in sessions.items():
    t = s['trials']; rt = t.rt.to_numpy(); keep = np.zeros(len(t), bool)
    mc, mm = (t.task == 'cat').to_numpy(), (t.task == 'mem').to_numpy()
    lo = max(np.nanmin(rt[mc]), np.nanmin(rt[mm]))
    hi = min(np.nanmax(rt[mc]), np.nanmax(rt[mm]))
    edges = np.linspace(lo, hi, 11)
    rng_m = np.random.default_rng(7)
    for j in range(10):
        b = (rt >= edges[j]) & (rt <= edges[j + 1])
        ic, im = np.flatnonzero(b & mc), np.flatnonzero(b & mm)
        k = min(len(ic), len(im))
        if k:
            keep[rng_m.choice(ic, k, replace=False)] = True
            keep[rng_m.choice(im, k, replace=False)] = True
    rt_match[sid] = keep

# (c) power control: keep the same FRACTION of trials as (a), chosen at random within task. If the
#     RT results look like this, the change is trial count, not RT.
frac = float(np.mean([m.mean() for m in rt_trim.values()]))
rand_mask = {}
for sid, s in sessions.items():
    t = s['trials']; keep = np.zeros(len(t), bool); rng_r = np.random.default_rng(11)
    for task in ('cat', 'mem'):
        idx = np.flatnonzero((t.task == task).to_numpy())
        keep[rng_r.choice(idx, int(round(frac * len(idx))), replace=False)] = True
    rand_mask[sid] = keep
print('trial fraction retained: RT-trim %.2f, RT-match %.2f, random control %.2f'
      % (frac, np.mean([m.mean() for m in rt_match.values()]), frac))

CTRL = []
for label, mask, mpc in [('primary', None, CFG2['min_per_cell']),
                         ('primary @ floor 3', None, 3),
                         ('correct-only', correct_mask, 3),
                         ('RT-trim within task', rt_trim, 3),
                         ('RT-matched across tasks', rt_match, 3),
                         ('random trim (power control)', rand_mask, 3)]:
    for reg in ['MFC', 'amygdala', 'hippocampus']:
        vals = [task_transfer(rep, reg, min_per_cell=mpc, trial_mask=mask)
                for rep in range(CFG2['rotations'])]
        vals = [v for v in vals if v is not None]
        if not vals:
            CTRL.append(dict(control=label, region=reg, n=0)); continue
        d = pd.DataFrame(vals)
        CTRL.append(dict(control=label, region=reg, n=len(d), n_neurons=d.n_neurons.mean(),
                         n_eval=d.n_eval_cat.mean() + d.n_eval_mem.mean(),
                         within=d['within'].mean(), across=d['across'].mean(),
                         across_auc=d['across_auc'].mean(), cosine=d['cosine'].mean()))
CTRL = pd.DataFrame(CTRL).round(3)
display(CTRL)

# -- region-matched neuron count ----------------------------------------------------------------
# The floor must come from the pseudopopulation actually built, not from the full neuron table:
# a rotation can drop thin sessions and so hold fewer neurons of a region than the table implies.
MATCH, nmins = [], []
for rep in range(CFG2['rotations']):
    B = build_aligned(rep, ('task', 'response'))
    if B is None:
        continue
    avail = {reg: int(region_mask(B['nr'], reg).sum())
             for reg in ['dACC', 'preSMA', 'amygdala', 'hippocampus']}
    nmin = min(avail.values())
    nmins.append(nmin)
    ytr = (B['mtr'].response.astype(float) > 0).astype(int).to_numpy()
    yev = (B['mev'].response.astype(float) > 0).astype(int).to_numpy()
    ctr, cev = (B['mtr'].task == 'cat').to_numpy(), (B['mev'].task == 'cat').to_numpy()
    for reg in ['dACC', 'preSMA', 'amygdala', 'hippocampus']:
        cols = np.flatnonzero(region_mask(B['nr'], reg))
        sel = np.random.default_rng(1000 + rep).choice(cols, nmin, replace=False)
        Xtr, Xev = B['Xtr'][:, sel], B['Xev'][:, sel]
        out = dec.bidirectional(Xtr[ctr], ytr[ctr], Xev[cev], yev[cev],
                                Xtr[~ctr], ytr[~ctr], Xev[~cev], yev[~cev], seed=rep)
        MATCH.append(dict(region=reg, repeat=rep, n_matched=nmin,
                          **{k: out[k] for k in ('within', 'across', 'across_auc', 'cosine')}))
MATCH = pd.DataFrame(MATCH)
print('\n=== regions matched to n = %d neurons (min over rotations %d-%d) ==='
      % (int(np.median(nmins)), min(nmins), max(nmins)))
display(MATCH.groupby('region')[['within', 'across', 'across_auc', 'cosine']].mean().round(3))
pd.concat([CTRL.assign(kind='control'),
           MATCH.groupby('region').mean(numeric_only=True).reset_index().assign(kind='n-matched')]
          ).to_csv(os.path.join(TABLES, 'nb2_controls.csv'), index=False)""")

md(r"""## 8. Summary""")

code(r"""lines = ['# NB2 summary (%s)' % pd.Timestamp.today().strftime('%Y-%m-%d'), '',
         'pseudopopulation, %d rotations, window %s, train S+T -> evaluate E'
         % (CFG2['rotations'], CFG2['window']), '',
         '| region | n | within task | across task | across AUC | cosine | across effector |',
         '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
for reg in [r for r in REGIONS if r in set(TASK.region)]:
    a = TASK[TASK.region == reg]
    b = EFF[EFF.region == reg]
    lines.append('| %s | %d | %.3f | %.3f | %.3f | %+.3f | %s |'
                 % (reg, a.n_neurons.mean(), a['within'].mean(), a['across'].mean(),
                    a['across_auc'].mean(), a['cosine'].mean(),
                    ('%.3f' % b['across'].mean()) if len(b) else 'n/a'))
lines += ['', '## Null', '']
for reg, r in NULLT.iterrows():
    lines.append('- %s: across %.3f vs null %.3f (p=%.4f) | AUC %.3f vs null %.3f '
                 '(p_above=%.4f, p_below=%.4f)'
                 % (reg, r.across_obs, r.null_across, r.across_p, r.across_auc_obs,
                    r.null_across_auc, r.across_auc_p, r.across_auc_p_lo))
lines += ['', '## Caveats carried forward', '',
          '- Pseudopopulation: noise correlations destroyed; levels inflated, contrasts are the quantity.',
          '- Rotation spread is Monte-Carlo precision, not a sample of participants.',
          '- The permutation null tests information against chance; it cannot separate choice from',
          '  "target category present" in categorization (accuracy 0.966, Gate 0).',
          '- Correct-only is a memory-side control only (~5 categorization errors per session).']
open(os.path.join(QC_DIR, 'nb2_summary.md'), 'w').write('\n'.join(lines) + '\n')
print('\n'.join(lines))""")

nb = {'cells': cells, 'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python',
      'name': 'python3'}, 'language_info': {'name': 'python'}}, 'nbformat': 4, 'nbformat_minor': 5}
with open(OUT, 'w') as f:
    json.dump(nb, f, indent=1)
print('wrote', OUT, '(%d cells)' % len(cells))
