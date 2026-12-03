"""Generate notebooks/01_load_validate_prepare.ipynb.

    python build_nb1.py
    jupyter nbconvert --to notebook --execute --inplace \
        --ExecutePreprocessor.timeout=7200 notebooks/01_load_validate_prepare.ipynb
"""
import json, os

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, 'notebooks', '01_load_validate_prepare.ipynb')
cells = []
def md(s):   cells.append({'cell_type': 'markdown', 'metadata': {}, 'source': s.splitlines(keepends=True)})
def code(s): cells.append({'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [],
                           'source': s.splitlines(keepends=True)})

md(r"""# NB1 — load, validate and prepare (human MFC + MTL, Minxha 2020)

Builds the canonical tables, activity arrays and split manifests for the human extension of the
TI / TD snCCGP framework. Nothing here decodes.

**What Gate 0 established** (`results/qc/README_gate0_audit.md`, 2026-09-17) and what it changes:

| Finding | Consequence encoded here |
| --- | --- |
| `gt` is **invalid on categorization trials** — 50/50 within each level of the true answer | Ground truth is **reconstructed**: `categories==target` (cat), `nr_appearances>=1` (mem). `gt` is carried as `gt_raw` for provenance only. Reconstruction also restores `stim == ch*oc`, the identity `analysis/sn_ccgp.py` relies on. |
| Categorization accuracy is **0.966** — choice and stimulus are collinear; 13/25 sessions have an empty (stim × choice) cell | Inverse-propensity weighting is degenerate. Use `choice_balanced_weights` (choice only, within task). |
| Median **3** choice-coding neurons per session | The session is not a viable unit. Everything downstream is a **pseudopopulation**; the dial is replaced by the within-population composition sweep. |
| Effector is interleaved **within** block; task is blocked | Block splits preserve effector balance automatically. But `target` is constant within a categorization block, so block-held-out "within-cat" is already a cross-target-category test. |
| snCCGP reliability 0.280 ungated / 0.491 gated | The eligibility gate is load-bearing, and belongs in NB3 on **S** trials only. |

**Primary window** is `reply_pre` = reply-aligned (−1.0, 0.5] s — the best of six screened at Gate 0.
Coverage is exactly [−2, +3] s stim / [−3, +2] s reply, and windows outside it are refused.""")

code(r"""import os, sys, json, itertools, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import rcParams

PROJ = '/Users/akhilbandi/Documents/Portfolio/code_projects/Context Paper Code/GLM_encoding_model/Human_MFC'
if os.path.join(PROJ, 'src') not in sys.path:
    sys.path.insert(0, os.path.join(PROJ, 'src'))
from minxha import io, preprocessing as pp, splits

RAW      = os.path.join(PROJ, 'data', 'raw')
DERIVED  = os.path.join(PROJ, 'data', 'derived')
QC_DIR   = os.path.join(PROJ, 'results', 'qc')
fig_dir  = '/Users/akhilbandi/Documents/Portfolio/code_projects/Context Paper Code/GLM_encoding_model/Human_MFC/results/figures/'
for d in (DERIVED, QC_DIR, fig_dir):
    os.makedirs(d, exist_ok=True)

# -- Plot style ------------------------------------------------------------
rcParams['font.family']       = 'Arial'
rcParams['axes.spines.right'] = False
rcParams['axes.spines.top']   = False
rcParams['axes.labelsize']    = 7
rcParams['xtick.labelsize']   = 7
rcParams['ytick.labelsize']   = 7
rcParams['figure.dpi']        = 800

# -- Analysis configuration ------------------------------------------------
CFG = dict(
    analysis_version   = 'nb1-v1',
    datasets           = ['mfc', 'ha'],
    include_control    = False,
    primary_window     = pp.PRIMARY_WINDOW,
    windows            = {k: list(v) for k, v in pp.WINDOWS.items()},
    units              = 'Hz',
    blocks_per_role    = splits.DEFAULT_BLOCKS_PER_ROLE,
    n_rotations        = len(splits.role_assignments()),
    task_cells         = ['task', 'response'],
    effector_cells     = ['effector', 'response'],
    seed               = 0,
)
CHOICE_COL = {0.0: '#2166AC', 1.0: '#B2182B'}   # no / yes
print(json.dumps(CFG, indent=2, default=str))
print('\nnumpy %s | pandas %s' % (np.__version__, pd.__version__))""")

md(r"""## 1. Provenance

Sizes and SHA-256 hashes are verified against the values recorded in the analysis plan §2.3.
A mismatch raises — a silently different release must not reach the analysis. The repository's
`.m` scripts are downloaded as documentation and **never executed**.""")

code(r"""manifest = io.ensure_raw(RAW)
manifest['acquired'] = pd.Timestamp.today().strftime('%Y-%m-%d')
manifest.to_csv(os.path.join(QC_DIR, 'source_manifest.csv'), index=False)
display(manifest[['file', 'osf_id', 'bytes', 'hash_verified', 'downloaded_now']])
print('all hash-checked files verified:',
      bool(manifest.loc[manifest.hash_verified, 'sha256'].notna().all()))""")

md(r"""## 2. Load records and build the neuron table

`mfc.mat` holds dACC / pre-SMA, `ha.mat` amygdala / hippocampus. The two files share session IDs,
so a session can contribute neurons from both — §3 checks that their behaviour agrees before they
are ever combined. Source order and source index are preserved; neuron identity is a composite key
(dataset, session, channel, cluster, area), never cluster number alone.""")

code(r"""records, neurons = {}, []
for ds in CFG['datasets']:
    records[ds] = io.load_records(RAW, ds)
    neurons.append(pp.neuron_table(records[ds], ds))
neurons = pd.concat(neurons, ignore_index=True)

print('records loaded: ' + ', '.join('%s %d' % (d, len(r)) for d, r in records.items()))
print('\nneurons by dataset x control:')
display(neurons.pivot_table(index='dataset', columns='is_control', values='source_index',
                            aggfunc='size', fill_value=0))
print('neurons by region (non-control):')
display(neurons[neurons.is_control == 0].groupby(['dataset', 'region'])
        .agg(n=('source_index', 'size'), n_sessions=('sid', 'nunique')))
print('unique neuron keys == n rows:', neurons.neuron_key.nunique() == len(neurons))""")

md(r"""## 3. Session-level validation

`frac_correct_eq_resp_vs_truth` is the check the plan assigned to `gt`. With ground truth
reconstructed it must be **1.000** in every session; `frac_correct_eq_resp_vs_gt_raw` is the same
check against the raw field and is expected to **fail** (~0.72–0.75) — that failure is the evidence
for the correction, not a defect to repair.""")

code(r"""def group_sessions(recs, keep_control=False):
    out = {}
    for c in recs:
        if not keep_control and int(c['is_control']) != 0:
            continue
        out.setdefault(c['sessionID'], []).append(c)
    return out

QC = []
for ds in CFG['datasets']:
    for sid, recs in group_sessions(records[ds], keep_control=True).items():
        row = pp.validate_session(recs)
        row['dataset'] = ds
        QC.append(row)
QC = pd.DataFrame(QC)
QC['participant'] = QC.sid.str.split('_').str[0]

checks = {
    'ground truth reconstructed correctly (==1.0)': (QC.frac_correct_eq_resp_vs_truth == 1).all(),
    'stim == ch*oc restored (==1.0)':               (QC.frac_stim_eq_ch_times_oc == 1).all(),
    'raw gt FAILS, as expected (<1.0 everywhere)':  (QC.frac_correct_eq_resp_vs_gt_raw < 1).all(),
    'behaviour agrees across neurons in a session': QC.behavior_agrees_across_neurons.all(),
    'timestamp length matches behaviour':           QC.ts_len_matches_behavior.all(),
    'no block mixes the two tasks':                 (QC.blocks_mixing_task == 0).all(),
    'no non-finite RT':                             (QC.n_nonfinite_rt == 0).all(),
}
for k, v in checks.items():
    print(('  PASS  ' if v else '  FAIL  ') + k)
print('\nraw-gt agreement range: %.3f - %.3f' % (QC.frac_correct_eq_resp_vs_gt_raw.min(),
                                                QC.frac_correct_eq_resp_vs_gt_raw.max()))
QC.to_csv(os.path.join(QC_DIR, 'session_qc.csv'), index=False)
display(QC[QC.dataset == 'mfc'][['sid', 'n_trials', 'n_neurons', 'n_blocks', 'is_control',
                                 'acc_cat', 'acc_mem', 'n_err_cat', 'n_err_mem', 'effectors',
                                 'effector_interleaved', 'min_stim_x_choice_cell']].head(12))""")

code(r"""# Cross-file agreement: sessions present in BOTH mfc and ha must carry identical behaviour,
# otherwise their neurons cannot be placed on a common trial axis.
shared = sorted(set(QC[QC.dataset == 'mfc'].sid) & set(QC[QC.dataset == 'ha'].sid))
mism = []
for sid in shared:
    a = pp.trial_table(group_sessions(records['mfc'], True)[sid][0])
    b = pp.trial_table(group_sessions(records['ha'], True)[sid][0])
    cols = ['task', 'response', 'truth', 'correct', 'block', 'effector', 'category', 'n_appearances']
    same = a.shape == b.shape and all(a[c].astype(str).equals(b[c].astype(str)) for c in cols)
    if not same:
        mism.append(sid)
print('sessions in both files: %d ; mfc-only %d ; ha-only %d'
      % (len(shared), len(set(QC[QC.dataset == 'mfc'].sid) - set(shared)),
         len(set(QC[QC.dataset == 'ha'].sid) - set(shared))))
print('behaviour mismatches across files:', mism if mism else 'none')
assert not mism, 'cannot pool datasets on a common trial axis'""")

md(r"""## 4. What the task looks like — before any derived index

Two example neurons, each shown as the raw thing being measured: spike rasters split by the
participant's actual choice, and the rate traces underneath, in both tasks side by side. If a
neuron carries a task-invariant choice signal, red and blue separate the same way in both columns;
if its signal is task-specific, they separate in one column only.""")

code(r"""mfc_sess = group_sessions(records['mfc'])
ann = io.load_annotations(RAW)
choice_idx = io.annotation_index(ann, 'idx_choice_either', len(records['mfc']))
# published labels are used ONLY to pick illustrative examples, never as an analysis gate
is_pub_choice = np.zeros(len(records['mfc']), bool); is_pub_choice[choice_idx] = True
cand = neurons[(neurons.dataset == 'mfc') & (neurons.is_control == 0)
               & neurons.source_index.isin(choice_idx)]
cand = cand[cand.sid.isin([s for s, v in mfc_sess.items() if len(v) >= 10])]
examples = [cand[cand.region == r].iloc[0] for r in ('dACC', 'preSMA') if (cand.region == r).any()]

n_ex = len(examples)
fig, axes = plt.subplots(4, n_ex, figsize=(2.3 * n_ex, 4.6), sharex=True, squeeze=False,
                         gridspec_kw={'height_ratios': [3, 1, 3, 1], 'hspace': .45, 'wspace': .42})
for e, ex in enumerate(examples):
    rec = records['mfc'][int(ex.source_index)]
    t = pp.trial_table(rec)
    rates, centres = pp.psth(rec, 'reply', -1.5, 1.0, binsize=0.25, step=0.025)
    trains = [pp._vec(x) - rec['ts']['baseline_reply'] for x in rec['ts']['reply']]
    for k, task in enumerate(('cat', 'mem')):
        ax_r, ax_p = axes[2 * k, e], axes[2 * k + 1, e]
        y = 0
        for ch in (0.0, 1.0):
            rows = np.flatnonzero((t.task == task).to_numpy() & (t.response.to_numpy() == ch))
            for r in rows:
                s = trains[r]; s = s[(s > -1.5) & (s <= 1.0)]
                ax_r.plot(s, np.full(s.size, y), '|', color=CHOICE_COL[ch], ms=1.2, mew=.35)
                y += 1
            m = rates[rows].mean(0)
            se = rates[rows].std(0) / max(1, np.sqrt(len(rows)))
            ax_p.plot(centres, m, color=CHOICE_COL[ch], lw=1)
            ax_p.fill_between(centres, m - se, m + se, color=CHOICE_COL[ch], alpha=.22, lw=0)
        for a in (ax_r, ax_p):
            a.axvline(0, color='k', lw=.6, ls='--')
            a.axvspan(-1.0, 0.5, color='#999999', alpha=.10, lw=0)
        ax_r.set_ylim(0, y); ax_r.set_yticks([])
        ax_r.set_ylabel({'cat': 'categorization', 'mem': 'memory'}[task], fontsize=6.5)
        if k == 0:
            ax_r.set_title('%s — %s' % (ex.region, ex.sid), fontsize=7, pad=4)
        ax_p.set_ylabel('Hz', fontsize=6.5)
        if k == 1:
            ax_p.set_xlabel('time from response (s)', fontsize=6.5)
axes[0, 0].plot([], [], color=CHOICE_COL[1.0], label='"yes"')
axes[0, 0].plot([], [], color=CHOICE_COL[0.0], label='"no"')
axes[0, 0].legend(frameon=False, fontsize=6, ncol=2, handlelength=.9, columnspacing=1.0,
                  loc='lower left', bbox_to_anchor=(0, 1.16))
plt.savefig(fig_dir + 'nb1_example_neurons.svg', bbox_inches='tight', facecolor='white', edgecolor='none')
plt.show()
print('shaded band = the primary window, reply-aligned (-1.0, 0.5] s')""")

md(r"""## 5. Trial structure and behaviour

Three facts that drive every design decision downstream: choice is imbalanced in **opposite**
directions in the two tasks; categorization sits at ceiling while memory does not; and the
(stimulus × choice) cells that inverse-propensity weighting needs are frequently empty.""")

code(r"""nc = QC[QC.is_control == 0]
mfc_qc = nc[nc.dataset == 'mfc'].sort_values('sid')

fig, axes = plt.subplots(1, 4, figsize=(9.0, 2.1))
ax = axes[0]
ax.scatter(mfc_qc.acc_cat, mfc_qc.acc_mem, s=10, color='#333333')
ax.plot([.5, 1], [.5, 1], color='#999999', lw=.6, ls='--')
ax.set_xlabel('categorization accuracy'); ax.set_ylabel('memory accuracy')
ax.set_xlim(.5, 1.02); ax.set_ylim(.5, 1.02); ax.set_title('behaviour', fontsize=7)

ax = axes[1]
ax.scatter(mfc_qc.p_yes_cat, mfc_qc.p_yes_mem, s=10, color='#333333')
ax.axhline(.5, color='#999999', lw=.6, ls='--'); ax.axvline(.5, color='#999999', lw=.6, ls='--')
ax.set_xlabel('P("yes") categorization'); ax.set_ylabel('P("yes") memory')
ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_title('choice bias flips sign', fontsize=7)

ax = axes[2]
ax.hist(mfc_qc.min_stim_x_choice_cell, bins=np.arange(-0.5, 20.5, 1), color='#777777')
ax.axvline(4, color='#B2182B', lw=.8, ls='--')
ax.set_xlabel('smallest (stimulus × choice) cell'); ax.set_ylabel('sessions')
ax.set_title('why IPW is degenerate', fontsize=7)

ax = axes[3]
counts = neurons[neurons.is_control == 0].groupby('sid').size().sort_values()
ax.hist(counts, bins=np.arange(0, 90, 5), color='#777777')
ax.axvline(counts.median(), color='#B2182B', lw=.8, ls='--')
ax.set_xlabel('neurons per session (all regions)'); ax.set_ylabel('sessions')
ax.set_title('median %d' % counts.median(), fontsize=7)
plt.tight_layout()
plt.savefig(fig_dir + 'nb1_behaviour_and_counts.svg', bbox_inches='tight', facecolor='white', edgecolor='none')
plt.show()

print('accuracy   cat %.3f   mem %.3f' % (mfc_qc.acc_cat.mean(), mfc_qc.acc_mem.mean()))
print('P(yes)     cat %.3f   mem %.3f' % (mfc_qc.p_yes_cat.mean(), mfc_qc.p_yes_mem.mean()))
print('error trials per session: cat %.0f   mem %.0f'
      % (mfc_qc.n_err_cat.mean(), mfc_qc.n_err_mem.mean()))
print('sessions with an empty (stim x choice) cell: %d / %d'
      % ((mfc_qc.min_stim_x_choice_cell == 0).sum(), len(mfc_qc)))""")

md(r"""## 6. Activity arrays

One `trials x neurons` array per session per named window, in Hz. Sessions are built per dataset
and then merged on the shared trial axis validated in §3.""")

code(r"""sessions = {}
for ds in CFG['datasets']:
    for sid, recs in group_sessions(records[ds], keep_control=CFG['include_control']).items():
        s = pp.build_session(recs, pp.WINDOWS, rates=(CFG['units'] == 'Hz'))
        s['dataset'] = ds
        if sid in sessions:                      # merge ha into mfc on the common trial axis
            base = sessions[sid]
            assert len(base['trials']) == len(s['trials'])
            for w in base['X']:
                base['X'][w] = np.hstack([base['X'][w], s['X'][w]])
            base['n_neurons'] += s['n_neurons']
            base['datasets'] = base.get('datasets', [base['dataset']]) + [ds]
        else:
            s['datasets'] = [ds]
            sessions[sid] = s

# neuron column order must equal the stacking order: mfc block then ha block, per session
order = []
for sid, s in sessions.items():
    for ds in s['datasets']:
        order.append(neurons[(neurons.dataset == ds) & (neurons.sid == sid)
                             & (neurons.is_control == (1 if CFG['include_control'] else 0))])
neuron_order = pd.concat(order, ignore_index=True)

print('sessions: %d   neurons: %d   windows: %s'
      % (len(sessions), sum(s['n_neurons'] for s in sessions.values()), list(pp.WINDOWS)))
print('example P58CS_1:', {w: v.shape for w, v in sessions['P58CS_1']['X'].items()})
rate = np.concatenate([s['X'][CFG['primary_window']].mean(0) for s in sessions.values()])
print('mean firing rate in the primary window: median %.2f Hz, IQR %.2f-%.2f'
      % (np.median(rate), *np.percentile(rate, [25, 75])))""")

md(r"""## 7. Split manifests — S / T / E

Roles are assigned **by block**, independently within each task, 2 / 1 / 1 per task. Because a
single repeat gives evaluation only one block per task, the design rotates: there are 12 distinct
2/1/1 allocations, and every block serves in every role across them. Downstream analyses aggregate
over rotations rather than trusting one.

`stratified_roles` is saved alongside as the labelled trial-level compatibility split — it leaks the
target-category context that the block split holds out, so it is never primary.""")

code(r"""ROT = CFG['n_rotations']
role_manifests, rows = {}, []
for rep in range(ROT):
    rr = {}
    for sid, s in sessions.items():
        rr[sid] = splits.block_roles(s['trials'], repeat=rep, sid=sid)
    role_manifests[rep] = rr
    for sid, r in rr.items():
        vc = r.value_counts(dropna=False)
        rows.append(dict(repeat=rep, sid=sid, S=int(vc.get('S', 0)), T=int(vc.get('T', 0)),
                         E=int(vc.get('E', 0)), dropped=int(r.isna().sum())))
manifest_roles = pd.DataFrame(rows)
manifest_roles.to_csv(os.path.join(DERIVED, 'split_manifest_block.csv'), index=False)

print('rotations: %d   (each block serves in each role across them)' % ROT)
display(manifest_roles.groupby('repeat')[['S', 'T', 'E', 'dropped']].sum().head())
# every trial of every session must be covered, and the roles must be disjoint
one = role_manifests[0]
assert all(one[sid].notna().sum() + int(one[sid].isna().sum()) == len(sessions[sid]['trials'])
           for sid in sessions)
cover = {sid: set() for sid in sessions}
for rep in range(ROT):
    for sid, r in role_manifests[rep].items():
        cover[sid] |= set(r.dropna().unique())
print('every session sees all three roles:', all(c == {'S', 'T', 'E'} for c in cover.values()))
print('training block dropped in:', sorted({sid for sid in sessions
                                            if role_manifests[0][sid].isna().any()}))""")

md(r"""## 8. Feasibility — which analyses the trial counts actually support

`n_per_cell` is the minimum over kept sessions, so one thin session caps the pseudopopulation.
Raising the floor drops sessions (losing neurons) and raises the trial floor. The two planned
analyses use different condition cells, and they are not equally affordable — the task analysis
does not need effector in the cell definition, and the effector analysis does not need task.""")

code(r"""neu_pool = neuron_order.copy()
sweeps = {}
for label, ck, rng_ in [('task transfer   (task × choice)',     CFG['task_cells'],     range(2, 16)),
                        ('effector transfer (effector × choice)', CFG['effector_cells'], range(2, 26)),
                        ('both crossed    (task × choice × effector)',
                         ['task', 'response', 'effector'], range(2, 11))]:
    sw = splits.feasibility_sweep(sessions, role_manifests[0], neu_pool, tuple(ck),
                                  thresholds=rng_, role='E')
    sweeps[label] = sw
    best = sw[sw.n_sessions > 0]
    print('\n=== %s ===' % label)
    print(best.to_string(index=False))

fig, axes = plt.subplots(1, len(sweeps), figsize=(3.0 * len(sweeps), 2.2))
for ax, (label, sw) in zip(np.atleast_1d(axes), sweeps.items()):
    s = sw[sw.n_sessions > 0]
    ax.plot(s.n_synthetic_trials, s.n_neurons, '-o', ms=3, lw=.8, color='#333333')
    for _, r in s.iterrows():
        ax.annotate(int(r.min_per_cell), (r.n_synthetic_trials, r.n_neurons), fontsize=5,
                    xytext=(2, 2), textcoords='offset points')
    ax.set_xlabel('synthetic evaluation trials'); ax.set_ylabel('neurons')
    ax.set_title(label, fontsize=6.5)
plt.tight_layout()
plt.savefig(fig_dir + 'nb1_feasibility_tradeoff.svg', bbox_inches='tight', facecolor='white', edgecolor='none')
plt.show()
print('labels on points = the per-cell floor that produces that operating point')""")

code(r"""# Build one pseudopopulation per role at the chosen operating point, as a smoke test.
OP = dict(task_cells=tuple(CFG['task_cells']), min_per_cell=6)
built = {}
for role in ('S', 'T', 'E'):
    X, meta, nr = splits.build_pseudopopulation(
        sessions, role_manifests[0], role, neu_pool, OP['task_cells'],
        window=CFG['primary_window'], min_per_cell=OP['min_per_cell'], seed=CFG['seed'])
    built[role] = (X, meta, nr)
    w = pp.choice_balanced_weights((meta.response.astype(float) > 0).astype(int),
                                   np.where(meta.task == 'cat', 1, 2))
    print('%s: X %s  cells %s  weights ok %s'
          % (role, X.shape, dict(meta.cell.value_counts()), w is not None))
nr = built['E'][2]
print('\nneurons by region in the pseudopopulation:', dict(nr.region.value_counts()))
print('neurons by dataset:', dict(nr.dataset.value_counts()))
print('participants contributing:', nr.participant.nunique())""")

md(r"""## 9. Export

Everything NB2 and NB3 need, plus a human-readable QC summary. Split membership is saved so the two
downstream notebooks can be compared on exactly the same held-out trials.""")

code(r"""trials_all = pd.concat([s['trials'].assign(sid=sid) for sid, s in sessions.items()],
                       ignore_index=True)
sessions_tbl = (QC[QC.is_control == (1 if CFG['include_control'] else 0)]
                .groupby('sid').agg(n_trials=('n_trials', 'first'), n_blocks=('n_blocks', 'first'),
                                    acc_cat=('acc_cat', 'first'), acc_mem=('acc_mem', 'first'),
                                    participant=('participant', 'first'),
                                    effectors=('effectors', 'first'),
                                    datasets=('dataset', lambda s: ','.join(sorted(set(s)))))
                .reset_index())

np.savez_compressed(os.path.join(DERIVED, 'activity.npz'),
                    **{f'{sid}__{w}': s['X'][w] for sid, s in sessions.items() for w in s['X']})
trials_all.to_parquet(os.path.join(DERIVED, 'trials.parquet'))
neuron_order.to_parquet(os.path.join(DERIVED, 'neurons.parquet'))
sessions_tbl.to_csv(os.path.join(DERIVED, 'sessions.csv'), index=False)
pd.concat([r.rename('role').to_frame().assign(repeat=rep, sid=sid)
           for rep, rr in role_manifests.items() for sid, r in rr.items()]
          ).to_parquet(os.path.join(DERIVED, 'roles_block.parquet'))
with open(os.path.join(DERIVED, 'config.json'), 'w') as f:
    json.dump(CFG, f, indent=2, default=str)

lines = [
    '# NB1 output summary (%s)' % pd.Timestamp.today().strftime('%Y-%m-%d'),
    '',
    'analysis_version: %s   primary window: %s %s' % (CFG['analysis_version'],
                                                      CFG['primary_window'],
                                                      pp.WINDOWS[CFG['primary_window']]),
    '',
    '- sessions: %d (non-control)  participants: %d' % (len(sessions), sessions_tbl.participant.nunique()),
    '- neurons: %d  (%s)' % (len(neuron_order),
                             ', '.join('%s %d' % (k, v) for k, v in
                                       neuron_order.region.value_counts().items())),
    '- trials: %d   windows: %s' % (len(trials_all), ', '.join(pp.WINDOWS)),
    '- ground truth reconstructed; `iscorrect == (response == truth)` = 1.000 in all sessions',
    '- raw `gt` agreement %.3f-%.3f (invalid on categorization trials, retained as gt_raw)'
    % (QC.frac_correct_eq_resp_vs_gt_raw.min(), QC.frac_correct_eq_resp_vs_gt_raw.max()),
    '- split: block-wise S/T/E 2/1/1 per task, %d rotations, all blocks serve all roles' % ROT,
    '',
    '## Feasibility (role E, minimum over kept sessions)',
]
for label, sw in sweeps.items():
    s = sw[sw.n_sessions > 0]
    lines.append('- **%s**: at floor %d -> %d sessions, %d neurons, %d synthetic trials'
                 % (label, int(s.iloc[0].min_per_cell), int(s.iloc[0].n_sessions),
                    int(s.iloc[0].n_neurons), int(s.iloc[0].n_synthetic_trials)))
open(os.path.join(QC_DIR, 'nb1_summary.md'), 'w').write('\n'.join(lines) + '\n')
print('\n'.join(lines))
print('\nwritten to', DERIVED)""")

nb = {'cells': cells, 'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python',
      'name': 'python3'}, 'language_info': {'name': 'python'}},
      'nbformat': 4, 'nbformat_minor': 5}
os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, 'w') as f:
    json.dump(nb, f, indent=1)
print('wrote', OUT, '(%d cells)' % len(cells))
