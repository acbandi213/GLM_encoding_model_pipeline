"""Shared GLM neuron classification for mouse PPC and macaque FEF (Figures 3 and 4).

One rule for both species:
  1. per neuron, the unique contribution of each predictor group = ΔFDE (full − lesion), clipped at 0
  2. raw groups are summed into merged classes (MERGE[species])
  3. dominant class = argmax; a neuron is 'Mixed' when the runner-up reaches MIXED_MARGIN of the
     dominant contribution; neurons below the responsiveness threshold are 'unclassified'
The responsiveness threshold is per species (RESP_THR) and can be overridden per call.

Figure 4 uses class CHOICE_CLASS[species] ('Choice' for the mouse, 'Direction' for FEF) as the
neuron group for snCCGP / TI-TD.
"""
from __future__ import annotations
import os, pickle
import numpy as np
import pandas as pd

MIXED_MARGIN = 0.9
RESP_THR = {'mouse': 0.10, 'fef': 0.05}
CHOICE_CLASS = {'mouse': 'Choice', 'fef': 'Direction'}

MERGE = {
    'mouse': {'Kinematics': ['position_only', 'velocity'],
              'Audio':      ['audio_context', 'audio_stim'],
              'Visual':     ['visual_context', 'visual_stim'],
              'Choice':     ['choice_spatial', 'turn_onset'],
              'Outcome':    ['outcome']},
    'fef':   {'Direction':  ['direction_shared', 'direction_diff', 'sustained_direction', 'catchup_direction'],
              'Movement':   ['movement', 'go', 'sustained', 'delay'],
              'Kinematics': ['eye_position', 'eye_velocity', 'catchup_saccade'],
              'Target':     ['target', 'stim_offset', 'jump'],
              'Context':    ['context'],
              'Reward':     ['reward']},
}
CLASS_ORDER = {'mouse': ['Choice', 'Kinematics', 'Visual', 'Audio', 'Outcome', 'Mixed'],
               'fef':   ['Direction', 'Movement', 'Kinematics', 'Target', 'Context', 'Reward', 'Mixed']}
# colours: the choice / direction class is red in both species; sensory classes keep the Figure-2 context colours
CLASS_COLORS = {'Choice': '#D62728', 'Direction': '#D62728', 'Kinematics': '#7F7F7F', 'Movement': '#BCBD22',
                'Visual': '#EC008C', 'Audio': '#27AAE1', 'Target': '#EC008C', 'Context': '#9467BD',
                'Outcome': '#2CA02C', 'Reward': '#2CA02C', 'Mixed': '#C7C7C7', 'unclassified': '#E5E5E5'}
GROUP_LABELS = {'position_only': 'position', 'velocity': 'velocity', 'audio_context': 'audio context', 'audio_stim': 'audio stim',
                'visual_context': 'visual context', 'visual_stim': 'visual stim', 'choice_spatial': 'choice × position',
                'turn_onset': 'turn onset', 'outcome': 'outcome',
                'target': 'target onset', 'movement': 'movement onset', 'go': 'go cue', 'reward': 'reward',
                'direction_shared': 'direction (shared)', 'direction_diff': 'direction (task diff.)', 'context': 'task context',
                'sustained': 'sustained', 'sustained_direction': 'sustained × direction', 'catchup_saccade': 'catch-up saccade',
                'catchup_direction': 'catch-up × direction', 'eye_position': 'eye position', 'eye_velocity': 'eye velocity',
                'stim_offset': 'stimulus offset', 'jump': 'target jump', 'delay': 'delay'}


def classify(df, species, resp_thr=None, mixed_margin=MIXED_MARGIN):
    """Add merged contributions (dc_<class>), dominant / runner-up class, mixedness, is_responsive and
    neuron_class to a per-neuron table that has delta_<group> columns. Returns a copy."""
    thr = RESP_THR[species] if resp_thr is None else resp_thr
    merge = MERGE[species]
    df = df.copy()
    dc = pd.DataFrame({k: df[[f'delta_{g}' for g in v if f'delta_{g}' in df]].clip(lower=0).sum(axis=1)
                       for k, v in merge.items()}, index=df.index)
    for k in dc:
        df[f'dc_{k}'] = dc[k]
    vals = dc.to_numpy(float)
    order = np.argsort(-vals, axis=1)
    dom_i, run_i = order[:, 0], order[:, 1]
    dom = vals[np.arange(len(vals)), dom_i]
    run = vals[np.arange(len(vals)), run_i]
    df['dominant_group'] = dc.columns[dom_i]
    df['dominant_delta'] = dom
    df['runner_up_group'] = dc.columns[run_i]
    df['runner_up_delta'] = run
    df['mixedness'] = np.where(dom > 0, run / np.where(dom > 0, dom, 1), 0.0)
    df['is_responsive'] = df['test_frac_dev'] > thr
    df['resp_threshold'] = thr
    cls = np.where(~df['is_responsive'] | (dom <= 0), 'unclassified',
                   np.where(df['mixedness'] >= mixed_margin, 'Mixed', df['dominant_group']))
    df['neuron_class'] = cls
    return df


def _load_pkl(d, name):
    for nm in (name, name.replace('glm_uni', 'GLM_uni'), name.replace('GLM_uni', 'glm_uni')):
        p = os.path.join(d, nm)
        if os.path.exists(p):
            with open(p, 'rb') as f:
                return pickle.load(f)
    return None


def load_mouse_table(base_path, registry, model_dir='GLM_uni_results', prefix='glm_uni', verbose=True):
    """One row per neuron from the unisensory fits + full lesion set. Columns are unified with the FEF table."""
    rows = []
    for mouse, dates in registry.items():
        for date in dates:
            d = os.path.join(base_path, mouse, date, model_dir)
            full, les = _load_pkl(d, f'{prefix}_full.pkl'), _load_pkl(d, f'{prefix}_lesion_all.pkl')
            if full is None or les is None:
                if verbose:
                    print(f'  {mouse}/{date}: missing {"fit" if full is None else "lesion"} — skipped')
                continue
            n = len(full['test_frac_dev'])
            r = pd.DataFrame({'species': 'mouse', 'session': f'{mouse}_{date}', 'animal': mouse, 'unit_key': f'{mouse}_{date}',
                              'neuron_idx': np.arange(n), 'test_frac_dev': full['test_frac_dev'],
                              'cv_frac_dev': full.get('cv_frac_dev', np.full(n, np.nan)),
                              'test_r2': full.get('test_trial_avg_r2', np.full(n, np.nan)),
                              'fde_ctx1': full['test_frac_dev_per_ctx'].get(1, np.full(n, np.nan)),
                              'fde_ctx2': full['test_frac_dev_per_ctx'].get(2, np.full(n, np.nan))})
            for g in les['groups']:
                r[f'delta_{g}'] = les['delta_frac_dev'].get(g, np.full(n, np.nan))
            r['pass_qc'] = True
            rows.append(r)
    df = pd.concat(rows, ignore_index=True)
    return classify(df, 'mouse')


def load_fef_table(results_dir, groups=None, verbose=True):
    """One row per neuron from the FEF base fits + per-group lesions (fits/<probe>/GLM_base_results)."""
    import csv
    groups = groups or [g for v in MERGE['fef'].values() for g in v]
    fits = os.path.join(results_dir, 'fits')
    qc = {}
    rel = os.path.join(results_dir, 'WP1', 'task_relevance.csv')
    if os.path.exists(rel):
        for r in csv.DictReader(open(rel)):
            qc[(r['session'].replace('kendra_scrappy_', '') + '_' + r['probe'], int(r['unit']))] = r['pass_qc'] == 'True'
    rows = []
    for key in sorted(os.listdir(fits)):
        d = os.path.join(fits, key, 'GLM_base_results')
        full = _load_pkl(d, 'glm_base_full.pkl')
        if full is None:
            continue
        n = len(full['test_frac_dev'])
        r = pd.DataFrame({'species': 'fef', 'session': key.rsplit('_', 1)[0], 'animal': 'Y' if key.startswith('Ya_') else 'S',
                          'unit_key': key, 'neuron_idx': np.arange(n), 'test_frac_dev': full['test_frac_dev'],
                          'cv_frac_dev': full.get('cv_frac_dev', np.full(n, np.nan)),
                          'test_r2': full.get('test_trial_avg_r2', np.full(n, np.nan)),
                          'fde_ctx1': full['test_frac_dev_per_ctx'].get(1, np.full(n, np.nan)),
                          'fde_ctx2': full['test_frac_dev_per_ctx'].get(2, np.full(n, np.nan))})
        for g in groups:
            L = _load_pkl(d, f'glm_base_lesion_{g}.pkl')
            r[f'delta_{g}'] = L['delta_frac_dev'] if L is not None else np.nan
        r['pass_qc'] = [qc.get((key, int(u)), False) for u in r.neuron_idx]
        rows.append(r)
    df = pd.concat(rows, ignore_index=True)
    if verbose:
        print(f'  FEF: {df.unit_key.nunique()} probes, {len(df):,} neurons, {int(df.pass_qc.sum()):,} pass QC')
    return classify(df, 'fef')


def group_neurons(df, species, require_qc=True):
    """Boolean mask of the Figure-4 neuron group: responsive, (QC), and in the choice / direction class."""
    m = (df['neuron_class'] == CHOICE_CLASS[species]) & df['is_responsive']
    if require_qc and 'pass_qc' in df:
        m &= df['pass_qc'].astype(bool)
    return m.to_numpy()


# ── analysed population and neuron accounting ────────────────────────────────────────────────────────
# One rule, both species: a neuron enters Figures 3-5 if it is (1) a well-isolated unit, (2) task-responsive
# (FDE > RESP_THR) and, for the TI/TD analyses, (3) in the choice / direction lesion class and (4) has a finite
# snCCGP. Step (1) is modality-specific in implementation only: FEF units must pass spike-sorting QC
# (firing rate >= 0.1 Hz, amplitude cutoff <= 0.1, ISI-violation ratio <= 0.1; WP0.5); mouse ROIs were curated
# at segmentation, so every fitted ROI passes.
QC_REASON = {'mouse': 'ROI curation at segmentation (every fitted ROI passes)',
             'fef': 'spike-sorting QC: rate >= 0.1 Hz, amplitude cutoff <= 0.1, ISI-violation ratio <= 0.1'}


def analysed_units(df):
    """The per-neuron table restricted to well-isolated units (the population every Figure-3 count refers to)."""
    return df[df['pass_qc'].astype(bool)].copy() if 'pass_qc' in df else df.copy()


def accounting(df, species, n_histogram=None, n_no_snccgp=0):
    """Neuron accounting, one row per step, from the full per-neuron table (classify() output).
    n_histogram: neurons that entered the snCCGP histogram; n_no_snccgp: group neurons without a finite snCCGP."""
    q = df['pass_qc'].astype(bool) if 'pass_qc' in df else pd.Series(True, index=df.index)
    resp, cls = df['is_responsive'], df['neuron_class'] == CHOICE_CLASS[species]
    steps = [('fitted units', len(df), ''),
             ('well-isolated units', int(q.sum()), QC_REASON[species]),
             ('task-responsive', int((q & resp).sum()), f'FDE > {float(df["resp_threshold"].iloc[0]):g}'),
             (f'{CHOICE_CLASS[species]} lesion class', int((q & resp & cls).sum()), 'dominant merged lesion group, mixed margin applied')]
    if n_histogram is not None:
        steps.append(('finite snCCGP (enters histogram)', int(n_histogram), f'{int(n_no_snccgp)} without a finite snCCGP'))
    t = pd.DataFrame(steps, columns=['step', 'n', 'rule']); t.insert(0, 'species', species)
    t['dropped'] = (-t.n.diff()).fillna(0).astype(int)
    t['not_QC_gated_reference'] = [len(df), len(df), int(resp.sum()), int((resp & cls).sum())] + ([np.nan] if n_histogram is not None else [])
    return t


def assert_accounting(n_histogram, df, species, n_no_snccgp=0):
    """Guard: neurons in the snCCGP histogram == lesion-identified choice / direction neurons - documented exclusions."""
    n_class = int(group_neurons(df, species).sum())
    assert n_histogram == n_class - n_no_snccgp, (
        f'{species}: {n_histogram:,} neurons in the snCCGP histogram but {n_class:,} {CHOICE_CLASS[species]} neurons '
        f'- {n_no_snccgp} documented exclusions = {n_class - n_no_snccgp:,}')
    return n_class
