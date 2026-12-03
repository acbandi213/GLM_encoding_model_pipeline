#!/usr/bin/env python
"""
split_coupling_analysis.py
==========================
Phase 4 analysis for the context-split coupling model (GLM_uni_coupling_split).

Question
--------
Fig. 4 claims context-invariant (CI) neurons couple to the population more
strongly than context-dependent (CD) neurons (Pearson r = -0.27 vs |CPI|). But
the coupling model fits ONE weight vector per neuron across both contexts, so a
neuron that REMAPS (active in both, inverted relation to the population in each)
has its +w and -w averaged toward zero — and group lasso, being retain-or-
discard, then drops the group outright. Such a neuron is CD by construction.
So "CD neurons couple less" may reduce to "we measured both axes with
stationary models".

The split model gives each neuron separate coupling weights per context on the
same pooled PCA basis. Shared coupling is the nested case w_vis = w_aud.

Gain definition
---------------
The nested per-context DeltaFDE, matching Fig. 4 exactly (cell 43,
plot_coupling_gain_vs_invariance, in analysis/notebooks/GLM_analyses_paper_figures.ipynb):

    gain = ((FDE_cpl_vis - FDE_base_vis) + (FDE_cpl_aud - FDE_base_aud)) / 2

with |CPI| and responsiveness (FDE > 0.1) taken from the BASE model. This route
reads only *_full.pkl (test_frac_dev_per_ctx) and needs no lesion files. The
canonical `network_pc` lesion route is NOT used: it cannot give a total coupling
gain here because lesion_all.pkl is a per-group collection, not a joint lesion
of all coupling groups, and prior work showed the two routes agree at r = 0.972.

Interpretation guardrails
-------------------------
* Absolute FDE/gain from the split model is NOT comparable to the shared model's
  (40 coupling columns vs 20, different penalty budget). Only the CI-vs-CD
  contrast WITHIN one fitting regime is interpretable.
* The published "CI-from-CI 0.087 / CD-from-CD 0.063" are NOT this quantity —
  they are diagonal blocks of the subpopulation LOO coupling matrix
  (GLM_all_ctx_cpl_subpop_results), a different model. The same-regime reference
  for the pooled route is CI 0.094 / CD 0.037 (reproduced here).
* Context is BLOCKED in time in these sessions (1-5 switches, ABAB), so
  context-specific coupling is a priori confusable with coupling that drifts
  over the session. --time-control reports the within-context across-block
  comparison where the block structure allows it.

Usage
-----
python analysis/split_coupling_analysis.py
python analysis/split_coupling_analysis.py --registry notebook   # the paper's 39
"""
import argparse
import os
import pickle
import sys

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, wilcoxon, mannwhitneyu

_HERE = os.path.dirname(os.path.abspath(__file__))
GLM_DIR = os.path.dirname(_HERE)
if GLM_DIR not in sys.path:
    sys.path.insert(0, GLM_DIR)

from core.session_pipeline import BASE_DATA_PATH
from config.session_registry import PPC_AVC

RESP_THRESHOLD   = 0.1
INVARIANT_THRESH = 0.1
CD_THRESH        = 0.8
MIXED_MARGIN     = 0.9

# Ported verbatim from GLM_analyses_paper_figures.ipynb cell 0 — do not reinvent.
MERGE_GROUPS = {
    'Kinematics': ['position_only', 'velocity'],
    'Audio':      ['audio_context', 'audio_stim'],
    'Visual':     ['visual_context', 'visual_stim'],
    'Choice':     ['choice_spatial', 'turn_onset'],
    'Outcome':    ['outcome'],
}
MERGE_ORDER = ['Kinematics', 'Audio', 'Visual', 'Choice', 'Outcome']

MODELS = {
    'base':   ('GLM_uni_results',                'glm_uni'),
    'shared': ('GLM_uni_coupling_results',       'glm_uni_cpl'),
    'split':  ('GLM_uni_coupling_split_results', 'glm_uni_cpl_split'),   # --mask context
    'sham':   ('GLM_uni_coupling_sham_results',  'glm_uni_cpl_sham'),    # --mask sham
    'time':   ('GLM_uni_coupling_time_results',  'glm_uni_cpl_time'),    # --mask time
}

# Variants that share the split model's structure (10 coupling groups, 40 columns,
# same penalty budget) and differ only in what the 1/2 labelling means.
SPLIT_VARIANTS = ['split', 'sham', 'time']

# The notebook's registry (cell 2) comments out KO-6-00/2026-04-06 -> 39 sessions,
# which reproduces the paper's n = 25,114 exactly. The code registry has 40.
NOTEBOOK_EXCLUDE = [('KO-6-00', '2026-04-06')]


def registry(which):
    reg = {m: list(d) for m, d in PPC_AVC.items()}
    if which == 'notebook':
        for m, d in NOTEBOOK_EXCLUDE:
            if m in reg and d in reg[m]:
                reg[m].remove(d)
    return reg


def load_model(reg, model_dir, prefix, need_lesion=False):
    """Per-neuron frame of FDE + per-context FDE (+ lesion deltas if asked)."""
    rows, missing = [], []
    for mouse, dates in reg.items():
        for date in dates:
            rd = os.path.join(BASE_DATA_PATH, mouse, date, model_dir)
            fp = os.path.join(rd, f'{prefix}_full.pkl')
            if not os.path.exists(fp):
                missing.append(f'{mouse}/{date}')
                continue
            with open(fp, 'rb') as f:
                full = pickle.load(f)
            n = len(full['test_frac_dev'])
            ctx = full['test_frac_dev_per_ctx']
            d = pd.DataFrame({
                'mouse_ID': [mouse] * n, 'date': [date] * n,
                'neuron_idx': np.arange(n),
                'test_frac_dev': full['test_frac_dev'],
                'frac_dev_visual': ctx.get(1, np.zeros(n)),
                'frac_dev_audio': ctx.get(2, np.zeros(n)),
            })
            if need_lesion:
                lp = os.path.join(rd, f'{prefix}_lesion_all.pkl')
                if os.path.exists(lp):
                    with open(lp, 'rb') as f:
                        les = pickle.load(f)
                    for g in les['groups']:
                        d[f'delta_fd_{g}'] = les['delta_frac_dev'].get(g, np.full(n, np.nan))
            rows.append(d)
    if not rows:
        raise SystemExit(f'  ✗ no results found for {model_dir}/{prefix}')
    df = pd.concat(rows, ignore_index=True)
    df['neuron_uid'] = (df['mouse_ID'] + '_' + df['date'] + '_n'
                        + df['neuron_idx'].astype(str))
    return df.set_index('neuron_uid'), missing


def classify(df_base):
    """
    Encoding class from the BASE model's lesion deltas — the paper's classifier
    (build_neuron_df, mixed_margin=0.9), merged to categories before picking the
    dominant one so that e.g. position+velocity don't fight and read as 'mixed'.
    Lesion the BASE model, not the coupling model.
    """
    cols = [c for c in df_base.columns if c.startswith('delta_fd_')]
    if not cols:
        df_base['merged_class'] = 'unclassified'
        return df_base
    raw = df_base[cols].clip(lower=0)
    merged = pd.DataFrame(index=df_base.index)
    for name, groups in MERGE_GROUPS.items():
        present = [f'delta_fd_{g}' for g in groups if f'delta_fd_{g}' in raw.columns]
        merged[name] = raw[present].sum(axis=1) if present else 0.0

    df_base['dominant_group'] = merged.idxmax(axis=1)
    df_base['dominant_delta'] = merged.max(axis=1)
    dm = merged.to_numpy().copy()
    dm[np.arange(len(dm)), merged.values.argmax(axis=1)] = 0.0
    df_base['runner_up_delta'] = dm.max(axis=1)
    with np.errstate(divide='ignore', invalid='ignore'):
        df_base['mixedness'] = np.where(df_base['dominant_delta'] > 0,
                                        df_base['runner_up_delta'] / df_base['dominant_delta'], 0.0)
    df_base['is_mixed'] = df_base['mixedness'] >= MIXED_MARGIN
    df_base['merged_class'] = np.where(
        ~df_base['is_responsive'] | (df_base['dominant_delta'] <= 0), 'unclassified',
        np.where(df_base['is_mixed'], 'mixed', df_base['dominant_group']))
    return df_base


def build(reg):
    base, miss_b = load_model(reg, *MODELS['base'], need_lesion=True)
    shared, miss_s = load_model(reg, *MODELS['shared'])

    # The controls may not exist yet (each mask is a separate ~29h sweep).
    loaded, missing = {'base': miss_b, 'shared': miss_s}, {}
    variants = {}
    for v in SPLIT_VARIANTS:
        try:
            variants[v], loaded[v] = load_model(reg, *MODELS[v])
        except SystemExit:
            print(f'  ⚠ variant {v!r} has no results yet — its panels will be skipped')

    if 'split' not in variants:
        raise SystemExit('  ✗ the context-split model (--mask context) has no results; '
                         'run models/unisensory/GLM_uni_coupling_split.py first.')

    idx = base.index.intersection(shared.index)
    for v in variants.values():
        idx = idx.intersection(v.index)
    base, shared = base.loc[idx], shared.loc[idx]
    variants = {k: v.loc[idx] for k, v in variants.items()}

    base['is_responsive'] = base['test_frac_dev'] > RESP_THRESHOLD
    base['vis_aud_ci'] = ((base['frac_dev_visual'] - base['frac_dev_audio']) /
                          (base['frac_dev_visual'] + base['frac_dev_audio'] + 1e-8))
    base = classify(base)

    d = pd.DataFrame(index=idx)
    for c in ('mouse_ID', 'date', 'neuron_idx', 'merged_class', 'is_responsive',
              'vis_aud_ci', 'test_frac_dev'):
        d[c] = base[c]
    d = d.rename(columns={'test_frac_dev': 'fde_base'})
    d['abs_cpi'] = d['vis_aud_ci'].abs()
    d['fde_shared'] = shared['test_frac_dev']

    models = {'shared': shared, **variants}
    for tag, m in models.items():
        d[f'fde_{tag}'] = m['test_frac_dev']
        for cn, col in (('vis', 'frac_dev_visual'), ('aud', 'frac_dev_audio')):
            d[f'gain_{tag}_{cn}'] = m[col].values - base[col].values
        # Fig-4 definition: mean of the two per-context deltas
        d[f'gain_{tag}'] = (d[f'gain_{tag}_vis'] + d[f'gain_{tag}_aud']) / 2
        # Panel 1: gain in each neuron's PREFERRED context.
        # CPI > 0 -> visual-preferring -> its visual-fit gain; CPI < 0 -> audio.
        # CI neurons (|CPI| < 0.1) have no meaningful preference -> mean of both.
        pref = np.where(d['vis_aud_ci'] >= 0, d[f'gain_{tag}_vis'], d[f'gain_{tag}_aud'])
        d[f'gain_{tag}_pref'] = np.where(d['abs_cpi'] < INVARIANT_THRESH,
                                         d[f'gain_{tag}'], pref)

    # ── csc: what each 1/2 labelling buys over the context-blind shared model ──
    for v in variants:
        d[f'csc_{v}'] = d[f'gain_{v}'] - d['gain_shared']
    # Back-compat name used by the notebook.
    d['context_specific_coupling'] = d['csc_split']

    # ── The controlled contrasts ──────────────────────────────────────────────
    # csc has a NEGATIVE, lambda-dependent null: the group-lasso penalty is
    # per-group, so 10 coupling groups cost ~2x what 5 do for the same function,
    # and the model under-fits rather than pay. csc_sham measures that null on the
    # same data with a meaningless labelling, so subtracting it cancels the
    # handicap and leaves only what the labelling actually encodes.
    if 'sham' in variants:
        d['context_effect'] = d['csc_split'] - d['csc_sham']
        if 'time' in variants:
            # Sessions are context-BLOCKED (ABAB), so context is partly confounded
            # with time. If time_effect ~ context_effect, "context-specific
            # coupling" is really non-stationarity.
            d['time_effect'] = d['csc_time'] - d['csc_sham']
    return d, loaded, list(variants)


def stats_block(d, variants):
    r = d[d['is_responsive']].copy()
    ci = r['abs_cpi'] < INVARIANT_THRESH
    cd = r['abs_cpi'] >= CD_THRESH
    out = {'n_resp': int(len(r)), 'n_ci': int(ci.sum()), 'n_cd': int(cd.sum()),
           'n_sessions': int(r.groupby(['mouse_ID', 'date']).ngroups)}

    for tag in ['shared'] + list(variants):
        for suf in ('', '_pref'):
            rr, pp = pearsonr(r['abs_cpi'], r[f'gain_{tag}{suf}'])
            out[f'r_{tag}{suf}'] = rr
            out[f'p_{tag}{suf}'] = pp
        out[f'ci_{tag}'] = r.loc[ci, f'gain_{tag}'].mean()
        out[f'cd_{tag}'] = r.loc[cd, f'gain_{tag}'].mean()
        out[f'ci_{tag}_sem'] = r.loc[ci, f'gain_{tag}'].sem()
        out[f'cd_{tag}_sem'] = r.loc[cd, f'gain_{tag}'].sem()
        out[f'gap_{tag}'] = out[f'ci_{tag}'] - out[f'cd_{tag}']
        u, pu = mannwhitneyu(r.loc[ci, f'gain_{tag}'], r.loc[cd, f'gain_{tag}'],
                             alternative='two-sided')
        out[f'gap_{tag}_p'] = pu

    rr, pp = pearsonr(r['abs_cpi'], r['context_specific_coupling'])
    out['r_csc'], out['p_csc'] = rr, pp
    out['csc_ci'] = r.loc[ci, 'context_specific_coupling'].mean()
    out['csc_cd'] = r.loc[cd, 'context_specific_coupling'].mean()

    # ── The controlled contrasts (the whole point of the sham/time variants) ──
    for eff in ('context_effect', 'time_effect'):
        if eff not in r.columns:
            continue
        out[f'{eff}_mean'] = r[eff].mean()
        out[f'{eff}_sem'] = r[eff].sem()
        out[f'{eff}_ci'] = r.loc[ci, eff].mean()
        out[f'{eff}_cd'] = r.loc[cd, eff].mean()
        out[f'{eff}_r'], out[f'{eff}_p'] = pearsonr(r['abs_cpi'], r[eff])
        # Gap CLOSURE is the DIFFERENTIAL (ce_cd - ce_ci)/gap, NOT ce_cd/gap: the CI>CD gap is a
        # difference and the effect raises BOTH endpoints, so ce_cd/gap would overstate closure by
        # crediting the CI uplift as zero.
        gap_sh = out['ci_shared'] - out['cd_shared']
        out[f'{eff}_gap_closure'] = (out[f'{eff}_cd'] - out[f'{eff}_ci']) / gap_sh if gap_sh else np.nan
        # Is it different from zero at the session level? (paper's paired convention)
        s = r.groupby(['mouse_ID', 'date'])[eff].mean().dropna()
        if len(s) > 5:
            out[f'{eff}_p_vs0'] = wilcoxon(s)[1]
            out[f'{eff}_n_sess'] = len(s)
    # Is the context effect bigger than the time effect? If not, "context-specific
    # coupling" is really non-stationarity (sessions are context-BLOCKED).
    if {'context_effect', 'time_effect'} <= set(r.columns):
        s = r.groupby(['mouse_ID', 'date'])[['context_effect', 'time_effect']].mean().dropna()
        if len(s) > 5:
            out['ctx_vs_time_p'] = wilcoxon(s['context_effect'], s['time_effect'])[1]
            out['ctx_vs_time_n'] = len(s)

    # Paired session-level (the paper's convention for paired comparisons).
    # Built by differencing two groupbys rather than groupby.apply — apply's
    # include_groups kwarg needs pandas >= 2.2 and this env has 2.0.3.
    keys, cols = ['mouse_ID', 'date'], ['gain_shared', 'gain_split']
    ci_s = r[r['abs_cpi'] < INVARIANT_THRESH].groupby(keys)[cols].mean()
    cd_s = r[r['abs_cpi'] >= CD_THRESH].groupby(keys)[cols].mean()
    sess = (ci_s - cd_s).dropna().rename(columns={'gain_shared': 'gap_shared',
                                                  'gain_split': 'gap_split'})
    out['n_sess_paired'] = len(sess)
    if len(sess) > 5:
        w, pw = wilcoxon(sess['gap_shared'], sess['gap_split'])
        out['gap_shared_vs_split_p'] = pw
    out['sess_gap_shared'] = sess['gap_shared'].mean()
    out['sess_gap_split'] = sess['gap_split'].mean()
    return out, r


def by_class(r):
    rows = []
    for cls in MERGE_ORDER + ['mixed']:
        s = r[r['merged_class'] == cls]
        if len(s) < 20:
            continue
        ci = s['abs_cpi'] < INVARIANT_THRESH
        cd = s['abs_cpi'] >= CD_THRESH
        row = dict(cls=cls, n=len(s), n_ci=int(ci.sum()), n_cd=int(cd.sum()))
        for tag in ('shared', 'split'):
            row[f'r_{tag}'] = pearsonr(s['abs_cpi'], s[f'gain_{tag}'])[0]
            row[f'ci_{tag}'] = s.loc[ci, f'gain_{tag}'].mean() if ci.sum() else np.nan
            row[f'cd_{tag}'] = s.loc[cd, f'gain_{tag}'].mean() if cd.sum() else np.nan
        row['csc'] = s['context_specific_coupling'].mean()
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--registry', choices=['full', 'notebook'], default='full',
                    help="'notebook' drops KO-6-00/2026-04-06 -> the paper's 39 sessions")
    ap.add_argument('--out', default=os.path.join(GLM_DIR, 'analysis', 'split_coupling'))
    args = ap.parse_args()

    if not os.path.isdir(BASE_DATA_PATH):
        raise SystemExit(f'  ✗ results drive not mounted: {BASE_DATA_PATH}')

    reg = registry(args.registry)
    d, missing, variants = build(reg)
    for k, v in missing.items():
        if v:
            print(f'  ⚠ {k}: {len(v)} sessions missing — {v}')

    st, r = stats_block(d, variants)
    cls = by_class(r)

    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    d.to_csv(args.out + '_neurons.csv')
    cls.to_csv(args.out + '_by_class.csv', index=False)

    print('=' * 78)
    print(f'SPLIT COUPLING — {st["n_sessions"]} sessions | {st["n_resp"]:,} responsive '
          f'| CI {st["n_ci"]:,} | CD {st["n_cd"]:,}')
    print('=' * 78)
    print(f'\n  PANEL 1 — gain in PREFERRED context vs |CPI|  (the decisive number)')
    print(f'    shared: r = {st["r_shared_pref"]:+.4f}  p = {st["p_shared_pref"]:.2e}')
    print(f'    SPLIT : r = {st["r_split_pref"]:+.4f}  p = {st["p_split_pref"]:.2e}')
    print(f'    (mean-of-contexts route: shared {st["r_shared"]:+.4f} | split {st["r_split"]:+.4f})')
    print(f'    published pooled route r = -0.27')
    print(f'\n  PANEL 2 — context_specific_coupling (split-shared) vs |CPI|')
    print(f'    r = {st["r_csc"]:+.4f}  p = {st["p_csc"]:.2e}   '
          f'CI mean {st["csc_ci"]:+.4f} | CD mean {st["csc_cd"]:+.4f}')
    print(f'\n  PANEL 3 — CI vs CD gain, mean +- sem  (same-regime contrast only)')
    for tag in ['shared'] + list(variants):
        print(f'    {tag:6s}: CI {st[f"ci_{tag}"]:+.4f}+-{st[f"ci_{tag}_sem"]:.4f} | '
              f'CD {st[f"cd_{tag}"]:+.4f}+-{st[f"cd_{tag}_sem"]:.4f} | '
              f'gap {st[f"gap_{tag}"]:+.4f} (MWU p={st[f"gap_{tag}_p"]:.2e})')
    if 'gap_shared_vs_split_p' in st:
        print(f'    session-level gap (n={st["n_sess_paired"]}): shared {st["sess_gap_shared"]:+.4f} '
              f'vs split {st["sess_gap_split"]:+.4f}  Wilcoxon p={st["gap_shared_vs_split_p"]:.2e}')
    print(f'\n  PANEL 4 — by encoding class (base-model lesion classifier)')
    print(cls.to_string(index=False))

    # ── PANEL 5 — the controlled contrasts ───────────────────────────────────
    print('\n' + '=' * 78)
    print('  PANEL 5 — CONTROLLED CONTRASTS  (read these, not raw csc)')
    print('=' * 78)
    if 'context_effect' not in d.columns:
        print('  sham variant not available — raw csc is NOT interpretable on its own.')
        print('  The group-lasso penalty gives (split - shared) a negative, lambda-')
        print('  dependent null (~-0.015 on the pilot). Run --mask sham to measure it.')
    else:
        print(f'  raw csc      (split - shared)        : {st["csc_ci"]:+.4f} CI | '
              f'{st["csc_cd"]:+.4f} CD    <- NOT interpretable: includes the penalty handicap')
        print(f'  sham csc     (penalty handicap only) : '
              f'{r.loc[r["abs_cpi"]<INVARIANT_THRESH,"csc_sham"].mean():+.4f} CI | '
              f'{r.loc[r["abs_cpi"]>=CD_THRESH,"csc_sham"].mean():+.4f} CD')
        print(f'\n  CONTEXT EFFECT (csc_split - csc_sham) : '
              f'{st["context_effect_mean"]:+.4f} +- {st["context_effect_sem"]:.4f}'
              + (f'  (session-level p vs 0 = {st["context_effect_p_vs0"]:.2e}, '
                 f'n={st["context_effect_n_sess"]})' if 'context_effect_p_vs0' in st else ''))
        print(f'    CI {st["context_effect_ci"]:+.4f} | CD {st["context_effect_cd"]:+.4f} | '
              f'vs |CPI|: r={st["context_effect_r"]:+.3f} p={st["context_effect_p"]:.2e}')
        print(f'    => closes {100*st["context_effect_gap_closure"]:.1f}% of the CI>CD gap '
              f'(differential (ce_cd - ce_ci)/gap; ce_cd/gap alone = '
              f'{100*st["context_effect_cd"]/(st["ci_shared"]-st["cd_shared"]):.1f}% overstates it)')
        if 'time_effect_mean' in st:
            print(f'\n  TIME EFFECT   (csc_time  - csc_sham) : '
                  f'{st["time_effect_mean"]:+.4f} +- {st["time_effect_sem"]:.4f}'
                  + (f'  (session-level p vs 0 = {st["time_effect_p_vs0"]:.2e})'
                     if 'time_effect_p_vs0' in st else ''))
            print(f'    CI {st["time_effect_ci"]:+.4f} | CD {st["time_effect_cd"]:+.4f} | '
                  f'vs |CPI|: r={st["time_effect_r"]:+.3f} p={st["time_effect_p"]:.2e}')
            if 'ctx_vs_time_p' in st:
                print(f'\n  context vs time (paired, session-level, n={st["ctx_vs_time_n"]}): '
                      f'Wilcoxon p={st["ctx_vs_time_p"]:.2e}')
            print('\n  READING:')
            print('    context_effect ~ 0            -> no context-specific coupling; Fig.4 survives')
            print('    context_effect > 0, > time    -> CD neurons couple DIFFERENTLY per context')
            print('    context_effect ~ time_effect  -> it is NON-STATIONARITY, not context')
            print('                                     (sessions are context-BLOCKED, ABAB)')
    print(f'\n  wrote {args.out}_neurons.csv  and  {args.out}_by_class.csv')
    return d, st, cls


if __name__ == '__main__':
    main()
