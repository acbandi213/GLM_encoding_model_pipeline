"""Item 1 — lesion profile along the snCCGP continuum.

For every choice-class (mouse) / direction-class (FEF) neuron with a finite all-trial snCCGP, the stored ΔFDE of each GLM
predictor group (full-model FDE minus the FDE of the model refitted without the group) is divided by the stored
full-model FDE: the lesion contribution share. Groups are summed into the simplified labels of LABELS.

    share_raw_<label>   sum of the raw ΔFDE of the label's groups / FDE          (kept in the CSV; can be negative)
    share_<label>       sum of the ΔFDE clipped at 0 per group / FDE             (plots and tests; the paper's rule for
                                                                                  merged classes, glm_classes.classify)

Nothing is refitted and no trial data are read: the table comes from store.neurons().
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from analysis.ti_td_profile.lib import paths as P, stats as ST, store

# simplified label -> GLM predictor groups. 'choice' is the paper's Choice / Direction lesion class.
LABELS = {
    'mouse': {'choice': ['choice_spatial', 'turn_onset'],
              'sensory': ['visual_stim', 'visual_context', 'audio_stim', 'audio_context'],      # the paper's Visual + Audio classes
              'stimulus': ['visual_stim', 'audio_stim'], 'stim_visual': ['visual_stim'], 'stim_audio': ['audio_stim'],
              'context': ['visual_context', 'audio_context'], 'context_visual': ['visual_context'], 'context_audio': ['audio_context'],
              'outcome': ['outcome'],
              'kinematics': ['velocity', 'position_only'], 'running': ['velocity'], 'position': ['position_only']},
    'fef': {'choice': ['direction_shared', 'direction_diff', 'sustained_direction', 'catchup_direction'],
            'direction_diff': ['direction_diff'],
            'stimulus': ['target'], 'target_class': ['target', 'stim_offset', 'jump'],
            'context': ['context'],
            'outcome': ['reward'],
            'kinematics': ['eye_position', 'eye_velocity'],
            'events': ['movement', 'go', 'catchup_saccade'],
            'other': ['sustained', 'delay', 'stim_offset', 'jump']},
}
MIN_STIM = 0.02                                                            # stimulus share needed to ask which modality carries it
PRIMARY = ['stimulus', 'context', 'outcome', 'kinematics']                 # one panel each
SECOND = {'mouse': ['stimulus', 'context', 'outcome', 'kinematics'],      # candidates for the second-largest share
          'fef': ['stimulus', 'context', 'outcome', 'kinematics', 'events', 'other']}
PRETTY = {'sensory': 'visual + audio', 'stimulus': 'stimulus', 'context': 'task / context', 'outcome': 'outcome', 'kinematics': 'kinematics',
          'events': 'events', 'other': 'other', 'none': 'none > 0', 'stim_visual': 'visual stimulus', 'stim_audio': 'auditory stimulus',
          'context_visual': 'visual context', 'context_audio': 'audio context', 'running': 'running', 'position': 'position',
          'direction_diff': 'direction × task', 'target_class': 'target class', 'choice': 'choice / direction'}


def shares(tag):
    """One row per group neuron with a finite all-trial snCCGP: FDE, raw ΔFDE per group, raw and clipped shares per label,
    the largest non-choice label ('second'), and whether the choice / direction share is the largest."""
    T = store.neurons(tag)
    T = T[np.isfinite(T.snCCGP)].reset_index(drop=True)
    out = T[['tag', 'sid', 'animal', 'col', 'snCCGP', 'sn_within', 'ti_td']].copy()
    out['fde'] = T.test_frac_dev.to_numpy()
    dcols = [c for c in T.columns if c.startswith('delta_')]
    for c in dcols:
        out[c] = T[c].to_numpy()
    for lab, groups in LABELS[tag].items():
        d = T[[f'delta_{g}' for g in groups]]
        out[f'share_raw_{lab}'] = d.sum(axis=1).to_numpy() / out.fde          # NaN groups (dropped for that animal) count as 0
        out[f'share_{lab}'] = d.clip(lower=0).sum(axis=1).to_numpy() / out.fde
        out[f'dfde_{lab}'] = d.clip(lower=0).sum(axis=1).to_numpy()            # not normalised (check against a compositional effect)
    S = out[[f'share_{k}' for k in SECOND[tag]]].to_numpy()
    out['second'] = np.where(S.max(1) > 0, np.array(SECOND[tag])[S.argmax(1)], 'none')
    out['choice_is_largest'] = out.share_choice.to_numpy() >= S.max(1)
    return out


def correlations(D, tag):
    """Within-session Spearman of snCCGP with every share (summary rows and the per-session table). The same correlation
    with the un-normalised ΔFDE (abs_*) and with the full-model FDE itself (label 'fde') are the checks against a purely
    compositional effect (a smaller choice share inflating every other share)."""
    rows, per = [], []
    for lab in LABELS[tag]:
        r, R = ST.spearman_summary(D, 'snCCGP', f'share_{lab}', label=PRETTY.get(lab, lab))
        a, _ = ST.spearman_summary(D, 'snCCGP', f'dfde_{lab}')
        r.update(abs_rho_mean=a['rho_mean'], abs_ci_lo=a['ci_lo'], abs_ci_hi=a['ci_hi'], abs_p=a['p'])
        rows.append(dict(tag=tag, label=lab, **r)); per.append(R.assign(tag=tag, label=lab))
    r, R = ST.spearman_summary(D, 'snCCGP', 'fde', label='full-model FDE')
    rows.append(dict(tag=tag, label='fde', **r)); per.append(R.assign(tag=tag, label='fde'))
    return pd.DataFrame(rows), pd.concat(per, ignore_index=True)


def ti_td_tests(D, tag):
    """Session means of every share for TI, Int and TD neurons, and the paired TD-vs-TI test across sessions."""
    rows, per = [], []
    for lab in LABELS[tag]:
        W = ST.class_means(D, f'share_{lab}')
        rows.append(dict(tag=tag, label=lab, mean_Int=W.Int.mean(), **ST.paired(W, 'TD', 'TI', f'{PRETTY.get(lab, lab)}: TD vs TI')))
        per.append(W.reset_index().assign(tag=tag, label=lab))
    return pd.DataFrame(rows), pd.concat(per, ignore_index=True)


def knees(D, tag):
    return pd.DataFrame([dict(tag=tag, label=lab, **ST.knee(D, 'snCCGP', f'share_{lab}', P.cuts(tag)[1])) for lab in PRIMARY])


def second_largest(D, tag):
    """Fraction of TI / Int / TD neurons whose largest non-choice share is each label (pooled neurons; per-session
    fractions are in the per-session table for the test of stimulus- and context-second fractions)."""
    cats = SECOND[tag] + ['none']
    F = (D.groupby('ti_td').second.value_counts(normalize=True).unstack(fill_value=0)
         .reindex(index=['TI', 'Int', 'TD'], columns=cats, fill_value=0))
    F.insert(0, 'n', D.groupby('ti_td').size().reindex(['TI', 'Int', 'TD']))
    per = []
    for c in cats:
        W = ST.class_means(D.assign(v=(D.second == c).astype(float)), 'v')
        per.append(dict(tag=tag, second=c, **ST.paired(W, 'TD', 'TI', f'second-largest is {PRETTY.get(c, c)}: TD vs TI')))
    return F.reset_index().assign(tag=tag), pd.DataFrame(per)


def modality(D):
    """Mouse only: is a neuron's stimulus share concentrated in one modality? Concentration = larger modality share /
    (visual + auditory share), for neurons with a positive stimulus share; 0.5 = evenly split, 1 = one modality only."""
    d = D[D.share_stimulus > MIN_STIM].copy()
    d['concentration'] = np.maximum(d.share_stim_visual, d.share_stim_audio) / d.share_stimulus
    d['visual_fraction'] = d.share_stim_visual / d.share_stimulus
    W = ST.class_means(d, 'concentration')
    Wv = ST.class_means(d, 'visual_fraction')
    summ = pd.DataFrame([dict(quantity=f'modality concentration (neurons with stimulus share > {MIN_STIM})', mean_Int=W.Int.mean(),
                              **ST.paired(W, 'TD', 'TI', 'concentration: TD vs TI')),
                         dict(quantity='visual fraction of the stimulus share', mean_Int=Wv.Int.mean(),
                              **ST.paired(Wv, 'TD', 'TI', 'visual fraction: TD vs TI'))])
    frac = d.groupby('ti_td').agg(n=('concentration', 'size'), frac_of_class=('concentration', 'size'),
                                  median_concentration=('concentration', 'median'),
                                  frac_one_modality_090=('concentration', lambda s: float((s >= .9).mean())),
                                  frac_visual_dominant=('visual_fraction', lambda s: float((s > .5).mean()))).reindex(['TI', 'Int', 'TD'])
    frac['frac_of_class'] = frac.n / D.groupby('ti_td').size().reindex(['TI', 'Int', 'TD'])
    return summ, frac.reset_index(), d
