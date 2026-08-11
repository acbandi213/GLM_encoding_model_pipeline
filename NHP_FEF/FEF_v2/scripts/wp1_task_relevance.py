"""
WP1 step 2 — task-relevance criteria and the three-bin taxonomy.

Implements Noneman's four inclusion criteria exactly as registered in
THRESHOLDS.json -> task_relevance (adopted verbatim from their Methods lines
235-253, before any value here was computed). Nothing in this file chooses a
threshold.

The output is a per-unit table with a tuning flag PER TASK, which is what makes
the three-bin taxonomy possible:

    tuned in BOTH tasks  -> DGI is defined here, and only here (REMAPPING)
    tuned in ONE only    -> EXCLUSIVITY; counted, never dropped
    tuned in NEITHER     -> excluded

Registered in THRESHOLDS.json -> task_relevance.two_kinds_of_dependence: DGI
cannot see exclusivity, because a correlation needs variance in both arms, so
measuring dependence only on both-tuned units deletes an entire kind of
dependence. Both bins are reported, always.

Power matching is not optional here. Pursuit has 2.1x lower whole-trial rate and
loses 8.3% of its correct trials to recording truncation, so every one of the
four criteria has less power in pursuit than in saccade. The saccade arm is
therefore ALSO evaluated on a spike-count-matched subsample, and both the matched
and unmatched counts are reported.

    python scripts/wp1_task_relevance.py
"""

from __future__ import annotations

import csv
import glob
import json
import os
import sys

import numpy as np
from scipy.stats import wilcoxon

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fef import config as C          # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EPOCHDIR = os.path.join(C.RESULTS_DIR, 'epochs')
OUT_CSV = os.path.join(C.RESULTS_DIR, 'WP1', 'task_relevance.csv')
OUT_SUMMARY = os.path.join(ROOT, 'results', 'WP1_task_relevance_summary.csv')
QC_CSV = os.path.join(C.RESULTS_DIR, 'WP0.5', 'unit_qc.csv')

EPOCH_MS = 100.0        # all three response epochs are 100 ms wide


def load_thresholds():
    with open(os.path.join(ROOT, 'THRESHOLDS.json')) as fh:
        t = json.load(fh)['task_relevance']
    c = t['criteria']
    return dict(
        presence=c['presence']['value'],
        alpha_baseline=c['baseline_modulation']['alpha'],
        rate_floor=c['rate_floor_hz']['value'],
        alpha_tuning=c['direction_tuning']['alpha'],
        n_perm=c['direction_tuning']['n_permutations'],
        si_max=c['direction_tuning']['selectivity_index_max'],
        baseline_sd_max=t['cross_task_exclusion']['baseline_rate_diff_sd_max'],
    )


def selectivity_index(mu):
    """
    Noneman eq. 2, on the 2*theta harmonic.

    NOTE this is AXIAL (orientation) selectivity, not direction selectivity:
    e^(i2theta) maps theta and theta+180 to the same phase. Registered in
    THRESHOLDS.json -> task_relevance.known_subtlety. It is used here only for
    the SI < 1 outlier exclusion, which is what the paper uses it for; the
    tuning SIGNIFICANCE test below is on the best-minus-worst range and is
    direction-sensitive.

    mu: (n_dirs, n_units) mean rate per direction.
    """
    th = np.deg2rad(np.arange(0, 360, 45))
    num = np.abs((mu * np.exp(1j * 2 * th)[:, None]).sum(0))
    den = np.abs(mu).sum(0)
    return np.divide(num, den, out=np.full(den.shape, np.nan), where=den > 0)


def direction_tuning(counts, dirs, n_perm, alpha, rng):
    """
    Permutation test on the best-minus-worst range across the 8 directions.

    Returns (significant, observed_range, mean_per_direction).
    """
    u = np.unique(dirs)
    mu = np.stack([counts[dirs == k].mean(0) for k in u])       # (n_dirs, n_units)
    obs = mu.max(0) - mu.min(0)
    null = np.empty((n_perm, counts.shape[1]))
    for i in range(n_perm):
        gp = rng.permutation(dirs)
        m2 = np.stack([counts[gp == k].mean(0) for k in u])
        null[i] = m2.max(0) - m2.min(0)
    thresh = np.percentile(null, 100 * (1 - alpha), axis=0)
    return obs > thresh, obs, mu


def evaluate_epoch(counts, base, dirs, TH, rng, n_sub=None):
    """
    The four criteria for one epoch. `counts` and `base` are (n_trials, n_units)
    spike counts; `dirs` is the 0-7 direction index per trial.

    n_sub: if given, subsample this many trials (stratified by direction) before
    testing — the power-matching arm.
    """
    n_units = counts.shape[1]
    idx = np.arange(counts.shape[0])
    if n_sub is not None and n_sub < idx.size:
        # stratified by direction so the design stays balanced
        take = []
        per = max(1, n_sub // max(len(np.unique(dirs)), 1))
        for k in np.unique(dirs):
            ik = idx[dirs == k]
            take.append(rng.choice(ik, size=min(per, ik.size), replace=False))
        idx = np.concatenate(take)
    c, b, g = counts[idx], base[idx], dirs[idx]

    rate = c.mean(0) / (EPOCH_MS / 1e3)

    # (1) presence: fired at least once in >=90% of direction blocks.
    #     DEVIATION, registered: a block is one direction, not one full condition
    #     combination -- Monkey S has 80 condition cells against Monkey Y's 8.
    u = np.unique(g)
    fired = np.stack([(c[g == k].sum(0) > 0) for k in u])       # (n_dirs, n_units)
    presence = fired.mean(0)

    # (2) epoch vs 100 ms pre-target baseline, per trial, Wilcoxon signed-rank
    p_base = np.ones(n_units)
    d = c.astype(float) - b.astype(float)
    for j in range(n_units):
        dj = d[:, j]
        if np.any(dj != 0):
            try:
                p_base[j] = wilcoxon(dj, zero_method='wilcox').pvalue
            except ValueError:
                p_base[j] = 1.0

    # (3) >= 1 Hz for at least one direction
    mu_dir = np.stack([c[g == k].mean(0) for k in u]) / (EPOCH_MS / 1e3)
    best_dir_rate = mu_dir.max(0)

    # (4) direction tuning, permutation on best-minus-worst; plus SI < 1
    sig, obs, mu = direction_tuning(c, g, TH['n_perm'], TH['alpha_tuning'], rng)
    si = selectivity_index(mu)

    passes = ((presence >= TH['presence'])
              & (p_base < TH['alpha_baseline'])
              & (best_dir_rate >= TH['rate_floor'])
              & sig & (si < TH['si_max']))
    return dict(passes=passes, presence=presence, p_baseline=p_base,
                best_dir_rate=best_dir_rate, tuned=sig, si=si,
                rate=rate, n_trials=int(idx.size))


def main():
    TH = load_thresholds()
    print('thresholds (from THRESHOLDS.json, pre-registered):')
    for k, v in TH.items():
        print(f'   {k} = {v}')

    qc = {}
    if os.path.exists(QC_CSV):
        for r in csv.DictReader(open(QC_CSV)):
            qc[(r['session'], r['probe'], int(r['unit']))] = r['pass_qc'] == 'True'
        print(f'loaded QC flags for {len(qc):,} units')

    files = sorted(glob.glob(os.path.join(EPOCHDIR, '*.npz')))
    print(f'{len(files)} probe files\n')
    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)

    fields = ['session', 'monkey', 'probe', 'unit', 'pass_qc',
              'sac_pass', 'pur_pass', 'sac_tuned', 'pur_tuned',
              'sac_pass_matched', 'bin',
              'sac_rate_hz', 'pur_rate_hz', 'sac_si', 'pur_si',
              'sac_best_dir_hz', 'pur_best_dir_hz',
              'baseline_sd_diff', 'cross_task_excluded', 'depth_um']
    summary = []
    with open(OUT_CSV, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for fi, f in enumerate(files, 1):
            d = np.load(f, allow_pickle=True)
            sess = str(d['sess_name']); probe = str(d['probe']); mk = str(d['monkey'])
            rng = np.random.default_rng(0)
            ctx = d['trial_context']; kept = ~d['trial_truncated'].astype(bool)
            ang = d['trial_movement_direction']
            ok = kept & np.isfinite(ang)
            dirs = (np.round(ang / 45.0) % 8).astype(int)

            sac = ok & (ctx == C.CTX_SACCADE)
            pur = ok & (ctx == C.CTX_PURSUIT)
            if sac.sum() < 16 or pur.sum() < 16:
                print(f'[{fi:2d}/{len(files)}] {sess} {probe}: too few trials '
                      f'(sac {sac.sum()}, pur {pur.sum()}) -- skipped')
                continue

            cs, cp = d['counts_saccade'], d['counts_pursuit']
            cb = d['counts_baseline']
            n_units = int(d['n_units'])

            r_s = evaluate_epoch(cs[sac], cb[sac], dirs[sac], TH, rng)
            r_p = evaluate_epoch(cp[pur], cb[pur], dirs[pur], TH, rng)

            # POWER MATCHING: re-test saccade on a subsample carrying the same
            # total spike count as pursuit, so 'more saccade-tuned units' cannot
            # be a statistical-power artifact.
            tot_s = cs[sac].sum(); tot_p = cp[pur].sum()
            frac = min(1.0, float(tot_p) / max(float(tot_s), 1.0))
            n_sub = max(16, int(round(sac.sum() * frac)))
            r_sm = evaluate_epoch(cs[sac], cb[sac], dirs[sac], TH, rng, n_sub=n_sub)

            # cross-task baseline exclusion (>3 SD). Applied AFTER the truncation
            # gate, which is a known cause of exactly this signature.
            bs = cb[sac].mean(0) / (EPOCH_MS / 1e3)
            bp = cb[pur].mean(0) / (EPOCH_MS / 1e3)
            pooled_sd = np.sqrt((cb[sac].std(0) ** 2 + cb[pur].std(0) ** 2) / 2) \
                / (EPOCH_MS / 1e3)
            sd_diff = np.divide(np.abs(bs - bp), pooled_sd,
                                out=np.zeros_like(bs), where=pooled_sd > 0)
            excluded = sd_diff > TH['baseline_sd_max']

            depths = d['unit_depth_um']
            for j in range(n_units):
                sp, pp = bool(r_s['passes'][j]), bool(r_p['passes'][j])
                b = ('both' if sp and pp else
                     'saccade_only' if sp else
                     'pursuit_only' if pp else 'neither')
                w.writerow(dict(
                    session=sess, monkey=mk, probe=probe, unit=j,
                    pass_qc=qc.get((sess, probe, j), ''),
                    sac_pass=sp, pur_pass=pp,
                    sac_tuned=bool(r_s['tuned'][j]), pur_tuned=bool(r_p['tuned'][j]),
                    sac_pass_matched=bool(r_sm['passes'][j]), bin=b,
                    sac_rate_hz=round(float(r_s['rate'][j]), 3),
                    pur_rate_hz=round(float(r_p['rate'][j]), 3),
                    sac_si=round(float(r_s['si'][j]), 4),
                    pur_si=round(float(r_p['si'][j]), 4),
                    sac_best_dir_hz=round(float(r_s['best_dir_rate'][j]), 3),
                    pur_best_dir_hz=round(float(r_p['best_dir_rate'][j]), 3),
                    baseline_sd_diff=round(float(sd_diff[j]), 3),
                    cross_task_excluded=bool(excluded[j]),
                    depth_um=round(float(depths[j]), 1) if j < len(depths) else ''))

            q = np.array([qc.get((sess, probe, j), True) for j in range(n_units)])
            both = r_s['passes'] & r_p['passes']
            so = r_s['passes'] & ~r_p['passes']
            po = ~r_s['passes'] & r_p['passes']
            summary.append(dict(
                session=sess, monkey=mk, probe=probe, n_units=n_units,
                n_qc_pass=int(q.sum()),
                both=int((both & q).sum()), saccade_only=int((so & q).sum()),
                pursuit_only=int((po & q).sum()),
                neither=int((~(both | so | po) & q).sum()),
                sac_pass=int((r_s['passes'] & q).sum()),
                sac_pass_matched=int((r_sm['passes'] & q).sum()),
                pur_pass=int((r_p['passes'] & q).sum()),
                sac_trials=int(sac.sum()), pur_trials=int(pur.sum()),
                sac_trials_matched=r_sm['n_trials'],
                sac_rate_hz=round(float(np.median(r_s['rate'])), 2),
                pur_rate_hz=round(float(np.median(r_p['rate'])), 2),
                cross_task_excluded=int((excluded & q).sum())))
            s = summary[-1]
            print(f"[{fi:2d}/{len(files)}] {sess:22s} {probe:5s} "
                  f"qc {s['n_qc_pass']:5d}  both {s['both']:4d}  "
                  f"sac-only {s['saccade_only']:4d}  pur-only {s['pursuit_only']:4d}  "
                  f"neither {s['neither']:4d}   "
                  f"sac {s['sac_pass']:4d}->{s['sac_pass_matched']:4d} matched")

    with open(OUT_SUMMARY, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(summary[0]))
        w.writeheader(); w.writerows(summary)

    tot = lambda k: sum(s[k] for s in summary)                    # noqa: E731
    n_qc = tot('n_qc_pass')
    relevant = tot('both') + tot('saccade_only') + tot('pursuit_only')
    print(f'\n-- WP1 task relevance -------------------------------------')
    print(f'post-QC units          : {n_qc:,}')
    print(f'task-relevant (any)    : {relevant:,}  ({100*relevant/max(n_qc,1):.1f}%)')
    print(f"  paper: 11,411 -> 3,716 (32.6%); our prediction was ~3,900")
    print(f"tuned in BOTH tasks    : {tot('both'):,}")
    print(f"saccade only           : {tot('saccade_only'):,}")
    print(f"pursuit only           : {tot('pursuit_only'):,}")
    print(f"  EXCLUSIVITY total    : {tot('saccade_only')+tot('pursuit_only'):,} "
          f"({100*(tot('saccade_only')+tot('pursuit_only'))/max(relevant,1):.1f}% of relevant)")
    print(f"neither                : {tot('neither'):,}")
    print(f"\npower matching: saccade pass {tot('sac_pass'):,} -> "
          f"{tot('sac_pass_matched'):,} when spike-count-matched to pursuit "
          f"({tot('pur_pass'):,})")
    print(f"cross-task baseline excluded (>3 SD): {tot('cross_task_excluded'):,}")
    print(f'\nwrote {OUT_CSV}\nwrote {OUT_SUMMARY}')


if __name__ == '__main__':
    main()
