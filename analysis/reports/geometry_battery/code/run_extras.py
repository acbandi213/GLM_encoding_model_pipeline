"""Remaining Phase 1-3 items:
  (1) CD alignment  - cos sim between the choice coding direction in the visual and
      audio contexts, population and by subpopulation (Prompt A question 6).
      Coding direction formula ported from Figure_2 CodingDirectionAnalyzer.
  (2) Per-encoding-class CI vs CD CCGP gap.
  (3) Intermediate units, n- and FDE-matched against CI and CD.
"""
import os, sys, pickle, warnings
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
from joblib import Parallel, delayed

warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from geometry import balanced_dichotomies, ccgp_dichotomy, decode_dichotomy_cv, parallelism_score

N_DRAWS = 20
MIN_N = 15


def coding_direction(X, y):
    """Fig-2 convention: (mu1 - mu0)/sqrt(var0+var1), then L1-normalised."""
    a, b = X[y == 0], X[y == 1]
    if len(a) < 3 or len(b) < 3:
        return None
    cd = (b.mean(0) - a.mean(0)) / np.sqrt(a.var(0) + b.var(0) + 1e-12)
    s = np.abs(cd).sum()
    return cd / s if s > 0 else None


def cos(u, v):
    nu, nv = np.linalg.norm(u), np.linalg.norm(v)
    return float(u @ v / (nu * nv)) if nu > 0 and nv > 0 else np.nan


def session_extras(sid, s):
    rng = np.random.default_rng(abs(hash(sid)) % 2**32)
    neu = s['neurons']
    r = neu[neu['is_responsive']].reset_index(drop=True)
    pos = np.arange(len(r))
    cpi = r['vis_aud_ci'].abs().to_numpy()
    fde = r['test_frac_dev'].to_numpy()
    cls = r['neuron_class'].to_numpy()
    is_ci, is_cd = cpi < 0.1, cpi >= 0.8
    is_int = ~is_ci & ~is_cd
    resp = neu['is_responsive'].to_numpy()
    t = s['trials']
    rows = []

    # ── (1) CD alignment, correct trials, n-matched across subpopulations ──
    n_match = min(is_ci.sum(), is_cd.sum(), is_int.sum())
    for epoch in ['stim', 'choice']:
        E = s['epochs'][epoch][:, resp]
        m1 = ((t['context'] == 1) & (t['oc'] == 1)).to_numpy()
        m2 = ((t['context'] == 2) & (t['oc'] == 1)).to_numpy()
        y1 = (t.loc[m1, 'ch'] == 1).astype(int).to_numpy()
        y2 = (t.loc[m2, 'ch'] == 1).astype(int).to_numpy()
        groups = {'all': pos, 'CI': pos[is_ci], 'CD': pos[is_cd], 'INT': pos[is_int]}
        for name, pool in groups.items():
            if len(pool) < MIN_N:
                continue
            for d in range(N_DRAWS if name != 'all' else 1):
                cols = rng.choice(pool, n_match, replace=False) if (
                    name != 'all' and n_match >= MIN_N) else pool
                c1 = coding_direction(E[m1][:, cols], y1)
                c2 = coding_direction(E[m2][:, cols], y2)
                if c1 is None or c2 is None:
                    continue
                rows.append(dict(kind='cd_align', sid=sid, epoch=epoch, subpop=name,
                                 draw=d, n_neurons=len(cols), value=cos(c1, c2)))

    # ── (2) per-encoding-class CI vs CD ────────────────────────────────────
    levels = [(c, ch, pc) for c in (1, 2) for ch in (-1, 1) for pc in (-1, 1)]
    lut = {lv: i for i, lv in enumerate(levels)}
    keys = list(zip(t['context'], t['ch'], t['pc']))
    cond = np.array([lut[k] for k in keys])
    if len(np.unique(cond)) < 8:
        return rows
    counts = np.bincount(cond, minlength=8)
    if counts.min() < 4:
        return rows
    keep = np.concatenate([rng.choice(np.flatnonzero(cond == c), counts.min(), replace=False)
                           for c in range(8)])
    cond_b = cond[keep]
    A_ch = [lut[lv] for lv in levels if lv[1] == -1]
    B_ch = [lut[lv] for lv in levels if lv[1] == 1]
    dichs = balanced_dichotomies(range(8))

    for epoch in ['stim', 'choice']:
        E = s['epochs'][epoch][:, resp][keep]
        for cl in ['Choice', 'Kinematics', 'Outcome', 'Mixed']:
            inc = cls == cl
            a, b = pos[is_ci & inc], pos[is_cd & inc]
            n = min(len(a), len(b))
            if n < MIN_N:
                continue
            for d in range(min(N_DRAWS, 8)):
                for nm, pool in [('CI', a), ('CD', b)]:
                    cols = rng.choice(pool, n, replace=False)
                    rows.append(dict(kind='by_class', sid=sid, epoch=epoch,
                                     subpop=nm, cls=cl, draw=d, n_neurons=n,
                                     ccgp_choice=ccgp_dichotomy(E[:, cols], cond_b, A_ch, B_ch),
                                     sd=float(np.nanmean([decode_dichotomy_cv(E[:, cols], cond_b, x, y)
                                                          for x, y in dichs]))))
        # ── (3) intermediate, n+FDE matched vs CI and vs CD ────────────────
        for ref_mask, ref_name in [(is_ci, 'CI'), (is_cd, 'CD')]:
            both = np.concatenate([pos[ref_mask], pos[is_int]])
            if len(both) < 20:
                continue
            edges = np.quantile(fde[both], np.linspace(0, 1, 11)); edges[-1] += 1e-9
            bins = np.digitize(fde, edges) - 1
            for d in range(min(N_DRAWS, 8)):
                sel_r, sel_i = [], []
                for bn in range(10):
                    x, y = pos[ref_mask & (bins == bn)], pos[is_int & (bins == bn)]
                    k = min(len(x), len(y))
                    if k:
                        sel_r.append(rng.choice(x, k, replace=False))
                        sel_i.append(rng.choice(y, k, replace=False))
                if not sel_r or sum(len(z) for z in sel_r) < MIN_N:
                    continue
                for nm, cols in [(ref_name, np.concatenate(sel_r)), ('INT', np.concatenate(sel_i))]:
                    rows.append(dict(kind=f'int_vs_{ref_name}', sid=sid, epoch=epoch,
                                     subpop=nm, draw=d, n_neurons=len(cols),
                                     ccgp_choice=ccgp_dichotomy(E[:, cols], cond_b, A_ch, B_ch),
                                     sd=float(np.nanmean([decode_dichotomy_cv(E[:, cols], cond_b, x, y)
                                                          for x, y in dichs]))))
    return rows


def main():
    cache = pickle.load(open(os.path.join(HERE, 'epoch_cache.pkl'), 'rb'))
    out = Parallel(n_jobs=20, verbose=5)(delayed(session_extras)(sid, s)
                                         for sid, s in cache.items())
    df = pd.DataFrame([r for rs in out for r in rs])
    df.to_csv(os.path.join(HERE, 'battery_extras.csv'), index=False)
    print(f'{len(df):,} rows')

    # ── report ────────────────────────────────────────────────────────────
    al = df[df.kind == 'cd_align'].groupby(['sid', 'epoch', 'subpop'])['value'].mean().reset_index()
    print('\n' + '=' * 70)
    print('CD ALIGNMENT  cos(CD_choice,visual , CD_choice,audio)   [n-matched]')
    print('=' * 70)
    print(al.groupby(['epoch', 'subpop'])['value'].agg(['mean', 'sem', 'count']).to_string(float_format='%.4f'))
    for ep in ['stim', 'choice']:
        w = al[al.epoch == ep].pivot(index='sid', columns='subpop', values='value').dropna()
        if {'CI', 'CD'} <= set(w.columns):
            print(f"  {ep}: CI vs CD  Wilcoxon p={wilcoxon(w['CI'], w['CD']).pvalue:.3g}  "
                  f"(CI>CD in {(w['CI']>w['CD']).mean()*100:.0f}% of {len(w)} sessions)")

    print('\n' + '=' * 70)
    print('PER-ENCODING-CLASS  CI vs CD  (n-matched within class)')
    print('=' * 70)
    bc = df[df.kind == 'by_class'].groupby(['sid', 'epoch', 'cls', 'subpop'])[
        ['ccgp_choice', 'sd', 'n_neurons']].mean().reset_index()
    for ep in ['stim', 'choice']:
        print(f'\n--- {ep} ---')
        for cl, g in bc[bc.epoch == ep].groupby('cls'):
            w = g.pivot(index='sid', columns='subpop', values='ccgp_choice').dropna()
            ws = g.pivot(index='sid', columns='subpop', values='sd').dropna()
            if len(w) < 5:
                print(f'  {cl:11s} n={len(w)} sessions — too few'); continue
            p = wilcoxon(w['CI'], w['CD']).pvalue
            ps = wilcoxon(ws['CI'], ws['CD']).pvalue
            print(f'  {cl:11s} n={len(w):2d}  CCGP CI={w["CI"].mean():.3f} CD={w["CD"].mean():.3f} '
                  f'd={w["CI"].mean()-w["CD"].mean():+.3f} p={p:.3g}  |  '
                  f'SD CI={ws["CI"].mean():.3f} CD={ws["CD"].mean():.3f} '
                  f'd={ws["CI"].mean()-ws["CD"].mean():+.3f} p={ps:.3g}')

    print('\n' + '=' * 70)
    print('INTERMEDIATE UNITS  (n + FDE matched against CI and against CD)')
    print('=' * 70)
    for ref in ['CI', 'CD']:
        iv = df[df.kind == f'int_vs_{ref}'].groupby(['sid', 'epoch', 'subpop'])[
            ['ccgp_choice', 'sd']].mean().reset_index()
        for ep in ['stim', 'choice']:
            g = iv[iv.epoch == ep]
            for meas in ['ccgp_choice', 'sd']:
                w = g.pivot(index='sid', columns='subpop', values=meas).dropna()
                if len(w) < 5 or 'INT' not in w or ref not in w:
                    continue
                p = wilcoxon(w['INT'], w[ref]).pvalue
                print(f'  {ep:6s} {meas:12s} INT={w["INT"].mean():.4f} vs {ref}={w[ref].mean():.4f} '
                      f'd={w["INT"].mean()-w[ref].mean():+.4f} p={p:.3g} (n={len(w)})')


if __name__ == '__main__':
    main()
