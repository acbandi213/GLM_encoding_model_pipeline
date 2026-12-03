"""
aggregate.py
============
Discover and pool the per-session outputs of the FEF pipeline across ALL
sessions in the results tree, and report the session-level statistics that make
Figure 4 meaningful (the mouse notebook pools ~40 sessions; this does the same
for however many FEF sessions have been fit).

Nothing here refits — it only reads the CSVs / pkls that `run_session` and
`run_coupling` already wrote, so it is cheap to re-run after adding sessions.

    from nhp import aggregate as agg
    reg   = agg.build_registry()                 # [{monkey, session, hemisphere, ...}]
    cpi   = agg.load_master_cpi()                # pooled per-neuron CPI table
    coup  = agg.load_master_coupling()           # pooled per-neuron coupling table
    agg.report_cpi(cpi)
    agg.report_coupling_slope(coup)              # per-hemi + pooled + session-level
"""

from __future__ import annotations

import glob
import os
import sys

import numpy as np
import pandas as pd

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

from . import config as C          # noqa: E402
from . import cpi as cpi_mod       # noqa: E402
from . import coupling as cp_mod   # noqa: E402


# ---------------------------------------------------------------------------
# Discovery
# ---------------------------------------------------------------------------
def build_registry(results_dir=None):
    """
    Scan the results tree for every fitted (monkey, session, hemisphere).

    A probe directory is `results/{monkey}/{session}_{hemi}/`; it counts as
    fitted once it holds a `cpi_units.csv`. Returns a list of dicts, one per
    probe, sorted by (monkey, session, hemisphere) — the FEF analogue of the
    mouse `PPC_AVC` registry, built automatically instead of hand-listed.
    """
    root = C.RESULTS_DIR if results_dir is None else results_dir
    reg = []
    for cpi_csv in sorted(glob.glob(os.path.join(root, '*', '*_*', 'cpi_units.csv'))):
        probe_dir = os.path.dirname(cpi_csv)
        monkey = os.path.basename(os.path.dirname(probe_dir))
        session, hemi = os.path.basename(probe_dir).rsplit('_', 1)
        reg.append(dict(monkey=monkey, session=session, hemisphere=hemi,
                        date=f'{session}_{hemi}', dir=probe_dir))
    return reg


def _sessions_with(master_glob, results_dir=None):
    root = C.RESULTS_DIR if results_dir is None else results_dir
    return sorted(glob.glob(os.path.join(root, '*', master_glob)))


# ---------------------------------------------------------------------------
# Pooled tables
# ---------------------------------------------------------------------------
def load_master_cpi(results_dir=None):
    """Concatenate every per-hemisphere `cpi_units.csv` into one table."""
    reg = build_registry(results_dir)
    frames = []
    for r in reg:
        df = pd.read_csv(os.path.join(r['dir'], 'cpi_units.csv'))
        # session/monkey/hemisphere are already columns in the unit table, but
        # re-stamp defensively so pooling is unambiguous.
        df['monkey'] = r['monkey']; df['session'] = r['session']
        df['hemisphere'] = r['hemisphere']
        frames.append(df)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def load_master_coupling(results_dir=None):
    """Concatenate every session-level `{sess}_coupling.csv` into one table.

    Adds `monkey` / `session` columns (parsed from the path) so a pooled table
    can be grouped by session for session-level statistics.
    """
    root = C.RESULTS_DIR if results_dir is None else results_dir
    frames = []
    for f in _sessions_with('*_coupling.csv', results_dir):
        monkey = os.path.basename(os.path.dirname(f))
        session = os.path.basename(f).replace('_coupling.csv', '')
        df = pd.read_csv(f)
        df['monkey'] = monkey; df['session'] = session
        frames.append(df)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


# ---------------------------------------------------------------------------
# Reports
# ---------------------------------------------------------------------------
def report_cpi(master):
    """Per-session/hemisphere and pooled CPI breakdown."""
    if master.empty:
        print('no CPI data'); return
    print(f'\n{"#" * 70}\nPOOLED CPI  ({master["session"].nunique()} sessions, '
          f'{master.groupby(["session", "hemisphere"]).ngroups} probes)\n{"#" * 70}')
    for (sess, hemi), g in master.groupby(['session', 'hemisphere']):
        r = g[g['responsive']]
        med = f'{r["abs_cpi"].median():.3f}' if len(r) else 'n/a'
        print(f'  {sess} {hemi}: {len(g):4d} units | {len(r):4d} gated | '
              f'|CPI| med {med}')
    cpi_mod.summarise(master, label='(all sessions pooled)')


def report_coupling_slope(master, seed=0, make_fig=False, fig_path=None):
    """
    The mouse §2.2 test pooled across sessions: |CPI| vs coupling ΔFDE slope.

    Prints per-hemisphere and pooled Pearson/Spearman/partial-r on `seed`, plus
    the SESSION-LEVEL slope (per-session Pearson r, then mean ± SEM across
    sessions) — the statistic the single-session figure could not provide.
    """
    if master.empty:
        print('no coupling data'); return {}
    from scipy.stats import pearsonr, spearmanr
    m = master[master['seed'] == seed].copy()
    print(f'\n{"#" * 70}\nPOOLED COUPLING SLOPE  (seed {seed}, '
          f'{m["session"].nunique()} sessions)\n{"#" * 70}')

    out = {}
    for name, sub in ([('pooled', m)] +
                      [(h, m[m['hemisphere'] == h]) for h in sorted(m['hemisphere'].unique())]):
        out[name] = cp_mod.slope_report(sub, label=name)

    # Session-level slope: one r per session, then mean ± SEM (mouse-style).
    per_sess = []
    for (sess, hemi), g in m.groupby(['session', 'hemisphere']):
        gr = g[g['responsive']]
        if len(gr) >= 6:
            r, _ = pearsonr(gr['abs_cpi'], gr['gain'])
            per_sess.append(dict(session=sess, hemisphere=hemi, n=len(gr), r=r))
    ps = pd.DataFrame(per_sess)
    if len(ps) >= 2:
        print(f'\nSESSION-LEVEL slope (n={len(ps)} probes with >=6 gated):')
        print(f'  mean Pearson r = {ps["r"].mean():+.3f} ± {ps["r"].sem():.3f} '
              f'(SEM)   range [{ps["r"].min():+.3f}, {ps["r"].max():+.3f}]')
        from scipy.stats import wilcoxon
        try:
            _, pw = wilcoxon(ps['r'])
            print(f'  Wilcoxon r vs 0: p={pw:.3g}  '
                  f'({(ps["r"] < 0).sum()}/{len(ps)} negative)')
        except Exception:
            pass
    out['session_level'] = ps

    if make_fig:
        _plot_pooled_slope(m, ps, fig_path)
    return out


def _plot_pooled_slope(m, per_sess, fig_path=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from scipy.stats import pearsonr
    g = m[m['responsive']]
    a, d = g['abs_cpi'].to_numpy(), g['gain'].to_numpy()
    fig, ax = plt.subplots(figsize=(2.2, 1.5), dpi=800)
    bins = np.linspace(0, 1, 11)
    idx = np.clip(np.digitize(a, bins) - 1, 0, 9)
    xs, ms, es = [], [], []
    for b in range(10):
        mm = idx == b
        if mm.sum():
            xs.append((bins[b] + bins[b + 1]) / 2); ms.append(d[mm].mean())
            es.append(d[mm].std() / np.sqrt(mm.sum()) if mm.sum() > 1 else 0)
    xs, ms, es = map(np.array, (xs, ms, es))
    ax.fill_between(xs, ms - es, ms + es, alpha=0.25, color='#555555')
    ax.plot(xs, ms, color='#333333', lw=1.5, marker='o', ms=4, zorder=3)
    sl, ic = np.polyfit(a, d, 1)
    xx = np.linspace(0, 1, 100)
    ax.plot(xx, sl * xx + ic, color='#E74C3C', lw=1.0, ls='--')
    r, _ = pearsonr(a, d)
    ax.text(0.97, 0.97, f'r = {r:.2f}', transform=ax.transAxes, fontsize=6,
            ha='right', va='top', color='#333333')
    ax.set_xlabel('|CPI|  (0 = invariant, 1 = dependent)', fontsize=7)
    ax.set_ylabel('ΔFDE (network − base)', fontsize=7)
    ax.set_xlim(0, 1); ax.set_ylim(bottom=0)
    try:
        import seaborn as sns; sns.despine()
    except Exception:
        pass
    fig.tight_layout()
    out = fig_path or os.path.join(os.path.dirname(C.RESULTS_DIR),
                                   'figures', 'all_sessions_coupling_slope.png')
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, bbox_inches='tight', facecolor='white')
    print(f'  slope figure -> {out}')
