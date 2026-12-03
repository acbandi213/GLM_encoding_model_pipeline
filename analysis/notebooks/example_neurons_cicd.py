"""Example CI / CD neurons per encoding class, plotted as context-averaged dF/F traces.

Grid layout: rows = {context-invariant, context-dependent}, columns = encoding class
(Kinematics, Choice, Outcome, Mixed).  Each panel shows two mean +/- SEM traces,
visual context (pink) and audio context (blue), on the stitched trial-start /
turn-onset axis used by Figure 2.

Two-stage neuron selection
--------------------------
CPI (= vis_aud_ci) is a *GLM fit-quality* statistic: CD means "captured by the
encoding model in only one context", which is not the same as "silent in one
context".  Real CD cells are often active in both contexts with remapped tuning,
so ranking on |CPI| alone can hand you a correctly-labelled neuron whose
context-averaged traces overlap.  So:

  stage 1  CPI + FDE quality filters define the candidate POOL (paper-consistent labels)
  stage 2  candidates are constrained to peak in a window that matches their encoding
           label (Kinematics and Choice before turn onset, Outcome after), then ranked
           by a trace-based context-separation statistic; the exemplar is the most (CD)
           / least (CI) separated cell that survives.  The CD row is also balanced so
           both CPI = +1 (visual) and CPI = -1 (audio) cells appear.

That is exemplar selection for a figure panel, not a statistical claim -- state it
in the legend.

Typical use
-----------
    import example_neurons_cicd as ex

    pool   = ex.build_candidate_pool()
    scored = ex.score_candidates(pool, cache_path='cicd_candidate_scores.csv')
    sel    = ex.select_exemplars(scored)
    fig, axes = ex.plot_ci_cd_grid(sel)

    # to browse alternatives for one cell before committing:
    ex.plot_candidate_grid(scored, 'Choice', 'CD', top_k=8)
    sel = ex.select_exemplars(scored, override={('Choice','CD'): 'KO-6-00_2026-03-12_n181'})
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
from scipy.ndimage import gaussian_filter1d
from scipy.stats import rankdata

# ---------------------------------------------------------------- paths / constants

BASE_DATA_PATH = '/Volumes/Akhil Data/Akhil/ProcessedData'
_HERE = os.path.dirname(os.path.abspath(__file__))
CPI_CSV = os.path.join(_HERE, '..', 'reports', 'phase0_geometry', 'phase0_neurons39.csv')

# context codes in task_df: 0 = congruent/multisensory (excluded here), 1 = visual, 2 = audio
CTX_CODES = (1, 2)
CTX_NAMES = {1: 'Visual', 2: 'Audio'}
CTX_COLORS = {1: '#EC008C', 2: '#27AAE1'}

# encoding-class colours, matching MERGE_COLORS in GLM_analyses_paper_figures.ipynb
CLASS_COLORS = {
    'Kinematics': 'grey',
    'Audio':      '#27AAE1',
    'Visual':     '#EC008C',
    'Choice':     'red',
    'Outcome':    'green',
    'Mixed':      '#95A5A6',
}
DEFAULT_CLASSES = ['Kinematics', 'Choice', 'Outcome', 'Mixed']

# stitched display window, identical to plot_unisensory_choice_activity (Figure 2).
# raw trial tensor is 179 frames = baseline 0:15 | stimulus 15:60 | choice 60:105 | iti 105:179
FRAME_RANGES = [slice(0, 45), slice(60, 105), slice(105, 150)]
EPOCH_LEN = 45
N_STITCH = 135                                   # 3 epochs x 45 frames @ 15 Hz = 9 s
TIME = np.linspace(0, 9, N_STITCH)
CHOICE_EPOCH = slice(45, 90)                     # middle epoch = turn-onset-aligned
TURN_ONSET_T = 6.0                               # turn onset in stitched seconds (bin 90)

# where each class's exemplar should peak, so the panel matches the encoding label:
# movement/decision variables lead the turn, outcome signals follow it.
#   'approach'  the 3 s immediately before the turn (the '-2/-1' window)
#   'pre'       anywhere before the turn -- looser, and in practice it returns cells
#               peaking ~1 s into the trial, which read as early-trial ramps rather
#               than movement/decision signals
#   'post'      after the turn, stopping short of the window edge so the exemplar is
#               a real post-turn peak and not a trace still rising when the data ends
DEFAULT_TIMING = {'Kinematics': 'pre', 'Choice': 'approach',
                  'Outcome': 'post', 'Mixed': None}
TIMING_WINDOWS = {'approach': (3.0, TURN_ONSET_T), 'pre': (0.0, TURN_ONSET_T),
                  'post': (TURN_ONSET_T, 8.5), None: None}

# sustain_pre = mean/peak of the response over the pre-turn window, so 1.0 is a flat
# plateau held across every tick before the turn and a brief transient scores low.
# Kinematics is required to be sustained; a movement signal should be up throughout
# the approach rather than spiking once.  Measured from bin 10 because the per-trial
# baseline subtraction pins the first 10 bins near zero by construction.
# 0.4 is as strict as the data allows while keeping the CD row balanced: at 0.5 there
# are no visual-preferring sustained Kinematics CD cells at all, so cd_sign='balance'
# would fall back and the row would come out all-audio.
PRE_TURN_SLICE = slice(10, 90)
DEFAULT_SUSTAIN = {'Kinematics': 0.4}
# for a sustain-constrained class, keep this fraction of candidates on the usual
# context-separation ranking, then pick the most sustained of those
SUSTAIN_GATE_FRAC = 0.3
XTICKS = list(range(9))
XTICKLABELS = ['Trial\nstart', '+1', '+2', '//', '-2', '-1', 'Turn\nonset', '+1', '+2']
SEAMS = (3.0, 6.0)                               # grey dashed epoch boundaries
BASELINE_FRAMES = 10                             # per-trial baseline = first 10 stitched frames

_TASK_DF_CACHE = {}


# ---------------------------------------------------------------- stage 1: candidate pool

def load_cpi_table(path=CPI_CSV):
    """Per-neuron CPI / encoding-class table written by phase0_cicd.py (39 sessions)."""
    return pd.read_csv(path, index_col=0)


def build_candidate_pool(df=None, classes=DEFAULT_CLASSES,
                         ci_thresh=0.1, cd_thresh=0.8,
                         min_fde_both=0.05, min_fde_max=0.10):
    """CPI-defined candidate pool, one block per (class, CI/CD) grid cell.

    ci_thresh / cd_thresh reproduce the paper's masks (|CPI| < 0.1, |CPI| >= 0.8)
    on responsive neurons (test_frac_dev > 0.1).

    The two FDE guards defend against the clipping artefact: per-context FDE is
    clipped at 0 upstream, so a neuron whose non-preferred context lands at
    exactly 0 pins at |CPI| = 1 for degenerate reasons, and a neuron with ~0 FDE
    in both contexts gives CPI ~ 0/0.
      min_fde_both -- CI cells must be genuinely fit in BOTH contexts
      min_fde_max  -- CD cells must be genuinely fit in their PREFERRED context
    """
    if df is None:
        df = load_cpi_table()
    resp = df[df['is_responsive']].copy()
    resp['abs_cpi'] = resp['vis_aud_ci'].abs()
    resp['fde_min_ctx'] = resp[['frac_dev_visual', 'frac_dev_audio']].min(axis=1)
    resp['fde_max_ctx'] = resp[['frac_dev_visual', 'frac_dev_audio']].max(axis=1)

    blocks = []
    for cls in classes:
        sub = resp[resp['neuron_class'] == cls]
        ci = sub[(sub['abs_cpi'] < ci_thresh) & (sub['fde_min_ctx'] > min_fde_both)].copy()
        cd = sub[(sub['abs_cpi'] >= cd_thresh) & (sub['fde_max_ctx'] > min_fde_max)].copy()
        ci['kind'], cd['kind'] = 'CI', 'CD'
        blocks += [ci, cd]

    pool = pd.concat(blocks)
    pool['cell'] = pool['neuron_class'] + '_' + pool['kind']
    return pool


# ---------------------------------------------------------------- trace loading

def _session_paths(mouse_ID, date, base_path=BASE_DATA_PATH):
    d = os.path.join(base_path, mouse_ID, date)
    return os.path.join(d, 'neural_activity_windows_dff.npz'), os.path.join(d, 'task_df_pruned.csv')


def load_task_df(mouse_ID, date, base_path=BASE_DATA_PATH):
    key = (mouse_ID, date)
    if key not in _TASK_DF_CACHE:
        _, td_path = _session_paths(mouse_ID, date, base_path)
        _TASK_DF_CACHE[key] = pd.read_csv(td_path)
    return _TASK_DF_CACHE[key]


def load_session_dff(mouse_ID, date, neuron_idx, base_path=BASE_DATA_PATH):
    """dF/F for selected neurons of one session -> (n_trials, 179, n_selected) float32.

    neuron_idx indexes the raw ROI axis.  The GLM applies no neuron filtering
    (neuron_idx = arange(n_neurons) over this same axis), so the phase-0 CPI table
    joins to this tensor directly on (mouse_ID, date, neuron_idx).
    """
    npz_path, _ = _session_paths(mouse_ID, date, base_path)
    cols = np.asarray(neuron_idx, dtype=int)
    with np.load(npz_path) as z:
        n_neurons = z['baseline'].shape[2]
        if cols.max(initial=-1) >= n_neurons:
            raise IndexError(f'{mouse_ID}/{date}: neuron_idx {cols.max()} >= n_neurons {n_neurons}')
        parts = [np.asarray(z[k][:, :, cols], dtype=np.float32)
                 for k in ('baseline', 'stimulus', 'choice', 'iti')]
    return np.concatenate(parts, axis=1)


def stitch(activity):
    """(n_trials, 179, ...) -> (n_trials, 135, ...); drops raw frames 45:60 (the '//')."""
    return np.concatenate([activity[:, fr] for fr in FRAME_RANGES], axis=1)


# ---------------------------------------------------------------- traces + metrics

def _smooth(x, sigma, per_epoch=False):
    """Gaussian smooth along the stitched time axis.

    per_epoch=False (default) smooths the concatenated 135-vector, which blends
    across the epoch seams and softens the step at the '//' and at turn onset.
    This is what Figure 2 does.  Note the two seams are not equivalent: t=3 spans
    the dropped raw frames 45:60, so blending there is cosmetic, whereas t=6 joins
    raw frames 104->105 and is contiguous data, so blending there is simply correct.

    per_epoch=True smooths each 45-bin epoch independently, preserving both steps
    at full sharpness (and imposing a reflected edge at the contiguous t=6 seam).
    """
    if sigma is None or sigma <= 0:
        return x
    if not per_epoch:
        return gaussian_filter1d(x, sigma=sigma)
    out = x.copy()
    for i in range(0, N_STITCH, EPOCH_LEN):
        out[i:i + EPOCH_LEN] = gaussian_filter1d(x[i:i + EPOCH_LEN], sigma=sigma)
    return out


def context_traces(activity_1n, task_df, correct_only=False, sigma=2.0,
                   smooth_sem=True, per_epoch=False):
    """Per-context mean +/- SEM for ONE neuron.

    activity_1n : (n_trials, 179) raw dF/F for a single neuron
    returns {ctx: dict(mean, sem, n)} over CTX_CODES, plus baseline-subtracted.
    """
    if len(task_df) != activity_1n.shape[0]:
        raise ValueError(f'task_df has {len(task_df)} rows but tensor has '
                         f'{activity_1n.shape[0]} trials')
    stitched = stitch(activity_1n[:, :, None])[:, :, 0]          # (n_trials, 135)

    out = {}
    for ctx in CTX_CODES:
        mask = (task_df['context'] == ctx).to_numpy()
        if correct_only and 'outcome' in task_df.columns:
            mask &= (task_df['outcome'] == 1).to_numpy()
        act = stitched[mask]
        if act.shape[0] < 2:
            out[ctx] = dict(mean=np.full(N_STITCH, np.nan),
                            sem=np.full(N_STITCH, np.nan), n=int(act.shape[0]))
            continue
        act = act - act[:, :BASELINE_FRAMES].mean(axis=1, keepdims=True)   # per-trial baseline
        m = _smooth(act.mean(axis=0), sigma, per_epoch)
        s = act.std(axis=0, ddof=1) / np.sqrt(act.shape[0])
        if smooth_sem:
            s = _smooth(s, sigma, per_epoch)
        out[ctx] = dict(mean=m, sem=s, n=int(act.shape[0]))
    return out


def _auc(a, b):
    """AUC of a vs b (rank-based Mann-Whitney); 0.5 = no separation."""
    if len(a) < 2 or len(b) < 2:
        return np.nan
    r = rankdata(np.concatenate([a, b]))
    return (r[:len(a)].sum() - len(a) * (len(a) + 1) / 2.0) / (len(a) * len(b))


def trace_metrics(activity_1n, task_df, **kw):
    """Context-separation statistics for one neuron, computed on the plotted traces."""
    tr = context_traces(activity_1n, task_df, **kw)
    mv, sv, nv = tr[1]['mean'], tr[1]['sem'], tr[1]['n']
    ma, sa, na = tr[2]['mean'], tr[2]['sem'], tr[2]['n']

    if not np.isfinite(mv).all() or not np.isfinite(ma).all():
        return dict(n_vis=nv, n_aud=na, peak_dff=np.nan, peak_abs_dff=np.nan,
                    peak_time=np.nan, sustain_pre=np.nan, fill_pre=np.nan,
                    ctx_dprime_max=np.nan, ctx_auc=np.nan, ctx_sep_rel=np.nan)

    grand = 0.5 * (mv + ma)
    # signed peak = size of the positive-going response.  Ranking on this rather than
    # on |grand| keeps purely suppressed cells from winning a panel slot.
    peak = float(np.nanmax(grand))
    peak_abs = float(np.nanmax(np.abs(grand)))
    # when the cell is most active, taken over the envelope of the two contexts so a
    # CD cell is timed by its preferred context rather than by the average of both
    env = np.maximum(mv, ma)
    peak_time = float(TIME[int(np.nanargmax(env))])
    # sustain_pre = how high the response FLOOR sits across the pre-turn window,
    # relative to its own peak.  1.0 = held flat across every tick before the turn.
    # Uses the 10th percentile rather than the minimum so one noisy bin doesn't veto
    # an otherwise flat trace, and rather than the mean so a deep mid-window dip
    # (e.g. at the '//') is properly penalised.
    pre = np.clip(env[PRE_TURN_SLICE], 0, None)
    denom = np.nanmax(pre) + 1e-9
    sustain_pre = float(np.nanpercentile(pre, 10) / denom)
    fill_pre = float(np.nanmean(pre) / denom)
    denom = np.sqrt(sv ** 2 + sa ** 2) + 1e-9
    dprime_max = float(np.nanmax(np.abs(mv - ma) / denom))       # do the ribbons separate?
    sep_rel = float(np.linalg.norm(mv - ma) / (np.linalg.norm(grand) + 1e-9))

    # amplitude-based context selectivity on the turn-onset epoch, same convention
    # as SI elsewhere in the repo: 2*(AUC - 0.5), signed +ve = visual-preferring
    stitched = stitch(activity_1n[:, :, None])[:, :, 0]
    stitched = stitched - stitched[:, :BASELINE_FRAMES].mean(axis=1, keepdims=True)
    epoch_mean = stitched[:, CHOICE_EPOCH].mean(axis=1)
    ctx = task_df['context'].to_numpy()
    auc = _auc(epoch_mean[ctx == 1], epoch_mean[ctx == 2])

    return dict(n_vis=nv, n_aud=na, peak_dff=peak, peak_abs_dff=peak_abs,
                peak_time=peak_time, sustain_pre=sustain_pre, fill_pre=fill_pre,
                ctx_dprime_max=dprime_max,
                ctx_auc=np.nan if np.isnan(auc) else float(2 * (auc - 0.5)),
                ctx_sep_rel=sep_rel)


# ---------------------------------------------------------------- stage 2: scoring

def score_candidates(pool=None, sessions=None, max_per_cell_per_session=None,
                     min_trials_per_ctx=20, base_path=BASE_DATA_PATH,
                     cache_path=None, verbose=True, **trace_kw):
    """Compute trace metrics for every candidate, one session load at a time.

    A full 39-session scan of the default pool is ~8.7k candidates / ~4 min, so
    pass cache_path and it only ever runs once.

    pool                      candidate table from build_candidate_pool(); may be
                              omitted when cache_path already exists
    sessions                  list of (mouse_ID, date) to scan; default = all in the pool
    max_per_cell_per_session  cap candidates per grid cell per session (speed knob)
    cache_path                if the file exists it is loaded and returned; otherwise
                              the result is written there
    """
    if cache_path and os.path.exists(cache_path):
        if verbose:
            print(f'loading cached scores from {cache_path}')
        return pd.read_csv(cache_path, index_col=0)
    if pool is None:
        raise ValueError('pool is required when no cached score file exists '
                         '-- call build_candidate_pool() first')

    work = pool.copy()
    if max_per_cell_per_session is not None:
        work = (work.groupby(['mouse_ID', 'date', 'cell'], group_keys=False)
                    .apply(lambda g: g.head(max_per_cell_per_session)))

    keys = sessions if sessions is not None else sorted(
        work.groupby(['mouse_ID', 'date']).groups.keys())

    rows, skipped = [], []
    for i, (mouse_ID, date) in enumerate(keys, 1):
        sub = work[(work['mouse_ID'] == mouse_ID) & (work['date'] == date)]
        if sub.empty:
            continue
        try:
            task_df = load_task_df(mouse_ID, date, base_path)
            n_ctx = {c: int((task_df['context'] == c).sum()) for c in CTX_CODES}
            if min(n_ctx.values()) < min_trials_per_ctx:
                skipped.append((mouse_ID, date, f'trials/context {n_ctx}'))
                continue
            act = load_session_dff(mouse_ID, date, sub['neuron_idx'].to_numpy(), base_path)
        except Exception as e:                                    # missing/corrupt session
            skipped.append((mouse_ID, date, repr(e)))
            continue

        if verbose:
            print(f'[{i}/{len(keys)}] {mouse_ID}/{date}  n_cand={len(sub)}  '
                  f'trials={act.shape[0]}', flush=True)

        for j, (uid, r) in enumerate(sub.iterrows()):
            m = trace_metrics(act[:, :, j], task_df, **trace_kw)
            rows.append({'neuron_uid': uid, **r.to_dict(), **m})
        del act

    if skipped and verbose:
        print(f'\nskipped {len(skipped)} session(s):')
        for s in skipped:
            print('   ', s)

    scored = pd.DataFrame(rows).set_index('neuron_uid')
    if cache_path:
        scored.to_csv(cache_path)
        if verbose:
            print(f'wrote {cache_path}  ({len(scored)} candidates)')
    return scored


def select_exemplars(scored, classes=DEFAULT_CLASSES, min_peak_pct=60,
                     rank_by='ctx_dprime_max', top_k=1, unique_sessions=False,
                     cd_sign='balance', min_abs_cpi=None, timing='default',
                     sustain='default', override=None):
    """Rank each (class, kind) cell and return the chosen exemplars.

    min_peak_pct   drop candidates whose positive-going response is below this
                   percentile of peak_dff *within their own cell* -- keeps flat or
                   purely suppressed cells from winning a panel slot
    rank_by        metric to sort on; CD takes the largest, CI the smallest
    top_k          rows returned per cell (1 = final figure; >1 = browse)
    cd_sign        which context the CD exemplars prefer.  'balance' (default)
                   alternates visual / audio across the columns, so the CD row
                   shows both CPI = +1 and CPI = -1 cells -- left to itself the
                   d' ranking favours audio-preferring cells (1386 vs 925 in the
                   pool) and the whole row comes out CPI = -1.  Also accepts None
                   (any sign), 'visual' / +1, 'audio' / -1, or a dict {class: sign}.
    min_abs_cpi    tighten the CD row beyond the pool's 0.8 cut, e.g. 0.99 to force
                   every CD exemplar to be a near-pure CPI = +-1 cell
    timing         require the exemplar to peak in a given window, so the trace
                   matches its encoding label -- 'default' applies DEFAULT_TIMING
                   (Kinematics and Choice peak before turn onset, Outcome after).
                   Also accepts None (no constraint) or a dict {class: spec} where
                   spec is 'pre', 'post', None, or an explicit (t_min, t_max) in
                   stitched seconds.  Applies to both the CI and CD row.
    sustain        require the response to fill the pre-turn window rather than
                   spike once -- 'default' applies DEFAULT_SUSTAIN (Kinematics only).
                   Also accepts None or a dict {class: min sustain_pre in 0..1}.
    override       {(class, kind): neuron_uid} to pin a hand-picked cell
    """
    override = override or {}
    if timing == 'default':
        timing = DEFAULT_TIMING
    if sustain == 'default':
        sustain = DEFAULT_SUSTAIN
    _sign = {'visual': 1, 'audio': -1, 1: 1, -1: -1, None: None}
    picked = []
    used_sessions = set()

    for ci_cls, cls in enumerate(classes):
        for kind in ('CI', 'CD'):
            cell = scored[(scored['neuron_class'] == cls) & (scored['kind'] == kind)].copy()
            cell = cell[np.isfinite(cell[rank_by])]

            if timing:
                spec = timing.get(cls)
                win = TIMING_WINDOWS.get(spec, spec) if not isinstance(spec, tuple) else spec
                if win is not None:
                    if 'peak_time' not in cell.columns:
                        raise KeyError('scored table has no peak_time column -- it '
                                       'predates the timing feature; delete the '
                                       'score cache and re-run score_candidates()')
                    keep = cell[cell['peak_time'].between(*win)]
                    if len(keep):
                        cell = keep
                    else:
                        print(f'WARNING: no {cls}/{kind} candidate peaking in {win}s')

            if sustain and sustain.get(cls) is not None:
                if 'sustain_pre' not in cell.columns:
                    raise KeyError('scored table has no sustain_pre column -- it '
                                   'predates the sustain feature; delete the score '
                                   'cache and re-run score_candidates()')
                keep = cell[cell['sustain_pre'] >= sustain[cls]]
                if len(keep):
                    cell = keep
                else:
                    print(f'WARNING: no {cls}/{kind} candidate with '
                          f'sustain_pre >= {sustain[cls]}')

            if kind == 'CD' and min_abs_cpi is not None:
                keep = cell[cell['vis_aud_ci'].abs() >= min_abs_cpi]
                if len(keep):
                    cell = keep
                else:
                    print(f'WARNING: no {cls}/CD candidate with |CPI| >= {min_abs_cpi}')

            if kind == 'CD' and cd_sign is not None:
                if isinstance(cd_sign, dict):
                    want = cd_sign.get(cls)
                elif cd_sign == 'balance':
                    want = 'visual' if ci_cls % 2 == 0 else 'audio'
                else:
                    want = cd_sign
                want = _sign.get(want, want)
                if want is not None:
                    keep = cell[np.sign(cell['vis_aud_ci']) == want]
                    if len(keep):
                        cell = keep
                    else:
                        print(f'WARNING: no {cls}/CD candidate with sign {want}; '
                              f'falling back to either sign')

            if cell.empty:
                print(f'WARNING: no candidates for {cls} / {kind}')
                continue

            if (cls, kind) in override:
                sel = scored.loc[[override[(cls, kind)]]].copy()
            else:
                if min_peak_pct:
                    thr = np.nanpercentile(cell['peak_dff'], min_peak_pct)
                    keep = cell[cell['peak_dff'] >= thr]
                    cell = keep if len(keep) else cell
                cell = cell.sort_values(rank_by, ascending=(kind == 'CI'))
                if sustain and sustain.get(cls) is not None and len(cell) > 1:
                    # for a sustain-constrained class the flatness of the trace is the
                    # point of the panel, so rank_by demotes to a gate (keep the best
                    # slice on context separation) and sustain_pre picks the winner
                    n_gate = max(5, int(np.ceil(SUSTAIN_GATE_FRAC * len(cell))))
                    cell = (cell.head(n_gate)
                                .sort_values('sustain_pre', ascending=False))
                if unique_sessions:
                    cell = cell[~cell.apply(
                        lambda r: (r['mouse_ID'], r['date']) in used_sessions, axis=1)]
                sel = cell.head(top_k).copy()
                used_sessions.update(zip(sel['mouse_ID'], sel['date']))

            sel['neuron_class'], sel['kind'], sel['rank'] = cls, kind, range(len(sel))
            picked.append(sel)

    out = pd.concat(picked)
    out.index.name = 'neuron_uid'
    return out


# ---------------------------------------------------------------- plotting

def apply_paper_style():
    """rcParams matching the Figure 2 example-neuron panels."""
    plt.rcParams.update({
        'font.family': 'Arial', 'font.size': 7, 'axes.labelsize': 7,
        'xtick.labelsize': 7, 'ytick.labelsize': 7,
        'axes.spines.top': False, 'axes.spines.right': False,
        'svg.fonttype': 'none', 'pdf.fonttype': 42,
    })


def _draw_panel(ax, traces, color_by_ctx=CTX_COLORS, linewidth=1.5, alpha=0.2,
                y_max=None, show_xlabels=True, show_ylabel=False):
    for ctx in CTX_CODES:
        tr = traces[ctx]
        if not np.isfinite(tr['mean']).any():
            continue
        ax.plot(TIME, tr['mean'], color=color_by_ctx[ctx], linewidth=linewidth,
                label=f"{CTX_NAMES[ctx]} (n={tr['n']})", zorder=3)
        ax.fill_between(TIME, tr['mean'] - tr['sem'], tr['mean'] + tr['sem'],
                        color=color_by_ctx[ctx], alpha=alpha, linewidth=0, zorder=2)

    for x in SEAMS:
        ax.axvline(x=x, color='gray', linestyle='--', alpha=0.5, linewidth=0.6, zorder=1)

    ax.set_xlim(0, 9)
    ax.set_xticks(XTICKS)
    if show_xlabels:
        ax.set_xticklabels(XTICKLABELS)
        ax.tick_params(axis='x', labelsize=4)
    else:
        ax.set_xticklabels([])
    ax.tick_params(axis='y', labelsize=6)
    ax.yaxis.set_major_formatter(FormatStrFormatter('%.1f'))
    if y_max is not None:
        ax.set_ylim(top=y_max)
    if show_ylabel:
        ax.set_ylabel(r'$\Delta$F/F', fontsize=7)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)


_CORNERS = {                       # name -> (x, y, ha, va) in axes coords
    'top-left':     (0.02, 0.97, 'left',  'top'),
    'top-right':    (0.98, 0.97, 'right', 'top'),
    'bottom-left':  (0.02, 0.03, 'left',  'bottom'),
    'bottom-right': (0.98, 0.03, 'right', 'bottom'),
}


def _emptiest_corner(ax, traces, exclude=(), frac=3):
    """Corner the traces intrude on least, so an annotation can sit there."""
    good = [t for t in traces.values() if np.isfinite(t['mean']).any()]
    hi = np.nanmax(np.vstack([t['mean'] + t['sem'] for t in good]), axis=0)
    lo = np.nanmin(np.vstack([t['mean'] - t['sem'] for t in good]), axis=0)
    ylo, yhi = ax.get_ylim()
    span = (yhi - ylo) + 1e-12
    hi, lo = (hi - ylo) / span, (lo - ylo) / span
    w = max(1, len(hi) // frac)

    room = {
        'top-left':     1.0 - np.nanmax(hi[:w]),
        'top-right':    1.0 - np.nanmax(hi[-w:]),
        'bottom-left':  np.nanmin(lo[:w]),
        'bottom-right': np.nanmin(lo[-w:]),
    }
    for k in exclude:
        room.pop(k, None)
    return max(room, key=room.get)


def _traces_for_row(row, base_path=BASE_DATA_PATH, **trace_kw):
    task_df = load_task_df(row['mouse_ID'], row['date'], base_path)
    act = load_session_dff(row['mouse_ID'], row['date'], [int(row['neuron_idx'])], base_path)
    return context_traces(act[:, :, 0], task_df, **trace_kw)


def plot_ci_cd_grid(selection, classes=DEFAULT_CLASSES, figsize=(6.0, 2.7), dpi=300,
                    share_y_within_column=False, annotate_cpi=True, show_legend=True,
                    row_labels=('Context-\ninvariant', 'Context-\ndependent'),
                    save_path=None, base_path=BASE_DATA_PATH, **trace_kw):
    """The 2 x n_classes figure.  Top row CI, bottom row CD, columns = encoding class."""
    apply_paper_style()
    kinds = ('CI', 'CD')
    fig, axes = plt.subplots(len(kinds), len(classes), figsize=figsize, dpi=dpi,
                             squeeze=False)

    cache = {}
    for r, kind in enumerate(kinds):
        for c, cls in enumerate(classes):
            sel = selection[(selection['neuron_class'] == cls) &
                            (selection['kind'] == kind)]
            if 'rank' in sel.columns:
                sel = sel[sel['rank'] == 0]
            ax = axes[r][c]
            if sel.empty:
                ax.set_visible(False)
                continue
            row = sel.iloc[0]
            cache[(r, c)] = (row, _traces_for_row(row, base_path, **trace_kw))

    # optional common y within a column so CI and CD are directly comparable
    ymax = {}
    if share_y_within_column:
        for c in range(len(classes)):
            vals = [np.nanmax(t[ctx]['mean'] + t[ctx]['sem'])
                    for (r, cc), (_, t) in cache.items() if cc == c for ctx in CTX_CODES]
            if vals:
                ymax[c] = 1.05 * max(vals)

    for (r, c), (row, traces) in cache.items():
        ax = axes[r][c]
        _draw_panel(ax, traces, y_max=ymax.get(c), show_xlabels=(r == len(kinds) - 1),
                    show_ylabel=(c == 0))
        if r == 0:
            ax.set_title(classes[c], fontsize=7,
                         color=CLASS_COLORS.get(classes[c], 'k'), pad=3)
        if annotate_cpi:
            ax.text(0.02, 0.97, f"CPI {row['vis_aud_ci']:+.2f}", transform=ax.transAxes,
                    fontsize=4.5, va='top', ha='left', color='0.35')
        if show_legend and r == 0 and c == len(classes) - 1:
            # the CPI tag owns the top-left, so the legend takes the emptiest of the rest
            x, y, ha, va = _CORNERS[_emptiest_corner(ax, traces, exclude=('top-left',))]
            step = -0.16 if va == 'top' else 0.16
            for k, ctx in enumerate(CTX_CODES):
                ax.text(x, y + step * (len(CTX_CODES) - 1 - k if va == 'bottom' else k),
                        CTX_NAMES[ctx], transform=ax.transAxes, fontsize=5,
                        va=va, ha=ha, color=CTX_COLORS[ctx])

    # reserve a left margin for the row labels, then place each one just outside the
    # left column's tight bbox so it clears the tick labels and the dF/F ylabel
    left_pad = 0.09 if row_labels else 0.0
    fig.tight_layout(rect=[left_pad, 0, 1, 1], w_pad=0.6, h_pad=0.5)
    if row_labels:
        fig.canvas.draw()
        inv = fig.transFigure.inverted()
        gap = 0.008
        for r, label in enumerate(row_labels):
            ax0 = axes[r][0]
            pos = ax0.get_position()
            try:
                rend = fig.canvas.get_renderer()
                x_edge = ax0.get_tightbbox(rend).transformed(inv).x0
                t = fig.text(x_edge - gap, 0.5 * (pos.y0 + pos.y1), label, fontsize=6,
                             va='center', ha='center', rotation=90)
                # the rotated label is centred on x_edge, so half of it still sticks
                # out to the right; measure it and shift left by the actual overlap
                over = t.get_window_extent(rend).transformed(inv).x1 - (x_edge - gap)
                if over > 0:
                    t.set_x(x_edge - gap - over)
            except Exception:
                fig.text(pos.x0 - 0.06, 0.5 * (pos.y0 + pos.y1), label, fontsize=6,
                         va='center', ha='center', rotation=90)
    if save_path:
        fig.savefig(save_path, bbox_inches='tight', dpi=dpi)
        print(f'saved {save_path}')
    return fig, axes


def plot_candidate_grid(scored, neuron_class, kind, top_k=8, ncols=4,
                        rank_by='ctx_dprime_max', min_peak_pct=60, cd_sign=None,
                        figsize=None, dpi=150, base_path=BASE_DATA_PATH, **trace_kw):
    """Browse the top-k candidates for one grid cell, to pick an exemplar by eye."""
    apply_paper_style()
    sel = select_exemplars(scored, classes=[neuron_class], min_peak_pct=min_peak_pct,
                           rank_by=rank_by, top_k=top_k, cd_sign=cd_sign)
    sel = sel[sel['kind'] == kind]

    nrows = int(np.ceil(len(sel) / ncols))
    figsize = figsize or (1.6 * ncols, 1.4 * nrows)
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, dpi=dpi, squeeze=False)
    for ax in axes.ravel():
        ax.set_visible(False)

    for i, (uid, row) in enumerate(sel.iterrows()):
        ax = axes[i // ncols][i % ncols]
        ax.set_visible(True)
        _draw_panel(ax, _traces_for_row(row, base_path, **trace_kw),
                    show_xlabels=False, show_ylabel=(i % ncols == 0))
        ax.set_title(f"{uid}\nCPI {row['vis_aud_ci']:+.2f}  "
                     f"d' {row['ctx_dprime_max']:.2f}  pk {row['peak_dff']:.2f}",
                     fontsize=4.5, pad=2)

    fig.suptitle(f'{neuron_class} / {kind}  -- top {len(sel)} by {rank_by}'
                 f'{" (ascending)" if kind == "CI" else ""}', fontsize=7)
    fig.tight_layout()
    return fig, axes, sel
