# =============================================================================
# CI / CD example-neuron grid -- PLOTTING ONLY (paste into a notebook cell)
#
# Selection + scoring stay in example_neurons_cicd; this cell owns everything
# that controls how the figure looks.  Edit freely.
#
#   import example_neurons_cicd as ex
#   scored = ex.score_candidates(cache_path='cicd_candidate_scores.csv')
#   sel    = ex.select_exemplars(scored)
#   fig, axes = plot_grid(sel, save_path='figures/ci_cd_examples.svg')
# =============================================================================
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
from scipy.ndimage import gaussian_filter1d
import example_neurons_cicd as ex          # used only to load traces off disk

# ------------------------------------------------------------------ style knobs
CTX_CODES    = (1, 2)                                  # 1 = visual, 2 = audio
CTX_NAMES    = {1: 'Visual', 2: 'Audio'}
CTX_COLORS   = {1: '#EC008C', 2: '#27AAE1'}
CLASS_COLORS = {'Kinematics': 'grey', 'Choice': 'red',
                'Outcome': 'green', 'Mixed': '#95A5A6'}
CLASSES      = ['Kinematics', 'Choice', 'Outcome', 'Mixed']
ROW_LABELS   = ('Context-\ninvariant', 'Context-\ndependent')

FIGSIZE, DPI = (6.0, 2.7), 300
LINEWIDTH, BAND_ALPHA = 1.5, 0.2
FS_TITLE, FS_YLABEL, FS_XTICK, FS_YTICK, FS_CPI, FS_LEG, FS_ROW = 7, 7, 4, 6, 4.5, 5, 6
YLABEL = r'$\Delta$F/F'

# trace processing (these change the curves, not just the styling)
SIGMA           = 2.0     # gaussian smoothing of the mean, in bins
SMOOTH_SEM      = True    # also smooth the SEM band (False = Figure-2 behaviour)
PER_EPOCH       = False   # True = don't smooth across the '//' and turn-onset seams
BASELINE_FRAMES = 10      # per-trial baseline = mean of first N stitched frames
CORRECT_ONLY    = False   # restrict to correct trials

# ------------------------------------------------------- stitched display axis
# raw trial tensor = 179 frames: baseline 0:15 | stim 15:60 | choice 60:105 | iti 105:179
FRAME_RANGES = [slice(0, 45), slice(60, 105), slice(105, 150)]   # frames 45:60 dropped = '//'
EPOCH_LEN, N_STITCH = 45, 135
TIME = np.linspace(0, 9, N_STITCH)
XTICKS = list(range(9))
XTICKLABELS = ['Trial\nstart', '+1', '+2', '//', '-2', '-1', 'Turn\nonset', '+1', '+2']
SEAMS = (3.0, 6.0)


def compute_traces(mouse_ID, date, neuron_idx):
    """-> {ctx: dict(mean, sem, n)} for one neuron, baseline-subtracted + smoothed."""
    task_df = ex.load_task_df(mouse_ID, date)
    act = ex.load_session_dff(mouse_ID, date, [int(neuron_idx)])[:, :, 0]   # (n_trials, 179)
    stitched = np.concatenate([act[:, fr] for fr in FRAME_RANGES], axis=1)  # (n_trials, 135)

    def smooth(x):
        if not SIGMA:
            return x
        if not PER_EPOCH:
            return gaussian_filter1d(x, sigma=SIGMA)
        out = x.copy()
        for i in range(0, N_STITCH, EPOCH_LEN):
            out[i:i + EPOCH_LEN] = gaussian_filter1d(x[i:i + EPOCH_LEN], sigma=SIGMA)
        return out

    out = {}
    for ctx in CTX_CODES:
        mask = (task_df['context'] == ctx).to_numpy()
        if CORRECT_ONLY:
            mask &= (task_df['outcome'] == 1).to_numpy()
        a = stitched[mask]
        a = a - a[:, :BASELINE_FRAMES].mean(axis=1, keepdims=True)
        sem = a.std(axis=0, ddof=1) / np.sqrt(a.shape[0])
        out[ctx] = dict(mean=smooth(a.mean(axis=0)),
                        sem=smooth(sem) if SMOOTH_SEM else sem, n=int(a.shape[0]))
    return out


def draw_panel(ax, traces, show_xlabels=True, show_ylabel=False, y_max=None):
    for ctx in CTX_CODES:
        t = traces[ctx]
        ax.plot(TIME, t['mean'], color=CTX_COLORS[ctx], linewidth=LINEWIDTH, zorder=3)
        ax.fill_between(TIME, t['mean'] - t['sem'], t['mean'] + t['sem'],
                        color=CTX_COLORS[ctx], alpha=BAND_ALPHA, linewidth=0, zorder=2)
    for x in SEAMS:
        ax.axvline(x, color='gray', ls='--', alpha=0.5, lw=0.6, zorder=1)

    ax.set_xlim(0, 9)
    ax.set_xticks(XTICKS)
    ax.set_xticklabels(XTICKLABELS if show_xlabels else [])
    ax.tick_params(axis='x', labelsize=FS_XTICK)
    ax.tick_params(axis='y', labelsize=FS_YTICK)
    ax.yaxis.set_major_formatter(FormatStrFormatter('%.1f'))
    if y_max is not None:
        ax.set_ylim(top=y_max)
    if show_ylabel:
        ax.set_ylabel(YLABEL, fontsize=FS_YLABEL)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)


_CORNERS = {'top-right': (0.98, 0.97, 'right', 'top'),
            'bottom-left': (0.02, 0.03, 'left', 'bottom'),
            'bottom-right': (0.98, 0.03, 'right', 'bottom')}


def _legend_corner(ax, traces):
    """Emptiest corner, excluding top-left where the CPI tag lives."""
    hi = np.nanmax(np.vstack([t['mean'] + t['sem'] for t in traces.values()]), axis=0)
    lo = np.nanmin(np.vstack([t['mean'] - t['sem'] for t in traces.values()]), axis=0)
    y0, y1 = ax.get_ylim()
    hi, lo = (hi - y0) / (y1 - y0 + 1e-12), (lo - y0) / (y1 - y0 + 1e-12)
    w = len(hi) // 3
    room = {'top-right': 1 - np.nanmax(hi[-w:]),
            'bottom-left': np.nanmin(lo[:w]), 'bottom-right': np.nanmin(lo[-w:])}
    return max(room, key=room.get)


def plot_grid(sel, classes=CLASSES, figsize=FIGSIZE, dpi=DPI, save_path=None,
              share_y_within_column=False, annotate_cpi=True, show_legend=True,
              row_labels=ROW_LABELS):
    """sel = the selection table from ex.select_exemplars()."""
    plt.rcParams.update({'font.family': 'Arial', 'font.size': 7,
                         'svg.fonttype': 'none', 'pdf.fonttype': 42})
    kinds = ('CI', 'CD')
    fig, axes = plt.subplots(len(kinds), len(classes), figsize=figsize, dpi=dpi,
                             squeeze=False)

    cache = {}
    for r, kind in enumerate(kinds):
        for c, cls in enumerate(classes):
            s = sel[(sel['neuron_class'] == cls) & (sel['kind'] == kind)]
            if 'rank' in s.columns:
                s = s[s['rank'] == 0]
            if s.empty:
                axes[r][c].set_visible(False)
                continue
            row = s.iloc[0]
            cache[(r, c)] = (row, compute_traces(row['mouse_ID'], row['date'],
                                                 row['neuron_idx']))

    ymax = {}
    if share_y_within_column:
        for c in range(len(classes)):
            v = [np.nanmax(t[ctx]['mean'] + t[ctx]['sem'])
                 for (rr, cc), (_, t) in cache.items() if cc == c for ctx in CTX_CODES]
            if v:
                ymax[c] = 1.05 * max(v)

    for (r, c), (row, traces) in cache.items():
        ax = axes[r][c]
        draw_panel(ax, traces, show_xlabels=(r == len(kinds) - 1),
                   show_ylabel=(c == 0), y_max=ymax.get(c))
        if r == 0:
            ax.set_title(classes[c], fontsize=FS_TITLE,
                         color=CLASS_COLORS.get(classes[c], 'k'), pad=3)
        if annotate_cpi:
            ax.text(0.02, 0.97, f"CPI {row['vis_aud_ci']:+.2f}", transform=ax.transAxes,
                    fontsize=FS_CPI, va='top', ha='left', color='0.35')
        if show_legend and r == 0 and c == len(classes) - 1:
            x, y, ha, va = _CORNERS[_legend_corner(ax, traces)]
            step = -0.16 if va == 'top' else 0.16
            for k, ctx in enumerate(CTX_CODES):
                kk = (len(CTX_CODES) - 1 - k) if va == 'bottom' else k
                ax.text(x, y + step * kk, CTX_NAMES[ctx], transform=ax.transAxes,
                        fontsize=FS_LEG, va=va, ha=ha, color=CTX_COLORS[ctx])

    fig.tight_layout(rect=[0.09 if row_labels else 0, 0, 1, 1], w_pad=0.6, h_pad=0.5)
    if row_labels:
        fig.canvas.draw()
        rend, inv = fig.canvas.get_renderer(), fig.transFigure.inverted()
        for r, label in enumerate(row_labels):
            pos = axes[r][0].get_position()
            xe = axes[r][0].get_tightbbox(rend).transformed(inv).x0 - 0.008
            t = fig.text(xe, 0.5 * (pos.y0 + pos.y1), label, fontsize=FS_ROW,
                         va='center', ha='center', rotation=90)
            over = t.get_window_extent(rend).transformed(inv).x1 - xe
            if over > 0:
                t.set_x(xe - over)

    if save_path:
        fig.savefig(save_path, bbox_inches='tight', dpi=dpi)
        print(f'saved {save_path}')
    return fig, axes
