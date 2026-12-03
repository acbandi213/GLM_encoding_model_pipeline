"""Generate analysis/notebooks/FigS_7_categorical_structure.ipynb — are TI / TD neurons discrete classes or the tails
of one graded population? The categorical-structure tests of Posani et al. 2026 (Nature, "Rarely categorical, highly
separable representations along the cortical hierarchy") applied to mouse PPC and macaque FEF, with calibrated nulls.

Engine: analysis/categorical_structure.py (ePAIRS, silhouette test, nulls, synthetic populations).
Data:   analysis/posani_data.py (per-neuron selectivity tables, same neurons / windows as the paper notebooks).

    python analysis/build_figS7_categorical_notebook.py
    PATH=~/anaconda3/envs/runyan_lab_alignment/bin:$PATH jupyter nbconvert --to notebook --execute --inplace \
        --ExecutePreprocessor.timeout=14400 analysis/notebooks/FigS_7_categorical_structure.ipynb
"""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, 'analysis', 'notebooks', 'FigS_7_categorical_structure.ipynb')
cells = []


def md(src):
    cells.append({'cell_type': 'markdown', 'metadata': {}, 'source': src.strip('\n').splitlines(keepends=True)})


def code(src):
    cells.append({'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [],
                  'source': src.strip('\n').splitlines(keepends=True)})


md(r"""
# Figure S7 — TI and TD are the tails of one graded population, not discrete cell classes

**The question.** Fig. 3 splits choice (mouse PPC) and direction (macaque FEF) neurons into task-invariant (TI) and
task-dependent (TD) groups by the quartiles of snCCGP. Quartiles cut any distribution, so the split alone cannot tell
whether the brain contains two (or three) *kinds* of neuron — TI cells, one-context cells, reversing cells — or one
continuous population whose tails we label. Posani et al. (Nature 2026) asked the same question across 43 areas of the
mouse cortex and found that representations are "rarely categorical": outside primary sensory cortex, neurons do not
fall into functional clusters. This figure applies their tests to our two areas.

**How.** A population is *categorical* when its neurons' response profiles cluster more than a single, unimodal
population with the same overall shape would. Two tests, each against a matched unimodal null:
1. **The invariance plane** (targeted). Each neuron is a point (output selectivity d′ in context 1, d′ in context 2).
   TI neurons lie on the diagonal, one-context TD neurons on the axes, reversing TD neurons on the anti-diagonal. If
   these were classes, the neurons' *angles* in this plane would pile up at those directions beyond what one elliptical
   cloud predicts.
2. **ePAIRS on the whole response profile** (Posani et al.'s test). Each neuron's mean response in the 8 conditions
   (context × output × epoch), z-scored, reduced by PCA; statistic = median angle to the nearest other neuron; smaller
   than the null = clustered.

**Calibration first.** Both tests were run on synthetic populations with and without planted classes before touching
the data, because the published null models turned out to give false positives in regimes our data are in (panels
e–f). Every null used on the data passed that calibration.

Same neurons, windows and labels as the paper: mouse = 8,187 choice neurons, 39 sessions, 7 mice, window 'fig3f';
FEF = 1,123 direction neurons (1,104 tuned in both tasks), Monkey S 16 + Monkey Y 10 sessions, ±50 ms around movement
onset. Epochs for the 8 conditions: mouse stimulus (frames 15–60) and choice (60–105) windows; FEF onset (±50 ms) and
steady state (+100–400 ms) — the TI_TD_geometry_8cond design.
""")

code(r"""
# ── FigS_7: output folder, style, data ──
import os, sys, json, pickle, time
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from matplotlib import rcParams
from joblib import Parallel, delayed
FIG = 'FigS_7'
ROOT = '/Users/akhilbandi/Documents/Portfolio/code_projects/Context Paper Code/GLM_encoding_model'
if ROOT not in sys.path: sys.path.insert(0, ROOT)
fig_dir = '/Users/akhilbandi/Documents/Portfolio/code_projects/Context Paper Code/GLM_encoding_model/figures/paper/FigS_7/'
os.makedirs(fig_dir, exist_ok=True)
rcParams['font.family']       = 'Arial'
rcParams['axes.spines.right'] = False
rcParams['axes.spines.top']   = False
rcParams['axes.labelsize']    = 7
rcParams['xtick.labelsize']   = 7
rcParams['ytick.labelsize']   = 7
rcParams['figure.dpi']        = 800
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)
import analysis.categorical_structure as CS, analysis.posani_data as PD
CACHE = PD.CACHE + '/'
N_JOBS = 20
CLS_C = {'TI': '#1E86B5', 'TD': '#111111', 'Int': '#BBBBBB'}
SP_T = {'mouse': 'Mouse PPC (choice)', 'fef': 'Macaque FEF (direction)'}
CTX_T = {'mouse': ('visual', 'audio'), 'fef': ('saccade', 'pursuit')}
M_COLS = [f'm{c}' for c in range(8)]
T = {tag: PD.selectivity_table(tag) for tag in ('mouse', 'fef')}

def plane(tag, animal=None):
    g = T[tag][T[tag].is_group & np.isfinite(T[tag][['s1', 's2', 'v1', 'v2']]).all(1)]
    if animal: g = g[g.animal == animal]
    return g

def cached(name, fn):
    f = CACHE + name
    if os.path.exists(f): return pd.read_csv(f)
    d = fn(); d.to_csv(f, index=False); return d

for tag in T:
    g = plane(tag)
    print(f"{SP_T[tag]}: {len(g):,} group neurons with a finite plane ({T[tag].is_group.sum():,} in the group), "
          f"{T[tag].is_resp.sum():,} responsive; r(d'1, d'2) = {np.corrcoef(g.s1, g.s2)[0, 1]:.2f}; "
          f"median noise sd of d' {np.sqrt(g.v1).median():.3f}")
""")

md(r"""
## FigS_7 a · What classes would look like

`plane_real_vs_graded_vs_classes.svg`

**What was done.** Each dot is one neuron in the invariance plane: output selectivity d′ (right − left, in units of
the neuron's trial-to-trial SD) in context 1 on the x-axis and in context 2 on the y-axis. Middle column: a synthetic
*graded* population — one elliptical cloud with the data's correlation. Right column: a synthetic *categorical*
population made of three discrete kinds of neuron — TI (same preference in both contexts), one-context (tuned in one
context only) and reversing (opposite preference) — in proportions fitted so that it has the **same correlation and the
same share of opposite-preference neurons as the real data** (so the only difference from the graded cloud is that the
neurons come in kinds). Both synthetic populations have the real data's number of neurons, overall spread, measurement
noise (each neuron's own d′ sampling SD, which matches the split-half noise: ratio 1.14 mouse, 0.96 FEF) and
neuron-to-neuron differences in strength (log-SD 0.45).

**What it shows.** The real mouse population is one continuous cloud stretched along the TI diagonal: TI (blue) and TD
(black) neurons are its two ends, joined through the middle, not separate islands. The matched class population has the
same correlation (0.73 vs 0.72) and the same share of opposite-preference neurons (7 %), yet looks different — its
neurons crowd onto the diagonal away from the origin (85 % TI / 10 % one-context / 5 % reversed). FEF is one cloud
stretched along the saccade axis; its matched class population (40 % / 45 % / 15 %) has an X-shaped structure that the
data do not have.
""")

code(r"""
def synth_plane(S, V, kind, rng, rho=None, frac=(.4, .4, .2), amp_sd=.45, spread=.25):
    # a graded or class-structured population with the data's size, spread and per-neuron noise
    n = len(S); noise = np.sqrt(V)
    sig = np.sqrt(max(np.cov(S, rowvar=False).trace() / 2 - V.mean(), .02))
    if kind == 'graded':
        r = np.corrcoef(S[:, 0], S[:, 1])[0, 1] if rho is None else rho
        s = rng.multivariate_normal([0, 0], [[1, r], [r, 1]], n)
    else:
        lab = rng.choice(3, n, p=list(frac)); amp = rng.choice([-1, 1], n); one = rng.random(n) < .5
        s = np.where(lab[:, None] == 0, np.column_stack([amp, amp]), np.where(lab[:, None] == 2, np.column_stack([amp, -amp]),
                     np.column_stack([np.where(one, amp, 0), np.where(one, 0, amp)]))).astype(float)
        s += spread * rng.normal(size=s.shape)
    s = sig * s / np.sqrt((s ** 2).mean()) * np.exp(rng.normal(0, amp_sd, n) - amp_sd ** 2)[:, None]
    return s + noise * rng.normal(size=s.shape)

def plane_summary(X):
    # correlation, and share of opposite preference among neurons tuned (|d'| >= 0.3) in both contexts
    tuned = (np.abs(X) >= .3).all(1); return np.corrcoef(X[:, 0], X[:, 1])[0, 1], (np.sign(X[tuned, 0]) != np.sign(X[tuned, 1])).mean()
def fit_fractions(S, V, step=.05):
    # class proportions (TI, one-context, reversed) whose synthetic population matches the data's summary
    target = np.array(plane_summary(S)); best = (np.inf, None)
    for p_ti in np.arange(0, 1 + 1e-9, step):
        for p_r in np.arange(0, 1 - p_ti + 1e-9, step):
            fr = (p_ti, max(1 - p_ti - p_r, 0), p_r)
            err = np.mean([np.sum((np.array(plane_summary(synth_plane(S, V, 'classes', np.random.default_rng(k), frac=fr))) - target) ** 2) for k in range(2)])
            if err < best[0]: best = (err, fr)
    return best[1]
FRAC = {tag: fit_fractions(plane(tag)[['s1', 's2']].to_numpy(), plane(tag)[['v1', 'v2']].to_numpy()) for tag in ('mouse', 'fef')}
for tag, fr in FRAC.items():
    g = plane(tag); S, V = g[['s1', 's2']].to_numpy(), g[['v1', 'v2']].to_numpy()
    print(f"{SP_T[tag]}: matched classes TI / one-context / reversed = {fr[0]:.0%} / {fr[1]:.0%} / {fr[2]:.0%};  "
          f"real r = {plane_summary(S)[0]:.2f}, opposite {plane_summary(S)[1]:.0%}  |  synthetic r = {plane_summary(synth_plane(S, V, 'classes', np.random.default_rng(9), frac=fr))[0]:.2f}, "
          f"opposite {plane_summary(synth_plane(S, V, 'classes', np.random.default_rng(9), frac=fr))[1]:.0%}")
fig, axes = plt.subplots(2, 3, figsize=(5.4, 3.7))
for r, tag in enumerate(('mouse', 'fef')):
    g = plane(tag); S, V = g[['s1', 's2']].to_numpy(), g[['v1', 'v2']].to_numpy()
    rng = np.random.default_rng(1)
    for c, (name, X) in enumerate((('real data', S), ('graded (one cloud)', synth_plane(S, V, 'graded', rng)),
                                   ('classes, matched', synth_plane(S, V, 'classes', rng, frac=FRAC[tag])))):
        ax = axes[r, c]; lim = 2.5 if tag == 'mouse' else 2.0
        if c == 0:
            for k in ('Int', 'TD', 'TI'):
                m = (g.cls == k).to_numpy(); ax.scatter(X[m, 0].clip(-lim, lim), X[m, 1].clip(-lim, lim), s=1 if tag == 'mouse' else 3, color=CLS_C[k], lw=0, alpha=.5, label=k)
            ax.legend(fontsize=5, markerscale=3, frameon=False, loc='lower right', handletextpad=.1)
        else:
            ax.scatter(X[:, 0].clip(-lim, lim), X[:, 1].clip(-lim, lim), s=1 if tag == 'mouse' else 3, color='#555555', lw=0, alpha=.4)
        for a in (0,): ax.axhline(a, color='k', lw=.3); ax.axvline(a, color='k', lw=.3)
        ax.plot([-lim, lim], [-lim, lim], ':', color='#1E86B5', lw=.5); ax.plot([-lim, lim], [lim, -lim], ':', color='#D62728', lw=.5)
        ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect('equal'); ax.tick_params(labelsize=5)
        ax.set_title(f"{'Mouse PPC' if tag == 'mouse' else 'FEF'} — {name}", fontsize=5.5)
        if c == 0: ax.set_ylabel(f"d′ {CTX_T[tag][1]}", fontsize=6)
        if r == 1 or True: ax.set_xlabel(f"d′ {CTX_T[tag][0]}", fontsize=6)
plt.tight_layout()
plt.savefig(fig_dir + 'plane_real_vs_graded_vs_classes.svg', bbox_inches='tight', facecolor='white', edgecolor='none')
plt.show()
""")

md(r"""
## FigS_7 b · The angle distribution against one elliptical cloud

`plane_angle_distribution.svg`

**What was done.** The angle of every neuron in the plane (0° = context-1 preference only, 45° = same preference in
both contexts = TI, 90° = context-2 only, 135° = opposite preference = reversed; ±180° mirrors). Bars: neurons. Blue
line: the angle distribution predicted by a single Gaussian with the data's mean and covariance. Red line: the
prediction of the **heterogeneous-strength null** — the same elliptical cloud, but neurons differ in strength (log-normal,
spread fitted to the data) and each carries its own measurement noise; this is what a graded population with strong
and weak neurons predicts (panel d shows why the single Gaussian is not enough). z: a chi-square-like distance between
the observed and predicted histograms, compared with the same distance for 1,000 simulated populations from the null
(z > 3 = the angles are not those of one cloud).

**What it shows.** The mouse angle distribution is indistinguishable from one Gaussian cloud (z = 1.1). Against the
heterogeneous-strength model it deviates (z = 5.9) through a small, smooth excess along the TI diagonal (panel d).
FEF: z = 2.5 / 2.8 (Monkey S 1.7 / 2.1; Monkey Y −0.1 / −0.3), none above 3; the one visible bump is an excess of
neurons tuned for saccade direction with near-zero pursuit tuning (0° and ±180°).
""")

code(r"""
def plane_tests(g, n_null=1000, seed=0):
    S, V = g[['s1', 's2']].to_numpy(), g[['v1', 'v2']].to_numpy()
    a = CS.angle_test(S, n_null, seed, return_hist=True); b = CS.angle_test_smn(S, V, n_null, seed, return_hist=True)
    return a, b
PLANE = {}
for key, (tag, an) in {'mouse': ('mouse', None), 'fef': ('fef', None), 'fef S': ('fef', 'S'), 'fef Y': ('fef', 'Y')}.items():
    PLANE[key] = plane_tests(plane(tag, an))
ctr = np.rad2deg((CS.ANGLE_BINS[:-1] + CS.ANGLE_BINS[1:]) / 2)
fig, axes = plt.subplots(2, 2, figsize=(5.2, 3.2), gridspec_kw={'height_ratios': [2, 1]})
for c, tag in enumerate(('mouse', 'fef')):
    a, b = PLANE[tag]
    ax = axes[0, c]
    ax.bar(ctr, a['hist_obs'] * 100, width=9, color='#BBBBBB', label='neurons')
    ax.plot(ctr, a['hist_ref'] * 100, color='#1E86B5', lw=1, label='one Gaussian cloud')
    ax.plot(ctr, b['hist_ref'] * 100, color='#D62728', lw=1, label='graded, heterogeneous strength')
    for x, lab in ((45, 'TI'), (-135, 'TI'), (0, '1 only'), (90, '2 only'), (135, 'rev'), (-45, 'rev')):
        ax.axvline(x, color='k', lw=.3, ls=':')
    ax.set_title(f"{SP_T[tag]}  n = {a['n']:,}\nz (one cloud) = {a['z']:.1f}   z (heterogeneous) = {b['z']:.1f}", fontsize=6)
    ax.set_ylabel('% of neurons', fontsize=6); ax.set_xticks([-180, -135, -90, -45, 0, 45, 90, 135, 180]); ax.tick_params(labelsize=5)
    if c == 0: ax.legend(fontsize=5, frameon=False, loc='upper left')
    ax = axes[1, c]
    ax.bar(ctr, (a['hist_obs'] - a['hist_ref']) * 100, width=9, color='#1E86B5', alpha=.6, label='− one cloud')
    ax.bar(ctr, (b['hist_obs'] - b['hist_ref']) * 100, width=4, color='#D62728', alpha=.8, label='− heterogeneous')
    ax.axhline(0, color='k', lw=.4)
    for x in (-135, -90, -45, 0, 45, 90, 135): ax.axvline(x, color='k', lw=.3, ls=':')
    ax.set_xticks([-180, -135, -90, -45, 0, 45, 90, 135, 180]); ax.tick_params(labelsize=5)
    ax.set_xlabel(f"angle (°): 45 TI · 0 / 90 {CTX_T[tag][0]} / {CTX_T[tag][1]} only · 135 reversed", fontsize=5.5)
    ax.set_ylabel('observed −\npredicted (%)', fontsize=6)
    if c == 0: ax.legend(fontsize=5, frameon=False)
plt.tight_layout()
plt.savefig(fig_dir + 'plane_angle_distribution.svg', bbox_inches='tight', facecolor='white', edgecolor='none')
plt.show()
PLANE_TAB = pd.DataFrame([dict(population=k, n=a['n'], z_one_cloud=a['z'], z_heterogeneous=b['z'], fitted_strength_logSD=b['sa'],
                               TV_one_cloud=.5 * np.abs(a['hist_obs'] - a['hist_ref']).sum(), TV_heterogeneous=.5 * np.abs(b['hist_obs'] - b['hist_ref']).sum())
                          for k, (a, b) in PLANE.items()])
PLANE_TAB.to_csv(fig_dir + 'plane_tests.csv', index=False); PLANE_TAB.round(3)
""")

md(r"""
## FigS_7 c · How far is the data from one cloud, compared with real classes?

`plane_effect_size.svg`

**What was done.** z grows with the number of neurons, so at 8,187 neurons even a tiny, smooth mismatch between the
data and any simple model becomes 'significant'. The effect size here is the share of neurons whose angle would have to
change for the observed angle histogram to match the prediction (total-variation distance, %), against the single
Gaussian (left of each pair) and the heterogeneous-strength null (right). It is shown for the real data (black diamond)
and for 20 synthetic graded, 20 matched-class and 20 '40 / 40 / 20' class populations built with each dataset's size,
spread, strength heterogeneity and noise (as in panel a). The spread of the synthetic graded dots is what sampling alone
produces.

**What it shows.** Mouse: 2.8 % (one cloud) / 4.3 % (heterogeneous) of neurons off the graded prediction, against
2.6–3.4 % expected from sampling alone in a graded population and 14–16 % for class populations with the same
correlation. FEF: 8.9 % / 9.2 %, against 7.0–7.1 % (maximum 9.1 %) for graded and 14 % for matched classes. Both
species sit at or just above the graded range and several-fold below any class population.
""")

code(r"""
def tv_one(S, V, seed):
    a = CS.angle_test(S, 2, seed, return_hist=True); b = CS.angle_test_smn(S, V, 2, seed, return_hist=True)
    return .5 * np.abs(a['hist_obs'] - a['hist_ref']).sum(), .5 * np.abs(b['hist_obs'] - b['hist_ref']).sum()
KINDS = {'graded': None, 'classes, matched': 'matched', 'classes 40/40/20': (.4, .4, .2)}
def synth_tv(tag, kind, rep):
    g = plane(tag); S, V = g[['s1', 's2']].to_numpy(), g[['v1', 'v2']].to_numpy(); rng = np.random.default_rng(rep)
    fr = FRAC[tag] if KINDS[kind] == 'matched' else KINDS[kind]
    X = synth_plane(S, V, 'graded' if kind == 'graded' else 'classes', rng, frac=fr if fr is not None else (.4, .4, .2))
    t1, t2 = tv_one(X, V, rep); return dict(species=tag, kind=kind, rep=rep, TV_one_cloud=t1, TV_heterogeneous=t2)
import warnings; warnings.filterwarnings('ignore', category=RuntimeWarning)
TVS = cached('plane_effect_size_synthetic_v2.csv', lambda: pd.DataFrame(Parallel(n_jobs=N_JOBS)(delayed(synth_tv)(tag, kind, rep)
             for tag in ('mouse', 'fef') for kind in KINDS for rep in range(20))))
fig, axes = plt.subplots(1, 2, figsize=(4.6, 2.0))
KC = {'graded': '#999999', 'classes, matched': '#D62728', 'classes 40/40/20': '#F4A582'}
for c, tag in enumerate(('mouse', 'fef')):
    ax = axes[c]; real = PLANE_TAB.set_index('population').loc[tag]
    for i, (kind, col) in enumerate(list(KC.items()) + [('real', 'k')]):
        for j, (metric, dx) in enumerate((('TV_one_cloud', -.17), ('TV_heterogeneous', .17))):
            if kind == 'real':
                ax.scatter([i + dx], [real[metric] * 100], s=18, color='k', marker='D' if j else 'd', zorder=3)
            else:
                v = TVS[(TVS.species == tag) & (TVS.kind == kind)][metric] * 100
                ax.scatter(np.full(len(v), i + dx) + np.random.default_rng(i).uniform(-.06, .06, len(v)), v, s=3, color=col, lw=0, alpha=.5 if j == 0 else 1)
    ax.set_xticks(range(4)); ax.set_xticklabels(['graded', 'classes,\nmatched', 'classes\n40/40/20', 'real'], fontsize=5)
    ax.set_ylabel('neurons off the prediction (%)\nleft: one cloud · right: heterogeneous', fontsize=5.5); ax.set_title(SP_T[tag], fontsize=6); ax.set_ylim(0, None); ax.tick_params(labelsize=5)
plt.tight_layout()
plt.savefig(fig_dir + 'plane_effect_size.svg', bbox_inches='tight', facecolor='white', edgecolor='none')
plt.show()
print(TVS.groupby(['species', 'kind'])[['TV_one_cloud', 'TV_heterogeneous']].agg(['median', 'max']).mul(100).round(1))
""")

md(r"""
## FigS_7 d · Where the extra neurons sit

`plane_sector_excess.svg`

**What was done.** Classes and a merely *stretched* cloud leave different fingerprints. Discrete TI / one-context /
reversed kinds put extra neurons on the one-context axes and the reversed diagonal as well as on the TI diagonal; a
cloud that is simply elongated along the TI direction adds neurons only on that diagonal. The plane is cut into three
sectors (±15° around the TI diagonal, around the four one-context axes, and around the reversed diagonal; the rest is
'between'), and for each sector the observed share of neurons minus the share predicted by the heterogeneous-strength
null is shown (bars), with the 95 % range of the same difference in 500 populations simulated from the null (grey) and,
for 20 matched-class populations, the same difference against each population's own fitted null (red dots).

**What it shows.** Measured against their own graded null, class populations carry a clear fingerprint: +13 % (mouse) /
+10 % (FEF) extra neurons on the TI diagonal and fewer on the one-context axes. The real mouse population has +1.8 % on
the TI diagonal (graded range ±1.1 %; p = 0.004) and −1.1 % on the reversed diagonal, nothing on the axes: a cloud a
little more elongated along the TI direction than the heterogeneous model predicts — about one-seventh of the class
fingerprint, and without its axis deficit. FEF shows the opposite pattern: +6.2 % on the one-context axes (graded range
−3.4 to +2.6 %; p = 0.002), almost all on the saccade axis, and −2.5 % on the TI diagonal. That is not the class
fingerprint either; it says that more FEF direction neurons have near-zero pursuit tuning than an elliptical cloud
allows (a graded population in which each neuron's pursuit gain varies independently of its saccade gain would do this;
not yet tested).

**How to frame it.** In both species TI and TD are the two ends of one graded population: the quartile labels are cuts
on a continuum, which is what the 'dial' language of Figs 3–4 assumes. The small departures from a single elliptical
cloud are stretches of the cloud (mouse: along TI; FEF: along the saccade axis), not additional kinds of neuron.
""")

code(r"""
SECT = {'TI diagonal': (45, -135), 'one-context axes': (0, 90, 180, -90), 'reversed diagonal': (135, -45)}
def sector_share(X):
    phi = np.rad2deg(np.arctan2(X[:, 1], X[:, 0])); out = {}
    for k, cs in SECT.items():
        out[k] = np.mean(np.any([np.abs((phi - c + 180) % 360 - 180) <= 15 for c in cs], 0))
    return out
def sector_excess(tag, n_null=500):
    g = plane(tag); S, V = g[['s1', 's2']].to_numpy(), g[['v1', 'v2']].to_numpy()
    model = CS.smn_fit(S, V, seed=0); rng = np.random.default_rng(11)
    ref = sector_share(CS.smn_sample(model, rng, 100)); obs = sector_share(S)
    nul = pd.DataFrame([sector_share(CS.smn_sample(model, rng)) for _ in range(n_null)])
    def own_excess(X, k):   # a synthetic population against ITS OWN fitted graded null, like the data
        m = CS.smn_fit(X, V, seed=k); r = sector_share(CS.smn_sample(m, np.random.default_rng(k + 50), 100)); o = sector_share(X)
        return {kk: o[kk] - r[kk] for kk in SECT}
    cls = pd.DataFrame([own_excess(synth_plane(S, V, 'classes', np.random.default_rng(k), frac=FRAC[tag]), k) for k in range(20)])
    grd = pd.DataFrame([own_excess(synth_plane(S, V, 'graded', np.random.default_rng(k)), k) for k in range(20)])
    rows = []
    for k in SECT:
        rows.append(dict(species=tag, sector=k, observed=obs[k], predicted=ref[k], excess=obs[k] - ref[k],
                         null_lo=np.percentile(nul[k] - ref[k], 2.5), null_hi=np.percentile(nul[k] - ref[k], 97.5),
                         classes_excess=cls[k].median(), graded_excess=grd[k].median(),
                         p=(np.sum(np.abs(nul[k] - ref[k]) >= abs(obs[k] - ref[k])) + 1) / (n_null + 1)))
    return rows, cls, ref
SE = []; CLS_SE = {}
fig, axes = plt.subplots(1, 2, figsize=(4.4, 1.9), sharey=True)
for c, tag in enumerate(('mouse', 'fef')):
    rows, cls, ref = sector_excess(tag); SE += rows; d = pd.DataFrame(rows); ax = axes[c]; x = np.arange(len(SECT))
    ax.bar(x, d.excess * 100, color='#555555', width=.5, label='real')
    ax.vlines(x, d.null_lo * 100, d.null_hi * 100, color='#BBBBBB', lw=4, alpha=.8, label='graded null, 95 %')
    for i, k in enumerate(SECT): ax.scatter(np.full(len(cls), i + .32), cls[k] * 100, s=3, color='#D62728', lw=0, label='matched classes' if i == 0 else None)
    ax.axhline(0, color='k', lw=.4); ax.set_xticks(x); ax.set_xticklabels([k.replace(' ', '\n', 1) for k in SECT], fontsize=5)
    ax.set_title(SP_T[tag], fontsize=6); ax.tick_params(labelsize=5)
    if c == 0: ax.set_ylabel('observed − predicted\n(% of neurons)', fontsize=6); ax.legend(fontsize=4.5, frameon=False)
plt.tight_layout()
plt.savefig(fig_dir + 'plane_sector_excess.svg', bbox_inches='tight', facecolor='white', edgecolor='none')
plt.show()
SE = pd.DataFrame(SE); SE.to_csv(fig_dir + 'plane_sector_excess.csv', index=False); SE.round(4)
""")

md(r"""
## FigS_7 e · Calibration: which null models can be trusted

`calibration_nulls.svg`

**What was done.** Before the data, every test was run on synthetic populations where the answer is known:
*graded* ones that must NOT be called categorical (isotropic Gaussian selectivity; 'uneven' selectivity dominated by a
few variables; 50 % neurons with no selectivity at all; skewed, log-normal firing rates; cosine direction tuning with
preferred directions spread around the circle, the FEF-like 'ring'; and a graded TI tendency), and *categorical* ones
that must be (k-means-style clusters; a ring in which 30 % of neurons flip preference between tasks; TI / one-context /
reversed classes). 300 neurons (the size of a Posani et al. area), 8 repeats each; the cell colour is the fraction of
repeats called clustered (ePAIRS z < −3).

Null models compared (all fitted to the data, then put through the same z-score + PCA + nearest-neighbour steps):
*log-normal, own PCs* = the published pipeline; *Gaussian* / *log-normal, data PCs* = the same null, but every null
draw keeps the data's number of PCs; *post-PCA Gaussian* = the older pipeline (Hirokawa et al. 2019; our earlier
`nulls_labelfree/a4_structure.py`); *copula* = every condition keeps its exact distribution across neurons, dependence
between conditions from one Gaussian (our choice).

**What it shows.** Only the copula null with the data's number of PCs gives no false positive on any graded population
while detecting every clustered one it can. The published pipeline calls the direction ring categorical (z −21): the
90 %-variance rule keeps 2 PCs for the ring but 9–10 for its log-normal null, so the two are compared in different
spaces; fixing the PC count cures it. Gaussian nulls call skewed (log-normal) rates categorical (z −8), and the post-PCA
null of our earlier `nulls_labelfree/a4_structure.py` also fails on 'uneven' populations — **the earlier a4 ePAIRS
numbers (mouse z 3.1, FEF z 22) should be retired**. No null detects TI / TD classes from the whole 8-condition profile
at 300 neurons (the class structure lives in 2 of 7 dimensions), which is why panels a–d use the targeted plane test.
""")

code(r"""
SCEN = [('gaussian', 'graded', lambda r: CS.synth_population('gaussian', 300, rng=r) + 6),
        ('uneven', 'graded', lambda r: CS.synth_population('uneven', 300, rng=r) + 6),
        ('junk 50%', 'graded', lambda r: CS.synth_population('junk', 300, rng=r) + 6),
        ('log-normal rates', 'graded', lambda r: CS.synth_population('lognormal', 300, rng=r)),
        ('direction ring', 'graded', lambda r: CS.synth_population('ring', 300, rng=r)),
        ('TI/TD graded', 'graded', lambda r: CS.synth_invariance('graded', 300, rng=r)[0] + 6),
        ('clusters', 'categorical', lambda r: CS.synth_population('clusters', 300, rng=r, spread=0.4) + 8),
        ('ring + 30% flipped', 'categorical', lambda r: CS.synth_population('ring_flip', 300, rng=r)),
        ('TI/TD classes', 'categorical', lambda r: CS.synth_invariance('classes', 300, rng=r)[0] + 6)]
NULLS = [('lognormal', 'original', 'own'), ('gaussian', 'original', 'data'), ('lognormal', 'original', 'data'),
         ('gaussian', 'post', 'own'), ('copula', 'original', 'data')]
def calib_one(si, rep):
    name, truth, gen = SCEN[si]; R = gen(np.random.default_rng(1000 * si + rep)); R = R[(R > 0).all(1)]; out = []
    for null, space, nc in NULLS:
        r = CS.epairs(R, n_null=300, null=null, null_space=space, ncomp_null=nc, seed=rep)
        out.append(dict(scenario=name, truth=truth, rep=rep, null=f'{null}-{space}-{nc}', z=r['z'], n=r['n'], n_comp=r['n_comp'], d_angle=r['angle_obs'] - r['angle_null']))
    return out
CAL = cached('synthetic_calibration_epairs_N300.csv', lambda: pd.DataFrame([x for r in Parallel(n_jobs=N_JOBS)(delayed(calib_one)(si, rep) for si in range(len(SCEN)) for rep in range(8)) for x in r]))
NULL_T = {'lognormal-original-own': 'log-normal,\nown PCs\n(published)', 'gaussian-original-data': 'Gaussian,\ndata PCs',
          'lognormal-original-data': 'log-normal,\ndata PCs', 'gaussian-post-own': 'post-PCA\nGaussian\n(earlier a4)', 'copula-original-data': 'copula,\ndata PCs\n(ours)'}
order = [s[0] for s in SCEN]
F = CAL.assign(called=CAL.z < -3).pivot_table(index='scenario', columns='null', values='called', aggfunc='mean').loc[order, list(NULL_T)]
Z = CAL.pivot_table(index='scenario', columns='null', values='z', aggfunc='median').loc[order, list(NULL_T)]
fig, ax = plt.subplots(figsize=(3.6, 2.8))
truth = np.array([s[1] for s in SCEN])
# graded rows: red = false positive; categorical rows: blue = detected
img = np.where(truth[:, None] == 'graded', F.to_numpy(), np.nan); img2 = np.where(truth[:, None] == 'categorical', F.to_numpy(), np.nan)
ax.imshow(img, cmap='Reds', vmin=0, vmax=1, aspect='auto'); ax.imshow(img2, cmap='Blues', vmin=0, vmax=1, aspect='auto')
for i in range(F.shape[0]):
    for j in range(F.shape[1]):
        ax.text(j, i, f'{F.iloc[i, j]:.0%}\n({Z.iloc[i, j]:.1f})', ha='center', va='center', fontsize=4.5, color='k')
ax.axhline(5.5, color='k', lw=.8)
ax.set_xticks(range(F.shape[1])); ax.set_xticklabels(NULL_T.values(), fontsize=4.5)
ax.set_yticks(range(F.shape[0])); ax.set_yticklabels([f'{s} ({t})' for s, t in zip(order, truth)], fontsize=5)
ax.set_title('fraction called clustered (median z)\nred = false positive on a graded population, blue = detection', fontsize=5.5)
plt.tight_layout()
plt.savefig(fig_dir + 'calibration_nulls.svg', bbox_inches='tight', facecolor='white', edgecolor='none')
plt.show()
""")

md(r"""
## FigS_7 f · Calibration: strong and weak neurons in the same population

`calibration_heterogeneous_strength.svg`

**What was done.** Real populations mix strong and weak neurons measured with the same noise. Graded populations
(left) and TI / one-context / reversed classes (right) were simulated with neuron strengths varying log-normally (x-axis:
log-SD; the data's fitted value is ≈ 0.45–0.5, dashed), 1,000 or 8,000 neurons, 5 repeats. Top: the invariance-plane
angle test with a single Gaussian null (the published choice) vs the heterogeneous-strength null. Bottom: whole-profile
ePAIRS with the Gaussian and copula nulls (negative = clustered for ePAIRS; the plane test is two-sided, z > 3).

**What it shows.** With a single Gaussian null the plane test calls graded populations categorical as soon as neurons
differ in strength (8,000 neurons: z 3.0 at log-SD 0.5, 14 at 0.8); the heterogeneous-strength null stays near zero at
the data's spread (−0.5 at 0.5) and still detects classes (z 26 at 8,000 neurons). For whole-profile ePAIRS,
strength heterogeneity pushes z positive (conservative, no false positives) and costs power: at the data's spread,
planted classes are still detected with 8,000 neurons (copula z −5.0) but not with 1,000 (−0.6).
""")

code(r"""
def het_plane(scen, amp_sd, n, rep, noise=.5):
    rng = np.random.default_rng(rep + 1000 * n + int(amp_sd * 100))
    if scen == 'graded': s = rng.multivariate_normal([0, 0], [[1, .7], [.7, 1]], n)
    else:
        lab = rng.choice(3, n, p=[.4, .4, .2]); amp = rng.choice([-1, 1], n); o = rng.random(n) < .5
        s = np.where(lab[:, None] == 0, np.column_stack([amp, amp]), np.where(lab[:, None] == 2, np.column_stack([amp, -amp]), np.column_stack([np.where(o, amp, 0), np.where(o, 0, amp)]))).astype(float) + .25 * rng.normal(size=(n, 2))
    a = np.exp(rng.normal(0, amp_sd, n))[:, None]
    S = s * a + rng.normal(0, noise, (n, 2)); v = np.full(n, noise ** 2)
    D = CS.binary_design(3); C = np.column_stack([D[:, :6], D[:, 0] * D[:, 1] * D[:, 2]])
    F = np.column_stack([np.zeros(n), (s[:, 0] + s[:, 1]) / 2, np.zeros(n), (s[:, 0] - s[:, 1]) / 2, np.zeros((n, 3))]); F[:, [0, 2, 4, 5, 6]] = .5 * rng.normal(size=(n, 5))
    R = 5 + (a * F) @ C.T + rng.normal(0, noise, (n, 8))
    return dict(scen=scen, amp_sd=amp_sd, n=n, rep=rep, plane_gauss=CS.angle_test(S, 300, rep)['z'], plane_het=CS.angle_test_smn(S, v, 300, rep)['z'],
                epairs_gauss=CS.epairs(R, 300, null='gaussian', ncomp_null='data', seed=rep)['z'], epairs_copula=CS.epairs(R, 300, null='copula', ncomp_null='data', seed=rep)['z'])
HET = cached('synthetic_calibration_heterogeneous.csv', lambda: pd.DataFrame(Parallel(n_jobs=N_JOBS)(delayed(het_plane)(sc, a, n, r)
             for sc in ('graded', 'classes') for a in (0.0, 0.5, 0.8, 1.2) for n in (1000, 8000) for r in range(5))))
fig, axes = plt.subplots(2, 2, figsize=(4.4, 3.2), sharex=True)
for c, scen in enumerate(('graded', 'classes')):
    for r, (cols, thr) in enumerate([((('plane_gauss', 'one Gaussian'), ('plane_het', 'heterogeneous')), 3),
                                     ((('epairs_gauss', 'Gaussian'), ('epairs_copula', 'copula')), -3)]):
        ax = axes[r, c]
        for (col, lab), clr in zip(cols, ('#1E86B5', '#D62728')):
            for n, ls in ((1000, '--'), (8000, '-')):
                d = HET[(HET.scen == scen) & (HET.n == n)].groupby('amp_sd')[col].median()
                ax.plot(d.index, d.values, ls, color=clr, lw=.8, label=f'{lab}, n={n:,}')
        ax.axhline(thr, color='k', lw=.4, ls=':'); ax.axhline(0, color='k', lw=.3); ax.axvspan(.45, .5, color='#CCCCCC', alpha=.6)
        ax.set_title(f"{'graded (no classes)' if scen == 'graded' else 'planted classes'} — {'plane angle test' if r == 0 else 'whole-profile ePAIRS'}", fontsize=5.5)
        ax.set_ylabel('median z', fontsize=6); ax.tick_params(labelsize=5); ax.set_yscale('symlog', linthresh=5)
        if r == 1: ax.set_xlabel('neuron-to-neuron strength spread (log-SD)', fontsize=6)
        if c == 0: ax.legend(fontsize=4.5, frameon=False)
plt.tight_layout()
plt.savefig(fig_dir + 'calibration_heterogeneous_strength.svg', bbox_inches='tight', facecolor='white', edgecolor='none')
plt.show()
""")

md(r"""
## FigS_7 g · Whole-profile ePAIRS on our data and on the Posani et al. areas

`epairs_ours_vs_ibl.svg`

**What was done.** The published whole-profile ePAIRS (8 conditions here, their 16 conditions for the IBL areas),
run on (i) the 16 IBL areas released with Posani et al. (their `mfr_all_conditions.pck`; their published z in grey,
our re-run of their exact pipeline, and the calibrated copula null), and (ii) our populations: choice / direction
neurons, all responsive neurons, and FEF by monkey. Because z scales with the number of neurons (a Posani area has
~50–500; our mouse group has 8,187), our populations are also shown as the median z of 20 random subsamples of 300
neurons. Right: the effect size, observed / null nearest-neighbour angle (< 1 = neurons closer together than the null).

**What it shows.** Their pipeline, re-run by us on their data, reproduces the published values (VISp −4.6 vs −4.5; MOs
−3.91 vs −3.91; ACAd −1.67 vs −1.64). Under the calibrated copula null only VISp stays categorical (z −4.7; nearest
neighbours 27 % closer than the null). MOs, called categorical by ePAIRS in the paper, falls to −1.5: its published value
comes from the PC-count mismatch of panel e. Our populations have angle ratios of 0.88–0.95, the range of the
non-categorical association areas (ACAd, AId, PL 0.91; AUDp 0.89) and far from VISp (0.73). Their large full-sample z
values (mouse −11.7 group, −17.9 responsive) reflect the number of neurons: at 300 neurons, the size of a Posani area,
the median z is −1.3 to −2.6, inside the non-categorical range. FEF with the log-normal null (the published choice for
spike rates): +2.4 (direction group) and −0.1 (all responsive).

**How to frame it.** By Posani et al.'s own criterion, run with a calibrated null, mouse PPC and macaque FEF are
non-categorical, like the association areas of their survey.
""")

code(r"""
IBL_DIR = CACHE + 'posani2026_reference/'   # copy of github.com/realwsq/clustering-analysis data (commit in SOURCE_COMMIT.txt)
mfr = pickle.load(open(IBL_DIR + 'mfr_all_conditions.pck', 'rb'))
pub = pickle.load(open(IBL_DIR + 'results_supplfig6_condition_space_ICFalse.pk', 'rb')); pubz = dict(zip(pub['region'], pub['epairs_z']))
POPS = {}
for area in pub['region']:      # their preprocessing: per-session trial means per condition, neurons with every mean > 0
    conds = list(mfr[area][0].keys()); R = np.concatenate([np.stack([d[c].mean(0) for c in conds], 1) for d in mfr[area]])
    POPS[f'IBL {area}'] = R[(R > 0).all(1)]
for tag in ('mouse', 'fef'):
    t = T[tag][np.isfinite(T[tag][M_COLS]).all(1)]
    POPS[f'{tag} group'] = t[t.is_group][M_COLS].to_numpy(); POPS[f'{tag} responsive'] = t[t.is_resp][M_COLS].to_numpy()
    if tag == 'fef':
        for mk in 'SY': POPS[f'fef group {mk}'] = t[t.is_group & (t.animal == mk)][M_COLS].to_numpy()
VARIANTS = [('lognormal', 'own', 5000), ('lognormal', 'data', 2000), ('gaussian', 'data', 2000), ('copula', 'data', 2000)]
def run_pop(name, v):
    R = POPS[name]; null, nc, nn = v
    if null == 'lognormal': R = R[(R > 0).all(1)]
    if len(R) < 40 or (null == 'lognormal' and len(R) < 0.5 * len(POPS[name])): return None    # mouse dF/F: no log-normal null
    r = CS.epairs(R, nn, null=null, ncomp_null=nc, seed=0)
    return dict(pop=name, null=f'{null}/{nc}PC', n=r['n'], n_comp=r['n_comp'], ratio=r['angle_obs'] / r['angle_null'], z=r['z'])
def run_sub(name, rep, n=300):
    R = POPS[name]; idx = np.random.default_rng(rep).choice(len(R), n, replace=False)
    r = CS.epairs(R[idx], 1000, null='copula', ncomp_null='data', seed=rep); return dict(pop=name, rep=rep, z=r['z'], ratio=r['angle_obs'] / r['angle_null'])
RES = cached('epairs_ibl_anchor_and_ours.csv', lambda: pd.DataFrame([r for r in Parallel(n_jobs=N_JOBS)(delayed(run_pop)(k, v) for k in POPS for v in VARIANTS) if r]))
SUB = cached('epairs_ours_N300_copula.csv', lambda: pd.DataFrame(Parallel(n_jobs=N_JOBS)(delayed(run_sub)(k, rep) for k in POPS if not k.startswith('IBL') and len(POPS[k]) > 300 for rep in range(20))))
W = RES.pivot_table(index='pop', columns='null', values='z')
W['published'] = [pubz.get(p.replace('IBL ', ''), np.nan) for p in W.index]
W['ratio'] = RES[RES.null == 'copula/dataPC'].set_index('pop').ratio
W['N300'] = SUB.groupby('pop').z.median(); W['n'] = RES.groupby('pop').n.max()
ibl = [p for p in W.index if p.startswith('IBL')]; ours = ['mouse group', 'mouse responsive', 'fef group', 'fef group S', 'fef group Y', 'fef responsive']
rows = ibl + ours
fig, axes = plt.subplots(1, 2, figsize=(5.4, 3.2), gridspec_kw={'width_ratios': [3, 1.3]})
ax = axes[0]; y = np.arange(len(rows))[::-1]
ax.scatter(W.loc[rows, 'published'], y, s=10, color='#BBBBBB', label='published (their run)', zorder=3)
ax.scatter(W.loc[rows, 'lognormal/ownPC'], y, s=6, marker='x', color='#555555', lw=.6, label='their pipeline, our re-run', zorder=4)
ax.scatter(W.loc[rows, 'copula/dataPC'], y, s=10, color='#D62728', label='copula null (calibrated)', zorder=5)
ax.scatter(W.loc[rows, 'N300'], y, s=14, facecolor='none', edgecolor='#D62728', lw=.6, label='copula, 300-neuron subsamples', zorder=5)
ax.axvline(-3, color='k', lw=.4, ls=':'); ax.axvline(0, color='k', lw=.3)
ax.set_yticks(y); ax.set_yticklabels([f"{p.replace('IBL ', '')} (n={int(W.loc[p, 'n']):,})" for p in rows], fontsize=4.5)
ax.axhline(len(ours) - .5, color='k', lw=.5)
ax.set_xlabel('ePAIRS z (negative = clustered)', fontsize=6); ax.set_xscale('symlog', linthresh=5); ax.tick_params(labelsize=5)
ax.set_xticks([-20, -10, -5, -3, 0, 3]); ax.set_xticklabels(['−20', '−10', '−5', '−3', '0', '3'])
ax.legend(fontsize=4.5, frameon=False, loc='lower left')
ax = axes[1]
ax.barh(y, W.loc[rows, 'ratio'] - 1, left=1, color=['#999999' if p.startswith('IBL') else '#D62728' for p in rows], height=.7)
ax.axvline(1, color='k', lw=.4); ax.set_yticks([]); ax.set_xlabel('angle obs / null\n(copula)', fontsize=6); ax.tick_params(labelsize=5)
plt.tight_layout()
plt.savefig(fig_dir + 'epairs_ours_vs_ibl.svg', bbox_inches='tight', facecolor='white', edgecolor='none')
plt.show()
W.loc[rows].round(3).to_csv(fig_dir + 'epairs_ours_vs_ibl.csv'); W.loc[rows].round(3)
""")

md(r"""
## Summary

* **TI and TD are the tails of one graded population in both species (a–d).** The invariance plane is one elliptical
  cloud: the mouse matches a single Gaussian (z = 1.1), and both species deviate from a graded model by a few percent of
  neurons, against 14–16 % for class populations with the same correlation and reversal share. The residual departures
  are stretches of the cloud (mouse along TI, FEF along the saccade axis), opposite to or far smaller than the class
  fingerprint.
* **Whole-profile ePAIRS (Posani et al.'s test) calls both areas non-categorical (g)** once the null is calibrated:
  effect sizes like their association areas (ACAd / AId / PL), not like VISp.
* **Method (e–f).** The published null (log-normal, per-draw PC count) and the Gaussian / post-PCA nulls give false
  positives on graded populations; the copula null with the data's PC count (whole profile) and the heterogeneous-
  strength null (plane) are calibrated on every graded scenario and keep power for planted classes. Their MOs call does
  not survive this correction; VISp does.
* Still to do (step 2): the silhouette / k-means version of the test with the variable footprint, a sweep of the
  responsiveness gate, the Fig. 2 pre-movement window as a window check, and a graded null with independent task gains
  for the FEF saccade-axis excess.
""")

nb = {'cells': cells, 'metadata': {'kernelspec': {'display_name': 'runyan_lab_alignment', 'language': 'python', 'name': 'python3'},
                                   'language_info': {'name': 'python'}}, 'nbformat': 4, 'nbformat_minor': 5}
with open(OUT, 'w') as f:
    json.dump(nb, f, indent=1)
print('wrote', OUT)
