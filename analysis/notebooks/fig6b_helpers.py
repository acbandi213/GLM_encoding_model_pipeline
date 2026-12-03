"""
fig6b_helpers.py
================
Shared machinery for Figure_6b_rule_coding.ipynb (uni -> ICG rule-coding analyses).

Design:
  - All heavy computation lives here, cached to fig6b_cache/ so the notebook
    re-runs in minutes. Delete a cache file to force recomputation.
  - Every reconstruction of model predictions goes through SessionScorer, which
    (a) applies the context filter BEFORE using stored masks (masks index the
        context-filtered frame array), and
  - (b) reproduces the pipeline's exact FDE conventions (core.glm_class.deviance:
        stable(eps=1e-33), no clipping of the exponential link, and the
        frac_dev[mean_y == 0] = 0 guard).
  - validate() must pass (r > 0.99 per context) before any downstream number
    from a scorer is trusted; gate_all_sessions() runs this for every session.
"""

import os
import sys
import pickle
import hashlib
import numpy as np
import pandas as pd

from pathlib import Path

_GLM_DIR = str(next(p for p in [Path(__file__).resolve().parent,
                                *Path(__file__).resolve().parents]
                    if (p / 'core' / 'session_pipeline.py').exists()))
if _GLM_DIR not in sys.path:
    sys.path.insert(0, _GLM_DIR)

from core.session_pipeline import BASE_DATA_PATH, open_glm_stacked_data
from config.session_registry_multisensory import (
    PPC_AVC_PRIMING, PPC_VACANT, CROSS_TASK_PAIRS,
)

CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fig6b_cache')
os.makedirs(CACHE_DIR, exist_ok=True)

EPS_STABLE = 1e-33          # core.glm_class.stable()
RESP_THRESHOLD = 0.1
CI_THRESH = 0.1
CD_THRESH = 0.8

# Fixed design-matrix column ranges (identical across tasks; verified against
# glm_data_stacked group_indices and feature_group_size).
GROUP_SLICES = {
    'position_only':  slice(0, 10),
    'audio_context':  slice(10, 20),
    'audio_stim':     slice(20, 30),
    'visual_context': slice(30, 40),
    'visual_stim':    slice(40, 50),
    'velocity':       slice(50, 70),
    'choice_spatial': slice(70, 130),
    'turn_onset':     slice(130, 138),
    'outcome':        slice(138, 150),
}
FINE_GROUPS = list(GROUP_SLICES.keys())

# Model registry: model key -> (results dir, file prefix, fit contexts)
MODELS = {
    'priming_uni':      ('GLM_priming_uni_results',              'glm_priming_uni',              (1, 2)),
    'priming_uni_cpl':  ('GLM_priming_uni_coupling_results',     'glm_priming_uni_cpl',          (1, 2)),
    'vacant_co':        ('GLM_vacant_conflict_only_results',     'glm_vacant_conflict_only',     (1, 2)),
    'vacant_co_cpl':    ('GLM_vacant_conflict_only_coupling_results', 'glm_vacant_conflict_only_cpl', (1, 2)),
    'vacant_all':       ('GLM_vacant_all_results',               'glm_vacant_all',               (0, 1, 2)),
    'vacant_all_cpl':   ('GLM_vacant_all_coupling_results',      'glm_vacant_all_cpl',           (0, 1, 2)),
    'cross_task':       ('GLM_cross_task_results',               'glm_cross_task',               (1, 2)),
}

PRIM_TO_VAC = {(m, p): v for m, prs in CROSS_TASK_PAIRS.items() for p, v in prs}
VAC_TO_PRIM = {(m, v): p for m, prs in CROSS_TASK_PAIRS.items() for p, v in prs}

# Sessions actually usable for paired analyses (KO-6-00 2026-04-07 has no
# priming fit; excluded from pairs but kept in VACANT-only analyses).
def paired_sessions():
    out = []
    for m, prs in CROSS_TASK_PAIRS.items():
        for p, v in prs:
            if os.path.exists(_full_path(m, p, 'priming_uni')) and \
               os.path.exists(_full_path(m, v, 'vacant_co')):
                out.append((m, p, v))
    return out


def vacant_sessions():
    return [(m, d) for m, dates in PPC_VACANT.items() for d in dates
            if os.path.exists(_full_path(m, d, 'vacant_co'))]


# ---------------------------------------------------------------------------
# Low-level IO
# ---------------------------------------------------------------------------

def _full_path(mouse, date, model):
    mdir, prefix, _ = MODELS[model]
    return os.path.join(BASE_DATA_PATH, mouse, date, mdir, f'{prefix}_full.pkl')


def _lesion_path(mouse, date, model):
    mdir, prefix, _ = MODELS[model]
    return os.path.join(BASE_DATA_PATH, mouse, date, mdir, f'{prefix}_lesion_all.pkl')


def load_full(mouse, date, model):
    with open(_full_path(mouse, date, model), 'rb') as f:
        return pickle.load(f)


def load_lesion(mouse, date, model):
    p = _lesion_path(mouse, date, model)
    if not os.path.exists(p):
        return None
    with open(p, 'rb') as f:
        return pickle.load(f)


def cache(name, fn, *args, refresh=False, **kwargs):
    """Disk-cache fn() result under fig6b_cache/<name>.pkl."""
    path = os.path.join(CACHE_DIR, f'{name}.pkl')
    if os.path.exists(path) and not refresh:
        with open(path, 'rb') as f:
            return pickle.load(f)
    out = fn(*args, **kwargs)
    with open(path, 'wb') as f:
        pickle.dump(out, f)
    return out


# ---------------------------------------------------------------------------
# Exact-FDE scoring engine
# ---------------------------------------------------------------------------

def _stable(x):
    return x + EPS_STABLE


class SessionScorer:
    """
    Reconstruct one model's predictions on one session and score FDE on
    arbitrary frame subsets, exactly reproducing the fitting pipeline's
    conventions.

    Parameters
    ----------
    mouse, date : session identifiers. `date` is the session whose stacked
        data is loaded (for cross-task scoring pass the VACANT date).
    model : key into MODELS; the _full.pkl this model saved for (mouse, date)
        supplies the weights, unless weights_from is given.
    weights_from : optional (mouse, date, model) triple to take weights/w0
        from a different fit (e.g. cross-task weights stored under the VACANT
        date, or priming weights applied to VACANT data).
    contexts : contexts used to filter frames before scoring. Defaults to the
        model's fit contexts. Stored masks are only meaningful when this
        matches the fit contexts.
    """

    def __init__(self, mouse, date, model, weights_from=None, contexts=None,
                 verbose=False, stacked=None):
        self.mouse, self.date, self.model = mouse, date, model
        src = weights_from or (mouse, date, model)
        self.full_res = load_full(*src)
        _, _, fit_ctx = MODELS[model]
        self.contexts = tuple(contexts) if contexts is not None else tuple(fit_ctx)

        if stacked is None:
            stacked = open_glm_stacked_data(mouse, date, print_summary=False)
        X, Y, metadata, *_ = stacked
        keep = np.isin(metadata['context'], self.contexts)
        self.meta = {k: np.asarray(v)[keep] for k, v in metadata.items()}
        X = np.asarray(X, np.float64)[keep]
        Y = np.asarray(Y, np.float64)[keep]

        W  = np.asarray(self.full_res['weights'], np.float64)      # (150, N)
        w0 = np.asarray(self.full_res['w0'], np.float64).reshape(1, -1)
        if X.shape[1] != W.shape[0]:
            raise ValueError(f'{mouse}/{date}: X has {X.shape[1]} cols, '
                             f'weights expect {W.shape[0]}')

        mu = np.exp(w0 + X @ W)                                    # pipeline: no clip
        # Pointwise model deviance + y*log(y) terms, precomputed once so any
        # frame-subset FDE is just row sums (float32 to bound memory).
        logy = np.log(_stable(Y))
        self._dev_model_pt = (2.0 * (Y * (logy - np.log(_stable(mu))) + mu - Y)).astype(np.float32)
        self._ylogy = (Y * logy).astype(np.float32)
        self._ysum_pt = Y.astype(np.float32)
        self.X = X.astype(np.float32)
        self.n_neurons = W.shape[1]
        self.W, self.w0 = W, w0
        del mu, logy, Y, X
        if verbose:
            print(f'  scorer ready: {mouse}/{date} [{model}] '
                  f'{self._dev_model_pt.shape[0]:,} frames x {self.n_neurons} neurons')

    # -- frame selectors ---------------------------------------------------
    def frames(self, context=None, test_only=True, extra_mask=None):
        """Row indices into the (context-filtered) frame array."""
        n = self._dev_model_pt.shape[0]
        m = np.ones(n, bool)
        if test_only:
            tm = self.full_res.get('test_masks', {})
            if context is not None and context in tm:
                m &= np.asarray(tm[context], bool)
            elif 'combined_test_mask' in self.full_res:
                m &= np.asarray(self.full_res['combined_test_mask'], bool)
            if context is not None and context not in tm:
                m &= (self.meta['context'] == context)
        elif context is not None:
            m &= (self.meta['context'] == context)
        if extra_mask is not None:
            m &= extra_mask
        return np.flatnonzero(m)

    # -- scoring -----------------------------------------------------------
    def fde(self, rows, clip=True):
        """Per-neuron fraction deviance explained on the given frame rows,
        matching core.glm_class.deviance (incl. the mean_y==0 guard) AND the
        pipeline's storage convention np.maximum(fde, 0) (clip=True).
        Stored test_frac_dev / test_frac_dev_per_ctx are clipped, so every
        index built from stored values (CPI/RPI) implicitly uses clip=True."""
        rows = np.asarray(rows)
        n = len(rows)
        if n == 0:
            return np.full(self.n_neurons, np.nan)
        d_model = self._dev_model_pt[rows].sum(axis=0, dtype=np.float64)
        S       = self._ysum_pt[rows].sum(axis=0, dtype=np.float64)
        ylogy   = self._ylogy[rows].sum(axis=0, dtype=np.float64)
        mean_y  = S / n
        # null deviance: 2*[sum(y log y) - S*log(mean)] (the +mu-y terms cancel)
        d_null  = 2.0 * (ylogy - S * np.log(_stable(mean_y)))
        out = 1.0 - d_model / _stable(d_null)
        out[mean_y == 0] = 0.0
        return np.maximum(out, 0.0) if clip else out

    def rpi(self, rows_by_ctx=None, ctx_pair=(1, 2)):
        """(FDE_ctx1 - FDE_ctx2)/(sum + 1e-8) on held-out frames (or given rows)."""
        a, b = ctx_pair
        ra = rows_by_ctx[a] if rows_by_ctx else self.frames(context=a)
        rb = rows_by_ctx[b] if rows_by_ctx else self.frames(context=b)
        fa, fb = self.fde(ra), self.fde(rb)
        return (fa - fb) / (fa + fb + 1e-8), fa, fb

    def group_drive(self, group, rows):
        """Std of the linear-predictor contribution of one predictor group
        over the given frames, per neuron."""
        sl = GROUP_SLICES[group]
        contrib = self.X[rows][:, sl].astype(np.float64) @ self.W[sl]
        return contrib.std(axis=0)

    def ablated_fde(self, groups, rows):
        """FDE with the given groups' weights zeroed (pure weight ablation,
        recomputed from scratch for the subset — no refit)."""
        W = self.W.copy()
        for g in np.atleast_1d(groups):
            W[GROUP_SLICES[g]] = 0.0
        rows = np.asarray(rows)
        X = self.X[rows].astype(np.float64)
        Y = self._ysum_pt[rows].astype(np.float64)
        mu = np.exp(self.w0 + X @ W)
        logy = np.log(_stable(Y))
        d_model = (2.0 * (Y * (logy - np.log(_stable(mu))) + mu - Y)).sum(axis=0)
        n = len(rows)
        S = Y.sum(axis=0); ylogy = (Y * logy).sum(axis=0)
        mean_y = S / n
        d_null = 2.0 * (ylogy - S * np.log(_stable(mean_y)))
        out = 1.0 - d_model / _stable(d_null)
        out[mean_y == 0] = 0.0
        return np.maximum(out, 0.0)

    # -- validation --------------------------------------------------------
    def validate(self, atol=1e-3):
        """Reconstructed test FDE (combined + per-context) vs stored values.
        Returns dict of per-target (pearson r, median|diff|, frac within atol)."""
        out = {}
        targets = [('combined', None, self.full_res.get('test_frac_dev'))]
        for c, ref in self.full_res.get('test_frac_dev_per_ctx', {}).items():
            targets.append((f'ctx{c}', c, ref))
        for name, c, ref in targets:
            if ref is None:
                continue
            rec = self.fde(self.frames(context=c))
            ref = np.asarray(ref, float)
            good = np.isfinite(rec) & np.isfinite(ref)
            d = np.abs(rec[good] - ref[good])
            r = np.corrcoef(rec[good], ref[good])[0, 1] if good.sum() > 2 else np.nan
            out[name] = dict(r=float(r), median_abs_diff=float(np.median(d)),
                             frac_close=float((d < atol).mean()), n=int(good.sum()))
        return out


# ---------------------------------------------------------------------------
# Reconstruction gate (Tier 0 prerequisite)
# ---------------------------------------------------------------------------

def gate_all_sessions(refresh=False):
    """validate() for priming_uni + vacant_co + vacant_all on every session.
    Cached. The notebook asserts min r > 0.99 before trusting scorers."""
    def _run():
        rows = []
        for m, d in vacant_sessions():
            for model, date in [('vacant_co', d), ('vacant_all', d)]:
                sc = SessionScorer(m, date, model)
                for name, v in sc.validate().items():
                    rows.append(dict(mouse=m, date=date, model=model, target=name, **v))
                del sc
        for m, p, v in paired_sessions():
            sc = SessionScorer(m, p, 'priming_uni')
            for name, val in sc.validate().items():
                rows.append(dict(mouse=m, date=p, model='priming_uni', target=name, **val))
            del sc
        return pd.DataFrame(rows)
    return cache('gate_all_sessions', _run, refresh=refresh)


# ---------------------------------------------------------------------------
# Behavior (Section 1)
# ---------------------------------------------------------------------------

def trial_table(mouse, date):
    """Per-trial behavior for one VACANT session, with derived rule-block and
    followed-modality columns.

    Side mappings (which stimulus value means which choice) are derived
    empirically from correct trials of the relevant contexts and asserted
    to be consistent (>90% agreement)."""
    df = pd.read_pickle(os.path.join(BASE_DATA_PATH, mouse, date, 'task_df_pruned.pkl')).copy()
    df = df.reset_index(drop=True)
    df['trial_pos'] = np.arange(len(df))

    # Empirical stim->side maps from correct trials where each modality is relevant
    # (ctx1 + ctx0 for visual; ctx2 + ctx0 for audio).
    def side_map(stim_col, ctxs):
        sub = df[df.context.isin(ctxs) & (df.outcome == 1)]
        mp = sub.groupby(stim_col)['choice'].agg(lambda s: s.value_counts().idxmax())
        agree = np.mean([mp[v] == c for v, c in zip(sub[stim_col], sub['choice'])])
        return mp.to_dict(), float(agree)

    vis_map, vis_agree = side_map('Visual_Stim', [0, 1])
    aud_map, aud_agree = side_map('Audio_Stim',  [0, 2])
    assert vis_agree > 0.9 and aud_agree > 0.9, \
        f'{mouse}/{date}: side maps unreliable (vis {vis_agree:.2f}, aud {aud_agree:.2f})'

    df['vis_side'] = df['Visual_Stim'].map(vis_map)
    df['aud_side'] = df['Audio_Stim'].map(aud_map)
    df['followed_visual'] = df['choice'] == df['vis_side']
    df['followed_audio']  = df['choice'] == df['aud_side']
    df['is_conflict'] = df.context.isin([1, 2])
    df['relevant_side']   = np.where(df.context == 2, df['aud_side'], df['vis_side'])
    df['irrelevant_side'] = np.where(df.context == 2, df['vis_side'], df['aud_side'])
    df['followed_rule'] = np.where(df.context == 2, df['followed_audio'], df['followed_visual'])

    # Rule blocks: runs of constant context among conflict trials; ctx0 trials
    # inherit the block of the preceding conflict trial (first block if none).
    rule = df['context'].where(df['is_conflict']).ffill().bfill()
    df['block_rule'] = rule.astype(int)
    df['block_id'] = (rule != rule.shift()).cumsum() - 1
    df['trial_in_block'] = df.groupby('block_id').cumcount()
    return df


def behavior_table(refresh=False):
    """Per-session behavioral summary across all VACANT sessions."""
    def _run():
        rows = []
        for m, d in vacant_sessions():
            t = trial_table(m, d)
            conf = t[t.is_conflict]
            acc = t.groupby('context')['outcome'].mean()
            cnt = t.groupby('context')['outcome'].count()
            rule_seq = conf['context'].values
            switches = int((rule_seq[1:] != rule_seq[:-1]).sum())
            rows.append(dict(
                mouse=m, date=d, n_trials=len(t),
                n0=int(cnt.get(0, 0)), n1=int(cnt.get(1, 0)), n2=int(cnt.get(2, 0)),
                acc0=float(acc.get(0, np.nan)), acc1=float(acc.get(1, np.nan)),
                acc2=float(acc.get(2, np.nan)),
                strategy=float(acc.get(1, np.nan) - acc.get(2, np.nan)),
                n_rule_switches=switches, n_blocks=switches + 1,
                pct_follow_vis=float(conf['followed_visual'].mean()),
                n_violations=int((~conf['followed_rule']).sum()),
            ))
        return pd.DataFrame(rows)
    return cache('behavior_table', _run, refresh=refresh)


# ---------------------------------------------------------------------------
# Neuron tables (FDE, per-ctx FDE, lesion deltas) per model
# ---------------------------------------------------------------------------

def neuron_table(model, refresh=False):
    """Per-neuron dataframe for one model across its sessions:
    fde, fde_ctx*, CPI/RPI, fine-grained lesion deltas."""
    def _run():
        reg = PPC_VACANT if model.startswith(('vacant', 'cross')) else PPC_AVC_PRIMING
        rows = []
        for m, dates in reg.items():
            for d in dates:
                if not os.path.exists(_full_path(m, d, model)):
                    continue
                fr = load_full(m, d, model)
                n = len(fr['test_frac_dev'])
                base = dict(mouse=[m] * n, date=[d] * n, neuron_idx=np.arange(n),
                            fde=np.asarray(fr['test_frac_dev'], float))
                pc = fr.get('test_frac_dev_per_ctx', {})
                for c in (0, 1, 2):
                    base[f'fde_ctx{c}'] = (np.asarray(pc[c], float) if c in pc
                                           else np.full(n, np.nan))
                df = pd.DataFrame(base)
                lr = load_lesion(m, d, model)
                if lr is not None:
                    for g in lr.get('groups', []):
                        df[f'd_{g}'] = np.asarray(
                            lr['delta_frac_dev'].get(g, np.full(n, np.nan)), float)
                rows.append(df)
        out = pd.concat(rows, ignore_index=True)
        out['rpi'] = (out['fde_ctx1'] - out['fde_ctx2']) / \
                     (out['fde_ctx1'] + out['fde_ctx2'] + 1e-8)
        out['responsive'] = out['fde'] > RESP_THRESHOLD
        return out
    return cache(f'neuron_table_{model}', _run, refresh=refresh)


def matched_pairs_table(refresh=False):
    """Uni (priming_uni) x ICG (vacant_co) matched per neuron_idx across the
    same-day pair; adds the both/x_only/y_only taxonomy of Figure 6."""
    def _run():
        uni = neuron_table('priming_uni')
        icg = neuron_table('vacant_co')
        rows = []
        for m, p, v in paired_sessions():
            u = uni[(uni.mouse == m) & (uni.date == p)].set_index('neuron_idx')
            i = icg[(icg.mouse == m) & (icg.date == v)].set_index('neuron_idx')
            shared = u.index.intersection(i.index)
            if len(u) != len(i):
                shared = shared[:min(len(u), len(i))]
            j = u.loc[shared].add_suffix('_uni').join(i.loc[shared].add_suffix('_icg'))
            j['mouse'], j['prim_date'], j['vac_date'] = m, p, v
            rows.append(j.reset_index())
        out = pd.concat(rows, ignore_index=True)
        ru, ri = out['responsive_uni'], out['responsive_icg']
        out['group'] = np.select(
            [ru & ri, ru & ~ri, ~ru & ri], ['both', 'uni_only', 'icg_only'], 'neither')
        return out
    return cache('matched_pairs', _run, refresh=refresh)


# ---------------------------------------------------------------------------
# Tier 0.1 — split-half reliability of CPI / RPI
# ---------------------------------------------------------------------------

def _split_trials(trial_ids, strata, rng):
    """Split unique trials into two halves, stratified by the given per-trial
    strata labels. Returns (set_a, set_b) of trial ids."""
    tid = np.asarray(trial_ids)
    ut, first = np.unique(tid, return_index=True)
    st = np.asarray(strata)[first]
    a, b = [], []
    for s in np.unique(st):
        ids = ut[st == s]
        ids = ids[rng.permutation(len(ids))]
        h = len(ids) // 2
        a.extend(ids[:h]); b.extend(ids[h:])
    return set(a), set(b)


def splithalf_index_reliability(mouse, date, model, n_splits=50, seed=0,
                                scorer=None):
    """Split held-out test trials of each context into stratified halves,
    compute the preference index (CPI/RPI) per half, correlate across neurons.
    Returns dict with mean r, Spearman-Brown corrected r, and per-split rs.
    Restricted to neurons responsive in the full model (fde > RESP_THRESHOLD)."""
    sc = scorer or SessionScorer(mouse, date, model)
    rng = np.random.default_rng(seed)
    resp = np.asarray(sc.full_res['test_frac_dev'], float) > RESP_THRESHOLD
    ctx_rows = {c: sc.frames(context=c) for c in (1, 2)}
    tid = sc.meta['trial_id']
    strata = (sc.meta['choice'] * 2 + sc.meta['outcome'])

    rs = []
    for _ in range(n_splits):
        idx_h = {0: {}, 1: {}}
        for c in (1, 2):
            rows = ctx_rows[c]
            a, b = _split_trials(tid[rows], strata[rows], rng)
            idx_h[0][c] = rows[np.isin(tid[rows], list(a))]
            idx_h[1][c] = rows[np.isin(tid[rows], list(b))]
        cpi_h = []
        for h in (0, 1):
            f1, f2 = sc.fde(idx_h[h][1]), sc.fde(idx_h[h][2])
            cpi_h.append((f1 - f2) / (f1 + f2 + 1e-8))
        x, y = cpi_h[0][resp], cpi_h[1][resp]
        good = np.isfinite(x) & np.isfinite(y)
        from scipy.stats import spearmanr
        rs.append(spearmanr(x[good], y[good])[0])
    rs = np.asarray(rs)
    r = float(np.nanmean(rs))
    return dict(mouse=mouse, date=date, model=model, r_half=r,
                r_sb=float(2 * r / (1 + r)) if np.isfinite(r) else np.nan,
                r_splits=rs, n_resp=int(resp.sum()))


# ---------------------------------------------------------------------------
# Tier 0.2 — pseudo-RPI drift null
# ---------------------------------------------------------------------------

def pseudo_rpi_session(mouse, date, model='vacant_co', n_draws=20, seed=0,
                       scorer=None):
    """Drift null: within EACH single conflict context, an early-vs-late
    trial split produces a context-free pseudo index whose spread reflects
    nonstationarity. A random (non-contiguous) trial half-split gives a
    second, RTM-only null.

    Returns dict with observed RPI (test frames), pseudo indices per context,
    and the responsive mask."""
    sc = scorer or SessionScorer(mouse, date, model)
    rng = np.random.default_rng(seed)
    resp = np.asarray(sc.full_res['test_frac_dev'], float) > RESP_THRESHOLD
    rpi, _, _ = sc.rpi()

    tid = sc.meta['trial_id']
    pseudo = {}
    half_rows = {}
    for c in (1, 2):
        rows = sc.frames(context=c)
        ut = np.unique(tid[rows])                    # test trials, session order
        half = len(ut) // 2
        r_early = rows[np.isin(tid[rows], ut[:half])]
        r_late  = rows[np.isin(tid[rows], ut[half:])]
        f_e, f_l = sc.fde(r_early), sc.fde(r_late)
        pseudo[c] = [(f_e - f_l) / (f_e + f_l + 1e-8)]   # deterministic drift null
        rand_null = []                                    # RTM-only null
        half_rows[c] = (rows, ut, half)
        for _ in range(n_draws):
            perm = rng.permutation(len(ut))
            a, b = ut[perm[:half]], ut[perm[half:]]
            fa = sc.fde(rows[np.isin(tid[rows], a)])
            fb = sc.fde(rows[np.isin(tid[rows], b)])
            rand_null.append((fa - fb) / (fa + fb + 1e-8))
        pseudo[f'rand{c}'] = rand_null
    # Frame-matched OBSERVED index: RPI from a random half of ctx1 trials vs a
    # random half of ctx2 trials — same per-side trial budget as the nulls, so
    # observed and null CD fractions are directly comparable.
    obs_half = []
    for _ in range(n_draws):
        halves = {}
        for c in (1, 2):
            rows, ut, half = half_rows[c]
            a = ut[rng.permutation(len(ut))[:half]]
            halves[c] = sc.fde(rows[np.isin(tid[rows], a)])
        obs_half.append((halves[1] - halves[2]) / (halves[1] + halves[2] + 1e-8))
    pseudo['obs_half'] = obs_half
    return dict(mouse=mouse, date=date, rpi=rpi, resp=resp, pseudo=pseudo)


def pseudo_rpi_all(refresh=False):
    def _run():
        return [pseudo_rpi_session(m, d) for m, d in vacant_sessions()]
    return cache('pseudo_rpi_all', _run, refresh=refresh)


# ---------------------------------------------------------------------------
# Tier 0.4 — trial-count-matched evaluation (stage 1)
# ---------------------------------------------------------------------------

def trialmatched_eval_session(mouse, prim_date, vac_date, n_draws=20, seed=0,
                              scorer=None):
    """Score stored ICG (vacant_co) weights on test-frame subsets subsampled to
    the paired priming session's per-context TEST frame counts."""
    rng = np.random.default_rng(seed)
    prim = load_full(mouse, prim_date, 'priming_uni')
    prim_test_frames = {c: int(np.asarray(prim['test_masks'][c]).sum())
                        for c in prim.get('test_masks', {})}
    sc = scorer or SessionScorer(mouse, vac_date, 'vacant_co')
    tid = sc.meta['trial_id']
    fde_draws = []
    for _ in range(n_draws):
        sub_rows = []
        for c in (1, 2):
            r = sc.frames(context=c)
            target = prim_test_frames.get(c, len(r))
            if target >= len(r):
                sub_rows.append(r)
                continue
            ut = np.unique(tid[r])
            ut = ut[rng.permutation(len(ut))]
            take, count = [], 0
            for t in ut:
                rt = r[tid[r] == t]
                take.append(rt); count += len(rt)
                if count >= target:
                    break
            sub_rows.append(np.concatenate(take))
        fde_draws.append(sc.fde(np.concatenate(sub_rows)))
    return dict(mouse=mouse, prim_date=prim_date, vac_date=vac_date,
                fde_full=np.asarray(sc.full_res['test_frac_dev'], float),
                fde_matched=np.nanmean(fde_draws, axis=0),
                prim_test_frames=prim_test_frames)


def trialmatched_eval(n_draws=20, refresh=False):
    def _run():
        return [trialmatched_eval_session(m, p, v, n_draws)
                for m, p, v in paired_sessions()]
    return cache(f'trialmatched_eval_{n_draws}', _run, refresh=refresh)


# ---------------------------------------------------------------------------
# Tier 0.5 — behavior-matched RPI
# ---------------------------------------------------------------------------

def behavior_matched_rpi(mouse, date, model='vacant_co', n_draws=20, seed=0,
                         scorer=None):
    """RPI recomputed on choice x outcome matched trial subsets: for each
    (choice, outcome) cell, use min(n_ctx1, n_ctx2) trials per context.
    Removes per-context behavioral-statistics asymmetry from the index."""
    sc = scorer or SessionScorer(mouse, date, model)
    rng = np.random.default_rng(seed)
    tid = sc.meta['trial_id']
    rows_c = {c: sc.frames(context=c) for c in (1, 2)}

    # per-trial (choice, outcome) label
    def trial_cells(rows):
        t = tid[rows]
        ut, first = np.unique(t, return_index=True)
        ch = sc.meta['choice'][rows][first]
        oc = sc.meta['outcome'][rows][first]
        return ut, ch * 2 + oc

    ut1, cell1 = trial_cells(rows_c[1])
    ut2, cell2 = trial_cells(rows_c[2])

    draws = []
    for _ in range(n_draws):
        keep1, keep2 = [], []
        for cell in np.unique(np.concatenate([cell1, cell2])):
            a, b = ut1[cell1 == cell], ut2[cell2 == cell]
            k = min(len(a), len(b))
            if k == 0:
                continue
            keep1.extend(rng.choice(a, k, replace=False))
            keep2.extend(rng.choice(b, k, replace=False))
        r1 = rows_c[1][np.isin(tid[rows_c[1]], keep1)]
        r2 = rows_c[2][np.isin(tid[rows_c[2]], keep2)]
        f1, f2 = sc.fde(r1), sc.fde(r2)
        draws.append((f1 - f2) / (f1 + f2 + 1e-8))
    rpi_raw, _, _ = sc.rpi()
    return dict(mouse=mouse, date=date, rpi_raw=rpi_raw,
                rpi_matched=np.nanmean(draws, axis=0),
                resp=np.asarray(sc.full_res['test_frac_dev'], float) > RESP_THRESHOLD)


def behavior_matched_rpi_all(refresh=False):
    def _run():
        return [behavior_matched_rpi(m, d) for m, d in vacant_sessions()]
    return cache('behavior_matched_rpi_all', _run, refresh=refresh)


# ---------------------------------------------------------------------------
# Tier 1.1 — explicit-rule vs rule-gated decomposition (vacant_all)
# ---------------------------------------------------------------------------

def rule_signal_decomposition_session(mouse, date, scorer=None):
    """Per neuron (vacant_all fit): per-context per-group linear-predictor
    drive + per-group weight norms. Used to classify rule-CD neurons as
    explicit-rule (context groups carry signal) vs rule-gated (per-ctx FDE
    asymmetry with ~zero context contribution)."""
    sc = scorer or SessionScorer(mouse, date, 'vacant_all')
    n = sc.n_neurons
    rec = dict(mouse=[mouse] * n, date=[date] * n, neuron_idx=np.arange(n))
    for c in (0, 1, 2):
        rows = sc.frames(context=c)
        for g in ('audio_context', 'visual_context', 'audio_stim',
                  'visual_stim', 'choice_spatial', 'outcome'):
            rec[f'drive_{g}_ctx{c}'] = sc.group_drive(g, rows)
    for g, sl in GROUP_SLICES.items():
        rec[f'wnorm_{g}'] = np.linalg.norm(sc.W[sl], axis=0)
    return pd.DataFrame(rec)


def rule_signal_decomposition(refresh=False):
    def _run():
        return pd.concat([rule_signal_decomposition_session(m, d)
                          for m, d in vacant_sessions()
                          if os.path.exists(_full_path(m, d, 'vacant_all'))],
                         ignore_index=True)
    return cache('rule_signal_decomposition', _run, refresh=refresh)


# ---------------------------------------------------------------------------
# Tier 1.4 — cross-task per-context transfer + weight-block ablations
# ---------------------------------------------------------------------------

def cross_task_transfer_session(mouse, prim_date, vac_date, scorer=None):
    """Score frozen cross-task (priming-trained) weights per context on the
    paired VACANT session; plus weight-block ablations (context vs stim blocks)."""
    sc = scorer or SessionScorer(mouse, vac_date, 'vacant_all',
                                 weights_from=(mouse, vac_date, 'cross_task'),
                                 contexts=(0, 1, 2))
    n = sc.n_neurons
    rec = dict(mouse=[mouse] * n, prim_date=[prim_date] * n,
               vac_date=[vac_date] * n, neuron_idx=np.arange(n))
    ctx_rows = {c: sc.frames(context=c, test_only=False) for c in (0, 1, 2)}
    for c, rows in ctx_rows.items():
        rec[f'transfer_fde_ctx{c}'] = sc.fde(rows)
    rec['transfer_fde_all'] = sc.fde(np.concatenate(list(ctx_rows.values())))
    for label, groups in [('noctx', ['audio_context', 'visual_context']),
                          ('nostim', ['audio_stim', 'visual_stim'])]:
        for c in (1, 2):
            rec[f'transfer_fde_{label}_ctx{c}'] = sc.ablated_fde(groups, ctx_rows[c])
    return pd.DataFrame(rec)


def cross_task_transfer(refresh=False):
    def _run():
        return pd.concat([cross_task_transfer_session(m, p, v)
                          for m, p, v in paired_sessions()
                          if os.path.exists(_full_path(m, v, 'cross_task'))],
                         ignore_index=True)
    return cache('cross_task_transfer', _run, refresh=refresh)


# ---------------------------------------------------------------------------
# Precompute driver — one stacked-data load per session, all analyses
# ---------------------------------------------------------------------------

def reliability_all(n_splits=50, refresh=False):
    def _run():
        rows = []
        for m, p, v in paired_sessions():
            rows.append(splithalf_index_reliability(m, p, 'priming_uni', n_splits))
            rows.append(splithalf_index_reliability(m, v, 'vacant_co', n_splits))
        return pd.DataFrame(rows)
    return cache(f'reliability_all_{n_splits}', _run, refresh=refresh)


def precompute_all(n_splits=50, n_draws=20, log=print):
    """Run every stacked-data-dependent computation with ONE stacked load per
    session, writing the same cache files the per-analysis accessors read.
    Safe to re-run; each cache file is only written once here."""
    gate_rows, rel_rows, pseudo, behm, trialm, decomp, transfer = \
        [], [], [], [], [], [], []
    # key by (mouse, vac_date): different mice share session dates
    pairs = {(m, v): p for m, p, v in paired_sessions()}

    for m, d in vacant_sessions():
        log(f'=== VACANT {m}/{d} ===', flush=True)
        stacked = open_glm_stacked_data(m, d, print_summary=False)

        sc = SessionScorer(m, d, 'vacant_co', stacked=stacked)
        for name, val in sc.validate().items():
            gate_rows.append(dict(mouse=m, date=d, model='vacant_co', target=name, **val))
        pseudo.append(pseudo_rpi_session(m, d, scorer=sc, n_draws=n_draws))
        behm.append(behavior_matched_rpi(m, d, scorer=sc, n_draws=n_draws))
        if (m, d) in pairs:
            pp = pairs[(m, d)]
            rel_rows.append(splithalf_index_reliability(m, d, 'vacant_co',
                                                        n_splits, scorer=sc))
            trialm.append(trialmatched_eval_session(m, pp, d, n_draws, scorer=sc))
        del sc

        if os.path.exists(_full_path(m, d, 'vacant_all')):
            sc = SessionScorer(m, d, 'vacant_all', stacked=stacked)
            for name, val in sc.validate().items():
                gate_rows.append(dict(mouse=m, date=d, model='vacant_all', target=name, **val))
            decomp.append(rule_signal_decomposition_session(m, d, scorer=sc))
            del sc

        if (m, d) in pairs and os.path.exists(_full_path(m, d, 'cross_task')):
            pp = pairs[(m, d)]
            sc = SessionScorer(m, d, 'vacant_all',
                               weights_from=(m, d, 'cross_task'),
                               contexts=(0, 1, 2), stacked=stacked)
            transfer.append(cross_task_transfer_session(m, pp, d, scorer=sc))
            del sc
        del stacked

    for m, p, v in paired_sessions():
        log(f'=== PRIMING {m}/{p} ===', flush=True)
        stacked = open_glm_stacked_data(m, p, print_summary=False)
        sc = SessionScorer(m, p, 'priming_uni', stacked=stacked)
        for name, val in sc.validate().items():
            gate_rows.append(dict(mouse=m, date=p, model='priming_uni', target=name, **val))
        rel_rows.append(splithalf_index_reliability(m, p, 'priming_uni',
                                                    n_splits, scorer=sc))
        del sc, stacked

    results = {
        'gate_all_sessions': pd.DataFrame(gate_rows),
        f'reliability_all_{n_splits}': pd.DataFrame(rel_rows),
        'pseudo_rpi_all': pseudo,
        'behavior_matched_rpi_all': behm,
        f'trialmatched_eval_{n_draws}': trialm,
        'rule_signal_decomposition': pd.concat(decomp, ignore_index=True),
        'cross_task_transfer': pd.concat(transfer, ignore_index=True),
    }
    for name, obj in results.items():
        with open(os.path.join(CACHE_DIR, f'{name}.pkl'), 'wb') as f:
            pickle.dump(obj, f)
        log(f'cached: {name}', flush=True)
    return results


# ---------------------------------------------------------------------------
# Tier 1.5 — per-group weight similarity across regimes
# ---------------------------------------------------------------------------

def weight_similarity(refresh=False):
    """cosine(w_uni[g,n], w_icg[g,n]) per group on matched neurons, plus a
    magnitude-matched mismatched-pair null (cosine to a random other neuron
    within the same session)."""
    def _run():
        rng = np.random.default_rng(0)
        rows = []
        for m, p, v in paired_sessions():
            Wu = np.asarray(load_full(m, p, 'priming_uni')['weights'], float)
            Wi = np.asarray(load_full(m, v, 'vacant_co')['weights'], float)
            n = min(Wu.shape[1], Wi.shape[1])
            perm = rng.permutation(n)
            for g, sl in GROUP_SLICES.items():
                a, b = Wu[sl, :n], Wi[sl, :n]
                na = np.linalg.norm(a, axis=0); nb = np.linalg.norm(b, axis=0)
                ok = (na > 0) & (nb > 0)
                cos = np.full(n, np.nan)
                cos[ok] = (a[:, ok] * b[:, ok]).sum(0) / (na[ok] * nb[ok])
                nb_p = nb[perm]; ok_p = (na > 0) & (nb_p > 0)
                cos_null = np.full(n, np.nan)
                cos_null[ok_p] = (a[:, ok_p] * b[:, perm][:, ok_p]).sum(0) / (na[ok_p] * nb_p[ok_p])
                rows.append(pd.DataFrame(dict(
                    mouse=m, prim_date=p, vac_date=v, group=g,
                    neuron_idx=np.arange(n), cos=cos, cos_null=cos_null,
                    wnorm_uni=na, wnorm_icg=nb)))
        return pd.concat(rows, ignore_index=True)
    return cache('weight_similarity', _run, refresh=refresh)


# ---------------------------------------------------------------------------
# Tier 0.3 — kinematics stability positive control (lesion pkls only)
# ---------------------------------------------------------------------------

def cross_pair_stability(refresh=False):
    """Correlate per-group lesion deltas across the pair (priming_uni vs
    vacant_all) for both-responsive neurons: the stability spectrum."""
    def _run():
        uni = neuron_table('priming_uni')
        van = neuron_table('vacant_all')
        pairs = matched_pairs_table()
        both = pairs[pairs.group == 'both']
        rows = []
        from scipy.stats import spearmanr
        for m, p, v in paired_sessions():
            sel = both[(both.mouse == m) & (both.prim_date == p)]
            if len(sel) < 20:
                continue
            u = uni[(uni.mouse == m) & (uni.date == p)].set_index('neuron_idx')
            w = van[(van.mouse == m) & (van.date == v)].set_index('neuron_idx')
            idx = sel['neuron_idx'].values
            for g in FINE_GROUPS:
                cu, cv = f'd_{g}', f'd_{g}'
                if cu not in u.columns or cv not in w.columns:
                    continue
                x = u.loc[idx, cu].astype(float).clip(lower=0)
                y = w.loc[idx, cv].astype(float).clip(lower=0)
                good = x.notna() & y.notna()
                if good.sum() < 20:
                    continue
                r = spearmanr(x[good], y[good])[0]
                rows.append(dict(mouse=m, prim_date=p, group=g,
                                 r=float(r), n=int(good.sum())))
            # CPI vs RPI on the same neurons, same estimator, for the spectrum
            x = u.loc[idx, 'rpi'].astype(float)   # CPI in uni
            y = w.loc[idx, 'rpi'].astype(float)   # RPI (vacant_all ctx1 vs 2)
            good = x.notna() & y.notna()
            rows.append(dict(mouse=m, prim_date=p, group='CPI_vs_RPI',
                             r=float(spearmanr(x[good], y[good])[0]), n=int(good.sum())))
        return pd.DataFrame(rows)
    return cache('cross_pair_stability', _run, refresh=refresh)


# ═══════════════════════════════════════════════════════════════════════════
# Tier 2 — behavior-linked role tests (trial-aligned activity)
# ═══════════════════════════════════════════════════════════════════════════
# Trial layout in neural_activity_windows_dff.npz (per Fig 2/6 convention):
# epochs stored separately: baseline (15 fr) | stimulus (45) | choice (45) | iti (74).
# Row i of each epoch array is row i of task_df_pruned.pkl.

_EPOCH_MEAN_CACHE = {}

def trial_epoch_mean(mouse, date, epoch='stimulus', frame_slice=None,
                     signal='dff'):
    """Per-trial mean activity over one epoch (optionally a frame sub-slice).
    Returns (n_trials, n_neurons) float32. In-process cached (result is small)."""
    key = (mouse, date, epoch,
           None if frame_slice is None else (frame_slice.start, frame_slice.stop),
           signal)
    if key in _EPOCH_MEAN_CACHE:
        return _EPOCH_MEAN_CACHE[key]
    path = os.path.join(BASE_DATA_PATH, mouse, date,
                        f'neural_activity_windows_{signal}.npz')
    with np.load(path) as z:
        arr = z[epoch]
        if frame_slice is not None:
            arr = arr[:, frame_slice, :]
        out = np.asarray(arr, np.float32).mean(axis=1)
    _EPOCH_MEAN_CACHE[key] = out
    return out


def session_pools(mouse, vac_date, prim_date=None):
    """Neuron-index pools for one VACANT session.
    From vacant_co alone: rule_cd, rule_ci, all_resp.
    If the session is paired (prim_date given or derivable): recruited_cd,
    recruited_inv, stable."""
    icg = neuron_table('vacant_co')
    sel = icg[(icg.mouse == mouse) & (icg.date == vac_date)]
    a = sel.rpi.abs()
    pools = {
        'rule_cd':  sel[sel.responsive & (a >= CD_THRESH)].neuron_idx.values,
        'rule_ci':  sel[sel.responsive & (a < CI_THRESH)].neuron_idx.values,
        'all_resp': sel[sel.responsive].neuron_idx.values,
    }
    if prim_date is None:
        prim_date = VAC_TO_PRIM.get((mouse, vac_date))
    if prim_date is not None:
        pairs = matched_pairs_table()
        ps = pairs[(pairs.mouse == mouse) & (pairs.prim_date == prim_date)]
        if len(ps):
            r = ps.rpi_icg.abs()
            pools['recruited_cd']  = ps[(ps.group == 'icg_only') & (r >= CD_THRESH)].neuron_idx.values
            pools['recruited_inv'] = ps[(ps.group == 'icg_only') & (r < CI_THRESH)].neuron_idx.values
            pools['stable']        = ps[ps.group == 'both'].neuron_idx.values
    return pools


def _fit_predict_svc(X_tr, y_tr, X_te, seed=0):
    from sklearn.svm import LinearSVC
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    clf = make_pipeline(StandardScaler(),
                        LinearSVC(C=1.0, class_weight='balanced', max_iter=5000,
                                  random_state=seed))
    clf.fit(X_tr, y_tr)
    return clf.predict(X_te)


def policy_test_session(mouse, vac_date, window='stimulus', n_draws=20,
                        n_match=None, min_follow=10, min_viol=10, seed=0):
    """Block-vs-policy test. Train a rule decoder (ctx1 vs ctx2) on
    rule-FOLLOWING conflict trials, test on rule-VIOLATING trials.
    On violation trials acc_block = 1 - acc_policy, so the signed
    policy_index = acc_policy - 0.5:
       > 0 -> the signal tracks the rule the animal APPLIES,
       < 0 -> it tracks the experimenter's block label.
    Per pool, n-matched by subsampling neurons across draws."""
    td = trial_table(mouse, vac_date)
    feats = trial_epoch_mean(mouse, vac_date, window)
    if len(feats) != len(td):
        raise ValueError(f'{mouse}/{vac_date}: {len(feats)} activity rows vs {len(td)} trials')

    conf = td[td.is_conflict]
    follow = conf[conf.followed_rule]
    viol   = conf[~conf.followed_rule]
    n_f1, n_f2 = (follow.context == 1).sum(), (follow.context == 2).sum()
    if min(n_f1, n_f2) < min_follow or len(viol) < min_viol:
        return None

    pools = session_pools(mouse, vac_date)
    pools = {k: v for k, v in pools.items() if len(v) >= 10}
    if n_match is None:
        n_match = min(len(v) for v in pools.values())
    rng = np.random.default_rng(seed)

    rows = []
    for name, idx in pools.items():
        accs_pol, accs_cv = [], []
        for d in range(n_draws):
            sub = rng.choice(idx, min(n_match, len(idx)), replace=False)
            # class-balance training trials
            f1 = follow[follow.context == 1].trial_pos.values
            f2 = follow[follow.context == 2].trial_pos.values
            k = min(len(f1), len(f2))
            tr = np.concatenate([rng.choice(f1, k, replace=False),
                                 rng.choice(f2, k, replace=False)])
            y_tr = td.context.values[tr]
            te = viol.trial_pos.values
            pred = _fit_predict_svc(feats[tr][:, sub], y_tr, feats[te][:, sub],
                                    seed=d)
            acc_block = (pred == viol.context.values).mean()
            accs_pol.append(1.0 - acc_block)
            # within-follow 5-fold CV reference
            from sklearn.model_selection import cross_val_score
            from sklearn.svm import LinearSVC
            from sklearn.preprocessing import StandardScaler
            from sklearn.pipeline import make_pipeline
            clf = make_pipeline(StandardScaler(),
                                LinearSVC(C=1.0, class_weight='balanced',
                                          max_iter=5000, random_state=d))
            accs_cv.append(cross_val_score(clf, feats[tr][:, sub], y_tr, cv=5).mean())
        rows.append(dict(mouse=mouse, vac_date=vac_date, pool=name,
                         n_neurons=int(min(n_match, len(idx))),
                         n_follow=int(len(follow)), n_viol=int(len(viol)),
                         acc_policy=float(np.mean(accs_pol)),
                         policy_index=float(np.mean(accs_pol) - 0.5),
                         acc_follow_cv=float(np.mean(accs_cv))))
    return pd.DataFrame(rows)


def error_dissociation_session(mouse, vac_date, n_draws=20, n_match=None,
                               min_correct=5, min_err=3, seed=0):
    """Choice decoder trained on CORRECT conflict trials of one rule context,
    tested on ERROR trials of the same context. On conflict errors the chosen
    side == the irrelevant-stimulus side and the relevant side is the opposite,
    so err_choice_transfer = acc(chosen labels) - 0.5:
       > 0 -> choice/policy code, < 0 -> relevant-stimulus (gated sensory) code."""
    td = trial_table(mouse, vac_date)
    feats = trial_epoch_mean(mouse, vac_date, 'choice', frame_slice=slice(0, 15))
    if len(feats) != len(td):
        raise ValueError(f'{mouse}/{vac_date}: activity/trial mismatch')

    pools = session_pools(mouse, vac_date)
    pools = {k: v for k, v in pools.items() if len(v) >= 10}
    if not pools:
        return None
    if n_match is None:
        n_match = min(len(v) for v in pools.values())
    rng = np.random.default_rng(seed)

    rows = []
    for c in (1, 2):
        sub_td = td[(td.context == c)]
        cor = sub_td[sub_td.outcome == 1]
        err = sub_td[sub_td.outcome == 0]
        c0 = cor[cor.choice == 0].trial_pos.values
        c1 = cor[cor.choice == 1].trial_pos.values
        if min(len(c0), len(c1)) < min_correct:
            continue
        if min((err.choice == 0).sum(), (err.choice == 1).sum()) < min_err:
            continue
        for name, idx in pools.items():
            accs = []
            for d in range(n_draws):
                sub = rng.choice(idx, min(n_match, len(idx)), replace=False)
                k = min(len(c0), len(c1))
                tr = np.concatenate([rng.choice(c0, k, replace=False),
                                     rng.choice(c1, k, replace=False)])
                te = err.trial_pos.values
                pred = _fit_predict_svc(feats[tr][:, sub], td.choice.values[tr],
                                        feats[te][:, sub], seed=d)
                accs.append((pred == err.choice.values).mean())
            rows.append(dict(mouse=mouse, vac_date=vac_date, context=c, pool=name,
                             n_neurons=int(min(n_match, len(idx))),
                             n_correct=int(len(cor)), n_err=int(len(err)),
                             acc_chosen=float(np.mean(accs)),
                             err_choice_transfer=float(np.mean(accs) - 0.5)))
    return pd.DataFrame(rows) if rows else None


def rule_alignment_trials(mouse, vac_date, pool, window='stimulus',
                          n_folds=4, seed=0):
    """Cross-validated rule-axis projection per conflict trial for one pool.
    Axis = normalized mean(ctx1) - mean(ctx2) over rule-FOLLOWING train-fold
    trials; held-out trials projected. alignment = projection x block sign,
    z-scored WITHIN block (kills between-block confounds).
    Returns trial-level DataFrame for the compliance mixed model."""
    td = trial_table(mouse, vac_date)
    feats = trial_epoch_mean(mouse, vac_date, window)
    mu, sd = feats.mean(0, keepdims=True), feats.std(0, keepdims=True)
    Z = (feats - mu) / (sd + 1e-9)

    conf = td[td.is_conflict].copy()
    pos = conf.trial_pos.values
    rng = np.random.default_rng(seed)
    fold = rng.integers(0, n_folds, len(conf))

    proj = np.full(len(conf), np.nan)
    for f in range(n_folds):
        tr_mask = (fold != f) & conf.followed_rule.values
        te_mask = fold == f
        t1 = pos[tr_mask & (conf.context.values == 1)]
        t2 = pos[tr_mask & (conf.context.values == 2)]
        if len(t1) < 5 or len(t2) < 5:
            continue
        w = Z[t1][:, pool].mean(0) - Z[t2][:, pool].mean(0)
        nrm = np.linalg.norm(w)
        if nrm == 0:
            continue
        w /= nrm
        proj[te_mask] = Z[pos[te_mask]][:, pool] @ w

    conf['proj'] = proj
    conf['alignment'] = conf.proj * np.where(conf.context == 1, 1.0, -1.0)
    conf['alignment_z'] = (conf.groupby('block_id')['alignment']
                           .transform(lambda s: (s - s.mean()) / (s.std() + 1e-9)))
    conf['prev_outcome'] = td.outcome.shift(1).reindex(conf.index)
    conf['session'] = f'{mouse}_{vac_date}'
    return conf[['session', 'block_id', 'trial_in_block', 'context',
                 'prev_outcome', 'followed_rule', 'alignment', 'alignment_z']].dropna()


def precompute_tier2(refresh=False, log=print):
    """Policy test, error dissociation, and rule-alignment trials for every
    usable VACANT session; cached."""
    def _pol():
        out = []
        for m, d in vacant_sessions():
            try:
                r = policy_test_session(m, d)
                if r is not None:
                    out.append(r)
                else:
                    log(f'policy: [GATE] {m}/{d} skipped (insufficient trials)')
            except Exception as e:
                log(f'policy: [FAIL] {m}/{d}: {e}')
        return pd.concat(out, ignore_index=True)

    def _err():
        out = []
        for m, d in vacant_sessions():
            try:
                r = error_dissociation_session(m, d)
                if r is not None:
                    out.append(r)
                else:
                    log(f'error-diss: [GATE] {m}/{d} skipped')
            except Exception as e:
                log(f'error-diss: [FAIL] {m}/{d}: {e}')
        return pd.concat(out, ignore_index=True)

    def _align():
        out = []
        for m, d in vacant_sessions():
            try:
                pools = session_pools(m, d)
                for pname in ('recruited_cd', 'rule_cd', 'rule_ci', 'all_resp'):
                    if pname in pools and len(pools[pname]) >= 10:
                        t = rule_alignment_trials(m, d, pools[pname])
                        t['pool'] = pname
                        out.append(t)
            except Exception as e:
                log(f'alignment: [FAIL] {m}/{d}: {e}')
        return pd.concat(out, ignore_index=True)

    return dict(
        policy=cache('tier2_policy', _pol, refresh=refresh),
        error_diss=cache('tier2_error_diss', _err, refresh=refresh),
        alignment=cache('tier2_alignment', _align, refresh=refresh),
    )


# ---------------------------------------------------------------------------
# Tier 2.3b — circularity controls for the rule-state -> compliance test
# ---------------------------------------------------------------------------
# On a conflict trial followed_rule is a DETERMINISTIC function of the trial:
#     followed_rule == (choice == relevant_side)
# and the rule axis used in 2.3, mean(ctx1 rule-following) - mean(ctx2
# rule-following), is (because rule-following means choice == relevant_side)
# exactly the "chose the visual side vs chose the audio side" axis. Projecting a
# held-out trial on it and multiplying by the block sign therefore reproduces
# `followed_rule` whenever ANY choice-related activity is decodable — which in
# PPC it always is. In the stimulus/choice epochs the test is close to circular.
#
# Two controls make the result interpretable:
#   (1) EPOCH — recompute in the pre-stimulus BASELINE window. There the choice
#       has not been made, so a surviving effect is a genuine pre-trial state
#       that biases compliance rather than a readout of the choice itself.
#   (2) AXIS  — a pure CHOICE axis, built with no rule/context information at
#       all, scored against the same compliance labels. If it predicts
#       compliance as well as the "rule" axis, the rule reading is unsupported.

def choice_alignment_trials(mouse, vac_date, pool, window='stimulus',
                            n_folds=4, seed=0):
    """Cross-validated CHOICE-axis projection per conflict trial, expressed in
    compliance-aligned units. Axis = normalized mean(choice 0) - mean(choice 1)
    over train-fold conflict trials, using NO rule/context information.
    alignment = projection x (+1 if relevant_side == 0 else -1), so positive =
    neural evidence for choosing the block-relevant side = rule-following.
    Same within-block z-scoring as rule_alignment_trials, so the betas from the
    two are directly comparable."""
    td = trial_table(mouse, vac_date)
    feats = trial_epoch_mean(mouse, vac_date, window)
    mu, sd = feats.mean(0, keepdims=True), feats.std(0, keepdims=True)
    Z = (feats - mu) / (sd + 1e-9)

    conf = td[td.is_conflict].copy()
    pos = conf.trial_pos.values
    rng = np.random.default_rng(seed)
    fold = rng.integers(0, n_folds, len(conf))

    proj = np.full(len(conf), np.nan)
    for f in range(n_folds):
        tr_mask = fold != f
        te_mask = fold == f
        c0 = pos[tr_mask & (conf.choice.values == 0)]
        c1 = pos[tr_mask & (conf.choice.values == 1)]
        if len(c0) < 5 or len(c1) < 5:
            continue
        w = Z[c0][:, pool].mean(0) - Z[c1][:, pool].mean(0)
        nrm = np.linalg.norm(w)
        if nrm == 0:
            continue
        w /= nrm
        proj[te_mask] = Z[pos[te_mask]][:, pool] @ w

    conf['proj'] = proj
    conf['alignment'] = conf.proj * np.where(conf.relevant_side == 0, 1.0, -1.0)
    conf['alignment_z'] = (conf.groupby('block_id')['alignment']
                           .transform(lambda s: (s - s.mean()) / (s.std() + 1e-9)))
    conf['prev_outcome'] = td.outcome.shift(1).reindex(conf.index)
    conf['session'] = f'{mouse}_{vac_date}'
    return conf[['session', 'block_id', 'trial_in_block', 'context',
                 'prev_outcome', 'followed_rule', 'alignment', 'alignment_z']].dropna()


TIER2B_WINDOWS = ('baseline', 'stimulus', 'choice')
TIER2B_POOLS = ('recruited_cd', 'rule_cd', 'rule_ci', 'all_resp')


def precompute_tier2_controls(refresh=False, log=print):
    """Rule-axis and choice-axis alignment for every pool x epoch, so §5.3 can
    be read as a temporal profile with a circularity control."""
    def _run():
        out = []
        for m, d in vacant_sessions():
            try:
                pools = session_pools(m, d)
            except Exception as e:
                log(f'tier2b: [FAIL] {m}/{d}: {e}')
                continue
            for pname in TIER2B_POOLS:
                if pname not in pools or len(pools[pname]) < 10:
                    continue
                for win in TIER2B_WINDOWS:
                    for axis, fn in (('rule', rule_alignment_trials),
                                     ('choice', choice_alignment_trials)):
                        try:
                            t = fn(m, d, pools[pname], window=win)
                            t = t.assign(pool=pname, window=win, axis=axis)
                            out.append(t)
                        except Exception as e:
                            log(f'tier2b: [FAIL] {m}/{d} {pname}/{win}/{axis}: {e}')
        return pd.concat(out, ignore_index=True)
    return cache('tier2_controls', _run, refresh=refresh)
