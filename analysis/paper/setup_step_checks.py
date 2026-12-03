"""Checks for the pursuit-step control figure (extra_pursuit_step, tests T1-T2 of the 2026-11-09 prompt). Nothing in setup_step.py, the sandbox,
their caches or any GLM fit is changed; everything new is cached in ProcessedData/_paper_step_checks_cache/.

Run from the figure notebook AFTER setup_step.py (`%run -i ../paper/setup_step_checks.py`; it reuses META, masks, S, LF, C3, sb from that
namespace), or standalone (`python analysis/paper/setup_step_checks.py`), in which case it runs setup_step.py first.

  T1  EYE     one row per pursuit trial (all outcomes, both monkeys) from the raw monkey trial tables: target / pursuit-onset times, every
              detected saccade relative to target onset and to pursuit onset, the first saccade after target onset, saccade-in-window flags,
              and the target's starting offset estimated from steady-state eye position
      SACC    one row per detected saccade on those trials (time relative to pursuit onset, amplitude, direction relative to target motion)
      TRACE   per session x step direction x trial group (all | sac_at_onset: a saccade onset from -10 to +20 ms of pursuit onset | no_sacc: none
              from -50 to +100 ms): mean eye velocity along the target-motion axis (fraction of target speed) around pursuit onset, raw and
              with saccades cut out; keys '<session>|<jump>|<group>|<raw / des / n / n_des>'
      SESS1   one row per session x step direction with the T1 summary values
  T2  T3X     the TD-only / random / TI-only readouts of setup_step.T3 (same labels, halves, draws and subsample seeds) with pursuit trials
              restricted to those without a saccade onset near pursuit onset; variants:
                all               no exclusion, the session's own balanced count (must reproduce setup_step.T3 exactly)
                nosac_<a>_<b>     no saccade onset from -a to +b ms of pursuit onset; balancing redone on the remaining trials
                nosac_ov_50_50    no part of a saccade (onset to offset) inside the analysis window
                matched_<a>_<b>   no exclusion, but subsampled to the trial count of nosac_<a>_<b> (separates 'fewer trials' from 'no saccades')
      C3X     T3X averaged per session x variant x condition x population
"""
import os, sys, time, warnings
import numpy as np, pandas as pd
from joblib import Parallel, delayed
warnings.filterwarnings('ignore')
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, '..', '..'))
if 'META' not in globals():                                   # standalone: run the step setup first (figures go to a scratch folder)
    import runpy, tempfile
    if 'fig_dir' not in globals(): fig_dir = os.path.join(tempfile.gettempdir(), 'setup_step_checks_figs', '')
    os.makedirs(fig_dir, exist_ok=True)
    globals().update({k: v for k, v in runpy.run_path(os.path.join(_HERE, 'setup_step.py'), init_globals={'fig_dir': fig_dir}).items() if not k.startswith('__')})
from analysis.behavior_supp.extract_monkey import LeanMat, _col, _xy, wrap180
from analysis.behavior_supp import metrics as BM

CHK = os.path.join(WIN.BASE_DATA_PATH, '_paper_step_checks_cache'); os.makedirs(CHK, exist_ok=True)
ANALYSIS_WIN = (-50, 50)                                      # the paper's pursuit window, ms from pursuit onset
SAC_WINS = {'50_50': (-50, 50), '100_150': (-100, 150), '50_100': (-50, 100)}   # saccade-onset windows, ms from pursuit onset
OV_WIN = (-50, 50)                                            # 'ov_50_50': any part of a saccade (onset to offset) inside the analysis window
TRACE_T = np.arange(-200, 301)                                # ms from pursuit onset
STEADY_MS = 300                                               # steady-state pursuit starts this long after pursuit onset
SAC_PAD = 10                                                  # ms cut either side of a saccade in the 'saccades removed' velocity trace
NEAR_ONSET_MS = 10                                            # a saccade onset from -10 to +20 ms of pursuit onset counts as 'at' the onset

# ══════════════════════════════════════════════════════════════════════════════════════════════════════════════════════
# T1. eye behaviour from the raw monkey trial tables
# ══════════════════════════════════════════════════════════════════════════════════════════════════════════════════════
def _eye_session(path):
    """All pursuit trials of one session file: per-trial rows, per-saccade rows, mean velocity traces per step direction."""
    m = LeanMat(path); trials, saccs, tr_sum = [], [], {}
    try:
        sess = m.sess_name.replace('kendra_scrappy_', ''); monkey = 'S' if 'scrappy' in path else 'Y'
        for blk in m.blocks():
            if not blk.startswith(CFG.PURSUIT_BLOCK_PREFIX): continue
            tbl = m.read_columns(blk); n = m.n_trials(blk)
            t_on, t_off, p_on = _col(tbl, 'PURSUIT_TARG_ON', n), _col(tbl, 'PURSUIT_TARG_OFF', n), _col(tbl, 'pursuitOnset', n)
            ang, spd, jump = _col(tbl, 'angle', n), _col(tbl, 'speed', n), _col(tbl, 'jump', n)
            for tr in range(n):
                r = dict(session=sess, monkey=monkey, block=blk, trial=tr, result=tbl['result'][tr], angle=ang[tr], speed=spd[tr], jump=jump[tr],
                         t_on=t_on[tr], t_off=t_off[tr], p_on=p_on[tr], latency_ms=p_on[tr] - t_on[tr], n_sacc=0,
                         first_lat=np.nan, first_rel=np.nan, first_dir=np.nan, first_amp=np.nan, near_rel=np.nan, near_amp=np.nan, near_dir=np.nan,
                         near_dur=np.nan, pos0=np.nan, pos_slope=np.nan, sac_ov_50_50=np.nan, **{f'sac_{k}': np.nan for k in SAC_WINS})
                trials.append(r)
                if not (np.isfinite(t_on[tr]) and np.isfinite(p_on[tr])): continue
                ep, ev = _xy(tbl['eyePos'][tr]), _xy(tbl['eyeVel'][tr]); T = ep.shape[0]
                u = np.array([np.cos(np.radians(ang[tr])), np.sin(np.radians(ang[tr]))])
                sac = m.saccade_list(tbl['saccades'][tr]); sac = sac[np.isfinite(sac).all(1)] if len(sac) else sac
                rel, amp, dr, off = [], [], [], []
                for a, b in sac:
                    a, b = int(a), int(b)
                    if not (0 <= a < b < T): continue
                    d = ep[b] - ep[a]
                    rel.append(a - p_on[tr]); off.append(b - p_on[tr]); amp.append(float(np.hypot(*d)))
                    dr.append(float(wrap180(np.degrees(np.arctan2(d[CFG.EYE_V], d[CFG.EYE_H])) - ang[tr])))
                    saccs.append(dict(session=sess, monkey=monkey, block=blk, trial=tr, on_rel_pursuit=a - p_on[tr], on_rel_target=a - t_on[tr],
                                      dur=b - a, amp=amp[-1], dir_rel=dr[-1]))
                rel, amp, dr, off = np.asarray(rel, float), np.asarray(amp, float), np.asarray(dr, float), np.asarray(off, float); r['n_sacc'] = len(rel)
                r['sac_ov_50_50'] = float(np.any((rel <= OV_WIN[1]) & (off >= OV_WIN[0]))) if len(rel) else 0.0
                for k, (lo, hi) in SAC_WINS.items(): r[f'sac_{k}'] = float(np.any((rel >= lo) & (rel <= hi))) if len(rel) else 0.0
                after = np.flatnonzero(rel + p_on[tr] >= t_on[tr]) if len(rel) else []
                if len(after):
                    i = after[np.argmin(rel[after])]
                    r.update(first_lat=rel[i] + p_on[tr] - t_on[tr], first_rel=rel[i], first_dir=dr[i], first_amp=amp[i])
                if len(rel):
                    i = int(np.argmin(np.abs(rel))); r.update(near_rel=rel[i], near_amp=amp[i], near_dir=dr[i], near_dur=off[i] - rel[i])
                # target start offset along the motion axis: straight line through steady-state eye position (saccades left in: position
                # tracks the target), extrapolated to target onset. Fixation position = mean eye position in the 50 ms before target onset.
                i0, s0, s1 = int(t_on[tr]), int(p_on[tr] + STEADY_MS), int(t_off[tr]) if np.isfinite(t_off[tr]) else -1
                if tbl['result'][tr] == 'CORRECT' and 50 <= i0 and 0 <= s0 < s1 <= T and s1 - s0 >= 200:
                    x = (ep[s0:s1] - ep[i0 - 50:i0].mean(0)) @ u; tt = (np.arange(s0, s1) - i0) / 1000.0
                    if np.isfinite(x).all(): r['pos_slope'], r['pos0'] = np.polyfit(tt, x, 1)
                # velocity along the motion axis around pursuit onset
                i = int(p_on[tr]); a0, a1 = i + TRACE_T[0], i + TRACE_T[-1] + 1
                if tbl['result'][tr] == 'CORRECT' and a0 >= 0 and a1 <= T and np.isfinite(jump[tr]):
                    v = ev[a0:a1] @ u; keep = np.ones(T, bool)
                    for a, b in sac: keep[max(0, int(a) - SAC_PAD):int(b) + SAC_PAD + 1] = False
                    vd = np.where(keep[a0:a1], v, np.nan)
                    grp = ['all'] + (['sac_at_onset'] if np.any((rel >= -NEAR_ONSET_MS) & (rel <= 2 * NEAR_ONSET_MS)) else []) + ([] if r['sac_50_100'] else ['no_sacc'])
                    for gname in grp:
                        acc = tr_sum.setdefault((int(jump[tr]), gname), dict(raw=[], des=[]))
                        acc['raw'].append(v / spd[tr]); acc['des'].append(vd / spd[tr])
        traces = {f'{j}|{gname}': dict(raw=np.nanmean(a['raw'], 0), des=np.nanmean(a['des'], 0), n=len(a['raw']),
                                        n_des=np.isfinite(np.asarray(a['des'])).sum(0)) for (j, gname), a in tr_sum.items()}
        return pd.DataFrame(trials), pd.DataFrame(saccs), sess, traces
    finally:
        m.close()

def build_eye():
    f1, f2, f3 = os.path.join(CHK, 'eye_trials.csv'), os.path.join(CHK, 'eye_saccades.csv'), os.path.join(CHK, 'eye_traces.npz')
    if all(os.path.exists(f) for f in (f1, f2, f3)):
        z = np.load(f3); return pd.read_csv(f1, dtype={'session': str}), pd.read_csv(f2, dtype={'session': str}), {k: z[k] for k in z.files}
    t0 = time.time(); out = Parallel(n_jobs=4)(delayed(_eye_session)(p) for p in CFG.session_files())
    E = pd.concat([o[0] for o in out], ignore_index=True); SC = pd.concat([o[1] for o in out], ignore_index=True)
    TRC = {f'{sess}|{j}|{k}': v for _, _, sess, tr in out for j, d in tr.items() for k, v in d.items()}
    E.to_csv(f1, index=False); SC.to_csv(f2, index=False); np.savez(f3, **TRC)
    print(f'T1 eye tables: {len(E):,} pursuit trials, {len(SC):,} saccades, {time.time() - t0:.0f} s -> {CHK}')
    return E, SC, TRC
EYE, SACC, TRACE = build_eye()
EYE['step'] = np.where(EYE.jump > 0, 'forward', 'backward')
EYE['correct'] = EYE.result == 'CORRECT'

def session_summary_t1():
    """One row per session x step direction. Trial-level measures: correct pursuit trials with a detected pursuit onset; medians per session."""
    B = BM.load_monkey(); B = B[B.task == 'Pursuit'].copy(); B['step'] = np.where(B.jump > 0, 'forward', 'backward'); rows = []
    for (sid, mk, st), g in EYE.groupby(['session', 'monkey', 'step'], sort=False):
        c = g[g.correct & np.isfinite(g.p_on)]; b = B[(B.session == sid) & (B.step == st)]; bc = b[b.result == 'CORRECT']
        r = dict(session=sid, monkey=mk, step=st, n_trials=len(g), n_correct=len(c), pct_completed=100 * g.correct.mean(),
                 latency_ms=c.latency_ms.median(), abs_dir_err=bc.abs_dir_err.median(), open_loop_speed=bc.open_loop_speed.median(),
                 pct_first_sacc=100 * np.isfinite(c.first_lat).mean(), first_lat=c.first_lat.median(), first_rel=c.first_rel.median(),
                 first_abs_dir=c.first_dir.abs().median(), pct_first_along=100 * (c.first_dir.abs() < 90)[np.isfinite(c.first_dir)].mean(),
                 first_amp=c.first_amp.median(), pct_first_before_onset=100 * (c.first_rel < 0).mean(),
                 pct_onset_is_sacc=100 * c.near_rel.between(-NEAR_ONSET_MS, 2 * NEAR_ONSET_MS).mean(),
                 pct_sac_ov_50_50=100 * c.sac_ov_50_50.mean(), **{f'pct_sac_{k}': 100 * c[f'sac_{k}'].mean() for k in SAC_WINS})
        for v, cc in c.groupby('speed'):
            r[f'pos0_{v:g}'] = cc.pos0.median(); r[f'slope_{v:g}'] = cc.pos_slope.median()
            r[f'cross_ms_{v:g}'] = 1000 * (-cc.pos0 / cc.pos_slope).median() if st == 'backward' else np.nan
        rows.append(r)
    return pd.DataFrame(rows)
SESS1 = session_summary_t1()

# ── pursuit trials of the paper's arrays, keyed to the raw tables ──
def paper_trial_keys(sid):
    """(block, trial index in the raw table) of every trial of the paper's session arrays (same mask as setup_step / setup_population)."""
    ref = None
    for p in sorted(q for q in PROBES if q.rsplit('_', 1)[0] == sid):
        z = np.load(epoch_path(p), allow_pickle=True); tr = z['trial_truncated'].astype(bool)
        if ref is None: ref = dict(ctx=z['trial_context'].astype(int), ang=z['trial_movement_direction'], trunc=tr.copy(), block=z['trial_block'].astype(str),
                                   trial=z['trial_trial'].astype(int), angle=z['trial_angle'], jump=z['trial_jump'], lat=z['trial_move_onset_ms'] - z['trial_target_on_ms'])
        else: ref['trunc'] |= tr
    ang = ref['ang']; dirs = np.where(np.isfinite(ang), np.round(np.nan_to_num(ang) / 45.0) % 8, -1).astype(int)
    ok = (~ref['trunc']) & np.isfinite(ang) & np.isin(ref['ctx'], [1, 2]) & np.isin(dirs, HDIRS)
    return {k: ref[k][ok] for k in ('ctx', 'block', 'trial', 'angle', 'jump', 'lat')}

def saccade_flags(sid, e):
    """Per trial of the paper arrays: True where a pursuit trial has a saccade onset inside each SAC_WINS window (False on saccade-task trials)."""
    K = paper_trial_keys(sid); assert np.array_equal(K['ctx'], e['ctx']), sid
    g = EYE[EYE.session == sid]; pur = K['ctx'] == 2; best = None
    for off in (0, -1):                                       # the epochs' trial numbering: find the base that matches the raw table
        ix = pd.MultiIndex.from_arrays([K['block'][pur], K['trial'][pur] + off]); t = g.set_index(['block', 'trial']).reindex(ix)
        hit = np.isclose(t.angle.to_numpy(), K['angle'][pur]) & np.isclose(t.jump.to_numpy(), K['jump'][pur]) & np.isclose(t.latency_ms.to_numpy(), K['lat'][pur])
        if best is None or hit.mean() > best[0]: best = (hit.mean(), off, t)
    assert best[0] == 1.0, f'{sid}: only {100 * best[0]:.1f}% of pursuit trials match the raw table (offset {best[1]})'
    out = {}
    for k in list(SAC_WINS) + ['ov_50_50']:
        f = np.zeros(len(e['y']), bool); f[pur] = best[2][f'sac_{k}'].to_numpy() > 0; out[k] = f
    return out
FLAGS = {sid: saccade_flags(sid, sb.SESS_OF[FEF][sid]) for sid in META}

# ══════════════════════════════════════════════════════════════════════════════════════════════════════════════════════
# T2. the three readouts without saccade trials
# ══════════════════════════════════════════════════════════════════════════════════════════════════════════════════════
def n_min_of(e, m, keep):
    pur = e['ctx'] == 2
    return min(int((pur & keep & (m['d8'] == d) & (m['jump'] == s_)).sum()) for d in HDIRS for s_ in (1, -1))

def masks_keep(e, m, rng, keep, n):
    """setup_step.masks with pursuit trials restricted to `keep` and n trials per direction x step cell. With keep all True and
    n = m['n_min'] it draws exactly the trials of setup_step.masks (same generator calls in the same order)."""
    pur = e['ctx'] == 2; out = {k: np.zeros(len(e['y']), bool) for k in ('forward', 'backward')}
    for d in HDIRS:
        for s_, k in ((1, 'forward'), (-1, 'backward')):
            pick = rng.permutation(np.flatnonzero(pur & keep & (m['d8'] == d) & (m['jump'] == s_))); out[k][pick[:n]] = True
    return {k: v | (e['ctx'] == 1) for k, v in out.items()}

VARIANTS = ['all'] + [f'{a}_{k}' for k in ('100_150', '50_100', '50_50', 'ov_50_50') for a in ('nosac', 'matched')]
def variant_spec(sid, variant):
    e, m = sb.SESS_OF[FEF][sid], META[sid]; allk = np.ones(len(e['y']), bool)
    if variant == 'all': return allk, m['n_min']
    kind, w = variant.split('_', 1); keep = ~FLAGS[sid][w]
    return (keep, n_min_of(e, m, keep)) if kind == 'nosac' else (allk, n_min_of(e, m, keep))
NMIN = pd.DataFrame([dict(sid=sid, variant=v, per_direction=variant_spec(sid, v)[1]) for sid in META for v in VARIANTS])
NMIN['per_hemifield'] = 3 * NMIN.per_direction

def _pop_job_keep(sid, e, meta, six, Ls, cond, r, keep, n, variant, S, FEF):
    m = masks_keep(e, meta, np.random.default_rng([31, r, six]), keep, n)[cond]; e2 = dict(e, decode_mask=m); rows = []
    for seed in range(S['splits']):
        for x in sb._three_job(FEF, sid, seed, e2, six, Ls[Ls.seed == seed], S): rows.append(dict(x, cond=cond, sub=r, variant=variant, n_pursuit=int((m & (e['ctx'] == 2)).sum())))
    return rows

def build_t3x():
    f = os.path.join(CHK, 'three_point_nosac_rows.csv')
    if os.path.exists(f): return pd.read_csv(f, float_precision='round_trip', dtype={'sid': str})
    t0 = time.time(); jobs = []
    for sid in META:
        for v in VARIANTS:
            keep, n = variant_spec(sid, v)
            if n < 1: continue
            jobs += [(sid, sb.SESS_OF[FEF][sid], META[sid], sb.SID_IX[FEF][sid], LF[LF.sid == sid], cond, r, keep, n, v, S, FEF) for cond in ('forward', 'backward') for r in range(N_SUB_POP)]
    out = Parallel(n_jobs=-1)(delayed(_pop_job_keep)(*j) for j in jobs)
    T = pd.DataFrame([x for xx in out for x in xx]); T.to_csv(f, index=False, float_format='%.17g')
    print(f'T2 readouts: {len(T):,} rows, {len(jobs)} jobs, {time.time() - t0:.0f} s -> {f}')
    return T
T3X = build_t3x()
C3X = T3X.groupby(['sid', 'variant', 'cond', 'pop'], as_index=False)[['within_cd', 'across_cd', 'across_12', 'across_21', 'within_2', 'n_pursuit']].mean()

# the 'all' variant must reproduce setup_step's cached readouts exactly
_a = C3X[C3X.variant == 'all'].set_index(['sid', 'cond', 'pop']).across_cd; _b = C3[C3.cond != 'mixed'].assign(sid=lambda d: d.sid.astype(str)).set_index(['sid', 'cond', 'pop']).across_cd
REPRO_MAXDIFF = float((_a - _b.reindex(_a.index)).abs().max()); REPRO_N = (len(_a), len(_b))
print(f'step checks: {EYE.session.nunique()} sessions, {len(EYE):,} pursuit trials; recomputed all-trial readouts vs setup_step cache: max |difference| {REPRO_MAXDIFF:.2e} over {len(_a)} session x condition x population values')
