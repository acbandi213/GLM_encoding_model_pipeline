# ── the four numbers per neuron: response on left / right choices in each task ──
SHORT = {'Mouse PPC — choice': 'mouse', 'Macaque FEF — hemifield': 'fef'}; SPS = ('mouse', 'fef')
TITLE = {'mouse': 'Mouse PPC', 'fef': 'Macaque FEF'}; SESS_SP = {'mouse': MOUSE, 'fef': FEF}
TASKS = {'mouse': ('visual', 'audio'), 'fef': ('saccade', 'pursuit')}
MIN_CELL = 8                                   # trials per task x side needed in EACH half
NUM = ['L1', 'R1', 'L2', 'R2']                 # task 1 left, task 1 right, task 2 left, task 2 right
SCRATCH = os.path.join(ROOT, 'analysis', 'notebooks', 'scratch_choice_clusters_cache', ''); os.makedirs(SCRATCH, exist_ok=True)

def fef_baseline(sess_):
    """Spike count in the 100 ms before target onset, per trial and unit, with the trial filter and column order of FEF[sess_]['X']
    (the movement window is also 100 ms, so the two counts are directly comparable)."""
    mats, ref = [], None
    for key in sorted(fdf[fdf.session == sess_].probe.unique()):
        z = np.load(epoch_path(key), allow_pickle=True); ctx = z['trial_context'].astype(int); ang = z['trial_movement_direction']; trunc = z['trial_truncated'].astype(bool)
        if ref is None: ref, trunc_any = (ctx, ang), trunc.copy()
        else: trunc_any |= trunc
        mats.append(z['counts_baseline'].astype(float))
    ctx, ang = ref; dirs = np.where(np.isfinite(ang), np.round(ang / 45.0) % 8, -1).astype(int)
    ok = (~trunc_any) & np.isfinite(ang) & np.isin(ctx, [S_CTX, P_CTX]) & (np.isin(dirs, list(RIGHT)) | np.isin(dirs, list(LEFT)))
    Bm = np.concatenate(mats, 1)[ok]; assert Bm.shape == FEF[sess_]['X'].shape, sess_
    return Bm

def four_numbers(X, y, ctx, base=None):
    """neurons x 4 (task 1 left, task 1 right, task 2 left, task 2 right). Each task's two condition means are divided by the neuron's
    trial-to-trial SD in that task (pooled over the two sides), so right minus left is that task's d'. A neuron that never varies in one
    task (a unit silent in that task's window) takes its SD pooled over both tasks there, so one-task neurons are not dropped. base
    (trials x neurons) is subtracted task by task first, so that the level is a response above baseline. Also returns the sampling SD
    of each task's d'."""
    X = np.asarray(X, float); mu, ss, dof, se, b = [], [], [], [], []
    for c in (1, 2):
        Z0, Z1 = X[(ctx == c) & (y == 0)], X[(ctx == c) & (y == 1)]; m0, m1 = Z0.mean(0), Z1.mean(0); mu.append((m0, m1))
        ss.append(((Z0 - m0) ** 2).sum(0) + ((Z1 - m1) ** 2).sum(0)); dof.append(len(Z0) + len(Z1) - 2); se.append(np.sqrt(1 / len(Z0) + 1 / len(Z1)))
        b.append(0.0 if base is None else np.asarray(base, float)[ctx == c].mean(0))
    sd_all = np.sqrt((ss[0] + ss[1]) / (dof[0] + dof[1])); sd_all[sd_all == 0] = np.nan; out = np.empty((X.shape[1], 4))
    for t in (0, 1):
        sd = np.sqrt(ss[t] / dof[t]); sd = np.where(sd > 0, sd, sd_all)
        out[:, 2 * t] = (mu[t][0] - b[t]) / sd; out[:, 2 * t + 1] = (mu[t][1] - b[t]) / sd
    return out, se

def feature_table():
    f = SCRATCH + 'four_numbers.csv'
    if os.path.exists(f): return pd.read_csv(f, dtype={'half': str})
    rows, skipped = [], []
    for sp, SESS in SESS_SP.items():
        for sid, e in SESS.items():
            A, B = make_halves(e['y'], e['ctx']); g = e['group']
            n_min = min(int(((e['ctx'][m] == c) & (e['y'][m] == k)).sum()) for m in (A, B) for c in (1, 2) for k in (0, 1))
            if n_min < MIN_CELL or len(g) == 0: skipped.append((sp, sid, len(g), n_min)); continue
            base = fef_baseline(sid) if sp == 'fef' else None
            for h, m in (('A', A), ('B', B), ('all', np.ones(len(A), bool))):
                V, se = four_numbers(e['X'][m][:, g], e['y'][m], e['ctx'][m], None if base is None else base[m][:, g])
                T = pd.DataFrame(V, columns=NUM); T['se1'], T['se2'] = se
                T.insert(0, 'half', h); T.insert(0, 'col', g); T.insert(0, 'animal', e['animal']); T.insert(0, 'sid', sid); T.insert(0, 'sp', sp); rows.append(T)
    T = pd.concat(rows, ignore_index=True)
    T['sel1'] = T.R1 - T.L1; T['sel2'] = T.R2 - T.L2; T['lev1'] = (T.L1 + T.R1) / 2; T['lev2'] = (T.L2 + T.R2) / 2
    T.to_csv(f, index=False); pd.DataFrame(skipped, columns=['sp', 'sid', 'n_group', 'min_trials_per_cell']).to_csv(SCRATCH + 'skipped_sessions.csv', index=False)
    return T

FN = feature_table(); FN['ok'] = np.isfinite(FN[NUM]).all(1); FN = FN[FN.groupby(['sp', 'sid', 'col']).ok.transform('all')].drop(columns='ok')
# H[(species, half)]: one row per neuron, the SAME neuron order in every half
H = {(sp, h): FN[(FN.sp == sp) & (FN.half == h)].sort_values(['sid', 'col']).reset_index(drop=True) for sp in SPS for h in ('A', 'B', 'all')}
SKIP = pd.read_csv(SCRATCH + 'skipped_sessions.csv')
for sp in SPS:
    a = H[(sp, 'all')]; tot = sum(len(e['group']) for e in SESS_SP[sp].values()); assert (H[(sp, 'A')].col.values == H[(sp, 'B')].col.values).all()
    print(f'{TITLE[sp]}: {len(a):,} of {tot:,} choice neurons, {a.sid.nunique()} sessions. Skipped for fewer than {MIN_CELL} trials in a task x side cell of a half: '
          + (', '.join(f'{r.sid} ({r.n_group} neurons)' for r in SKIP[SKIP.sp == sp].itertuples()) or 'no session')
          + f'. Sampling SD of the selectivity, median over neurons (half A): {TASKS[sp][0]} {H[(sp, "A")].se1.median():.2f}, {TASKS[sp][1]} {H[(sp, "A")].se2.median():.2f}')
    r = {c: np.corrcoef(H[(sp, 'A')][c], H[(sp, 'B')][c])[0, 1] for c in ('sel1', 'sel2', 'lev1', 'lev2')}
    print(f'   same number on the two trial halves, correlation across neurons: selectivity {TASKS[sp][0]} {r["sel1"]:.2f}, {TASKS[sp][1]} {r["sel2"]:.2f}; level {r["lev1"]:.2f}, {r["lev2"]:.2f}')
    f = os.path.join(BASE_DATA_PATH, '_categorical_structure_cache', f'{sp}_selectivity.csv')
    if os.path.exists(f):                       # check against the per-task d' table built earlier (all trials)
        P = pd.read_csv(f); a = a.merge(P[['sid', 'col', 's1', 's2']], on=['sid', 'col'], how='left'); ok = np.isfinite(a.s1) & np.isfinite(a.s2)
        print(f'   check against the earlier per-task d\' table ({int(ok.sum()):,} neurons): r = {np.corrcoef(a.sel1[ok], a.s1[ok])[0, 1]:.3f} ({TASKS[sp][0]}), {np.corrcoef(a.sel2[ok], a.s2[ok])[0, 1]:.3f} ({TASKS[sp][1]}); median absolute difference {np.median(np.abs(np.r_[a.sel1[ok] - a.s1[ok], a.sel2[ok] - a.s2[ok]])):.3f}')
