# ── are these real clusters? silhouette of the k-means groups against one-cloud surrogates, and against synthetic populations ──
import analysis.categorical_structure as CS
N_SURR = 30; SUR_COLS = ['sel1', 'sel2', 'lev1', 'lev2']

def sil_curve(T, seed=0):
    """silhouette of the k-means solution at every k (1 = tight, well separated groups; near 0 = groups that touch)"""
    F, _ = folded_features(T)
    return [float(silhouette_score(F, KMeans(k, n_init=10, random_state=seed).fit_predict(F), sample_size=min(3000, len(F)), random_state=seed)) for k in KS]

def surrogate(T, seed):
    """One smooth cloud with the data's spread: every one of the four numbers keeps its exact distribution across neurons, and the
    relation between them is a single Gaussian (copula). Drawn BEFORE folding, then treated exactly like the data."""
    rng = np.random.default_rng(seed); a, b = CS.fit_null(T[SUR_COLS].values, 'copula')
    return pd.DataFrame(CS.sample_null(a, b, len(T), 'copula', rng), columns=SUR_COLS)

def synthetic(kind, T, seed, frac=(0.4, 0.2, 0.2, 0.2), spread=0.25):
    """A made-up population of the same size, selectivity spread, sampling noise and levels as T.
    'types'  : four discrete types planted - keeps side, task 1 only, task 2 only, flips side (shares `frac`)
    'graded' : no types, one correlated cloud (correlation as in T)
    Modelled on categorical_structure.synth_invariance. Returns the table and the planted type of every neuron."""
    rng = np.random.default_rng(seed); n = len(T); noise = np.column_stack([T.se1.values, T.se2.values]); sd = float(np.sqrt((T.sel1.var() + T.sel2.var()) / 2 - (noise ** 2).mean()))
    if kind == 'graded':
        rho = float(np.corrcoef(T.sel1, T.sel2)[0, 1]); s = rng.multivariate_normal([0, 0], [[1, rho], [rho, 1]], n) * sd; lab = np.zeros(n, int)
    else:
        lab = rng.choice(4, n, p=list(frac)); amp = np.exp(rng.normal(0, 0.3, n)) * rng.choice([-1, 1], n)
        s = np.column_stack([np.where(lab == 2, 0, amp), np.where(lab == 1, 0, np.where(lab == 3, -amp, amp))]) + spread * rng.normal(size=(n, 2)); s = s * sd / np.sqrt((s ** 2).mean())
    s = s + noise * rng.normal(size=(n, 2)); L = T[['lev1', 'lev2']].values[rng.permutation(n)]
    return pd.DataFrame(dict(sel1=s[:, 0], sel2=s[:, 1], lev1=L[:, 0], lev2=L[:, 1], se1=noise[:, 0], se2=noise[:, 1])), lab

def sil_job(sp, what, seed):
    T = H[(sp, 'A')]
    if what == 'data': return sil_curve(T)
    if what == 'surrogate': return sil_curve(surrogate(T, seed))
    S, lab = synthetic(what.split(':')[0], T, seed)
    return sil_curve(S) if what.endswith(':data') else sil_curve(surrogate(S, 1000 + seed))

f = SCRATCH + 'silhouette.csv'
if os.path.exists(f): SIL = pd.read_csv(f)
else:
    jobs = [(sp, w, s) for sp in SPS for w, n in (('data', 1), ('surrogate', N_SURR), ('types:data', 5), ('types:surrogate', N_SURR), ('graded:data', 5), ('graded:surrogate', N_SURR)) for s in range(n)]
    out = Parallel(n_jobs=20)(delayed(sil_job)(*j) for j in jobs)
    SIL = pd.DataFrame([dict(sp=sp, what=w, seed=s, k=k, sil=v) for (sp, w, s), o in zip(jobs, out) for k, v in zip(KS, o)]); SIL.to_csv(f, index=False)

def sil_z(sp, pop):   # how far the population's silhouette sits above its own one-cloud surrogates, in surrogate SDs, per k
    d = SIL[(SIL.sp == sp) & (SIL.what == ('data' if pop == 'data' else f'{pop}:data'))].groupby('k').sil.mean()
    s = SIL[(SIL.sp == sp) & (SIL.what == ('surrogate' if pop == 'data' else f'{pop}:surrogate'))].groupby('k').sil.agg(['mean', 'std'])
    return pd.DataFrame({'silhouette': d, 'surrogate': s['mean'], 'z': (d - s['mean']) / s['std']})
ZT = pd.concat([sil_z(sp, pop).assign(sp=sp, population=pop).reset_index() for sp in SPS for pop in ('data', 'types', 'graded')])
print('silhouette of the k-means groups, and its distance from one-cloud surrogates (z, in surrogate SDs)')
print(ZT.pivot_table(index=['sp', 'population'], columns='k', values='silhouette').round(3).to_string()); print(ZT.pivot_table(index=['sp', 'population'], columns='k', values='z').round(1).to_string())
# does k-means find planted types when they exist? agreement (adjusted Rand, 1 = perfect) between 4 k-means groups and the 4 planted types
for sp in SPS:
    S, lab = synthetic('types', H[(sp, 'A')], 0); x, y = fold(S.sel1, S.sel2); sector = (((np.degrees(np.arctan2(y, x)) % 360 + 45) % 360) // 90).astype(int)
    print(f'{TITLE[sp]}-like made-up population with four planted types. Agreement with the planted types (adjusted Rand, 1 = perfect): '
          f'k-means, 4 groups, the four folded numbers {adjusted_rand_score(lab, fit_groups(S, 4)["labels"]):.2f}; k-means on the selectivity pair alone '
          f'{adjusted_rand_score(lab, KMeans(4, n_init=20, random_state=0).fit_predict(np.column_stack([x, y]))):.2f}; the correct rule (which quarter of the folded plane) {adjusted_rand_score(lab, sector):.2f}')

fig, axes = plt.subplots(1, 2, figsize=(4.6, 2.0), sharey=True)
for ax, sp in zip(axes, SPS):
    for pop, col, lab_ in (('types', PAL[2], 'made-up population, four planted types'), ('graded', PAL[3], 'made-up population, no types'), ('data', INK, 'data')):
        Z = sil_z(sp, pop); ax.plot(Z.index, Z.silhouette, '-o', color=col, lw=1.2 if pop == 'data' else 0.9, ms=2.5, label=lab_)
    S = SIL[(SIL.sp == sp) & (SIL.what == 'surrogate')].groupby('k').sil.agg(['min', 'max', 'mean'])
    ax.fill_between(S.index, S['min'], S['max'], color=MUTED, alpha=0.35, lw=0, label='one-cloud surrogates of the data (range)')
    ax.set_xlabel('number of groups', fontsize=6); ax.set_title(TITLE[sp], fontsize=7); ax.set_xticks(KS); ax.tick_params(labelsize=6, width=0.5, length=2)
axes[0].set_ylabel('silhouette\n(higher = better separated groups)', fontsize=6); axes[1].legend(frameon=False, fontsize=5, loc='upper left', bbox_to_anchor=(1.0, 1.0))
plt.tight_layout(); plt.savefig(fig_dir + 'silhouette_vs_surrogate.svg', bbox_inches='tight', facecolor='white', edgecolor='none'); plt.show()
