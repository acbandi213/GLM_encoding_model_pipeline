# ── clustering: k-means on the four numbers as they are, and on the same four numbers with left / right folded out ──
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, adjusted_rand_score, cohen_kappa_score
from scipy.optimize import linear_sum_assignment
KS = list(range(2, 9)); K_SHOW = (3, 4)

def folded_features(T, scale=None):
    """The clustering features: task bias, agreement, level in task 1, level in task 2. The selectivity pair shares ONE scale and the
    level pair shares ONE scale (so angles in the selectivity plane are kept), and the two pairs get equal weight."""
    x, y = fold(T.sel1.values, T.sel2.values); S = np.column_stack([x, y]); L = T[['lev1', 'lev2']].values
    if scale is None: scale = dict(s=float(np.sqrt((S ** 2).mean())), mu=L.mean(0), l=float(np.sqrt(L.var(0).mean())))
    return np.column_stack([S / scale['s'], (L - scale['mu']) / scale['l']]), scale

def fit_groups(T, k, seed=0):
    """k-means on the folded features; groups numbered from the strongest selectivity to the weakest."""
    F, sc = folded_features(T); km = KMeans(k, n_init=20, random_state=seed).fit(F); C = km.cluster_centers_
    order = np.argsort(-np.hypot(C[:, 0], C[:, 1])); rank = np.empty(k, int); rank[order] = np.arange(k)
    return dict(centres=C[order], scale=sc, labels=rank[km.labels_], F=F)

def assign(T, fit):
    """group of every neuron in T = nearest centre of an existing fit (features scaled with that fit's scale)"""
    F, _ = folded_features(T, fit['scale']); return np.argmin(((F[:, None, :] - fit['centres'][None]) ** 2).sum(-1), 1)

def match_to(fit, ref):
    """renumber the groups of `fit` so that each one carries the number of the closest group of `ref`"""
    cost = ((fit['centres'][:, None, :] - ref['centres'][None]) ** 2).sum(-1); r, c = linear_sum_assignment(cost); m = np.empty(len(r), int); m[r] = c
    inv = np.argsort(m); return dict(centres=fit['centres'][inv], scale=fit['scale'], labels=m[fit['labels']], F=fit['F'])

def describe(T, lab, sp):
    """one row per group: size, mean |selectivity| in each task, where its centre sits in the folded plane, level, and a plain name"""
    x, y = fold(T.sel1, T.sel2); rms = float(np.sqrt((T.sel1 ** 2 + T.sel2 ** 2).mean())); rows = []
    for g in range(int(lab.max()) + 1):
        m = lab == g; bx, by = float(x[m].mean()), float(y[m].mean()); rc = float(np.hypot(bx, by)); a = np.degrees(np.arctan2(by, bx)) % 360; t1, t2 = TASKS[sp]
        kind = ('weakly selective' if rc < 0.5 * rms else
                [f'{t1} only', f'keeps side, stronger in {t1}', 'keeps side', f'keeps side, stronger in {t2}', f'{t2} only',
                 f'flips side, stronger in {t2}', 'flips side', f'flips side, stronger in {t1}'][int(((a + 22.5) % 360) // 45)])
        rows.append(dict(group=g, n=int(m.sum()), share=float(m.mean()), sel_task1=float(T.sel1[m].abs().mean()), sel_task2=float(T.sel2[m].abs().mean()), task_bias=bx,
                         agreement=by, strength=rc, level_task1=float(T.lev1[m].mean()), level_task2=float(T.lev2[m].mean()), kind=kind))
    D = pd.DataFrame(rows); D['name'] = D.kind
    for kind, d in D.groupby('kind'):          # same kind twice: tell them apart by what differs most (level if weakly selective, else strength)
        if len(d) > 1:
            key = 'level' if kind == 'weakly selective' else 'strength'; v = (d.level_task1 + d.level_task2) / 2 if key == 'level' else d.strength
            words = (['least active', 'less active', 'more active', 'most active'] if key == 'level' else ['weakest', 'weaker', 'stronger', 'strongest'])
            pick = {2: [1, 2], 3: [0, 1, 3], 4: [0, 1, 2, 3]}.get(len(d), list(range(len(d))))
            for j, i in enumerate(v.sort_values().index): D.loc[i, 'name'] = f'{kind}, {words[pick[j]] if len(d) <= 4 else "#" + str(j + 1)}'
    return D

# fits: FIT[(species, k, label half)] ; GRP = group of every neuron ; DESC = the group table (from the half-A fit)
FIT, GRP, DESC = {}, {}, {}
for sp in SPS:
    for k in KS:
        FIT[(sp, k, 'A')] = fit_groups(H[(sp, 'A')], k); GRP[(sp, k, 'A')] = FIT[(sp, k, 'A')]['labels']; DESC[(sp, k)] = describe(H[(sp, 'A')], GRP[(sp, k, 'A')], sp)
    for k in K_SHOW:                         # an independent fit on half B (used when half B defines the groups for decoding half A)
        FIT[(sp, k, 'B')] = match_to(fit_groups(H[(sp, 'B')], k), FIT[(sp, k, 'A')]); GRP[(sp, k, 'B')] = FIT[(sp, k, 'B')]['labels']
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)
for sp in SPS:
    for k in K_SHOW:
        print(f'\n{TITLE[sp]}, {k} groups (half A). selectivity = mean |right minus left| in SDs; level = response above baseline in SDs')
        print(DESC[(sp, k)][['name', 'n', 'share', 'sel_task1', 'sel_task2', 'agreement', 'task_bias', 'level_task1', 'level_task2']].rename(columns={'sel_task1': f'sel {TASKS[sp][0]}', 'sel_task2': f'sel {TASKS[sp][1]}', 'level_task1': f'level {TASKS[sp][0]}', 'level_task2': f'level {TASKS[sp][1]}'}).round(2).to_string(index=False))

# the literal version: k-means on [L1, R1, L2, R2] with nothing folded
LIT = {}
for sp in SPS:
    V = H[(sp, 'A')][NUM].values; km = KMeans(4, n_init=20, random_state=0).fit(V); LIT[sp] = (km.labels_, km.cluster_centers_)
fig, axes = plt.subplots(2, 4, figsize=(5.6, 2.9), sharey='row')
for i, sp in enumerate(SPS):
    lab, C = LIT[sp]; order = np.argsort(-np.bincount(lab))
    for ax, g in zip(axes[i], order):
        for j in range(4): ax.bar(j + 0.5 * (j > 1), C[g, j], 0.7, color=SIDE_COL[('left', 'right')[j % 2]], label=('left', 'right')[j % 2] if j < 2 else None)
        ax.axhline(0, color=INK, lw=0.4); ax.set_xticks([0.5, 3.0]); ax.set_xticklabels(TASKS[sp], fontsize=6); ax.tick_params(labelsize=6, width=0.5, length=2)
        ax.set_title(f'{(lab == g).sum():,} neurons ({100 * (lab == g).mean():.0f}%)', fontsize=6)
    axes[i, 0].set_ylabel(f'{TITLE[sp]}\nresponse (SDs)', fontsize=6)
axes[0, -1].legend(frameon=False, fontsize=5.5, handlelength=0.8, loc='upper left', bbox_to_anchor=(1.0, 1.0))
fig.suptitle('k-means, 4 groups, on the four numbers as they are: group centres', fontsize=6.5, y=1.0); plt.tight_layout()
plt.savefig(fig_dir + 'literal_kmeans_centres.svg', bbox_inches='tight', facecolor='white', edgecolor='none'); plt.show()
print('\nkinds of group found at every number of groups (half A):')
for sp in SPS:
    for k in KS: print(f'  {TITLE[sp]}, {k}: ' + '; '.join(f'{r.kind} {100 * r.share:.0f}%' for r in DESC[(sp, k)].itertuples()))

# how much does the grouping depend on including the two level numbers? the same k-means on the selectivity pair alone
PAIR = {}
for sp in SPS:
    T = H[(sp, 'A')]; S2 = np.column_stack(fold(T.sel1, T.sel2))
    for k in KS: PAIR[(sp, k)] = KMeans(k, n_init=20, random_state=0).fit_predict(S2)
print('\nselectivity pair alone (no level numbers): kinds of group found')
for sp in SPS:
    for k in KS: print(f'  {TITLE[sp]}, {k}: ' + '; '.join(f'{r.kind} {100 * r.share:.0f}%' for r in describe(H[(sp, "A")], PAIR[(sp, k)], sp).sort_values('strength', ascending=False).itertuples()))
    print(f'  {TITLE[sp]}: overlap between the grouping with and without the level numbers (adjusted Rand, 1 = same groups, 0 = unrelated): ' + ', '.join(f'{k} groups {adjusted_rand_score(GRP[(sp, k, "A")], PAIR[(sp, k)]):.2f}' for k in K_SHOW))
