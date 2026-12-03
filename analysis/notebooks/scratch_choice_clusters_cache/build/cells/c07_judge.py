# ── judge the groups: do neurons land in the same group on the other trial half, and are the groups big enough per session? ──
N_DEC = 6                                     # neurons per decoding subset = the smallest group size that can be used
IDXH = {sp: RES[name]['IDX'] for name, sp in SHORT.items()}; CLS = {'TI': '#1E86B5', 'Int': '#BBBBBB', 'TD': '#111111'}

def stability(sp, k):
    """groups from half A; the same neurons re-described on half B and given to the nearest half-A centre"""
    a = GRP[(sp, k, 'A')]; b = assign(H[(sp, 'B')], FIT[(sp, k, 'A')]); D = DESC[(sp, k)]
    R = pd.DataFrame([dict(scheme=f'{k} k-means groups', group=D.name[g], n=int((a == g).sum()), same=float((b[a == g] == g).mean()), by_chance=float((b == g).mean())) for g in range(k)])
    return R, float(cohen_kappa_score(a, b))

def stability_snccgp(sp):
    """the same question for today's classes: snCCGP quartile class on half A vs on half B, same neurons"""
    T = H[(sp, 'A')][['sid', 'col']]; I = IDXH[sp]; a = T.merge(I[I.half == '0'][['sid', 'col', 'cls']], on=['sid', 'col'], how='left').cls.values; b = T.merge(I[I.half == '1'][['sid', 'col', 'cls']], on=['sid', 'col'], how='left').cls.values
    ok = pd.notna(a) & pd.notna(b); a, b = a[ok], b[ok]
    R = pd.DataFrame([dict(scheme='snCCGP quartiles', group=g, n=int((a == g).sum()), same=float((b[a == g] == g).mean()), by_chance=float((b == g).mean())) for g in ('TI', 'Int', 'TD')])
    return R, float(cohen_kappa_score(a, b))

def rule_types(T, p=0.95):
    """Types by rule instead of by clustering: outside the radius that pure sampling noise reaches with probability p, the quarter of the
    folded plane the neuron sits in (keeps / flips / task 1 only / task 2 only); inside it, 'not selective'."""
    from scipy.stats import chi2
    x, y = fold(T.sel1.values, T.sel2.values); r = np.hypot(x, y); ang = np.degrees(np.arctan2(y, x)) % 360
    lab = np.array(['task 1 only', 'keeps side', 'task 2 only', 'flips side'], dtype=object)[(((ang + 45) % 360) // 90).astype(int)]
    lab[r < np.sqrt(chi2.ppf(p, 2) * (T.se1.values ** 2 + T.se2.values ** 2) / 2)] = 'not selective'; return lab

STAB, KAPPA, SIZES, RULE = [], [], [], []
for sp in SPS:
    for k in K_SHOW:
        R, kp = stability(sp, k); STAB.append(R.assign(sp=sp)); KAPPA.append(dict(sp=sp, scheme=f'{k} k-means groups', kappa=kp))
        T = H[(sp, 'A')]; lab = GRP[(sp, k, 'A')]; C = pd.crosstab(T.sid, lab).reindex(columns=range(k), fill_value=0)
        for g in range(k): SIZES.append(dict(sp=sp, k=k, group=DESC[(sp, k)].name[g], per_session_median=float(C[g].median()), per_session_min=int(C[g].min()), sessions_with_6=int((C[g] >= N_DEC).sum()), sessions=len(C)))
    R, kp = stability_snccgp(sp); STAB.append(R.assign(sp=sp)); KAPPA.append(dict(sp=sp, scheme='snCCGP quartiles', kappa=kp))
    a, b = rule_types(H[(sp, 'A')]), rule_types(H[(sp, 'B')]); C = pd.crosstab(H[(sp, 'A')].sid, a)
    for g in ('keeps side', 'flips side', 'task 1 only', 'task 2 only', 'not selective'):
        RULE.append(dict(sp=sp, type=g.replace('task 1', TASKS[sp][0]).replace('task 2', TASKS[sp][1]), n=int((a == g).sum()), share=float((a == g).mean()), same=float((b[a == g] == g).mean()), by_chance=float((b == g).mean()),
                         sessions_with_6=int((C[g] >= N_DEC).sum()) if g in C else 0, sessions=len(C)))
STAB, KAPPA, SIZES, RULE = pd.concat(STAB, ignore_index=True), pd.DataFrame(KAPPA), pd.DataFrame(SIZES), pd.DataFrame(RULE)
for sp in SPS:
    print(f'\n{TITLE[sp]} — share of each group that lands in the SAME group on the other trial half (by_chance = that group\'s share of all neurons)')
    print(STAB[STAB.sp == sp].drop(columns='sp').round(2).to_string(index=False))
    print('agreement beyond chance between the two halves (kappa, 0 = chance, 1 = identical): ' + ', '.join(f'{r.scheme} {r.kappa:.2f}' for r in KAPPA[KAPPA.sp == sp].itertuples()))
    print(f'\n{TITLE[sp]} — neurons per session in each group'); print(SIZES[SIZES.sp == sp].drop(columns='sp').to_string(index=False))
    T = H[(sp, 'A')]; print(f'\n{TITLE[sp]} — % of each animal\'s neurons in each of the {K_SHOW[-1]} groups'); print((100 * pd.crosstab(T.animal, pd.Series(GRP[(sp, K_SHOW[-1], "A")]).map(DESC[(sp, K_SHOW[-1])].name).values, normalize='index')).round(0).astype(int).to_string())
    print(f'\n{TITLE[sp]} — the wanted types drawn by rule (not by clustering), for reference'); print(RULE[RULE.sp == sp].drop(columns='sp').round(2).to_string(index=False))

fig, axes = plt.subplots(2, 3, figsize=(6.6, 4.0), sharey=True, gridspec_kw=dict(width_ratios=[3, 4, 3]))
for i, sp in enumerate(SPS):
    for ax, scheme in zip(axes[i], [f'{k} k-means groups' for k in K_SHOW] + ['snCCGP quartiles']):
        R = STAB[(STAB.sp == sp) & (STAB.scheme == scheme)].reset_index(drop=True); cols = [CLS[g] for g in R.group] if scheme.startswith('sn') else PAL[:len(R)]
        ax.bar(range(len(R)), R.same, 0.7, color=cols); ax.hlines(R.by_chance, np.arange(len(R)) - 0.35, np.arange(len(R)) + 0.35, color='white', lw=2.4); ax.hlines(R.by_chance, np.arange(len(R)) - 0.35, np.arange(len(R)) + 0.35, color=INK, lw=1.0, label='expected by chance')
        ax.set_xticks(range(len(R))); ax.set_xticklabels(list(R.group), fontsize=4.5, rotation=25, ha='right'); ax.set_ylim(0, 1); ax.tick_params(labelsize=6, width=0.5, length=2)
        ax.set_title(f'{TITLE[sp]}: {scheme}\nagreement beyond chance {KAPPA[(KAPPA.sp == sp) & (KAPPA.scheme == scheme)].kappa.iloc[0]:.2f}', fontsize=5.5)
    axes[i, 0].set_ylabel('share in the same group\non the other trial half', fontsize=6)
axes[0, -1].legend(frameon=False, fontsize=5, loc='upper right')
plt.tight_layout(); plt.savefig(fig_dir + 'same_group_on_other_half.svg', bbox_inches='tight', facecolor='white', edgecolor='none'); plt.show()
