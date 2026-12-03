# ── pilot decoding on held-out trials: groups from one trial half, choice decoded on the other half (within task and across tasks) ──
N_DRAWS_DEC = 20
REF = ['TD (snCCGP)', 'random', 'TI (snCCGP)']; REF_COL = {'TD (snCCGP)': '#111111', 'random': '#8A8A8A', 'TI (snCCGP)': '#555555'}

def decode_groups(k):
    rows = []
    for sp, SESS in SESS_SP.items():
        I = IDXH[sp]; names = DESC[(sp, k)].name
        for si, (sid, e) in enumerate(SESS.items()):
            if sid not in set(H[(sp, 'A')].sid): continue
            A, B = make_halves(e['y'], e['ctx']); rng = np.random.default_rng(1000 * k + si)
            for hl, mdec, hidx in (('A', B, '0'), ('B', A, '1')):                    # (half that defines the groups, half that is decoded)
                Xd = prep(e['X'][mdec], e['ctx'][mdec], 'zctx'); yd, cd = e['y'][mdec], e['ctx'][mdec]
                m = (H[(sp, hl)].sid == sid).values; cols = H[(sp, hl)].col.values[m]; lab = GRP[(sp, k, hl)][m]
                J = I[(I.sid == sid) & (I.half == hidx) & I.col.isin(cols)]
                pools = {names[g]: cols[lab == g] for g in range(k)}; pools.update({'TD (snCCGP)': J[J.cls == 'TD'].col.values, 'random': cols, 'TI (snCCGP)': J[J.cls == 'TI'].col.values})
                for pop, pool in pools.items():
                    if len(pool) < N_DEC: continue
                    r = _mean_res([cd_decode(Xd[:, rng.choice(pool, N_DEC, replace=False)], yd, cd) for _ in range(N_DRAWS_DEC)])
                    if r: rows.append(dict(sp=sp, sid=sid, k=k, label_half=hl, pop=pop, n_pool=len(pool), **r))
    return pd.DataFrame(rows)

f = SCRATCH + 'decode_groups.csv'
if os.path.exists(f): DEC = pd.read_csv(f)
else: DEC = pd.concat([decode_groups(k) for k in K_SHOW], ignore_index=True); DEC.to_csv(f, index=False)
DS = DEC.groupby(['sp', 'k', 'pop', 'sid'])[['within_cd', 'across_cd']].mean().reset_index()       # one value per session (both directions averaged)
SUM = DS.groupby(['sp', 'k', 'pop']).agg(sessions=('sid', 'size'), within=('within_cd', 'mean'), across=('across_cd', 'mean')).reset_index()
for sp in SPS:
    for k in K_SHOW:
        order = list(DESC[(sp, k)].name) + REF; S = SUM[(SUM.sp == sp) & (SUM.k == k)].set_index('pop').reindex(order).dropna(how='all')
        print(f'\n{TITLE[sp]}, {k} groups: choice decoding from {N_DEC} neurons on held-out trials (mean over sessions)'); print(S.drop(columns=['sp', 'k']).round(3).to_string())

for k in K_SHOW:
    fig, axes = plt.subplots(1, 2, figsize=(6.2, 2.5), sharey=True)
    for ax, sp in zip(axes, SPS):
        order = [p for p in list(DESC[(sp, k)].name) + REF if ((DS.sp == sp) & (DS.k == k) & (DS['pop'] == p)).any()]; cols = dict(zip(DESC[(sp, k)].name, PAL)); cols.update(REF_COL)
        for j, p in enumerate(order):
            d = DS[(DS.sp == sp) & (DS.k == k) & (DS['pop'] == p)]
            for dx, col, face, lab_ in ((-0.17, 'within_cd', 'white', 'within task'), (0.17, 'across_cd', None, 'across tasks')):
                v = d[col].values; ax.scatter(np.full(len(v), j + dx), v, s=3, color=cols[p], alpha=0.25, lw=0, rasterized=True)
                ax.errorbar(j + dx, v.mean(), v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0, fmt='o', ms=4, color=cols[p], mfc=face or cols[p], mew=1.0, lw=0.8, zorder=5, label=lab_ if j == len(order) - 2 else None)
            ax.text(j, 0.27, f'{len(d)}', ha='center', fontsize=5, color=INK)
        ax.axhline(0.5, color=INK, lw=0.5, ls='--'); ax.axvline(len(order) - 3.5, color=MUTED, lw=0.5); ax.set_xticks(range(len(order))); ax.set_xticklabels(order, fontsize=4.5, rotation=25, ha='right')
        ax.set_ylim(0.25, 1.0); ax.tick_params(labelsize=6, width=0.5, length=2); ax.set_title(f'{TITLE[sp]} (numbers = sessions)', fontsize=6.5)
    axes[0].set_ylabel(f'choice decoding accuracy\n({N_DEC} neurons, held-out trials)', fontsize=6); axes[1].legend(frameon=False, fontsize=5, loc='upper left', bbox_to_anchor=(1.0, 1.0))
    plt.tight_layout(); plt.savefig(fig_dir + f'decoding_k{k}.svg', bbox_inches='tight', facecolor='white', edgecolor='none'); plt.show()
