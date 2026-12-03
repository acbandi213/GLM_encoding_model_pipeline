# ── look before clustering: example neurons, the selectivity plane, and the same plane with left / right folded out ──
INK, MUTED = '#222222', '#8A8A8A'
SIDE_COL = {'left': '#2a78d6', 'right': '#eb6834'}
PAL = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300', '#4a3aa7', '#e34948']   # group colours, fixed order

def fold(s1, s2):
    """Left / right folded out of the two selectivities. Returns task bias (+ = selective in task 1 only, - = task 2 only) and
    agreement (+ = same side in both tasks, - = opposite sides). The distance from the origin (overall strength) is unchanged, and
    a neuron and its mirror image (left and right swapped) land on the same point."""
    s1, s2 = np.asarray(s1, float), np.asarray(s2, float); r = np.hypot(s1, s2); r0 = np.where(r == 0, 1.0, r)
    return (s1 ** 2 - s2 ** 2) / r0, 2 * s1 * s2 / r0

def pick_examples(sp):
    """One neuron per type, chosen on half A only: the neuron closest to the 90th percentile of strength inside a 45-degree sector of
    the folded plane; 'unselective, active' = weakest fifth of selectivity, 90th percentile of level."""
    T = H[(sp, 'A')]; x, y = fold(T.sel1, T.sel2); r = np.hypot(x, y); ang = np.degrees(np.arctan2(y, x)); lev = (T.lev1 + T.lev2).values / 2; out = {}
    for name, a0 in (('keeps side', 90), (f'{TASKS[sp][0]} only', 0), (f'{TASKS[sp][1]} only', 180), ('flips side', -90)):
        m = np.abs((ang - a0 + 180) % 360 - 180) <= 22.5; i = np.flatnonzero(m); out[name] = int(i[np.argmin(np.abs(r[i] - np.quantile(r[i], .9)))])
    i = np.flatnonzero(r <= np.quantile(r, .2)); out['unselective, active'] = int(i[np.argmin(np.abs(lev[i] - np.quantile(lev[i], .9)))])
    return out

for sp in SPS:
    T = H[(sp, 'A')]; ex = pick_examples(sp); unit = 10.0 if sp == 'fef' else 1.0
    fig, axes = plt.subplots(1, len(ex), figsize=(1.35 * len(ex), 1.6), sharey=False)
    for ax, (name, i) in zip(axes, ex.items()):
        e = SESS_SP[sp][T.sid[i]]; A, B = make_halves(e['y'], e['ctx']); v = e['X'][B][:, T.col[i]] * unit
        for j, (c, k) in enumerate(((1, 0), (1, 1), (2, 0), (2, 1))):
            z = v[(e['ctx'][B] == c) & (e['y'][B] == k)]; side = ('left', 'right')[k]
            ax.bar(j + 0.5 * (j > 1), z.mean(), 0.7, color=SIDE_COL[side], yerr=z.std(ddof=1) / np.sqrt(len(z)), error_kw=dict(lw=0.6, ecolor=INK), label=side if j < 2 else None)
        ax.axhline(0, color=INK, lw=0.4); ax.set_xticks([0.5, 3.0]); ax.set_xticklabels(TASKS[sp], fontsize=6); ax.set_title(name, fontsize=6, color=INK); ax.tick_params(labelsize=6, width=0.5, length=2)
    axes[0].set_ylabel('spikes / s' if sp == 'fef' else 'activity (dF/F, a.u.)', fontsize=6); axes[-1].legend(frameon=False, fontsize=5.5, handlelength=0.8, loc='upper left', bbox_to_anchor=(1.0, 1.0))
    fig.suptitle(f'{TITLE[sp]}: one neuron per type, picked on trial half A, drawn from half B', fontsize=6.5, y=1.0); plt.tight_layout()
    plt.savefig(fig_dir + f'examples_{sp}.svg', bbox_inches='tight', facecolor='white', edgecolor='none'); plt.show()

fig, axes = plt.subplots(2, 2, figsize=(4.6, 4.4))
for j, sp in enumerate(SPS):
    T = H[(sp, 'A')]; lim = float(np.quantile(np.abs(T[['sel1', 'sel2']].values), .995)); x, y = fold(T.sel1, T.sel2); kw = dict(s=1.2 if sp == 'mouse' else 3, color=MUTED, alpha=0.35 if sp == 'mouse' else 0.6, lw=0, rasterized=True)
    ax = axes[0, j]; ax.scatter(T.sel1, T.sel2, **kw); ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect('equal'); ax.axhline(0, color=INK, lw=0.4); ax.axvline(0, color=INK, lw=0.4)
    ax.set_xlabel(f'choice selectivity, {TASKS[sp][0]} task\n(right minus left, in SDs)', fontsize=6); ax.set_ylabel(f'choice selectivity, {TASKS[sp][1]} task', fontsize=6); ax.set_title(f'{TITLE[sp]} ({len(T):,} neurons)', fontsize=7)
    ax = axes[1, j]; ax.scatter(x, y, **kw); ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect('equal'); ax.axhline(0, color=INK, lw=0.4); ax.axvline(0, color=INK, lw=0.4)
    for txt, xy, ha, va in (('keeps side', (0, .97), 'center', 'top'), ('flips side', (0, .03), 'center', 'bottom'), (f'{TASKS[sp][0]}\nonly', (.98, .5), 'right', 'center'), (f'{TASKS[sp][1]}\nonly', (.02, .5), 'left', 'center')):
        ax.text(xy[0] if xy[0] else .5, xy[1], txt, transform=ax.transAxes, ha=ha, va=va, fontsize=5.5, color=INK, bbox=dict(fc='white', ec='none', alpha=0.7, pad=0.5))
    ax.set_xlabel('task bias (left / right folded out)', fontsize=6); ax.set_ylabel('agreement between tasks', fontsize=6)
for ax in axes.ravel(): ax.tick_params(labelsize=6, width=0.5, length=2)
plt.tight_layout(); plt.savefig(fig_dir + 'selectivity_plane.svg', bbox_inches='tight', facecolor='white', edgecolor='none'); plt.show()
