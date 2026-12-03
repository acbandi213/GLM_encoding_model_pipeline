# ── what the folded groups are: where they sit in the folded plane, and their average left / right profile on held-out trials ──
def aligned_profile(sp, half_side='A', half_data='B'):
    """neurons x 4 on `half_data`: (task 1 preferred side, task 1 other side, task 2 preferred, task 2 other), where the preferred side
    is the side the neuron favoured on `half_side` in the task where it was more selective. Side from one half, responses from the
    other, so a preference that is only noise averages to nothing."""
    Ta, Tb = H[(sp, half_side)], H[(sp, half_data)]; pref_right = np.where(Ta.sel1.abs() >= Ta.sel2.abs(), Ta.sel1 > 0, Ta.sel2 > 0)
    V = Tb[NUM].values; return np.where(pref_right[:, None], V[:, [1, 0, 3, 2]], V)

for k in K_SHOW:
    fig, axes = plt.subplots(1, 2, figsize=(4.9, 2.5))
    for ax, sp in zip(axes, SPS):
        T = H[(sp, 'A')]; lab = GRP[(sp, k, 'A')]; D = DESC[(sp, k)]; x, y = fold(T.sel1, T.sel2); lim = float(np.quantile(np.abs(T[['sel1', 'sel2']].values), .995))
        for g in range(k)[::-1]: ax.scatter(x[lab == g], y[lab == g], s=1.2 if sp == 'mouse' else 3, color=PAL[g], alpha=0.5, lw=0, rasterized=True)
        for g in range(k): ax.scatter([], [], s=10, color=PAL[g], label=f'{D.name[g]} ({100 * D.share[g]:.0f}%)')
        ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect('equal'); ax.axhline(0, color=INK, lw=0.4); ax.axvline(0, color=INK, lw=0.4); ax.tick_params(labelsize=6, width=0.5, length=2)
        ax.set_xlabel(f'task bias   ({TASKS[sp][1]} only  ←  →  {TASKS[sp][0]} only)', fontsize=6); ax.set_ylabel('agreement   (flips  ←  →  keeps)', fontsize=6); ax.set_title(TITLE[sp], fontsize=7)
        ax.legend(frameon=False, fontsize=5, loc='upper center', bbox_to_anchor=(0.5, -0.24), handletextpad=0.2, labelcolor=INK)
    plt.tight_layout(); plt.savefig(fig_dir + f'groups_k{k}_folded_plane.svg', bbox_inches='tight', facecolor='white', edgecolor='none'); plt.show()

    fig, axes = plt.subplots(2, k, figsize=(1.3 * k + 0.6, 3.0), sharey='row')
    for i, sp in enumerate(SPS):
        P = aligned_profile(sp); lab = GRP[(sp, k, 'A')]; D = DESC[(sp, k)]
        for g, ax in enumerate(axes[i]):
            m = lab == g; mu = P[m].mean(0); se = P[m].std(0, ddof=1) / np.sqrt(m.sum())
            for j in range(4): ax.bar(j + 0.5 * (j > 1), mu[j], 0.7, color=PAL[g], alpha=1.0 if j % 2 == 0 else 0.45, yerr=se[j], error_kw=dict(lw=0.6, ecolor=INK))
            ax.axhline(0, color=INK, lw=0.4); ax.set_xticks([0.5, 3.0]); ax.set_xticklabels(TASKS[sp], fontsize=6); ax.tick_params(labelsize=6, width=0.5, length=2)
            ax.set_title(f'{D.name[g]}\n{D.n[g]:,} neurons', fontsize=5.5, color=INK)
        axes[i, 0].set_ylabel(f'{TITLE[sp]}\nresponse on half B (SDs)', fontsize=6)
    fig.suptitle('average profile of each group on held-out trials  (dark bar = side preferred on half A, light bar = other side)', fontsize=6, y=1.0)
    plt.tight_layout(); plt.savefig(fig_dir + f'groups_k{k}_profiles.svg', bbox_inches='tight', facecolor='white', edgecolor='none'); plt.show()
