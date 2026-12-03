fig, ax = plt.subplots(figsize=(2.2, 1.5))
for M, x, N in ((MF, xf, NF), (MB, xb, NB_)):
    keep = (x >= -30) & (x <= 60)
    xk, Mk, Nk = x[keep], M[:, keep], N[keep]
    mean = np.nanmean(Mk, 0)
    sem = np.nanstd(Mk, 0, ddof=1) / np.sqrt(np.isfinite(Mk).sum(0))
    ax.errorbar(xk, mean, yerr=sem, color=ICG_COL, lw=1.3, capsize=0)
ax.axhline(.5, color='k', ls='--', lw=.5)
ax.axhline(CRIT, color='k', ls=':', lw=.5)
ax.axvline(0, color='k', lw=.5)

# ax2 = ax.twinx()
# # for x, N in ((xf, NF), (xb, NB_)):
# #     keep = (x >= -30) & (x <= 60)
# #     ax2.bar(x[keep], N[keep], width=4, color='#DDDDDD', zorder=0)
# ax2.set_ylim(0, 4 * max(NF[(xf >= -50) & (xf <= 50)].max(),
#                          NB_[(xb >= -50) & (xb <= 50)].max()))
#ax2.set_yticks([0, int(max(NF.max(), NB_.max()))])
#ax2.set_ylabel('blocks', fontsize=6)
#ax2.spines['right'].set_visible(True)

#ax.set_zorder(ax2.get_zorder() + 1)
ax.patch.set_visible(False)
ax.set_xlim(-30, 60)
ax.set_ylim(.2, 1)
ax.set_xticks([-30, -15, 0, 15, 30, 45, 60])
ax.tick_params(axis='both', which='major', labelsize=6)
ax.set_xticklabels(['−30\nto next', '-15', 'switch', '+15', '+30', '+45', '+60\nsince'], fontsize=6)
ax.set_ylabel('P(correct), conflict trials', fontsize=6)
#ax.set_title(f'covert rule switch ({len(E)} sessions, {int((INFO.rule_blocks - 1).sum())} switches)', fontsize=6.5)
_save(fig, 'b_behavior_covert_switch_curve')