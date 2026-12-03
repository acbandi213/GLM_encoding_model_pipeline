# Cosyne Fig 3, quartile ladder: random, then every neuron of each snCCGP quartile (TD, Int-low, Int-high, TI).
# Uses the functions and settings of the cell above (analysis/xor_removal/cosyne_fig3_int.py); plotting only.
#     python -m analysis.xor_removal.cosyne_fig3_ladder
if 'VERSIONS' not in globals():
    from analysis.xor_removal.cosyne_fig3_int import *                    # noqa: F401,F403  (also draws the Int version)
    from analysis.xor_removal.cosyne_fig3_int import show

with plt.rc_context(STYLE):
    figure('cosyne_fig3_ladder')
NUM_LADDER = numbers('cosyne_fig3_ladder'); show(NUM_LADDER.round(4))
pd.concat([NUM_INT, NUM_LADDER]).to_csv(fig_dir + 'cosyne_fig3_int_numbers.csv', index=False)

# is the change graded with snCCGP? per session, Spearman rank correlation between quartile (1 = TD ... 4 = TI) and the
# difference from the size-matched random removal; Wilcoxon of the session correlations against 0
from scipy.stats import spearmanr
rows = []
for tag, sp in SPECIES.items():
    W = load(tag)
    for m, label, _ in GROUPS:
        c = W[m]['c'][['TD', 'IntLo', 'IntHi', 'TI']].dropna()
        rho = c.apply(lambda v: spearmanr([1, 2, 3, 4], v.to_numpy())[0], axis=1)
        rows.append(dict(species=sp, variable=label, n_sessions=len(c), **{'vs random, ' + LABEL[k]: c[k].mean() for k in c.columns},
                         rho_mean=rho.mean(), p=wilcoxon(rho).pvalue, sessions_rho_below_0=f'{int((rho < 0).sum())}/{len(rho)}'))
GRADED = pd.DataFrame(rows); GRADED.to_csv(fig_dir + 'cosyne_fig3_ladder_graded.csv', index=False); show(GRADED.round(4))
