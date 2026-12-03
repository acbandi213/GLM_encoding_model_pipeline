"""Gate 1 consolidation: V3 null calibration and V4 reliability across all 39 sessions, + figures."""
import os, sys, pickle, time
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

REPO = '/Users/akhilbandi/Documents/Portfolio/code_projects/Context Paper Code/GLM_encoding_model'
sys.path.insert(0, REPO)
OUT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
CACHE = '/Volumes/Akhil Data/Akhil/ProcessedData/gate0_epoch_cache.pkl'
from analysis import sn_ccgp as S   # noqa: E402

ALPHA, SIDAK, N_PERM = 0.05, 1 - 0.95 ** 0.5, 200
plt.rcParams.update({'font.size': 7, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.linewidth': .7, 'figure.dpi': 200, 'savefig.bbox': 'tight'})
CI_C, CD_C, GR = '#3c6ce8', '#c0392b', '#888'


def shuffle_cells(t, y, rng, mode='cell'):
    key = (t['context'].to_numpy().astype(int) * 2 + (t['stim'].to_numpy() > 0).astype(int)) \
        if mode == 'cell' else t['context'].to_numpy().astype(int)
    out = y.copy()
    for g in [np.flatnonzero(key == u) for u in np.unique(key)]:
        out[g] = rng.permutation(y[g])
    return out


def main():
    cache = pickle.load(open(CACHE, 'rb'))
    t0 = time.time()

    # ── V3 across all 39 sessions ────────────────────────────────────────────
    rows, nw, ng, nctx = [], [], [], []
    for sid, v in cache.items():
        t, X = S.prepare_session(v, 'fig3f')
        ctx = t['context'].to_numpy()
        y = (t['ch'].to_numpy() > 0).astype(int)
        y0 = shuffle_cells(t, y, np.random.default_rng(11))       # H0 dataset
        obs = S._summarise(S._decode_matrix(X, y0, ctx, method='fast', seed=42))
        vv = dict(v); vv['trials'] = t.assign(ch=np.where(y0 == 1, 1, -1))
        null = S.permutation_null(vv, n_perm=N_PERM,
                                  stats=('sn_within_1', 'sn_within_2', 'snCCGP'))
        pw = np.column_stack([S.null_pvalues(obs[f'sn_within_{c}'], null[f'sn_within_{c}'])
                              for c in (1, 2)])
        rows.append(pd.DataFrame({'session_id': sid, 'p1': pw[:, 0], 'p2': pw[:, 1],
                                  'p_either': pw.min(axis=1)}))
        nw.append(np.nanmean(null['sn_within_1'])); nw.append(np.nanmean(null['sn_within_2']))
        ng.append(np.nanmean(null['snCCGP']))
        # context-only null, to show where the sn_within offset comes from
        rr = np.random.default_rng(5); W = []
        for p in range(40):
            yp = shuffle_cells(t, y0, rr, mode='ctx')
            W.append(np.nanmean(S._summarise(S._decode_matrix(X, yp, ctx, 'fast', seed=42 + p))['sn_within']))
        nctx.append(float(np.mean(W)))
        print(f'  V3 {sid}', flush=True)
    D3 = pd.concat(rows, ignore_index=True)
    D3.to_csv(os.path.join(OUT, 'V3_null_calibration_all39.csv'), index=False)
    summ = {'null_mean_within': float(np.mean(nw)), 'null_mean_ccgp': float(np.mean(ng)),
            'null_mean_within_ctxonly': float(np.mean(nctx)),
            'fpr_per_context': float(np.mean([(D3.p1 < ALPHA).mean(), (D3.p2 < ALPHA).mean()])),
            'fpr_either_uncorrected': float((D3.p_either < ALPHA).mean()),
            'fpr_either_sidak': float((D3.p_either < SIDAK).mean()), 'n_neurons': int(len(D3))}
    print('\nV3 (39 sessions, %d neurons):' % summ['n_neurons'])
    for k, v_ in summ.items():
        print(f'  {k:26s} {v_}')

    # ── V4 across all 39 sessions ────────────────────────────────────────────
    r4 = []
    for sid, v in cache.items():
        r = S.split_half_reliability(v, n_repeats=20)
        if len(r):
            r['session_id'] = sid; r4.append(r)
        print(f'  V4 {sid}', flush=True)
    D4 = pd.concat(r4, ignore_index=True)
    D4.to_csv(os.path.join(OUT, 'V4_reliability_all39.csv'), index=False)
    print('\nV4 (39 sessions x 20 repeats):')
    for s, g in D4.groupby('stat'):
        print(f'  {s:12s} r_half {g.r_half.mean():.3f}  Spearman-Brown {g.r_sb.mean():.3f} '
              f'+/- {g.r_sb.sem():.3f}   [range {g.groupby("session_id").r_sb.mean().min():.2f}'
              f'-{g.groupby("session_id").r_sb.mean().max():.2f} across sessions]')

    # ── figures ──────────────────────────────────────────────────────────────
    D5 = pd.read_csv(os.path.join(OUT, 'V5_positive_control.csv'))
    D2 = pd.read_csv(os.path.join(OUT, 'V2_fast_vs_svc.csv'))

    fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.2))
    ax[0].scatter(D2.svc_ccgp, D2.fast_ccgp, s=2, alpha=.25, color=CI_C, edgecolors='none')
    ax[0].plot([.2, .95], [.2, .95], 'k--', lw=.8)
    r = np.corrcoef(D2.svc_ccgp, D2.fast_ccgp)[0, 1]
    ax[0].set_xlabel('snCCGP, LinearSVC'); ax[0].set_ylabel('snCCGP, fast threshold')
    ax[0].set_title(f'V2  r = {r:.4f}, n = {len(D2)}', fontsize=7)

    lbl = ['sn_within\n(ctx x stim null)', 'sn_within\n(ctx-only null)', 'snCCGP\n(ctx x stim null)']
    val = [summ['null_mean_within'], summ['null_mean_within_ctxonly'], summ['null_mean_ccgp']]
    ax[1].bar(range(3), val, color=[CD_C, GR, CI_C], edgecolor='k', linewidth=.4)
    ax[1].axhline(.5, color='k', ls='--', lw=.9)
    ax[1].set_ylim(.49, .525); ax[1].set_xticks(range(3)); ax[1].set_xticklabels(lbl, fontsize=5.5)
    for i, v_ in enumerate(val):
        ax[1].annotate(f'{v_:.4f}', (i, v_ + .0007), ha='center', fontsize=6)
    ax[1].set_ylabel('permutation-null mean'); ax[1].set_title('V3  null location', fontsize=7)

    g = D4[D4.stat == 'snCCGP'].groupby('session_id').r_sb.mean()
    ax[2].hist(g, bins=14, color=CI_C, edgecolor='k', linewidth=.4)
    ax[2].axvline(.3, color=CD_C, ls='--', lw=1.1)
    ax[2].annotate('floor 0.3', (.31, ax[2].get_ylim()[1] * .85), fontsize=6, color=CD_C)
    ax[2].set_xlabel('snCCGP split-half reliability\n(Spearman-Brown, per session)')
    ax[2].set_ylabel('sessions'); ax[2].set_title(f'V4  mean {g.mean():.3f}', fontsize=7)
    fig.savefig(os.path.join(OUT, 'G1_v2_v3_v4.svg'), format='svg', facecolor='white')
    plt.close(fig)

    order = ['a_invariant', 'b_remapping', 'c_one_context', 'd1_stim_general',
             'd2_stim_modality', 'e_noise']
    cls = ['Invariant', 'Remapping', 'Absent', 'Ambiguous', 'NonCoding']
    fig, ax = plt.subplots(1, 2, figsize=(7.4, 2.5))
    hi = D5[D5.gain == 0.8]
    ct = pd.crosstab(hi.truth, hi.assigned, normalize='index').reindex(index=order)
    ct = ct.reindex(columns=[c for c in cls if c in ct.columns]).fillna(0)
    bot = np.zeros(len(ct))
    for c, col in zip(ct.columns, [CI_C, CD_C, '#e8961c', '#9b59b6', GR]):
        ax[0].bar(range(len(ct)), ct[c], bottom=bot, color=col, label=c,
                  edgecolor='k', linewidth=.4)
        bot += ct[c].to_numpy()
    ax[0].set_xticks(range(len(ct)))
    ax[0].set_xticklabels([o.replace('_', '\n', 1) for o in ct.index], fontsize=5.5)
    ax[0].set_ylabel('fraction assigned'); ax[0].legend(fontsize=5.5, frameon=False, ncol=3)
    ax[0].set_title('V5  taxonomy recovery (gain 0.8)', fontsize=7)

    for i, o in enumerate(order):
        g2 = D5[(D5.gain == 0.8) & (D5.truth == o)].sn_transfer.dropna()
        ax[1].scatter(np.full(len(g2), i) + np.random.default_rng(0).normal(0, .09, len(g2)),
                      g2, s=2, alpha=.25, edgecolors='none',
                      color=CD_C if o.startswith('d') else (GR if o.startswith('e') else CI_C))
        ax[1].plot([i - .3, i + .3], [g2.mean()] * 2, 'k-', lw=1.6)
    ax[1].axhline(.5, color='k', ls='--', lw=.9)
    ax[1].set_xticks(range(len(order)))
    ax[1].set_xticklabels([o.replace('_', '\n', 1) for o in order], fontsize=5.5)
    ax[1].set_ylabel('sn_transfer  (correct → error)')
    ax[1].annotate('tracks CHOICE', (5.4, .93), fontsize=6, color='#1a7a3a', ha='right')
    ax[1].annotate('tracks STIMULUS', (5.4, .07), fontsize=6, color=CD_C, ha='right')
    ax[1].set_title('V5  the choice/stimulus discriminator', fontsize=7)
    fig.savefig(os.path.join(OUT, 'G1_v5.svg'), format='svg', facecolor='white')
    plt.close(fig)

    pd.Series(summ).to_csv(os.path.join(OUT, 'V3_summary.csv'))
    print(f'\ntotal {(time.time()-t0)/60:.1f} min')


if __name__ == '__main__':
    main()
