"""Gate 1 acceptance criteria V3 (null calibration), V4 (reliability), V5 (positive control)."""
import os, sys, pickle, time
import numpy as np, pandas as pd

REPO = '/Users/akhilbandi/Documents/Portfolio/code_projects/Context Paper Code/GLM_encoding_model'
sys.path.insert(0, REPO)
OUT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
CACHE = '/Volumes/Akhil Data/Akhil/ProcessedData/gate0_epoch_cache.pkl'

from analysis import sn_ccgp as S   # noqa: E402

N_PERM = 200
ALPHA = 0.05
SIDAK = 1 - (1 - ALPHA) ** 0.5      # per-context alpha giving family-wise 0.05 over 2 contexts


def _shuffle_within_cells(t, y, rng):
    """H0 data: permute the label within (context x stimulus) cells, preserving stimulus structure."""
    s = (t['context'].to_numpy().astype(int) * 2 + (t['stim'].to_numpy() > 0).astype(int))
    out = y.copy()
    for g in [np.flatnonzero(s == u) for u in np.unique(s)]:
        out[g] = rng.permutation(y[g])
    return out


# ── V3 ───────────────────────────────────────────────────────────────────────

def v3(cache, sessions, n_perm=N_PERM):
    rows, nullvals = [], []
    for sid in sessions:
        v = cache[sid]
        t, X = S.prepare_session(v, 'fig3f')
        ctx = t['context'].to_numpy()
        y_true = (t['ch'].to_numpy() > 0).astype(int)
        rng = np.random.default_rng(11)
        y0 = _shuffle_within_cells(t, y_true, rng)          # observed data, under H0 by construction

        obs = S._summarise(S._decode_matrix(X, y0, ctx, method='fast', seed=42))
        # null for THIS (H0) dataset
        vv = dict(v)
        vv['trials'] = t.assign(ch=np.where(y0 == 1, 1, -1))
        null = S.permutation_null(vv, n_perm=n_perm, stats=('sn_within_1', 'sn_within_2', 'snCCGP'))

        for c in (1, 2):
            k = f'sn_within_{c}'
            p = S.null_pvalues(obs[k], null[k], pool=True, tail='greater')
            rows.append(pd.DataFrame({'session_id': sid, 'context': c,
                                      'obs': obs[k], 'p': p}))
            nullvals.append(null[k].ravel())
        pc = np.column_stack([S.null_pvalues(obs[f'sn_within_{c}'], null[f'sn_within_{c}'],
                                             pool=True, tail='greater') for c in (1, 2)])
        rows.append(pd.DataFrame({'session_id': sid, 'context': 0,
                                  'obs': obs['sn_within'],
                                  'p': pc.min(axis=1)}))       # "either context" criterion
        print(f'  {sid}: {X.shape[1]} neurons', flush=True)
    D = pd.concat(rows, ignore_index=True)
    nullvals = np.concatenate(nullvals)
    return D, nullvals


# ── V4 ───────────────────────────────────────────────────────────────────────

def v4(cache, sessions, n_repeats=20):
    out = []
    for sid in sessions:
        r = S.split_half_reliability(cache[sid], n_repeats=n_repeats)
        if len(r):
            r['session_id'] = sid
            out.append(r)
        print(f'  {sid}', flush=True)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


# ── V5 ───────────────────────────────────────────────────────────────────────

TYPES = ['a_invariant', 'b_remapping', 'c_one_context',
         'd1_stim_general', 'd2_stim_modality', 'e_noise']


def synth(t, gain, n_each, rng):
    """Inject synthetic neurons with known ground truth into the REAL trial structure."""
    ch = t['ch'].to_numpy().astype(float)
    st = t['stim'].to_numpy().astype(float)
    c1 = (t['context'].to_numpy() == 1).astype(float)
    cs = np.where(t['context'].to_numpy() == 1, 1.0, -1.0)
    drive = {
        'a_invariant':      ch,            # same choice tuning in both contexts
        'b_remapping':      ch * cs,       # choice tuning, sign-reversed across contexts
        'c_one_context':    ch * c1,       # choice tuning in the visual context only
        'd1_stim_general':  st,            # modality-GENERAL stimulus category (cue meaning left)
        'd2_stim_modality': st * c1,       # modality-SPECIFIC stimulus (visual only)
        'e_noise':          np.zeros_like(ch),
    }
    cols, labels = [], []
    for k in TYPES:
        cols.append(gain * drive[k][:, None] + rng.standard_normal((len(t), n_each)))
        labels += [k] * n_each
    return np.concatenate(cols, axis=1), np.array(labels)


def v5(cache, sessions, gains=(0.2, 0.4, 0.8), n_each=200, n_perm=N_PERM):
    rows = []
    for sid in sessions:
        v = cache[sid]
        t, _ = S.prepare_session(v, 'fig3f')
        ctx = t['context'].to_numpy()
        y = (t['ch'].to_numpy() > 0).astype(int)
        for gain in gains:
            rng = np.random.default_rng(7)
            X, lab = synth(t, gain, n_each, rng)
            obs = S._summarise(S._decode_matrix(X, y, ctx, method='fast', seed=42))
            # null: permute labels within (ctx x stim) cells, same estimator
            nl = {k: np.full((n_perm, X.shape[1]), np.nan)
                  for k in ('sn_within_1', 'sn_within_2', 'snCCGP')}
            rr = np.random.default_rng(3)
            for p in range(n_perm):
                yp = _shuffle_within_cells(t, y, rr)
                r = S._summarise(S._decode_matrix(X, yp, ctx, method='fast', seed=42 + p))
                for k in nl:
                    nl[k][p] = r[k]
            pw = np.column_stack([S.null_pvalues(obs[f'sn_within_{c}'], nl[f'sn_within_{c}'],
                                                 tail='greater') for c in (1, 2)])
            p_hi = S.null_pvalues(obs['snCCGP'], nl['snCCGP'], tail='greater')
            p_lo = S.null_pvalues(obs['snCCGP'], nl['snCCGP'], tail='less')
            coding = (pw < SIDAK).any(axis=1)
            cls = S.classify_taxonomy(pw[:, 0], pw[:, 1], p_hi, p_lo, alpha=ALPHA)
            # the discriminator: train on correct, test on error, label by choice
            vv = dict(v)
            vv['epochs'] = {'fig3f': X}
            vv['trials'] = t
            tr = S.transfer_correct_to_error(vv, 'fig3f')
            rows.append(pd.DataFrame({'session_id': sid, 'gain': gain, 'truth': lab,
                                      'sn_within': obs['sn_within'], 'snCCGP': obs['snCCGP'],
                                      'sn_within_1': obs['sn_within_1'],
                                      'sn_within_2': obs['sn_within_2'],
                                      'coding': coding, 'assigned': cls, 'sn_transfer': tr}))
            print(f'  {sid} gain={gain}', flush=True)
    return pd.concat(rows, ignore_index=True)


if __name__ == '__main__':
    cache = pickle.load(open(CACHE, 'rb'))
    big = sorted(cache, key=lambda s: -len(cache[s]['trials']))[:4]
    t0 = time.time()

    print('V3 — permutation null calibration on label-shuffled data')
    D3, nullvals = v3(cache, big)
    D3.to_csv(os.path.join(OUT, 'V3_null_calibration.csv'), index=False)
    nm, ns = float(np.nanmean(nullvals)), float(np.nanstd(nullvals))
    print(f'\n  null mean = {nm:.4f} (sd {ns:.4f}, n = {len(nullvals):,})  '
          f"-> {'PASS' if abs(nm - .5) <= .005 else 'FAIL'} (criterion 0.500 +/- 0.005)")
    print(f'  null sd  = {ns:.4f}; class-imbalance diagnostic below')
    per = D3[D3.context > 0]
    fpr = float((per.p < ALPHA).mean())
    print(f'  per-context FPR at alpha=0.05 : {fpr:.4f}  '
          f"-> {'PASS' if abs(fpr - .05) <= .01 else 'FAIL'} (0.05 +/- 0.01)")
    either = D3[D3.context == 0]
    print(f'  "either context" uncorrected  : {float((either.p < ALPHA).mean()):.4f}  '
          f'(expected ~{1-(1-ALPHA)**2:.4f}: two tests)')
    fpr_s = float((either.p < SIDAK).mean())
    print(f'  "either context" Sidak-corr.  : {fpr_s:.4f}  '
          f"-> {'PASS' if abs(fpr_s - .05) <= .01 else 'FAIL'} (0.05 +/- 0.01)\n")

    print('V4 — split-half reliability')
    D4 = v4(cache, big)
    D4.to_csv(os.path.join(OUT, 'V4_reliability.csv'), index=False)
    print()
    for s, g in D4.groupby('stat'):
        print(f'  {s:10s}: r_half {g.r_half.mean():.3f}  '
              f'Spearman-Brown corrected {g.r_sb.mean():.3f} +/- {g.r_sb.sem():.3f}  '
              f'(20 repeats x {g.session_id.nunique()} sessions)')

    print('\nV5 — positive control on synthetic neurons with known ground truth')
    D5 = v5(cache, big[:2])
    D5.to_csv(os.path.join(OUT, 'V5_positive_control.csv'), index=False)
    print()
    for gain, g in D5.groupby('gain'):
        print(f'  --- gain {gain} ---')
        ct = pd.crosstab(g.truth, g.assigned, normalize='index').round(3)
        print(ct.to_string())
        print('  mean sn_transfer by truth:',
              {k: round(float(v), 3) for k, v in g.groupby('truth').sn_transfer.mean().items()})
    print(f'\ntotal {(time.time()-t0)/60:.1f} min')
