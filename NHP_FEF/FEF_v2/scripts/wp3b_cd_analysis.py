"""
WP3b — hemifield coding-direction (CD) analysis, the mouse Figure-2 port.

Approved design (Akhil, 2026-08-11), REVISED after a 3-reviewer adversarial
pass found four bugs in the first version (all fixed here, none of the first
version's numbers were ever reported):

  * hemifield axis (HEADLINE): w = mean(z|right) - mean(z|left), L1-normalized,
    on per-task z-scored rates (z per unit over trials x bins). This is a
    VARIANT of the mouse axis, not an exact port -- the mouse
    CodingDirectionAnalyzer uses a d-prime axis (mean1-mean0)/sqrt(var0+var1)
    computed in-window. The d-prime axis IS used for the mouse-literal line.
  * BASELINE RECENTERING (bug fix 1): each task's window matrix is recentred by
    its own label-free per-unit grand mean before any projection. Without
    this, the per-task baseline offset (z-scoring centers over all 32 bins,
    not the +/-50 ms window) rides through the train-side threshold and can
    manufacture OR mask below-chance transfer (measured: up to 0.19 accuracy
    shift, 7/84 direction flips). Recentering is unsupervised, so the
    train-fixed sign and threshold remain legitimate.
  * CORRECTED accuracy (headline): axis + threshold from TRAIN data only,
    sign FIXED by the training task (below-chance transfer stays visible);
    within-task via 5-fold CV. Known mild leakage: z-stats and recentering
    use the full task before the CV split (label-free; measured effect
    ~0.001, conservative).
  * MOUSE-LITERAL accuracy (secondary, comparability only): d-prime axis,
    test-side class-midpoint threshold, best of both sign directions, no CV
    -- the literal Figure-2 convention, which by construction cannot report
    below-chance transfer.
  * axis ALIGNMENT (bug fix 2): numerator AND denominator from half-split
    axes, exactly the DGI noise-ceiling construction (tuning.py): per split,
    two hemifield-balanced halves per task; rel = same-task cos, cross = the
    four opposite-half cross-task cosines; Fisher-z averaged over 50 splits;
        align_corrected = cross / sqrt(rel_s * rel_p)
    Floor 0.2 (the registered reliability_floor), both tasks. The first
    version divided a full-data numerator by half-split reliabilities
    (systematic over-correction, up to +38% at the floor).
  * CI/CD subpopulation alignment: same corrected construction on unit-count
    matched class subsets (secondary arm, >=6 each, 10 draws x 15 splits);
    Wilcoxon on jointly-finite pairs only.
  * S8 (bug fix 4): every scanned file is accounted for -- skipped probes are
    listed with reasons in the summary JSON.
  * read-time safety: the wp1b trial-alignment check (window bin-sums ==
    single-window counts) is re-verified per probe at load; per-file
    try/except so one bad file cannot abort the run.

Outputs:
  results/WP3b_cd_summary.json          per-probe + aggregate numbers
  results/WP3b_cd_timecourses.npz       grand-average projection time courses
                                        (Monkey S) + example probe traces

    python scripts/wp3b_cd_analysis.py
"""
from __future__ import annotations

import csv
import glob
import json
import os
import sys

import numpy as np
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from fef import config as C  # noqa: E402

BINDIR = os.path.join(C.RESULTS_DIR, 'epochs_binned')
EPOCHDIR = os.path.join(C.RESULTS_DIR, 'epochs')
REL_CSV = os.path.join(C.RESULTS_DIR, 'WP1', 'task_relevance.csv')
CLS_CSV = os.path.join(C.RESULTS_DIR, 'WP2', 'dgi_classes.csv')
OUT_JSON = os.path.join(ROOT, 'results', 'WP3b_cd_summary.json')
OUT_NPZ = os.path.join(ROOT, 'results', 'WP3b_cd_timecourses.npz')

RIGHT, LEFT = {7, 0, 1}, {3, 4, 5}
WIN_BINS = (14, 18)          # bins spanning [-50, +50) ms of the -400..400 grid
N_SPLITS = 50
ALIGN_FLOOR = 0.2            # THRESHOLDS.json dgi.reliability_floor
SEED = 0
EX_PROBE = ('kendra_scrappy_0136a', 'rFEF')


def hemi_labels(dirs8):
    lab = np.full(dirs8.size, -1)
    lab[np.isin(dirs8, list(RIGHT))] = 1     # right = positive pole
    lab[np.isin(dirs8, list(LEFT))] = 0
    return lab


def cd_axis(Xwin, lab):
    """Headline axis: mean(right) - mean(left) of z-scored rates, L1-norm."""
    w = Xwin[lab == 1].mean(0) - Xwin[lab == 0].mean(0)
    s = np.sum(np.abs(w))
    return w / s if s > 1e-12 else w


def cd_axis_dprime(Xwin, lab):
    """The mouse CodingDirectionAnalyzer's axis: (m1-m0)/sqrt(v0+v1), L1."""
    x1, x0 = Xwin[lab == 1], Xwin[lab == 0]
    denom = np.sqrt(x0.var(0) + x1.var(0))
    w = (x1.mean(0) - x0.mean(0)) / np.where(denom > 1e-12, denom, 1.0)
    s = np.sum(np.abs(w))
    return w / s if s > 1e-12 else w


def cos_sim(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(a @ b / (na * nb)) if na > 1e-12 and nb > 1e-12 else np.nan


def fisher_mean(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return np.nan
    return float(np.tanh(np.mean(np.arctanh(np.clip(v, -0.999999, 0.999999)))))


def balanced_halves(lab, rng):
    i1, i0 = np.flatnonzero(lab == 1), np.flatnonzero(lab == 0)
    h1, h0 = rng.permutation(i1), rng.permutation(i0)
    a = np.concatenate([h1[:len(h1) // 2], h0[:len(h0) // 2]])
    b = np.concatenate([h1[len(h1) // 2:], h0[len(h0) // 2:]])
    return a, b


def alignment_with_ceiling(Xs, ls, Xp, lp, rng, n_splits=N_SPLITS,
                           floor=ALIGN_FLOOR):
    """DGI-construction alignment: half-split axes for BOTH numerator and
    denominator, cross from opposite halves, Fisher-z averaging."""
    rel_s, rel_p, cross = [], [], []
    for _ in range(int(n_splits)):
        aS, bS = balanced_halves(ls, rng)
        aP, bP = balanced_halves(lp, rng)
        ws1, ws2 = cd_axis(Xs[aS], ls[aS]), cd_axis(Xs[bS], ls[bS])
        wp1, wp2 = cd_axis(Xp[aP], lp[aP]), cd_axis(Xp[bP], lp[bP])
        rel_s.append(cos_sim(ws1, ws2))
        rel_p.append(cos_sim(wp1, wp2))
        cross += [cos_sim(ws1, wp1), cos_sim(ws1, wp2),
                  cos_sim(ws2, wp1), cos_sim(ws2, wp2)]
    rs, rp, cr = fisher_mean(rel_s), fisher_mean(rel_p), fisher_mean(cross)
    usable = np.isfinite(rs) and np.isfinite(rp) and rs >= floor and rp >= floor
    return {'cross': cr, 'rel_s': rs, 'rel_p': rp, 'usable': bool(usable),
            'corrected': cr / np.sqrt(rs * rp) if usable else np.nan}


def corrected_accuracy_within(Xwin, lab, rng):
    from sklearn.model_selection import StratifiedKFold
    accs = []
    for tr, te in StratifiedKFold(5, shuffle=True,
                                  random_state=SEED).split(Xwin, lab):
        w = cd_axis(Xwin[tr], lab[tr])
        p_tr, p_te = Xwin[tr] @ w, Xwin[te] @ w
        thr = 0.5 * (p_tr[lab[tr] == 1].mean() + p_tr[lab[tr] == 0].mean())
        accs.append(((p_te > thr).astype(int) == lab[te]).mean())
    return float(np.mean(accs))


def corrected_accuracy_across(Xtr, ltr, Xte, lte):
    """Axis + threshold from the TRAIN task; sign fixed by training. Assumes
    both matrices are label-free recentred per task (bug fix 1)."""
    w = cd_axis(Xtr, ltr)
    p_tr, p_te = Xtr @ w, Xte @ w
    thr = 0.5 * (p_tr[ltr == 1].mean() + p_tr[ltr == 0].mean())
    return float(((p_te > thr).astype(int) == lte).mean())


def mouse_literal_accuracy(Xtr, ltr, Xte, lte):
    """Literal Figure-2 convention: d-prime axis, TEST-side threshold, best of
    both sign directions, no CV. Comparability only."""
    w = cd_axis_dprime(Xtr, ltr)
    p = Xte @ w
    thr = 0.5 * (p[lte == 1].mean() + p[lte == 0].mean())
    a1 = ((p > thr).astype(int) == lte).mean()
    a2 = ((p < thr).astype(int) == lte).mean()
    return float(max(a1, a2))


def verify_alignment(binned, ep, ctx):
    """Re-run wp1b's write-time invariant at read time (reviewer fix)."""
    b0, b1 = WIN_BINS
    win = binned[:, :, b0:b1].astype(np.int64).sum(2)
    win = np.where(binned[:, :, 0] < 0, -1, win)
    for cval, key in ((C.CTX_SACCADE, 'counts_saccade'),
                      (C.CTX_PURSUIT, 'counts_pursuit')):
        m = ctx == cval
        ref = ep[key][m].astype(np.int64)
        got = win[m]
        val = ref >= 0
        if not np.array_equal(got[val], ref[val]):
            raise RuntimeError('binned/epochs trial alignment FAILED')


def main():
    rel, cls = {}, {}
    for r in csv.DictReader(open(REL_CSV)):
        rel[(r['session'], r['probe'], int(r['unit']))] = r['pass_qc'] == 'True'
    for r in csv.DictReader(open(CLS_CSV)):
        cls[(r['session'], r['probe'], int(r['unit']))] = r['class_secondary']

    files = sorted(glob.glob(os.path.join(BINDIR, '*.npz')))
    probes, skipped, tc_store = [], [], {}
    grand = {k: [] for k in ('ss_R', 'ss_L', 'sp_R', 'sp_L',
                             'pp_R', 'pp_L', 'ps_R', 'ps_L')}

    for fi, f in enumerate(files, 1):
        name = os.path.basename(f)
        try:
            b = np.load(f, allow_pickle=True)
            ep = np.load(os.path.join(EPOCHDIR, name), allow_pickle=True)
            sess, probe = str(b['sess_name']), str(b['probe'])
            mk = str(b['monkey'])
            rng = np.random.default_rng(SEED)
            ctx = ep['trial_context']
            kept = ~ep['trial_truncated'].astype(bool)
            ang = ep['trial_movement_direction']
            ok = kept & np.isfinite(ang)
            with np.errstate(invalid='ignore'):
                dirs = np.where(np.isfinite(ang),
                                np.round(ang / 45.0) % 8, -1).astype(int)
            lab_all = hemi_labels(dirs)
            binned = b['counts_move_binned']
            verify_alignment(binned, ep, ctx)
            valid = (binned[:, 0, 0] >= 0 if binned.shape[1]
                     else np.zeros(binned.shape[0], bool))
            n_units = int(b['n_units'])
            qc_idx = np.array([j for j in range(n_units)
                               if rel.get((sess, probe, j), False)])

            masks = {}
            for tname, cval in (('s', C.CTX_SACCADE), ('p', C.CTX_PURSUIT)):
                masks[tname] = ok & valid & (ctx == cval) & (lab_all >= 0)
            gate = dict(
                n_units=int(qc_idx.size),
                n_sac=int(masks['s'].sum()), n_pur=int(masks['p'].sum()),
                min_hemi_sac=int(min(lab_all[masks['s']].sum(),
                                     (lab_all[masks['s']] == 0).sum()))
                if masks['s'].sum() else 0,
                min_hemi_pur=int(min(lab_all[masks['p']].sum(),
                                     (lab_all[masks['p']] == 0).sum()))
                if masks['p'].sum() else 0)
            if (gate['n_units'] < 5 or gate['n_sac'] < 40 or gate['n_pur'] < 40
                    or gate['min_hemi_sac'] < 10 or gate['min_hemi_pur'] < 10):
                skipped.append(dict(session=sess, probe=probe, monkey=mk,
                                    **gate))
                print(f'[{fi:2d}/{len(files)}] {sess} {probe}: gate fail '
                      f'{gate}, skipped')
                continue

            X, Xwin, lab = {}, {}, {}
            for tname in ('s', 'p'):
                m = masks[tname]
                T = binned[m][:, qc_idx, :].astype(float) / 0.025   # Hz
                mu = T.mean(axis=(0, 2), keepdims=True)
                sd = T.std(axis=(0, 2), keepdims=True)
                sd = np.where(sd > 1e-9, sd, 1.0)
                X[tname] = (T - mu) / sd
                W = X[tname][:, :, WIN_BINS[0]:WIN_BINS[1]].mean(2)
                # bug fix 1: label-free per-task recentering of the window
                Xwin[tname] = W - W.mean(0, keepdims=True)
                lab[tname] = lab_all[m]

            row = dict(session=sess, probe=probe, monkey=mk, **gate)

            # ---- accuracies -------------------------------------------------
            row['acc_within_s'] = corrected_accuracy_within(Xwin['s'],
                                                            lab['s'], rng)
            row['acc_within_p'] = corrected_accuracy_within(Xwin['p'],
                                                            lab['p'], rng)
            row['acc_sp'] = corrected_accuracy_across(Xwin['s'], lab['s'],
                                                      Xwin['p'], lab['p'])
            row['acc_ps'] = corrected_accuracy_across(Xwin['p'], lab['p'],
                                                      Xwin['s'], lab['s'])
            row['acc_sp_mouse'] = mouse_literal_accuracy(Xwin['s'], lab['s'],
                                                         Xwin['p'], lab['p'])
            row['acc_ps_mouse'] = mouse_literal_accuracy(Xwin['p'], lab['p'],
                                                         Xwin['s'], lab['s'])
            row['acc_within_s_mouse'] = mouse_literal_accuracy(
                Xwin['s'], lab['s'], Xwin['s'], lab['s'])
            row['acc_within_p_mouse'] = mouse_literal_accuracy(
                Xwin['p'], lab['p'], Xwin['p'], lab['p'])

            # ---- alignment (bug fix 2: DGI construction) --------------------
            al = alignment_with_ceiling(Xwin['s'], lab['s'],
                                        Xwin['p'], lab['p'], rng)
            row['align_cross'] = al['cross']
            row['align_rel_s'], row['align_rel_p'] = al['rel_s'], al['rel_p']
            row['align_usable'] = al['usable']
            row['align_corrected'] = al['corrected']
            # full-data raw cosine kept for reference only
            row['align_raw_fulldata'] = cos_sim(
                cd_axis(Xwin['s'], lab['s']), cd_axis(Xwin['p'], lab['p']))

            # CI/CD subpopulation alignment, same corrected construction
            classes = np.array([cls.get((sess, probe, int(j)), '')
                                for j in qc_idx])
            n_ci = int((classes == 'CI').sum())
            n_cd = int((classes == 'CD').sum())
            row['align_ci'] = row['align_cd'] = np.nan
            row['sub_n'] = 0
            if n_ci >= 6 and n_cd >= 6:
                mn = min(n_ci, n_cd)
                cols = {'CI': np.flatnonzero(classes == 'CI'),
                        'CD': np.flatnonzero(classes == 'CD')}
                res = {'CI': [], 'CD': []}
                for _ in range(10):
                    for cname in ('CI', 'CD'):
                        pick = rng.permutation(cols[cname])[:mn]
                        a = alignment_with_ceiling(
                            Xwin['s'][:, pick], lab['s'],
                            Xwin['p'][:, pick], lab['p'], rng, n_splits=15)
                        res[cname].append(a['corrected'] if a['usable']
                                          else np.nan)
                row['align_ci'] = (float(np.nanmean(res['CI']))
                                   if np.isfinite(res['CI']).any() else np.nan)
                row['align_cd'] = (float(np.nanmean(res['CD']))
                                   if np.isfinite(res['CD']).any() else np.nan)
                row['sub_n'] = mn

            # ---- projection time courses (recentred per test task) ----------
            def tc(train, test):
                w = cd_axis(Xwin[train], lab[train])
                P = np.einsum('tub,u->tb', X[test], w)
                P = P - P.mean()                       # label-free recentring
                return (P[lab[test] == 1].mean(0), P[lab[test] == 0].mean(0),
                        P[lab[test] == 1].std(0)
                        / np.sqrt((lab[test] == 1).sum()),
                        P[lab[test] == 0].std(0)
                        / np.sqrt((lab[test] == 0).sum()))

            if mk == 'S':
                for key, (train, test) in (('ss', ('s', 's')),
                                           ('sp', ('s', 'p')),
                                           ('pp', ('p', 'p')),
                                           ('ps', ('p', 's'))):
                    mR, mL, _, _ = tc(train, test)
                    grand[f'{key}_R'].append(mR)
                    grand[f'{key}_L'].append(mL)
            if (sess, probe) == EX_PROBE:
                for key, (train, test) in (('ss', ('s', 's')),
                                           ('sp', ('s', 'p')),
                                           ('pp', ('p', 'p')),
                                           ('ps', ('p', 's'))):
                    mR, mL, sR, sL = tc(train, test)
                    tc_store[f'ex_{key}'] = np.stack([mR, mL, sR, sL])

            probes.append(row)
            msg = (f"[{fi:2d}/{len(files)}] {sess:22s} {probe:5s} "
                   f"acc w {row['acc_within_s']:.2f}/{row['acc_within_p']:.2f} "
                   f"x {row['acc_sp']:.2f}/{row['acc_ps']:.2f} "
                   f"align {row['align_corrected']:+.2f}"
                   if row['align_usable'] else
                   f"[{fi:2d}/{len(files)}] {sess:22s} {probe:5s} "
                   f"acc w {row['acc_within_s']:.2f}/{row['acc_within_p']:.2f} "
                   f"x {row['acc_sp']:.2f}/{row['acc_ps']:.2f} align n/a")
            if row['sub_n']:
                msg += (f" (CI {row['align_ci']:+.2f} "
                        f"CD {row['align_cd']:+.2f})")
            print(msg)
        except Exception as exc:                              # noqa: BLE001
            skipped.append(dict(session=name, probe='', monkey='',
                                error=f'{type(exc).__name__}: {exc}'))
            print(f'[{fi:2d}/{len(files)}] {name} FAILED: {exc}')

    # ---- aggregate ----------------------------------------------------------
    def agg(mk=None):
        sub = [r for r in probes if mk is None or r['monkey'] == mk]
        if not sub:
            return None
        def col(k):
            v = np.array([r[k] for r in sub], float)
            return v[np.isfinite(v)]
        out = {'n_probes': len(sub)}
        for k in ('acc_within_s', 'acc_within_p', 'acc_sp', 'acc_ps',
                  'acc_sp_mouse', 'acc_ps_mouse', 'acc_within_s_mouse',
                  'acc_within_p_mouse', 'align_cross', 'align_corrected'):
            v = col(k)
            out[k] = ([float(v.mean()), float(stats.sem(v))]
                      if len(v) > 1 else None)
        out['n_align_usable'] = int(sum(r['align_usable'] for r in sub))
        # jointly-finite pairs only (reviewer fix)
        pairs = [(r['align_ci'], r['align_cd']) for r in sub
                 if np.isfinite(r['align_ci']) and np.isfinite(r['align_cd'])]
        if len(pairs) >= 6:
            ci = np.array([p[0] for p in pairs])
            cd = np.array([p[1] for p in pairs])
            wt = stats.wilcoxon(ci, cd)
            out['align_subpop'] = {'n_probes': len(pairs),
                                   'ci_mean': float(ci.mean()),
                                   'cd_mean': float(cd.mean()),
                                   'wilcoxon_p': float(wt.pvalue)}
        return out

    summary = {
        'files_seen': len(files), 'n_analyzed': len(probes),
        'n_skipped': len(skipped), 'skipped': skipped,
        'probes': probes, 'pooled': agg(), 'S': agg('S'), 'Y': agg('Y'),
        'design': {
            'window_bins': WIN_BINS, 'right': sorted(RIGHT),
            'left': sorted(LEFT), 'n_splits': N_SPLITS,
            'align_floor': ALIGN_FLOOR,
            'axis': 'headline: mean(R)-mean(L) of per-task z-scored rates, '
                    'L1-normalized, window recentred label-free per task '
                    '(VARIANT of the mouse axis); mouse-literal line uses the '
                    'd-prime axis (m1-m0)/sqrt(v0+v1)',
            'corrected_convention': 'train-side threshold, FIXED sign, '
                                    '5-fold CV within; per-task label-free '
                                    'recentring removes the baseline offset',
            'mouse_literal': 'd-prime axis, test-side threshold, max over '
                             'both signs, no CV (secondary; cannot report '
                             'below-chance)',
            'alignment': 'DGI construction: half-split axes for numerator '
                         'and denominator, cross from opposite halves, '
                         'Fisher-z, floor 0.2 both tasks'},
    }
    with open(OUT_JSON, 'w') as fh:
        json.dump(summary, fh, indent=2)
    np.savez(OUT_NPZ,
             bin_centers_ms=np.arange(-400, 400, 25) + 12.5,
             **{k: np.stack(v) for k, v in grand.items() if v},
             **tc_store)
    print(f'\nwrote {OUT_JSON} ({len(probes)} analyzed, {len(skipped)} '
          f'skipped of {len(files)} files)\nwrote {OUT_NPZ}')
    for mk in ('S', 'Y'):
        s = summary[mk]
        if s:
            line = (f"{mk}: within {s['acc_within_s'][0]:.3f}/"
                    f"{s['acc_within_p'][0]:.3f}"
                    f"  across {s['acc_sp'][0]:.3f}/{s['acc_ps'][0]:.3f}"
                    f"  align_corr {s['align_corrected'][0]:+.3f} "
                    f"(usable {s['n_align_usable']}/{s['n_probes']})")
            if s.get('align_subpop'):
                a = s['align_subpop']
                line += (f"  subpop CI {a['ci_mean']:+.3f} vs "
                         f"CD {a['cd_mean']:+.3f} (p={a['wilcoxon_p']:.2g})")
            print(line)


if __name__ == '__main__':
    main()
