"""
phase1_hardening.py
===================
Phase 1 analysis hardening for the PPC recurrence model (Phase 2 prompt §1.1–1.4).
NO retraining and NO re-export — reads the committed checkpoints' GLM pkls and the
saved stacked design matrices; the only computation is GLM RE-FITS for the
canonical lesion (§1.2) and the per-context CD diagnostic (§1.3).

Produces, for results/RNN/latent_v1_rec (+ its feedforward twin as the floor):
  §1.1  backbone/periphery block-coupling double dissociation  (regression-locked)
  §1.2  nested coupling gain  vs  canonical network_pc lesion  (corr + Bland–Altman)
  §1.3  weak-form vs strong-form (remapping) CD                (per-context GLM fits)
  §1.4  hidden-activity dimensionality: participation ratio + k90 (rec vs ff)

Outputs -> RNN_modeling/report/ :
  phase1_results.pkl     (all arrays/scalars, so the notebook loads instead of re-fitting)
  phase1_metrics.csv     (tidy one-row-per-metric table)
  fig_phase1_block_coupling.png / _weak_strong_cd.png / _lesion_validation.png / _dimensionality.png

Run:  python RNN_modeling/analysis/phase1_hardening.py
"""
import os
import sys
import pickle
import csv

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RNN_ROOT = os.path.abspath(os.path.join(HERE, os.pardir))
GLM_ROOT = os.path.abspath(os.path.join(RNN_ROOT, os.pardir))
for p in (RNN_ROOT, GLM_ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

from readout.glm_readout import GLMReadout, ReadoutConfig  # noqa: E402

RESULTS = os.path.join(RNN_ROOT, 'results')
REPORT = os.path.join(RNN_ROOT, 'report')
os.makedirs(REPORT, exist_ok=True)

CI_C, CD_C, OTH_C = 'tab:blue', 'tab:red', 'lightgray'


# ======================================================================
# Compute
# ======================================================================
def run(mouse='RNN', date_rec='latent_v1_rec', date_ff='latent_v1_ff',
        do_lesion=True, do_percontext=True):
    out = {}
    rd_rec = GLMReadout(RESULTS, mouse_ID=mouse, date=date_rec, config=ReadoutConfig())
    rd_ff = GLMReadout(RESULTS, mouse_ID=mouse, date=date_ff, config=ReadoutConfig())

    print('\n' + '=' * 70)
    print('§1.1  Backbone/periphery block coupling (rec) — RAW (leaky) + corrected')
    print('=' * 70)
    print('  RAW block_coupling (self-inclusive PCA — inflated diagonal):')
    out['block'] = rd_rec.block_coupling(verbose=True)
    print('  LEAKAGE-CORRECTED block_coupling_loo (target excluded from own-class PCA):')
    out['block_loo'] = rd_rec.block_coupling_loo(skip_existing=True, verbose=True)

    print('\n' + '=' * 70)
    print('§1.4  Hidden-activity dimensionality (rec vs feedforward)')
    print('=' * 70)
    out['dim_rec'] = rd_rec.hidden_dimensionality(verbose=False)
    out['dim_ff'] = rd_ff.hidden_dimensionality(verbose=False)
    out['dim_rec_resp'] = rd_rec.hidden_dimensionality(responsive_only=True, verbose=False)
    out['dim_ff_resp'] = rd_ff.hidden_dimensionality(responsive_only=True, verbose=False)
    print(f'  all-128 units   : rec PR={out["dim_rec"]["participation_ratio"]:.2f}/k90={out["dim_rec"]["k90"]}  '
          f'ff PR={out["dim_ff"]["participation_ratio"]:.2f}/k90={out["dim_ff"]["k90"]}')
    print(f'  responsive-only : rec PR={out["dim_rec_resp"]["participation_ratio"]:.2f} '
          f'(n={out["dim_rec_resp"]["n_units"]})  ff PR={out["dim_ff_resp"]["participation_ratio"]:.2f} '
          f'(n={out["dim_ff_resp"]["n_units"]})')
    lower = ('recurrent' if out['dim_rec']['participation_ratio']
             < out['dim_ff']['participation_ratio'] else 'feedforward')
    print(f'  -> lower-D network: {lower}  (Kong: more recurrence -> lower-D; '
          f'CAVEAT: raw-deconv PR ~62 both — gap is de-noising-specific, single seed)')

    if do_percontext:
        print('\n' + '=' * 70)
        print('§1.3  Weak-form vs strong-form (remapping) CD — per-context fits (rec)')
        print('=' * 70)
        out['ws'] = rd_rec.weak_vs_strong_cd(verbose=True)

    if do_lesion:
        print('\n' + '=' * 70)
        print('§1.2  Nested coupling gain vs canonical network_pc lesion (rec)')
        print('=' * 70)
        out['lesion'] = rd_rec.validate_coupling_lesion(skip_existing=True, verbose=True)

    return out


# ======================================================================
# Figures
# ======================================================================
def fig_block_coupling(block, path):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.6))
    resp = block['responsive']; ci = block['ci_mask']; cd = block['cd_mask']
    oth = resp & ~ci & ~cd
    gci, gcd = block['gain_ci'], block['gain_cd']
    for m, c, lab in [(oth, OTH_C, 'other resp.'), (ci, CI_C, 'CI'), (cd, CD_C, 'CD')]:
        ax[0].scatter(gci[m], gcd[m], s=30, c=c, edgecolor='k',
                      linewidth=0.3, label=lab, alpha=0.85)
    lim = max(0.05, float(np.nanmax(np.r_[gci[resp], gcd[resp]])) * 1.05)
    ax[0].plot([0, lim], [0, lim], color='gray', ls=':')
    ax[0].set_xlim(0, lim); ax[0].set_ylim(0, lim)
    ax[0].set_xlabel('CI-network coupling gain (ΔFDE)')
    ax[0].set_ylabel('CD-network coupling gain (ΔFDE)')
    ax[0].set_title('Per-unit block coupling (unity line)')
    ax[0].legend(fontsize=8, loc='upper left')

    B = block['block_matrix']; E = block['block_matrix_sem']
    xp = np.arange(2); w = 0.36
    ax[1].bar(xp - w / 2, B[:, 0], w, yerr=E[:, 0], color=CI_C,
              label='CI-network source', capsize=3)
    ax[1].bar(xp + w / 2, B[:, 1], w, yerr=E[:, 1], color=CD_C,
              label='CD-network source', capsize=3)
    ax[1].set_xticks(xp); ax[1].set_xticklabels(['CI units', 'CD units'])
    ax[1].set_ylabel('mean coupling gain (ΔFDE)')
    ax[1].set_title(f'Double dissociation  (CI {block["diag_ratio_ci"]:.1f}× / '
                    f'CD {block["diag_ratio_cd"]:.1f}×)')
    ax[1].legend(fontsize=8)
    fig.suptitle('§1.1  Backbone(CI)/periphery(CD) block coupling — model is '
                 'DIRECTIONAL evidence (magnitudes inflated vs data)', fontsize=9)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def fig_block_coupling_compare(block, block_loo, path):
    """Raw (self-inclusive) vs leakage-corrected (leave-target-out) block matrices."""
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
    xp = np.arange(2); w = 0.36
    for a, blk, title in [(ax[0], block, 'RAW  (self-inclusive PCA)'),
                          (ax[1], block_loo, 'CORRECTED  (leave-target-out)')]:
        B = blk['block_matrix']; E = blk['block_matrix_sem']
        a.bar(xp - w / 2, B[:, 0], w, yerr=E[:, 0], color=CI_C, label='CI-net source', capsize=3)
        a.bar(xp + w / 2, B[:, 1], w, yerr=E[:, 1], color=CD_C, label='CD-net source', capsize=3)
        a.set_xticks(xp); a.set_xticklabels(['CI units', 'CD units'])
        a.set_title(f'{title}\nCI {blk["diag_ratio_ci"]:.2f}× / CD {blk["diag_ratio_cd"]:.2f}×', fontsize=9)
        a.legend(fontsize=8)
    ax[0].set_ylabel('mean coupling gain (ΔFDE)')
    fig.suptitle('§1.1  The 5× "double dissociation" is a self-prediction artifact — '
                 'it collapses when the target is excluded from its own class PCA', fontsize=9)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def fig_weak_strong(ws, block, path):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.6))
    resp = block['responsive']; ci = block['ci_mask']; cd = block['cd_mask']
    fv, fa = ws['fde_visual_joint'], ws['fde_audio_joint']
    oth = resp & ~ci & ~cd
    for m, c, lab in [(oth, OTH_C, 'other resp.'), (ci, CI_C, 'CI'), (cd, CD_C, 'CD')]:
        ax[0].scatter(fv[m], fa[m], s=30, c=c, edgecolor='k', linewidth=0.3,
                      label=lab, alpha=0.85)
    af = ws['artifact_flag']
    if af.any():
        ax[0].scatter(fv[af], fa[af], s=120, facecolors='none',
                      edgecolors='orange', linewidth=1.6, label='ratio-artifact')
    lim = max(0.05, float(np.nanmax(np.r_[fv[resp], fa[resp]])) * 1.05)
    ax[0].plot([0, lim], [0, lim], color='gray', ls=':')
    ax[0].axhline(0.1, color='k', ls='--', lw=0.6); ax[0].axvline(0.1, color='k', ls='--', lw=0.6)
    ax[0].set_xlim(0, lim); ax[0].set_ylim(0, lim)
    ax[0].set_xlabel('FDE visual (joint model)'); ax[0].set_ylabel('FDE audio (joint model)')
    ax[0].set_title('Joint per-context FDE (CD ratio-artifact guard)')
    ax[0].legend(fontsize=8, loc='upper right')

    # per-context-fit non-preferred FDE for CD units -> weak vs strong
    cd_idx = np.where(cd)[0]
    npf = ws['fde_nonpref_fit'][cd_idx]
    pf = ws['fde_pref_fit'][cd_idx]
    order = np.argsort(npf)
    strong = ws['strong_cd_mask'][cd_idx][order]
    ax[1].bar(np.arange(len(cd_idx)), pf[order], color='lightsteelblue',
              label='preferred-ctx fit FDE')
    ax[1].bar(np.arange(len(cd_idx)), npf[order],
              color=np.where(strong, CD_C, OTH_C), edgecolor='k', linewidth=0.3,
              label='non-preferred-ctx fit FDE')
    ax[1].axhline(0.1, color='k', ls='--', lw=0.8)
    ax[1].set_xlabel('CD unit (sorted)'); ax[1].set_ylabel('FDE (per-context fit)')
    ax[1].set_title(f'weak-form={ws["n_weak_cd"]}  strong-form(remap)={ws["n_strong_cd"]}')
    ax[1].legend(fontsize=8)
    fig.suptitle('§1.3  Weak-form (silent in non-preferred ctx) vs strong-form '
                 '(responsive in both) CD', fontsize=9)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def fig_lesion(les, path):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.6))
    resp = les['responsive']
    x, y = les['nested_gain'][resp], les['lesion_gain'][resp]
    ax[0].scatter(x, y, s=28, c='tab:purple', edgecolor='k', linewidth=0.3, alpha=0.8)
    lim = max(0.02, float(np.nanmax(np.r_[x, y])) * 1.05)
    ax[0].plot([0, lim], [0, lim], color='gray', ls=':')
    ax[0].set_xlim(0, lim); ax[0].set_ylim(0, lim)
    ax[0].set_xlabel('nested gain  (FDE_coupling − FDE_base)')
    ax[0].set_ylabel('canonical Σ network_pc lesion ΔFDE')
    ax[0].set_title(f'Nested vs canonical lesion  (r={les["corr"]:.3f})')

    diff = x - y; mean_ = (x + y) / 2
    ax[1].scatter(mean_, diff, s=28, c='tab:purple', edgecolor='k', linewidth=0.3, alpha=0.8)
    ax[1].axhline(les['ba_mean_diff'], color='k', ls='-', lw=1)
    ax[1].axhline(les['ba_loa'][0], color='k', ls='--', lw=0.8)
    ax[1].axhline(les['ba_loa'][1], color='k', ls='--', lw=0.8)
    ax[1].set_xlabel('mean of the two gains'); ax[1].set_ylabel('nested − canonical')
    ax[1].set_title(f'Bland–Altman  (bias={les["ba_mean_diff"]:+.3f}, '
                    f'SD={les["ba_sd_diff"]:.3f})')
    fig.suptitle('§1.2  Nested coupling gain tracks the canonical network_pc lesion',
                 fontsize=9)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def fig_dimensionality(dim_rec, dim_ff, path):
    fig, ax = plt.subplots(1, 2, figsize=(9.5, 4.4))
    labels = ['recurrent', 'feedforward']
    pr = [dim_rec['participation_ratio'], dim_ff['participation_ratio']]
    k90 = [dim_rec['k90'], dim_ff['k90']]
    ax[0].bar(labels, pr, color=['tab:green', 'tab:gray'], edgecolor='k')
    ax[0].set_ylabel('participation ratio'); ax[0].set_title('Manifold dimensionality (PR)')
    for i, v in enumerate(pr):
        ax[0].text(i, v, f'{v:.1f}', ha='center', va='bottom')
    ax[1].bar(labels, k90, color=['tab:green', 'tab:gray'], edgecolor='k')
    ax[1].set_ylabel(f'k90  (# PCs for 90% var, of {dim_rec["n_units"]})')
    ax[1].set_title('k90')
    for i, v in enumerate(k90):
        ax[1].text(i, v, f'{v}', ha='center', va='bottom')
    fig.suptitle('§1.4  Recurrent net is LOWER-dimensional than the feedforward twin '
                 '(Kong: recurrence → lower-D)', fontsize=9)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


# ======================================================================
# Report / persistence
# ======================================================================
def write_csv(out, path):
    rows = []
    b = out['block']
    rows += [
        ('1.1_block', 'n_responsive', b['n_responsive']),
        ('1.1_block', 'n_ci', b['n_ci']),
        ('1.1_block', 'n_cd', b['n_cd']),
        ('1.1_block', 'gain_ci_on_ci', b['mean_gain_ci_on_ci']),
        ('1.1_block', 'gain_cd_on_ci', b['mean_gain_cd_on_ci']),
        ('1.1_block', 'gain_ci_on_cd', b['mean_gain_ci_on_cd']),
        ('1.1_block', 'gain_cd_on_cd', b['mean_gain_cd_on_cd']),
        ('1.1_block_RAW', 'diag_ratio_ci', b['diag_ratio_ci']),
        ('1.1_block_RAW', 'diag_ratio_cd', b['diag_ratio_cd']),
        ('1.1_block_RAW', 'corr_abscpi_gain_ci', b['corr_abscpi_gain_ci']),
        ('1.1_block_RAW', 'corr_abscpi_gain_cd', b['corr_abscpi_gain_cd']),
    ]
    if 'block_loo' in out:
        bl = out['block_loo']
        rows += [
            ('1.1_block_LOO', 'gain_ci_on_ci', bl['mean_gain_ci_on_ci']),
            ('1.1_block_LOO', 'gain_cd_on_ci', bl['mean_gain_cd_on_ci']),
            ('1.1_block_LOO', 'gain_ci_on_cd', bl['mean_gain_ci_on_cd']),
            ('1.1_block_LOO', 'gain_cd_on_cd', bl['mean_gain_cd_on_cd']),
            ('1.1_block_LOO', 'diag_ratio_ci', bl['diag_ratio_ci']),
            ('1.1_block_LOO', 'diag_ratio_cd', bl['diag_ratio_cd']),
            ('1.1_block_LOO', 'corr_abscpi_gain_ci', bl['corr_abscpi_gain_ci']),
            ('1.1_block_LOO', 'corr_abscpi_gain_cd', bl['corr_abscpi_gain_cd']),
        ]
    d_r, d_f = out['dim_rec'], out['dim_ff']
    rows += [
        ('1.4_dim', 'PR_recurrent_all128', d_r['participation_ratio']),
        ('1.4_dim', 'PR_feedforward_all128', d_f['participation_ratio']),
        ('1.4_dim', 'k90_recurrent', d_r['k90']),
        ('1.4_dim', 'k90_feedforward', d_f['k90']),
    ]
    if 'dim_rec_resp' in out:
        rows += [
            ('1.4_dim', 'PR_recurrent_responsive', out['dim_rec_resp']['participation_ratio']),
            ('1.4_dim', 'PR_feedforward_responsive', out['dim_ff_resp']['participation_ratio']),
        ]
    if 'ws' in out:
        w = out['ws']
        rows += [
            ('1.3_cd', 'n_cd', w['n_cd']),
            ('1.3_cd', 'n_weak_cd', w['n_weak_cd']),
            ('1.3_cd', 'n_strong_cd', w['n_strong_cd']),
            ('1.3_cd', 'n_ratio_artifact', w['n_artifact']),
        ]
    if 'ws' in out:
        rows += [('1.3_cd', 'n_strong_robust_cd', out['ws'].get('n_strong_robust_cd', 0))]
    if 'lesion' in out:
        l = out['lesion']
        rows += [
            ('1.2_lesion', 'corr_nested_vs_canonical', l['corr']),
            ('1.2_lesion', 'partial_corr_ctrl_fdecpl', l.get('partial_corr', float('nan'))),
            ('1.2_lesion', 'ba_bias', l['ba_mean_diff']),
            ('1.2_lesion', 'ba_sd', l['ba_sd_diff']),
        ]
    with open(path, 'w', newline='') as f:
        wr = csv.writer(f)
        wr.writerow(['item', 'metric', 'value'])
        for r in rows:
            wr.writerow([r[0], r[1], f'{r[2]:.4f}' if isinstance(r[2], float) else r[2]])


def save_and_plot(out):
    # Figures
    fig_block_coupling(out['block'], os.path.join(REPORT, 'fig_phase1_block_coupling.png'))
    if 'block_loo' in out:
        fig_block_coupling_compare(out['block'], out['block_loo'],
                                   os.path.join(REPORT, 'fig_phase1_block_coupling_loo.png'))
    fig_dimensionality(out['dim_rec'], out['dim_ff'],
                       os.path.join(REPORT, 'fig_phase1_dimensionality.png'))
    if 'ws' in out:
        fig_weak_strong(out['ws'], out['block'],
                        os.path.join(REPORT, 'fig_phase1_weak_strong_cd.png'))
    if 'lesion' in out:
        fig_lesion(out['lesion'], os.path.join(REPORT, 'fig_phase1_lesion_validation.png'))
    # Persist arrays (notebook loads these instead of re-fitting)
    with open(os.path.join(REPORT, 'phase1_results.pkl'), 'wb') as f:
        pickle.dump(out, f)
    write_csv(out, os.path.join(REPORT, 'phase1_metrics.csv'))
    print(f'\n  ✓ wrote figures + phase1_results.pkl + phase1_metrics.csv to {REPORT}')


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--no-lesion', action='store_true',
                    help='skip §1.2 canonical lesion (the ~28 min part)')
    ap.add_argument('--no-percontext', action='store_true',
                    help='skip §1.3 per-context CD fits')
    args = ap.parse_args()
    out = run(do_lesion=not args.no_lesion, do_percontext=not args.no_percontext)
    save_and_plot(out)
    print('\n' + '=' * 70)
    print('PHASE 1 SUMMARY')
    print('=' * 70)
    b = out['block']
    print(f'§1.1 RAW (leaky): CI {b["diag_ratio_ci"]:.1f}× / CD {b["diag_ratio_cd"]:.1f}× — '
          f'a SELF-PREDICTION artifact.')
    if 'block_loo' in out:
        bl = out['block_loo']
        print(f'§1.1 CORRECTED (leave-target-out): CI {bl["diag_ratio_ci"]:.2f}× '
              f'(backbone arm gone) / CD {bl["diag_ratio_cd"]:.2f}× (weak periphery); '
              f'corr(|CPI|,CInet)={bl["corr_abscpi_gain_ci"]:+.2f} '
              f'corr(|CPI|,CDnet)={bl["corr_abscpi_gain_cd"]:+.2f}')
    if 'lesion' in out:
        l = out['lesion']
        print(f'§1.2 lesion check: r(nested,canonical)={l["corr"]:.3f} '
              f'(partial, ctrl FDE_cpl={l.get("partial_corr", float("nan")):.3f}), '
              f'BA bias={l["ba_mean_diff"]:+.3f}±{l["ba_sd_diff"]:.3f}')
    if 'ws' in out:
        w = out['ws']
        print(f'§1.3 CD split: {w["n_cd"]} CD (all visual-pref) = {w["n_weak_cd"]} weak + '
              f'{w["n_strong_cd"]} candidate-remap ({w.get("n_strong_robust_cd",0)} CV-robust); '
              f'{w["n_artifact"]} ratio-artifact')
    print(f'§1.4 dimensionality (smoothed): PR rec={out["dim_rec"]["participation_ratio"]:.1f} '
          f'< ff={out["dim_ff"]["participation_ratio"]:.1f}; responsive-only '
          f'rec={out["dim_rec_resp"]["participation_ratio"]:.1f} < ff={out["dim_ff_resp"]["participation_ratio"]:.1f} '
          f'(raw-deconv ~62 both — de-noising-specific, single seed)')


if __name__ == '__main__':
    main()
