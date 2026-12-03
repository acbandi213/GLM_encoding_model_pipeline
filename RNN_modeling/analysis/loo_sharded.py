"""
loo_sharded.py
==============
Parallel/leakage-corrected coupling LOO. The per-target LOO fits in
`subpop_coupling_gain_loo` are independent and each cached to its own
{prefix}_u{t}_full.pkl, so they can be split across processes for a ~Kx speedup.

Two routes, both shardable (2026-07-16: `block` added — it was 69% of an N=256 run
and was the only major stage still running serially):

  global : PCs from the WHOLE population, target excluded. Feeds slope_loo /
           ci_gain_loo / cd_gain_loo in seed_loo.csv. Compare to the REAL
           **route-A** targets CI 0.094 / CD 0.037 and slope -0.27.
  block  : PCs from the target's OWN CLASS, target excluded (the Fig-4j/k-shaped
           diagonal). Feeds ci_on_ci / cd_on_cd. NOTE the real 0.087/0.063 are
           SHARED-DESIGN (leaky), not LOO — do not treat them as this route's target.
           See context/memory/rnn-phase0-null-and-target.md.

Usage
-----
  # global LOO — run K shards concurrently, then combine:
  OMP_NUM_THREADS=2 python loo_sharded.py <date> --shard 0 --nshards 8
  ...
  python loo_sharded.py <date> --combine

  # block LOO — same pattern, per class (ci and cd are independent, run both):
  OMP_NUM_THREADS=2 python loo_sharded.py <date> --route ci --shard 0 --nshards 8
  OMP_NUM_THREADS=2 python loo_sharded.py <date> --route cd --shard 0 --nshards 8
  python loo_sharded.py <date> --route block --combine

A shard with no cached pkls computes them; --combine assumes every target's pkl is
present (run all shards first) and just reads them via skip_existing=True.
Sharding only PRE-POPULATES the cache that the readout already reads, so combine
output is bit-identical to an unsharded run.
"""
import argparse
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RNN_ROOT = os.path.abspath(os.path.join(HERE, os.pardir))
GLM_ROOT = os.path.abspath(os.path.join(RNN_ROOT, os.pardir))
for p in (RNN_ROOT, GLM_ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)
import torch  # noqa: E402
torch.set_num_threads(2)
from readout.glm_readout import GLMReadout, ReadoutConfig  # noqa: E402
from core.session_pipeline import get_ci_cd_masks, subpop_coupling_gain_loo  # noqa: E402

RESULTS = os.path.join(RNN_ROOT, "results")


def parse_seed(tag):
    """
    Seed from a run tag. Must match `_s<digits>` bounded by `_` or end-of-string:
    hashed encoding tags carry the seed in the MIDDLE ('enc_N256_s1_a9791279_cs0.7'),
    and a bare tag.split('_s')[-1] returned '1_a9791279_cs0.7_cg0.15' for those —
    a non-integer that make_results_doc.py:91 then silently dropped via .isdigit(),
    excluding the ENTIRE encoding family from every generated report (fixed 2026-07-16).
    The `_` prefix is load-bearing: it stops 'cs0.6' matching as seed 0.
    """
    m = re.search(r"_s(\d+)(?:_|$)", tag)
    return m.group(1) if m else ""


def _setup(date):
    # ReadoutConfig() defaults are SAFE here even though the drivers differ
    # (run_encoding_seeds/run_twopop_seeds pass include_velocity=True): the two fields
    # that differ, `include_velocity` and `audio_start_position`, are consumed ONLY by
    # build_stacked() (glm_readout.py:88) at EXPORT time. _load_filtered() reads the
    # already-exported glm_data_stacked.pkl, so the design matrix comes from disk, not
    # from this config. Verified: sharded gains for enc_N256_s1_a9791279 match the
    # driver's in-process --loo gains exactly (CI 0.0716 / CD 0.1855).
    # ⚠️ If a future ReadoutConfig field ever affects FITTING rather than export, this
    # silently diverges from the driver — plumb it through then.
    rd = GLMReadout(RESULTS, mouse_ID="RNN", date=date, config=ReadoutConfig())
    X_base, Y, metadata, pinfo_base = rd._load_filtered()
    base = rd._load_model_res(rd.cfg.base_dir, rd.cfg.base_prefix)
    fde_base = np.asarray(base["test_frac_dev"], float)
    ci_mask, cd_mask, cpi, _ = get_ci_cd_masks(
        rd.mouse_ID, date, source_model_dir=rd.cfg.base_dir, source_prefix=rd.cfg.base_prefix,
        resp_threshold=rd.cfg.resp_threshold, invariant_thresh=rd.cfg.invariant_thresh,
        cd_thresh=rd.cfg.cd_thresh)
    resp = fde_base > rd.cfg.resp_threshold
    return rd, X_base, Y, metadata, pinfo_base, fde_base, ci_mask, cd_mask, cpi, resp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("date")
    ap.add_argument("--shard", type=int, default=None)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--combine", action="store_true")
    ap.add_argument("--route", choices=("global", "ci", "cd", "block"), default="global",
                    help="global = whole-population PCA (route A, feeds seed_loo.csv); "
                         "ci/cd = that class's block diagonal; block = combine both classes")
    a = ap.parse_args()
    if a.route == "block" and not a.combine:
        ap.error("--route block is combine-only; shard with --route ci / --route cd")

    rd, X_base, Y, metadata, pinfo_base, fde_base, ci_mask, cd_mask, cpi, resp = _setup(a.date)
    source = np.ones(Y.shape[1], dtype=bool)                 # whole population
    all_tgt = np.where(resp)[0]

    # ---- block route: shard one class's LOO diagonal -----------------------
    # Mirrors GLMReadout._loo_diagonal_gain exactly (source = the class itself,
    # targets = that class's units, same model_dir/prefix) so the pkls it writes
    # ARE the ones block_coupling_loo(skip_existing=True) reads.
    if a.route in ("ci", "cd"):
        cls_mask = ci_mask if a.route == "ci" else cd_mask
        cls_tgt = np.where(cls_mask)[0]
        if cls_mask.sum() <= 1:
            print(f"[{a.route}] n={int(cls_mask.sum())} <= 1 — nothing to do "
                  f"(block_coupling_loo skips this class too)")
            return
        tgt = cls_tgt[a.shard::a.nshards] if a.shard is not None else cls_tgt
        print(f"[{a.route} shard {a.shard}/{a.nshards}] {len(tgt)} of {len(cls_tgt)} "
              f"targets: {list(tgt)}")
        subpop_coupling_gain_loo(
            X_base, Y, metadata, dict(pinfo_base), source_mask=cls_mask, target_indices=tgt,
            base_fde=fde_base, mouse_ID=rd.mouse_ID, date=a.date,
            model_dir=f"{rd.cfg.cpl_dir}_{a.route}_loo",
            model_prefix=f"{rd.cfg.cpl_prefix}_{a.route}_loo",
            n_pcs=rd.cfg.n_pcs, n_lag_bases=rd.cfg.n_lag_bases, lag_frames=rd.cfg.lag_frames,
            contexts=tuple(rd.cfg.contexts), skip_existing=True)
        print(f"[{a.route} shard {a.shard}/{a.nshards}] done")
        return

    if a.route == "block":
        blk = rd.block_coupling_loo(skip_existing=True, verbose=True)
        print(f"\nCOMBINE-BLOCK [{a.date}]:  "
              f"CI<-CI {blk['mean_gain_ci_on_ci']:.4f}  CI<-CD {blk['mean_gain_cd_on_ci']:.4f}  "
              f"CD<-CD {blk['mean_gain_cd_on_cd']:.4f}  CD<-CI {blk['mean_gain_ci_on_cd']:.4f}")
        return

    if a.combine:
        loo = rd.global_coupling_loo(targets="responsive", skip_existing=True, verbose=True)
        gain = loo["gain"]; ok = np.isfinite(gain) & resp
        slope = float(np.corrcoef(np.abs(cpi)[ok], gain[ok])[0, 1])
        print(f"\nCOMBINE [{a.date}]: LOO slope={slope:+.4f}  "
              f"CI={loo['ci_mean_gain']:.3f} {'>' if loo['ci_gt_cd'] else '<='} CD={loo['cd_mean_gain']:.3f}  "
              f"(n_resp={int(resp.sum())} nCI={int(ci_mask.sum())} nCD={int(cd_mask.sum())})")
        # append to a seed LOO CSV for the multi-seed statistics
        import csv
        tag = a.date[3:] if a.date.startswith("rd_") else a.date
        seed = parse_seed(tag)
        row = dict(date=a.date, tag=tag, seed=seed, n_resp=int(resp.sum()),
                   n_ci=int(ci_mask.sum()), n_cd=int(cd_mask.sum()),
                   slope_loo=round(slope, 4), ci_gain_loo=round(loo["ci_mean_gain"], 4),
                   cd_gain_loo=round(loo["cd_mean_gain"], 4))
        csv_path = os.path.join(RNN_ROOT, "report", "seed_loo.csv")
        fields = list(row.keys())
        existing = []
        if os.path.exists(csv_path):
            with open(csv_path) as f:
                existing = [r for r in csv.DictReader(f) if r.get("date") != a.date]  # replace same date
        with open(csv_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields); w.writeheader()
            for e in existing:
                w.writerow({k: e.get(k, "") for k in fields})
            w.writerow(row)
        print(f"  -> appended LOO row to {csv_path}")
        return

    tgt = all_tgt[a.shard::a.nshards] if a.shard is not None else all_tgt
    print(f"[shard {a.shard}/{a.nshards}] {len(tgt)} of {len(all_tgt)} targets: {list(tgt)}")
    subpop_coupling_gain_loo(
        X_base, Y, metadata, dict(pinfo_base), source_mask=source, target_indices=tgt,
        base_fde=fde_base, mouse_ID=rd.mouse_ID, date=a.date,
        model_dir="GLM_uni_coupling_loo", model_prefix="glm_uni_cpl_loo",
        n_pcs=rd.cfg.n_pcs, n_lag_bases=rd.cfg.n_lag_bases, lag_frames=rd.cfg.lag_frames,
        contexts=tuple(rd.cfg.contexts), skip_existing=True)
    print(f"[shard {a.shard}/{a.nshards}] done")


if __name__ == "__main__":
    main()
