"""
loo_sharded.py
==============
Parallel/leakage-corrected global coupling LOO. The per-target LOO fits in
`subpop_coupling_gain_loo` are independent and each cached to its own
{prefix}_u{t}_full.pkl, so they can be split across processes for a ~Kx speedup on
the (otherwise ~30-min) 60-70-target global LOO.

Usage
-----
  # one shard (writes only its targets' cached pkls); run K of these concurrently:
  OMP_NUM_THREADS=2 python loo_sharded.py <date> --shard 0 --nshards 4
  ...
  OMP_NUM_THREADS=2 python loo_sharded.py <date> --shard 3 --nshards 4
  # then combine (reads all cached pkls, prints slope + CI/CD gains):
  python loo_sharded.py <date> --combine

A shard with no cached pkls computes them; --combine assumes every target's pkl is
present (run all shards first) and just reads them via global_coupling_loo(skip_existing).
"""
import argparse
import os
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


def _setup(date):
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
    a = ap.parse_args()

    rd, X_base, Y, metadata, pinfo_base, fde_base, ci_mask, cd_mask, cpi, resp = _setup(a.date)
    source = np.ones(Y.shape[1], dtype=bool)                 # whole population
    all_tgt = np.where(resp)[0]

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
        seed = tag.split("_s")[-1] if "_s" in tag else ""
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
