"""Split-half reliability of the TI/TD index at ceiling and in the matched settings.

Question: is the low agreement between matched-setting and stored labels just
estimation noise, or do the units that transfer really change at ~71 % accuracy?

Each setting gets ``--trials`` fresh label trials per task (seed base 204000,
disjoint from calibration, validation, Phase 1 label trials and every later
stimulation-test trial), split into interleaved halves (480 trials each by
default, the stored label count). Per network and pair:
  reliability    Spearman rho of the index between the two halves (units in the
                 choice group in both halves);
  cross-setting  rho between the ceiling index and the matched index, always on
                 opposite halves, averaged over the two pairings;
  disattenuated  cross / sqrt(reliability_ceiling * reliability_matched): about 1
                 if the ranking is the same and only noisier, well below 1 if it
                 reorganises.
TI/TD tails use 20/80 % cuts pooled over networks within each pair, setting and
half, because the stored run-wide cuts do not fit the matched settings.
Writes only results/reliability/ (or results/reliability_balanced/ with
--balanced) through lib.io; no stimulation is applied.
"""
from __future__ import annotations

import argparse
import json
import time
from .lib.runtime import configure, require_baseline
from .lib.io import ROOT, REPO, write_output, write_json

SEED_BASE = 204000


def save_table(out, name, table):
    write_output(f"results/{out}/{name}.csv", writer=lambda path: table.to_csv(path, index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", default=["q1_relu_shared", "q1_softplus_shared", "tm_relu_partial_g100"])
    parser.add_argument("--settings", nargs="+", default=["ceiling", "contrast", "noise"])
    parser.add_argument("--trials", type=int, default=960)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--balanced", action="store_true",
                        help="score the mean of left and right accuracies (networks lean off ceiling)")
    args = parser.parse_args()
    out = "reliability_balanced" if args.balanced else "reliability"
    configure()
    require_baseline()
    import numpy as np
    import pandas as pd
    import torch
    from multitask_ti_td.train import load_nets, provenance_check
    from .lib.difficulty import label_features
    from .lib.labels import compute_pair_indices, primary_window, _rho
    from .guard import check

    torch.set_num_threads(args.threads)
    torch.set_grad_enabled(False)
    grid = json.loads((ROOT / "default_grid.json").read_text())
    summary = {"status": "running", "arguments": vars(args), "seed_base": SEED_BASE, "runs": {}}
    start = time.perf_counter()

    def tails(table):
        """Label each (pair, setting, half) with its own pooled 20/80 % cuts."""
        out = []
        for _, g in table.groupby(["task_a", "task_b", "setting", "half"]):
            g = g.copy()
            grp = g.group.astype(bool) & np.isfinite(g.snCCGP)
            lo, hi = g.loc[grp, "snCCGP"].quantile([0.2, 0.8])
            g["label"] = np.where(~grp, "non-choice", np.where(g.snCCGP >= hi, "TI", np.where(g.snCCGP <= lo, "TD", "Int")))
            out.append(g)
        return pd.concat(out, ignore_index=True)

    def agreement(x, y):
        """rho over units in the choice group of both tables, plus symmetric TI / TD retention."""
        j = x.merge(y, on=["seed", "unit"], suffixes=("_x", "_y"))
        both = j.group_x.astype(bool) & j.group_y.astype(bool) & np.isfinite(j.snCCGP_x) & np.isfinite(j.snCCGP_y)
        row = dict(n_both=int(both.sum()), rho=_rho(j.loc[both, "snCCGP_x"], j.loc[both, "snCCGP_y"]))
        for label in ("TI", "TD"):
            lx, ly = j.label_x == label, j.label_y == label
            parts = [(lx & ly).sum() / n for n in (lx.sum(), ly.sum()) if n]
            row[f"{label}_retention"] = float(np.mean(parts)) if parts else np.nan
            row[f"{label}_chance"] = float(np.mean([(j.label_y[j.group_x.astype(bool)] == label).mean(),
                                                    (j.label_x[j.group_y.astype(bool)] == label).mean()]))
        return row

    try:
        for run in args.runs:
            rd = str(REPO / "multitask_ti_td" / "runs" / run)
            if not all(r["ok"] for r in provenance_check(rd, device="cpu")):
                raise RuntimeError(f"Checkpoint provenance failed for {run}")
            net, bat, cfg, _ = load_nets(rd, device="cpu")
            net.eval()
            pairs = grid["phase1_pairs"][run]
            tasks = list(dict.fromkeys(t for pair in pairs for t in pair))
            tables = []
            for setting in args.settings:
                settings = None
                if setting != "ceiling":
                    tag = "" if setting == "noise" else f"_{setting}"
                    settings = json.loads((ROOT / f"results/phase1/difficulty_settings_{run}{tag}.json").read_text())
                print(f"{run}: {setting} label features, {args.trials} trials per task", flush=True)
                F = label_features(net, bat, cfg, tasks, settings, n=args.trials, seed_base=SEED_BASE)
                for half in (0, 1):
                    for a, b in pairs:
                        w = primary_window(a, b)
                        T = compute_pair_indices(F[a][w][:, half::2], F[b][w][:, half::2],
                                                 F[a]["choice"][:, half::2], F[b]["choice"][:, half::2],
                                                 task_a=a, task_b=b, seeds=net.seeds, run=run, window=w,
                                                 balanced=args.balanced)
                        T["setting"], T["half"] = setting, half
                        T["p_right_a"] = np.repeat(F[a]["choice"][:, half::2].mean(1), net.N)
                        T["p_right_b"] = np.repeat(F[b]["choice"][:, half::2].mean(1), net.N)
                        tables.append(T)
                del F
            indices = tails(pd.concat(tables, ignore_index=True))
            save_table(out, f"indices_{run}", indices)
            rows = []
            for (a, b), g in indices.groupby(["task_a", "task_b"]):
                part = {(s, h): d for (s, h), d in g.groupby(["setting", "half"])}
                for k, seed in enumerate(net.seeds):
                    pick = lambda s, h: part[(s, h)][part[(s, h)].seed == seed]
                    for s in args.settings:
                        rows.append(dict(run=run, task_a=a, task_b=b, seed=seed, comparison=f"{s} half vs half",
                                         setting=s, **agreement(pick(s, 0), pick(s, 1))))
                        if s == "ceiling":
                            continue
                        c = [agreement(pick("ceiling", h), pick(s, 1 - h)) for h in (0, 1)]
                        rows.append(dict(run=run, task_a=a, task_b=b, seed=seed, comparison=f"ceiling vs {s}", setting=s,
                                         **{key: float(np.nanmean([x[key] for x in c])) for key in c[0]}))
            metrics = pd.DataFrame(rows)
            rel = metrics[metrics.comparison.str.contains("half vs half")].set_index(["task_a", "task_b", "seed", "setting"]).rho
            cross = metrics.comparison.str.startswith("ceiling vs")
            for i in metrics.index[cross]:
                r = metrics.loc[i]
                rc, rs = rel.get((r.task_a, r.task_b, r.seed, "ceiling")), rel.get((r.task_a, r.task_b, r.seed, r.setting))
                metrics.loc[i, "disattenuated_rho"] = (r.rho / np.sqrt(rc * rs)) if (rc and rs and rc > 0 and rs > 0) else np.nan
            save_table(out, f"metrics_{run}", metrics)
            med = (metrics.groupby(["task_a", "task_b", "comparison"])
                   [["rho", "disattenuated_rho", "TI_retention", "TI_chance", "TD_retention", "TD_chance", "n_both"]].median())
            save_table(out, f"summary_{run}", med.reset_index())
            summary["runs"][run] = json.loads(med.reset_index().to_json(orient="records"))
            print(med.round(3).to_string(), flush=True)
        summary["status"] = "passed"
    except Exception as exc:
        summary["status"] = "stopped"
        summary["reason"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        summary["elapsed_seconds"] = time.perf_counter() - start
        summary["guard_passed"] = check()
        write_json(f"results/{out}/summary.json", summary)
        if not summary["guard_passed"]:
            raise RuntimeError("GUARD FAIL: stop all work; see _guard check artifact.")


if __name__ == "__main__":
    main()
