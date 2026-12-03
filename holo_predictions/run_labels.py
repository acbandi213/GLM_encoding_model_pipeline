"""Choice-balanced TI/TD index for the matched-difficulty (~71 %) simulations.

Akhil, 2026-10-29: the ~71 % simulations use the input-noise setting with labels
measured in that setting, every accuracy scored as the mean of the left and right
accuracies. Ceiling simulations keep the stored labels. Label trials are the
Phase 1 label trials (480 per task, seed base 203000), disjoint from
calibration, validation, the reliability check and every stimulation-test trial.
Writes results/labels/matched_<mode>_balanced_<run>.csv through lib.io.
"""
from __future__ import annotations

import argparse
import json
import time
from .lib.runtime import configure, require_baseline
from .lib.io import ROOT, REPO, write_output, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", default=["q1_relu_shared", "q1_softplus_shared", "tm_relu_partial_g100"])
    parser.add_argument("--mode", choices=["noise", "contrast"], default="noise")
    parser.add_argument("--trials", type=int, default=480)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    configure()
    require_baseline()
    import pandas as pd
    import torch
    from multitask_ti_td.train import load_nets, provenance_check
    from .lib.difficulty import SEEDS, label_features
    from .lib.labels import compute_pair_indices, primary_window
    from .guard import check

    torch.set_num_threads(args.threads)
    torch.set_grad_enabled(False)
    grid = json.loads((ROOT / "default_grid.json").read_text())
    summary = {"status": "running", "arguments": vars(args), "seed_base": SEEDS["labels"], "runs": {}}
    start = time.perf_counter()
    try:
        for run in args.runs:
            rd = str(REPO / "multitask_ti_td" / "runs" / run)
            if not all(r["ok"] for r in provenance_check(rd, device="cpu")):
                raise RuntimeError(f"Checkpoint provenance failed for {run}")
            net, bat, cfg, _ = load_nets(rd, device="cpu")
            net.eval()
            tag = "" if args.mode == "noise" else f"_{args.mode}"
            settings = json.loads((ROOT / f"results/phase1/difficulty_settings_{run}{tag}.json").read_text())
            pairs = grid["phase1_pairs"][run]
            tasks = list(dict.fromkeys(t for pair in pairs for t in pair))
            F = label_features(net, bat, cfg, tasks, settings, n=args.trials, seed_base=SEEDS["labels"])
            tables = []
            for a, b in pairs:
                w = primary_window(a, b)
                T = compute_pair_indices(F[a][w], F[b][w], F[a]["choice"], F[b]["choice"], task_a=a, task_b=b,
                                         seeds=net.seeds, run=run, window=w, balanced=True)
                T["p_right_a"] = F[a]["choice"].mean(1).repeat(net.N)
                T["p_right_b"] = F[b]["choice"].mean(1).repeat(net.N)
                T["difficulty"], T["mode"], T["balanced"] = "matched", args.mode, True
                tables.append(T)
            table = pd.concat(tables, ignore_index=True)
            write_output(f"results/labels/matched_{args.mode}_balanced_{run}.csv",
                         writer=lambda path: table.to_csv(path, index=False))
            summary["runs"][run] = {"rows": len(table), "pairs": pairs, "trials_per_task": args.trials}
            print(f"{run}: {len(table)} unit rows", flush=True)
        summary["status"] = "passed"
    except Exception as exc:
        summary["status"] = "stopped"
        summary["reason"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        summary["elapsed_seconds"] = time.perf_counter() - start
        summary["guard_passed"] = check()
        write_json(f"results/labels/summary_{args.mode}.json", summary)
        if not summary["guard_passed"]:
            raise RuntimeError("GUARD FAIL: stop all work; see _guard check artifact.")


if __name__ == "__main__":
    main()
