"""Influence-matched control ensembles (HYPOTHESES_recruitment_2026-10-29_addendum2.md).

For each TI test ensemble (the same draws as run_recruitment.py), find a random or
TD ensemble of the same preference whose network influence is within
``--tolerance`` of it. Influence is the summed |rate change| of non-targeted
active units during a ``--dose`` SD pulse in the last 300 ms before go, averaged
over the two tasks. It is measured on screening trials (seed base 206000) that are
never used for testing. Dose SD here comes from the screening trials at ceiling.
Writes results/influence_match/<run>/ through lib.io.
"""
from __future__ import annotations

import argparse
import time
from .lib.runtime import configure, require_baseline
from .lib.io import ROOT, REPO, write_output, write_json

SEED_BASE = 206000
TEST_KINDS = ("TI-R", "TI-L", "TD-R", "TD-L", "Int-R", "Int-L", "random-R", "random-L")   # run_recruitment default
CANDIDATE_KINDS = ("random-R", "random-L", "TD-R", "TD-L")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default="tm_relu_partial_g100")
    parser.add_argument("--pair", nargs=2, default=["T-maze Vis", "T-maze Aud"])
    parser.add_argument("--settings", nargs="+", default=["ceiling", "matched"])
    parser.add_argument("--test-draws", type=int, default=10)
    parser.add_argument("--candidates", type=int, default=100)
    parser.add_argument("--trials", type=int, default=100)
    parser.add_argument("--dose", type=float, default=16.0)
    parser.add_argument("--tolerance", type=float, default=0.10)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    configure()
    require_baseline()
    import json
    import numpy as np
    import pandas as pd
    import torch
    from multitask_ti_td.train import load_nets, provenance_check
    from .lib.stim import seeded_rng, stimulate_from, within_condition_input_sd
    from .lib.trials import trials, render_inputs, epoch_bounds
    from .lib.readout import behavior
    from .lib.labels import load_stored_labels, load_matched_labels
    from .lib.ensembles import draw_ensembles, ensemble_mask
    from .guard import check

    torch.set_num_threads(args.threads)
    torch.set_grad_enabled(False)
    a, b = args.pair
    out = f"results/influence_match/{args.run}"
    summary = {"status": "running", "arguments": vars(args), "seed_base": SEED_BASE,
               "plan": "HYPOTHESES_recruitment_2026-10-29_addendum2.md"}
    t0 = time.perf_counter()
    try:
        rd = str(REPO / "multitask_ti_td" / "runs" / args.run)
        if not all(r["ok"] for r in provenance_check(rd, device="cpu")):
            raise RuntimeError(f"Checkpoint provenance failed for {args.run}")
        net, bat, cfg, _ = load_nets(rd, device="cpu")
        net.eval()
        K, N = net.K, net.N
        noise_cfg = json.loads((ROOT / f"results/phase1/difficulty_settings_{args.run}.json").read_text())
        tables = {"ceiling": load_stored_labels(args.run, pairs=[(a, b)])[0],
                  "matched": load_matched_labels(args.run, pairs=[(a, b)])[0]}
        sets = {}
        for s in args.settings:
            test = draw_ensembles(tables[s], stim_task=a, kinds=TEST_KINDS, draws=args.test_draws)
            ti = test[test.kind.isin(["TI-R", "TI-L"]) & (test.draw >= 0)].assign(role="TI")
            cand = draw_ensembles(tables[s], stim_task=a, kinds=CANDIDATE_KINDS, draws=args.candidates, seed=1)
            cand = cand[cand.draw >= 0].assign(role="candidate")
            sets[s] = pd.concat([ti, cand], ignore_index=True)

        rows = []
        for ti_, task in enumerate((a, b)):
            P = trials(bat, task, args.trials, SEED_BASE + 100 * bat.names.index(task))
            in_seed, rec_seed = SEED_BASE + 10 * ti_ + 1, SEED_BASE + 10 * ti_ + 2
            stim_code = np.unique(np.round(P["resp_dir"], 6), return_inverse=True)[1]
            start, stop = epoch_bounds(P, "pre")
            dose_sd = None
            for setting in sorted(args.settings, key=lambda s: s != "ceiling"):
                level = 0.0 if setting == "ceiling" else np.asarray(noise_cfg["tasks"][task]["extra_input_noise"])
                u = render_inputs(net, bat, cfg, P, seed=in_seed, noise=True, extra_input_noise=level)
                with seeded_rng(rec_seed, u.device):
                    R0, Z0 = net(u, noise=True)
                if dose_sd is None:
                    codes = stim_code[None] * 2 + behavior(Z0, P)["choice"].astype(int)
                    dose_sd = within_condition_input_sd(net, u, R0, start, stop, codes, noise_seed=rec_seed)
                base_win = R0[:, :, start:stop].mean(2).numpy()                    # K x B x N
                active = base_win.mean(1) > 1e-4
                E = sets[setting]
                for (kind, draw), pick in E.groupby(["kind", "draw"], sort=False):
                    mask_np = ensemble_mask(pick, K, N, net.seeds)
                    R1, _ = stimulate_from(net, u, R0, start, stop, current=args.dose * dose_sd,
                                           mask=torch.as_tensor(mask_np, dtype=u.dtype), noise=True, seed=rec_seed)
                    delta = np.abs((R1[:, :, :stop - start].mean(2).numpy() - base_win).mean(1))
                    for k, s in enumerate(net.seeds):
                        if mask_np[k].sum() == 0:
                            continue
                        keep = active[k] & (mask_np[k] == 0)
                        rows.append(dict(setting=setting, stim_task=task, kind=kind, draw=int(draw), seed=int(s),
                                         influence=float(delta[k, keep].sum())))
                    del R1
                print(f"{task} / {setting}: screened {E.groupby(['kind', 'draw']).ngroups} ensemble sets, "
                      f"{time.perf_counter() - t0:.0f} s", flush=True)
                del R0, u
        screen = pd.DataFrame(rows)
        write_output(f"{out}/screening.csv", writer=lambda p: screen.to_csv(p, index=False))
        infl = screen.groupby(["setting", "kind", "draw", "seed"]).influence.mean()

        matched = []
        for setting, E in sets.items():
            E = E.set_index(["kind", "draw", "seed"])
            for s in net.seeds:
                for side in ("R", "L"):
                    for control in ("random", "TD"):
                        pool = {d: infl.get((setting, f"{control}-{side}", d, s))
                                for d in range(args.candidates)}
                        pool = {d: v for d, v in pool.items() if v is not None and np.isfinite(v)}
                        for draw in range(args.test_draws):
                            target = infl.get((setting, f"TI-{side}", draw, s))
                            row = dict(setting=setting, kind=f"matched-{control}-{side}", draw=draw, seed=int(s),
                                       influence_target=target)
                            if target is None or not pool:
                                matched.append({**row, "draw": -1, "units": None})
                                continue
                            best = min(pool, key=lambda d: abs(pool[d] - target))
                            rel = (pool[best] - target) / target
                            if abs(rel) > args.tolerance:
                                matched.append({**row, "units": None, "unmatched_draw": draw, "draw": -1,
                                                "closest_rel_diff": rel})
                                continue
                            src = E.loc[(f"{control}-{side}", best, s)]
                            matched.append({**row, "units": src.units, "pool_size": src.pool_size, "n": src.n,
                                            "mean_index": src.mean_index, "frac_in_tail": src.frac_in_tail,
                                            "frac_pref_R": src.frac_pref_R, "frac_pref_agrees": src.frac_pref_agrees,
                                            "candidate_draw": int(best), "influence_matched": pool[best],
                                            "rel_diff": rel})
                            pool.pop(best)
        m = pd.DataFrame(matched)
        write_output(f"{out}/matched_ensembles.csv", writer=lambda p: m.to_csv(p, index=False))
        ok = m[m.draw >= 0]
        summary.update(status="passed",
                       match_rate=json.loads(m.assign(ok=m.draw >= 0).groupby(["setting", "kind"]).ok.mean()
                                             .reset_index().to_json(orient="records")),
                       median_abs_rel_diff=float(ok.rel_diff.abs().median()) if len(ok) else None,
                       influence_by_kind=json.loads(infl.groupby(level=["setting", "kind"]).mean()
                                                    .reset_index().to_json(orient="records")))
        print(m.assign(ok=m.draw >= 0).groupby(["setting", "kind"]).ok.mean().round(2).to_string(), flush=True)
    except Exception as exc:
        summary["status"] = "stopped"
        summary["reason"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        summary["elapsed_seconds"] = time.perf_counter() - t0
        summary["guard_passed"] = check()
        write_json(f"{out}/summary.json", summary)
        if not summary["guard_passed"]:
            raise RuntimeError("GUARD FAIL: stop all work; see _guard check artifact.")


if __name__ == "__main__":
    main()
