"""Phase 2: choice bias from stimulating 10-unit ensembles (excitation headline).

For one run and task pair: ensembles are drawn by their choice preference in the
DRAW task (lib/ensembles.py, labels per setting: stored at ceiling, choice-balanced
noise-setting labels at ~71 %) and stimulated in EACH task on separate trial sets,
so the same ensemble's bias can be compared across tasks.

Trials: ``--trials`` fresh test trials per task (seed base 205000), the same trial
parameters and noise seeds in both settings and for every perturbation, so every
stimulated trial has an unstimulated twin. Dose: ``dose`` × each unit's
within-condition input SD (per step, task × stimulus × own choice) measured at
ceiling on that task's unstimulated test trials in that epoch; the same absolute
current is used in the ~71 % setting, so the two settings differ in state, not in
dose. Choice = hemifield of the network's own response; DV = right-minus-left
projection of the response ring. Rows are per network (the unit of replication).
Writes only results/<out>/ through lib.io.
"""
from __future__ import annotations

import argparse
import json
import time
from .lib.runtime import configure, require_baseline
from .lib.io import ROOT, REPO, write_output, write_json

SEED_BASE = 205000


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default="tm_relu_partial_g100")
    parser.add_argument("--pair", nargs=2, default=["T-maze Vis", "T-maze Aud"])
    parser.add_argument("--draw-tasks", nargs="+", default=None, help="default: the first task of the pair")
    parser.add_argument("--settings", nargs="+", default=["ceiling", "matched"])
    parser.add_argument("--epochs", nargs="+", default=["pre"])
    parser.add_argument("--doses", nargs="+", type=float, default=[1.0, 4.0, 16.0])
    parser.add_argument("--perturbation", choices=["current", "silence"], default="current")
    parser.add_argument("--kinds", nargs="+", default=None)
    parser.add_argument("--draws", type=int, default=20)
    parser.add_argument("--trials", type=int, default=400)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--example-network", type=int, default=0)
    parser.add_argument("--out", default="phase2_pilot")
    args = parser.parse_args()
    configure()
    require_baseline()
    import numpy as np
    import pandas as pd
    import torch
    from multitask_ti_td.train import load_nets, provenance_check
    from .lib.stim import seeded_rng, stimulate_from, within_condition_input_sd, rate_change_fraction
    from .lib.trials import trials, render_inputs, epoch_bounds
    from .lib.readout import behavior
    from .lib.labels import load_stored_labels, load_matched_labels
    from .lib.ensembles import KINDS, draw_ensembles, ensemble_mask
    from .guard import check

    torch.set_num_threads(args.threads)
    torch.set_grad_enabled(False)
    out = args.out
    a, b = args.pair
    draw_tasks = args.draw_tasks or [a]
    kinds = tuple(args.kinds or KINDS)
    doses = [0.0] if args.perturbation == "silence" else args.doses
    summary = {"status": "running", "arguments": vars(args), "seed_base": SEED_BASE}
    t_start = time.perf_counter()
    n_forward, t_forward = 0, 0.0
    try:
        rd = str(REPO / "multitask_ti_td" / "runs" / args.run)
        if not all(r["ok"] for r in provenance_check(rd, device="cpu")):
            raise RuntimeError(f"Checkpoint provenance failed for {args.run}")
        net, bat, cfg, _ = load_nets(rd, device="cpu")
        net.eval()
        K, N = net.K, net.N
        noise_cfg = json.loads((ROOT / f"results/phase1/difficulty_settings_{args.run}.json").read_text())
        labels = {"ceiling": load_stored_labels(args.run, pairs=[(a, b)])[0],
                  "matched": load_matched_labels(args.run, pairs=[(a, b)])[0]}
        ensembles = {}
        for setting in args.settings:
            for dt in draw_tasks:
                E = draw_ensembles(labels[setting], stim_task=dt, kinds=kinds, draws=args.draws)
                E["setting"], E["draw_task"] = setting, dt
                ensembles[(setting, dt)] = E
        table = pd.concat(ensembles.values(), ignore_index=True)
        write_output(f"results/{out}/ensembles.csv", writer=lambda p: table.to_csv(p, index=False))

        rows, examples = [], []
        for ti, task in enumerate((a, b)):
            P = trials(bat, task, args.trials, SEED_BASE + 100 * bat.names.index(task))
            in_seed, rec_seed = SEED_BASE + 10 * ti + 1, SEED_BASE + 10 * ti + 2
            stim_code = np.unique(np.round(P["resp_dir"], 6), return_inverse=True)[1]
            sd_at_ceiling = {}
            for setting in sorted(args.settings, key=lambda s: s != "ceiling"):     # ceiling first
                level = 0.0 if setting == "ceiling" else np.asarray(noise_cfg["tasks"][task]["extra_input_noise"])
                u = render_inputs(net, bat, cfg, P, seed=in_seed, noise=True, extra_input_noise=level)
                with seeded_rng(rec_seed, u.device):
                    R0, Z0 = net(u, noise=True)
                base = behavior(Z0, P)
                for epoch in args.epochs:
                    start, stop = epoch_bounds(P, epoch)
                    if epoch not in sd_at_ceiling:
                        if setting != "ceiling":
                            raise RuntimeError("Dose SDs come from the ceiling setting; include it")
                        codes = stim_code[None] * 2 + base["choice"].astype(int)
                        sd_at_ceiling[epoch] = within_condition_input_sd(net, u, R0, start, stop, codes,
                                                                         noise_seed=rec_seed)
                    sd = sd_at_ceiling[epoch]
                    for dt in draw_tasks:
                        E = ensembles[(setting, dt)]
                        for kind in kinds:
                            for draw in range(args.draws):
                                pick = E[(E.kind == kind) & (E.draw == draw)]
                                if pick.empty:
                                    continue
                                mask = torch.as_tensor(ensemble_mask(pick, K, N, net.seeds), dtype=u.dtype)
                                has = mask.sum(1).numpy() > 0
                                for dose in doses:
                                    t0 = time.perf_counter()
                                    R1, Z1 = stimulate_from(net, u, R0, start, stop, current=dose * sd, mask=mask,
                                                            silence=args.perturbation == "silence",
                                                            noise=True, seed=rec_seed)
                                    t_forward += time.perf_counter() - t0
                                    n_forward += 1
                                    stim = behavior(torch.cat([Z0[:, :, :start], Z1], 2), P)
                                    effect = rate_change_fraction(R0[:, :, start:stop], R1[:, :, :stop - start],
                                                                  base["choice"], 0, stop - start)
                                    sign = {"R": 1.0, "L": -1.0}.get(kind.rpartition("-")[2], np.nan)
                                    for k, s in enumerate(net.seeds):
                                        if not has[k]:
                                            continue
                                        info = pick[pick.seed == s].iloc[0]
                                        target = mask[k].numpy() > 0
                                        dp = float(np.nanmean(stim["choice"][k]) - np.nanmean(base["choice"][k]))
                                        ddv = float(np.nanmean(stim["decision_variable"][k] - base["decision_variable"][k]))
                                        # Ensemble mean rate change over the ensemble's mean |R − L|
                                        # selectivity: a ratio of means, signed toward stimulation.
                                        # (The pilot's per-unit median of signed fractions mixed R and L
                                        # preferences and exploded on near-zero selectivities.)
                                        sel = np.abs(effect["selectivity"][k, target])
                                        frac = (float(effect["rate_change"][k, target].mean() / np.nanmean(sel))
                                                if np.isfinite(sel).any() and np.nanmean(sel) > 0 else np.nan)
                                        rows.append(dict(
                                            run=args.run, task_a=a, task_b=b, setting=setting, draw_task=dt,
                                            stim_task=task, epoch=epoch, perturbation=args.perturbation, dose_sd=dose,
                                            kind=kind, draw=draw, seed=int(s), pref_sign=sign,
                                            mean_index=info.mean_index, frac_in_tail=info.frac_in_tail,
                                            frac_pref_agrees=info.frac_pref_agrees,
                                            p_right_base=float(np.nanmean(base["choice"][k])),
                                            acc_base=float(np.nanmean(base["choice_correct"][k])),
                                            d_p_right=dp, d_dv=ddv, signed_d_p_right=dp * sign, signed_d_dv=ddv * sign,
                                            target_rate_change=float(effect["rate_change"][k, target].mean()),
                                            target_rate_change_over_selectivity=frac, n_trials=int(np.isfinite(base["choice"][k]).sum())))
                                    k = args.example_network
                                    if kind in ("TI-R", "TD-R") and draw == 0 and has[k]:
                                        examples.append(pd.DataFrame(dict(
                                            setting=setting, draw_task=dt, stim_task=task, epoch=epoch, dose_sd=dose,
                                            kind=kind, seed=int(net.seeds[k]), trial=np.arange(len(P["T"])),
                                            truth=base["truth"], choice_base=base["choice"][k], choice_stim=stim["choice"][k],
                                            dv_base=base["decision_variable"][k], dv_stim=stim["decision_variable"][k])))
                                    del R1, Z1
                print(f"{task} / {setting}: {n_forward} stimulated runs, {t_forward / max(n_forward, 1):.3f} s each", flush=True)
                del R0, Z0, u
        result = pd.DataFrame(rows)
        write_output(f"results/{out}/bias.parquet", writer=lambda p: result.to_parquet(p, index=False))
        if examples:
            ex = pd.concat(examples, ignore_index=True)
            write_output(f"results/{out}/example_trials.parquet", writer=lambda p: ex.to_parquet(p, index=False))
        summary.update(status="passed", rows=len(result), stimulated_runs=n_forward,
                       seconds_per_stimulated_run=t_forward / max(n_forward, 1))
    except Exception as exc:
        summary["status"] = "stopped"
        summary["reason"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        summary["elapsed_seconds"] = time.perf_counter() - t_start
        summary["guard_passed"] = check()
        write_json(f"results/{out}/summary.json", summary)
        if not summary["guard_passed"]:
            raise RuntimeError("GUARD FAIL: stop all work; see _guard check artifact.")


if __name__ == "__main__":
    main()
