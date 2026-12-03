"""Recruitment pilot: how non-targeted units respond to exciting a 10-unit ensemble.

Design and hypotheses: HYPOTHESES_recruitment_2026-10-29.md (hashed before this
ran). Ensembles come from lib/ensembles.py (drawn by preference in the draw
task) and are excited in each task on that task's Phase 2 test trials
(seed base 205000); every stimulated trial has an unstimulated twin, so each
response is a paired, causal difference. Dose = ``dose`` × the within-condition
input SD measured at ceiling (as in run_phase2.py).

Per (setting, stimulated task, kind, draw, dose, network, non-targeted unit):
  dz_during / dz_after   mean rate change over trials, during the pulse and in the
                         100 ms after it, divided by the unit's within-condition SD
                         of window-mean rate on unstimulated trials;
  w_from                 summed direct recurrent weight from the ensemble;
  noise_corr             correlation over unstimulated trials between the unit's
                         and the ensemble's window-mean rate after removing
                         task x stimulus x own-choice means;
  responder label and preference in both tasks (labels of that setting).
Per ensemble: the change in P(right) and the summed |rate change| over all
non-targeted units (empirical network influence, for later matching).
Writes only results/<out>/ through lib.io.
"""
from __future__ import annotations

import argparse
import json
import time
from .lib.runtime import configure, require_baseline
from .lib.io import ROOT, REPO, write_output, write_json

SEED_BASE = 205000
AFTER_STEPS = 5                                   # 100 ms at dt = 20 ms


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default="tm_relu_partial_g100")
    parser.add_argument("--pair", nargs=2, default=["T-maze Vis", "T-maze Aud"])
    parser.add_argument("--draw-task", default=None, help="default: the first task of the pair")
    parser.add_argument("--settings", nargs="+", default=["ceiling", "matched"])
    parser.add_argument("--epoch", default="pre")
    parser.add_argument("--doses", nargs="+", type=float, default=[4.0, 16.0])
    parser.add_argument("--kinds", nargs="+",
                        default=["TI-R", "TI-L", "TD-R", "TD-L", "Int-R", "Int-L", "random-R", "random-L"])
    parser.add_argument("--draws", type=int, default=10)
    parser.add_argument("--trials", type=int, default=400)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--out", default="recruitment_pilot")
    parser.add_argument("--extra-ensembles", default=None,
                        help="CSV of extra ensembles (e.g. influence-matched controls) with setting/kind/draw/seed/units")
    args = parser.parse_args()
    known = {f"{b}-{s}" for b in ("TI", "TD", "Int", "random", "matched-random", "matched-TD") for s in ("R", "L")}
    if unknown := [k for k in args.kinds if k not in known]:
        raise SystemExit(f"Unknown ensemble kinds: {unknown}")
    if any(k.startswith("matched-") for k in args.kinds) and not args.extra_ensembles:
        raise SystemExit("matched-* kinds need --extra-ensembles")
    configure()
    require_baseline()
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
    draw_task = args.draw_task or a
    summary = {"status": "running", "arguments": vars(args), "seed_base": SEED_BASE,
               "hypotheses": "HYPOTHESES_recruitment_2026-10-29.md"}
    t_start = time.perf_counter()
    n_runs = 0
    try:
        rd = str(REPO / "multitask_ti_td" / "runs" / args.run)
        if not all(r["ok"] for r in provenance_check(rd, device="cpu")):
            raise RuntimeError(f"Checkpoint provenance failed for {args.run}")
        net, bat, cfg, _ = load_nets(rd, device="cpu")
        net.eval()
        K, N = net.K, net.N
        W = net.W_rec.detach().numpy()                                   # K x target x source
        noise_cfg = json.loads((ROOT / f"results/phase1/difficulty_settings_{args.run}.json").read_text())
        tables = {"ceiling": load_stored_labels(args.run, pairs=[(a, b)])[0],
                  "matched": load_matched_labels(args.run, pairs=[(a, b)])[0]}

        def unit_info(table):
            """K x N arrays: label ('inactive' where absent), preference (+1 R / -1 L / 0) in each task."""
            label = np.full((K, N), "inactive", dtype=object)
            pref = {a: np.zeros((K, N)), b: np.zeros((K, N))}
            flip = table.task_a.iloc[0] != a
            for k, s in enumerate(net.seeds):
                t = table[table.seed == s]
                units = t.unit.to_numpy()
                label[k, units] = np.where(t.group.astype(bool), t.label, "non-choice")
                da, db = (t.d2, t.d1) if flip else (t.d1, t.d2)
                pref[a][k, units] = np.nan_to_num(np.sign(da))
                pref[b][k, units] = np.nan_to_num(np.sign(db))
            return label, pref

        info = {s: unit_info(tables[s]) for s in args.settings}
        ensembles = {}
        base_kinds = tuple(k for k in args.kinds if not k.startswith("matched-"))
        extra = None
        if args.extra_ensembles:
            import ast
            extra = pd.read_csv(ROOT / args.extra_ensembles)
            extra = extra[extra.draw >= 0].copy()
            extra["units"] = extra.units.map(ast.literal_eval)
        for s in args.settings:
            E = draw_ensembles(tables[s], stim_task=draw_task, kinds=base_kinds, draws=args.draws)
            E["setting"] = s
            if extra is not None:
                E = pd.concat([E, extra[(extra.setting == s) & extra.kind.isin(args.kinds)]], ignore_index=True)
            ensembles[s] = E
        all_e = pd.concat(ensembles.values(), ignore_index=True)
        write_output(f"results/{args.out}/ensembles.csv", writer=lambda p: all_e.to_csv(p, index=False))

        unit_rows, ens_rows = [], []
        for ti, task in enumerate((a, b)):
            P = trials(bat, task, args.trials, SEED_BASE + 100 * bat.names.index(task))
            in_seed, rec_seed = SEED_BASE + 10 * ti + 1, SEED_BASE + 10 * ti + 2
            stim_code = np.unique(np.round(P["resp_dir"], 6), return_inverse=True)[1]
            start, stop = epoch_bounds(P, args.epoch)
            after = (stop, min(stop + AFTER_STEPS, int(np.min(P["T"]))))
            dose_sd = None
            for setting in sorted(args.settings, key=lambda s: s != "ceiling"):
                level = 0.0 if setting == "ceiling" else np.asarray(noise_cfg["tasks"][task]["extra_input_noise"])
                u = render_inputs(net, bat, cfg, P, seed=in_seed, noise=True, extra_input_noise=level)
                with seeded_rng(rec_seed, u.device):
                    R0, Z0 = net(u, noise=True)
                base = behavior(Z0, P)
                codes = stim_code[None] * 2 + base["choice"].astype(int)
                if dose_sd is None:
                    if setting != "ceiling":
                        raise RuntimeError("Dose SDs come from the ceiling setting; include it")
                    dose_sd = within_condition_input_sd(net, u, R0, start, stop, codes, noise_seed=rec_seed)
                R0n = R0.numpy()
                win = {"during": R0n[:, :, start:stop].mean(2), "after": R0n[:, :, after[0]:after[1]].mean(2)}
                resid, sd = {}, {}
                for w, X in win.items():                                 # K x B x N window means
                    res = np.empty_like(X)
                    for k in range(K):
                        for c in np.unique(codes[k]):
                            m = codes[k] == c
                            res[k, m] = X[k, m] - X[k, m].mean(0)
                    resid[w] = res
                    with np.errstate(invalid="ignore", divide="ignore"):
                        sd[w] = np.where(res.std(1) > 1e-6, res.std(1), np.nan)
                active = R0n[:, :, start:stop].mean((1, 2)) > 1e-4
                label, pref = info[setting]
                E = ensembles[setting]
                for kind in args.kinds:
                    for draw in range(args.draws):
                        pick = E[(E.kind == kind) & (E.draw == draw)]
                        if pick.empty:
                            continue
                        mask_np = ensemble_mask(pick, K, N, net.seeds)
                        mask = torch.as_tensor(mask_np, dtype=u.dtype)
                        has = mask_np.sum(1) > 0
                        S = [np.flatnonzero(mask_np[k]) for k in range(K)]
                        w_from = np.stack([W[k][:, S[k]].sum(1) if has[k] else np.zeros(N) for k in range(K)])
                        ens_resid = np.stack([resid["during"][k][:, S[k]].mean(1) if has[k] else np.zeros(len(P["T"]))
                                              for k in range(K)])                       # K x B
                        x = resid["during"] - resid["during"].mean(1, keepdims=True)
                        e = ens_resid - ens_resid.mean(1, keepdims=True)
                        with np.errstate(invalid="ignore", divide="ignore"):
                            ncorr = (x * e[:, :, None]).sum(1) / np.sqrt((x ** 2).sum(1) * (e ** 2).sum(1)[:, None])
                        for dose in args.doses:
                            R1, Z1 = stimulate_from(net, u, R0, start, stop, current=dose * dose_sd, mask=mask,
                                                    noise=True, seed=rec_seed)
                            n_runs += 1
                            R1n = R1.numpy()
                            stim = behavior(torch.cat([Z0[:, :, :start], Z1], 2), P)
                            d_during = (R1n[:, :, :stop - start].mean(2) - win["during"]).mean(1)
                            d_after = (R1n[:, :, after[0] - start:after[1] - start].mean(2) - win["after"]).mean(1)
                            for k, s in enumerate(net.seeds):
                                if not has[k]:
                                    continue
                                keep = np.ones(N, bool)
                                keep[S[k]] = False
                                ens_rows.append(dict(
                                    setting=setting, stim_task=task, kind=kind, draw=draw, dose_sd=dose, seed=int(s),
                                    d_p_right=float(np.nanmean(stim["choice"][k]) - np.nanmean(base["choice"][k])),
                                    influence_abs_rate=float(np.abs(d_during[k, keep & active[k]]).sum()),
                                    target_rate_change=float(d_during[k, S[k]].mean())))
                                idx = np.flatnonzero(keep)
                                unit_rows.append(pd.DataFrame(dict(
                                    setting=setting, stim_task=task, kind=kind, draw=draw, dose_sd=dose, seed=int(s),
                                    unit=idx.astype(np.int16), label=label[k, idx], active=active[k, idx],
                                    pref_vis=pref[a][k, idx].astype(np.int8), pref_aud=pref[b][k, idx].astype(np.int8),
                                    d_during=d_during[k, idx].astype(np.float32),
                                    dz_during=(d_during[k, idx] / sd["during"][k, idx]).astype(np.float32),
                                    dz_after=(d_after[k, idx] / sd["after"][k, idx]).astype(np.float32),
                                    sd_during=sd["during"][k, idx].astype(np.float32),
                                    d_after=d_after[k, idx].astype(np.float32),
                                    w_from=w_from[k, idx].astype(np.float32),
                                    noise_corr=ncorr[k, idx].astype(np.float32),
                                    base_rate=win["during"][k, :, idx].mean(1).astype(np.float32))))
                            del R1, Z1, R1n
                print(f"{task} / {setting}: {n_runs} stimulated runs, {time.perf_counter() - t_start:.0f} s", flush=True)
                del R0, Z0, R0n, u
        if not unit_rows:
            raise RuntimeError("No stimulated runs: check --kinds and the ensemble tables")
        units = pd.concat(unit_rows, ignore_index=True)
        for col in ("setting", "stim_task", "kind", "label"):
            units[col] = units[col].astype("category")
        write_output(f"results/{args.out}/responses.parquet", writer=lambda p: units.to_parquet(p, index=False))
        ens = pd.DataFrame(ens_rows)
        write_output(f"results/{args.out}/ensembles_effects.csv", writer=lambda p: ens.to_csv(p, index=False))
        summary.update(status="passed", unit_rows=len(units), stimulated_runs=n_runs)
    except Exception as exc:
        summary["status"] = "stopped"
        summary["reason"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        summary["elapsed_seconds"] = time.perf_counter() - t_start
        summary["guard_passed"] = check()
        write_json(f"results/{args.out}/summary.json", summary)
        if not summary["guard_passed"]:
            raise RuntimeError("GUARD FAIL: stop all work; see _guard check artifact.")


if __name__ == "__main__":
    main()
