"""Phase 4: emulate imaging and compute trials needed (PLAN_phase4_2026-10-29.md, hashed first).

Uses the recruitment test trials and ensembles of results/recruitment_v2/<run>/
(TI, random and influence-matched random ensembles, ~71 % setting by default).
Even test trials form the stimulated arm, odd trials the unstimulated arm, so no
arm shares a trial with another. Measurement noise: k × each unit's
within-condition SD, with k recalibrated in this setting to the PPC single-unit
accuracy (primary) and the stored ceiling-calibrated k (sensitivity).
Writes results/phase4/ through lib.io.
"""
from __future__ import annotations

import argparse
import ast
import json
import time
from .lib.runtime import configure, require_baseline
from .lib.io import ROOT, REPO, write_output, write_json

SEED_BASE = 205000                                       # the recruitment test trials
PAIRS = {"tm_relu_partial_g100": ("T-maze Vis", "T-maze Aud"),
         "q1_relu_shared": ("Go Mod1", "Go Mod2"), "q1_softplus_shared": ("Go Mod1", "Go Mod2")}
STORED_K = {"tm_relu_partial_g100": 11.25, "q1_relu_shared": 0.1875, "q1_softplus_shared": 0.84375}
KINDS = ("TI-R", "TI-L", "random-R", "random-L", "matched-random-R", "matched-random-L")
GROUPS = (("TI", "same"), ("TI", "opposite"), ("TD", "same"), ("TD", "opposite"), ("Int", "same"), ("Int", "opposite"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", default=list(PAIRS))
    parser.add_argument("--setting", default="matched")
    parser.add_argument("--doses", nargs="+", type=float, default=[4.0, 16.0])
    parser.add_argument("--draws", type=int, default=10)
    parser.add_argument("--trials", type=int, default=400)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--out", default="phase4")
    args = parser.parse_args()
    configure()
    require_baseline()
    import numpy as np
    import pandas as pd
    import torch
    from multitask_ti_td.tasks import hemifield
    from multitask_ti_td.train import load_nets, provenance_check
    from .lib.stim import seeded_rng, stimulate_from, within_condition_input_sd
    from .lib.trials import trials, render_inputs, epoch_bounds
    from .lib.readout import behavior
    from .lib.labels import load_stored_labels, load_matched_labels
    from .lib.ensembles import ensemble_mask
    from .lib import power as pw
    from .guard import check

    torch.set_num_threads(args.threads)
    torch.set_grad_enabled(False)
    summary = {"status": "running", "arguments": vars(args), "plan": "PLAN_phase4_2026-10-29.md", "runs": {}}
    t0 = time.perf_counter()
    try:
        for run in args.runs:
            a, b = PAIRS[run]
            rd = str(REPO / "multitask_ti_td" / "runs" / run)
            if not all(r["ok"] for r in provenance_check(rd, device="cpu")):
                raise RuntimeError(f"Checkpoint provenance failed for {run}")
            net, bat, cfg, _ = load_nets(rd, device="cpu")
            net.eval()
            K, N = net.K, net.N
            noise_cfg = json.loads((ROOT / f"results/phase1/difficulty_settings_{run}.json").read_text())
            table = (load_matched_labels(run, pairs=[(a, b)]) if args.setting == "matched"
                     else load_stored_labels(run, pairs=[(a, b)]))[0]
            label = np.full((K, N), "inactive", dtype=object)
            group = np.zeros((K, N), bool)
            pref = {a: np.zeros((K, N)), b: np.zeros((K, N))}
            for k, s in enumerate(net.seeds):
                t = table[table.seed == s]
                u_ = t.unit.to_numpy()
                g_ = t.group.astype(bool).to_numpy()
                label[k, u_] = np.where(g_, t.label, "non-choice")
                group[k, u_] = g_
                pref[a][k, u_], pref[b][k, u_] = np.nan_to_num(np.sign(t.d1)), np.nan_to_num(np.sign(t.d2))
            E = pd.read_csv(ROOT / f"results/recruitment_v2/{run}/ensembles.csv")
            E = E[(E.setting == args.setting) & E.kind.isin(KINDS) & (E.draw >= 0) & (E.draw < args.draws)].copy()
            E["units"] = E.units.map(ast.literal_eval)

            data = {}
            for ti, task in enumerate((a, b)):
                P = trials(bat, task, args.trials, SEED_BASE + 100 * bat.names.index(task))
                in_seed, rec_seed = SEED_BASE + 10 * ti + 1, SEED_BASE + 10 * ti + 2
                start, stop = epoch_bounds(P, "pre")
                stim_code = np.unique(np.round(P["resp_dir"], 6), return_inverse=True)[1]
                u_c = render_inputs(net, bat, cfg, P, seed=in_seed, noise=True)
                with seeded_rng(rec_seed, u_c.device):
                    Rc, Zc = net(u_c, noise=True)
                dose_sd = within_condition_input_sd(net, u_c, Rc, start, stop,
                                                    stim_code[None] * 2 + behavior(Zc, P)["choice"].astype(int),
                                                    noise_seed=rec_seed)
                del Rc, Zc, u_c
                level = 0.0 if args.setting == "ceiling" else np.asarray(noise_cfg["tasks"][task]["extra_input_noise"])
                u = render_inputs(net, bat, cfg, P, seed=in_seed, noise=True, extra_input_noise=level)
                with seeded_rng(rec_seed, u.device):
                    R0, Z0 = net(u, noise=True)
                base = behavior(Z0, P)
                W0 = R0[:, :, start:stop].mean(2).numpy()
                choice = base["choice"].astype(int)
                data[task] = dict(P=P, u=u, R0=R0, Z0=Z0, W0=W0, choice=choice, start=start, stop=stop,
                                  rec_seed=rec_seed, dose_sd=dose_sd, side=hemifield(np.asarray(P["resp_dir"])),
                                  sd0=pw.within_sd(W0, stim_code[None] * 2 + choice),
                                  active=W0.mean(1) > 1e-4)
            units_for_k = group & data[a]["active"]
            k_cal, acc_cal = pw.calibrate_k({t: d["W0"] for t, d in data.items()},
                                            {t: d["choice"] for t, d in data.items()},
                                            {t: d["sd0"] for t, d in data.items()}, units_for_k)
            k_values = {"recalibrated": k_cal, "stored": STORED_K[run]}
            summary["runs"][run] = {"k_recalibrated": k_cal, "within_at_k": acc_cal, "k_stored": STORED_K[run],
                                    "within_at_k0": pw.mean_within_accuracy(
                                        {t: d["W0"] for t, d in data.items()}, {t: d["choice"] for t, d in data.items()},
                                        {t: d["sd0"] for t, d in data.items()}, units_for_k, 0.0)}
            print(f"{run}: k recalibrated {k_cal:.3f} (within {acc_cal:.3f}); stored {STORED_K[run]}", flush=True)

            rows = []
            even, odd = np.arange(args.trials) % 2 == 0, np.arange(args.trials) % 2 == 1
            for ti, task in enumerate((a, b)):
                d = data[task]
                nB = int(odd.sum())
                for k_type, k_val in k_values.items():
                    rng0 = np.random.default_rng([ti, 0, int(k_val * 1000)])
                    M0 = pw.measure(d["W0"], d["sd0"], k_val, rng0)
                    side_choice = d["side"][None] * 2 + d["choice"]
                    s_unit = pw.within_sd(M0[:, odd], side_choice[:, odd])          # unstimulated-arm SD per unit
                    with np.errstate(invalid="ignore", divide="ignore"):
                        Z0n = M0 / s_unit[:, None, :]
                    d[f"Z0_{k_type}"] = Z0n
                    d[f"s_{k_type}"] = s_unit
                signals = {}
                for (kind, draw), pick in E.groupby(["kind", "draw"]):
                    mask = ensemble_mask(pick, K, N, net.seeds)
                    sign_draw = 1 if kind.endswith("-R") else -1
                    agree = pick.set_index("seed").frac_pref_agrees.reindex(net.seeds).to_numpy() >= 0.5
                    ens_sign = np.where((task == a) | agree, sign_draw, -sign_draw)            # per network
                    for dose in args.doses:
                        R1, Z1 = stimulate_from(net, d["u"], d["R0"], d["start"], d["stop"],
                                                current=dose * d["dose_sd"],
                                                mask=torch.as_tensor(mask, dtype=d["u"].dtype), noise=True,
                                                seed=d["rec_seed"])
                        W1 = R1[:, :, :d["stop"] - d["start"]].mean(2).numpy()
                        stim = behavior(torch.cat([d["Z0"][:, :, :d["start"]], Z1], 2), d["P"])
                        del R1, Z1
                        for k_type, k_val in k_values.items():
                            rng1 = np.random.default_rng([ti, 1, int(k_val * 1000), KINDS.index(kind), draw, int(dose)])
                            Z1n = pw.measure(W1, d["sd0"], k_val, rng1) / d[f"s_{k_type}"][:, None, :]
                            for (lab, rel) in GROUPS:
                                own = pref[task]
                                rel_ok = (own * ens_sign[:, None] > 0) if rel == "same" else (own * ens_sign[:, None] < 0)
                                gmask = (label == lab) & rel_ok & d["active"] & (mask == 0)
                                signals[(kind, draw, dose, k_type, lab, rel)] = (
                                    pw.group_signal(Z1n, gmask), pw.group_signal(d[f"Z0_{k_type}"], gmask), gmask.sum(1),
                                    mask.sum(1) > 0)
                        choice_toward = np.where(ens_sign[:, None] > 0, stim["choice"], 1 - stim["choice"])
                        signals[(kind, draw, dose, "behaviour")] = (choice_toward, mask.sum(1) > 0)
                # per-network effects
                for (kind, draw, dose, k_type, lab, rel), (g1, g0, n_units, has) in [
                        (key, v) for key, v in signals.items() if len(key) == 6]:
                    mu, vA, vB = pw.arm_effect(g1[:, even], g0[:, odd], d["side"][even], d["side"][odd])
                    for k, s in enumerate(net.seeds):
                        if not has[k]:
                            continue
                        rows.append(dict(run=run, setting=args.setting, stim_task=task, dose_sd=dose, k_type=k_type,
                                         k=k_values[k_type], contrast=f"{lab}-{rel}", kind=kind, draw=draw, seed=int(s),
                                         mu=mu[k], var_stim=vA[k], var_control=vB[k], n_units=int(n_units[k])))
                # specificity: TI-stimulated arm (even) vs control-stimulated arm (odd)
                for control in ("random", "matched-random"):
                    for side_ in ("R", "L"):
                        for draw in range(args.draws):
                            for dose in args.doses:
                                for k_type in k_values:
                                    ti_key, c_key = (f"TI-{side_}", draw, dose, k_type), (f"{control}-{side_}", draw, dose, k_type)
                                    if (*ti_key, "TI", "same") not in signals or (*c_key, "TI", "same") not in signals:
                                        continue
                                    D_ti = signals[(*ti_key, "TI", "same")][0] - signals[(*ti_key, "TD", "same")][0]
                                    D_c = signals[(*c_key, "TI", "same")][0] - signals[(*c_key, "TD", "same")][0]
                                    mu, vA, vB = pw.arm_effect(D_ti[:, even], D_c[:, odd], d["side"][even], d["side"][odd])
                                    has_c = E[(E.kind == f"{control}-{side_}") & (E.draw == draw)].seed.to_numpy()
                                    for k, s in enumerate(net.seeds):
                                        if s not in has_c:
                                            continue
                                        rows.append(dict(run=run, setting=args.setting, stim_task=task, dose_sd=dose,
                                                         k_type=k_type, k=k_values[k_type],
                                                         contrast=f"specificity vs {control}", kind=f"TI-{side_}",
                                                         draw=draw, seed=int(s), mu=mu[k], var_stim=vA[k],
                                                         var_control=vB[k], n_units=np.nan))
                                ti_b, c_b = (f"TI-{side_}", draw, dose, "behaviour"), (f"matched-random-{side_}", draw, dose, "behaviour")
                                if control == "matched-random" and ti_b in signals and c_b in signals:
                                    ct, has_t = signals[ti_b]
                                    cc, has_cc = signals[c_b]
                                    for k, s in enumerate(net.seeds):
                                        if has_t[k] and has_cc[k]:
                                            rows.append(dict(run=run, setting=args.setting, stim_task=task, dose_sd=dose,
                                                             k_type="behaviour", k=np.nan,
                                                             contrast="choice toward preference: TI vs matched-random",
                                                             kind=f"TI-{side_}", draw=draw, seed=int(s),
                                                             p_stim=float(ct[k, even].mean()), p_control=float(cc[k, odd].mean())))
                print(f"{run} / {task}: {len(signals)} signal sets, {time.perf_counter() - t0:.0f} s", flush=True)
                for key in [k_ for k_ in d if k_.startswith(("Z0_", "u", "R0", "Z0"))]:
                    d.pop(key, None)
            res = pd.DataFrame(rows)
            write_output(f"results/{args.out}/{run}.parquet", writer=lambda p: res.to_parquet(p, index=False))
        summary["status"] = "passed"
    except Exception as exc:
        summary["status"] = "stopped"
        summary["reason"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        summary["elapsed_seconds"] = time.perf_counter() - t0
        summary["guard_passed"] = check()
        write_json(f"results/{args.out}/summary.json", summary)
        if not summary["guard_passed"]:
            raise RuntimeError("GUARD FAIL: stop all work; see _guard check artifact.")


if __name__ == "__main__":
    main()
