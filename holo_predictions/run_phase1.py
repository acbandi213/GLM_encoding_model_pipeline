"""Phase 1 validation only. Never trains, writes checkpoints, or runs paper panels.

Use Python -B; caches are redirected before numerical/project imports. Stop at
Gate 0. All persisted artifacts pass through lib.io.write_output.
"""
from __future__ import annotations

import argparse
import json
import platform
import time
from .lib.runtime import configure, require_baseline
from .lib.io import ROOT, REPO, write_output, write_json


def save_table(name, table):
    write_output(f"results/phase1/{name}.csv", writer=lambda path: table.to_csv(path, index=False))


def log(message):
    print(message, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["checks", "difficulty", "all"], default="all")
    parser.add_argument("--runs", nargs="+", default=["q1_relu_shared", "q1_softplus_shared", "tm_relu_partial_g100"])
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--chain-trials", type=int, default=200)
    parser.add_argument("--calibration-trials", type=int, default=512)
    parser.add_argument("--validation-trials", type=int, default=1024)
    parser.add_argument("--label-trials", type=int, default=480)
    parser.add_argument("--dose-trials", type=int, default=240)
    parser.add_argument("--difficulty-mode", choices=["noise", "contrast"], default="noise")
    args = parser.parse_args()
    # Noise-mode outputs keep their original names; other modes get a suffix.
    tag = "" if args.difficulty_mode == "noise" else f"_{args.difficulty_mode}"
    configure()
    require_baseline()
    import numpy as np
    import pandas as pd
    import torch
    # Audited read-only functions; see SOURCE_AUDIT.md.
    from multitask_ti_td.train import load_nets, provenance_check, eval_set, run_trials, perf_by_task
    from .lib.stim import chained_forward, state_dict_hash, total_input_sd, within_condition_input_sd, rate_change_fraction
    from .lib.trials import trials, render_inputs, epoch_bounds
    from .lib.readout import behavior, window_rates
    from .lib.labels import load_stored_labels, compute_pair_indices, compare_to_stored, primary_window
    from .guard import check

    torch.set_num_threads(args.threads)
    torch.set_grad_enabled(False)
    grid = json.loads((ROOT / "default_grid.json").read_text())
    summary = {"status": "running", "stage": args.stage, "arguments": vars(args), "runs": {},
               "environment": {"python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__,
                               "device": "cpu", "threads": args.threads, "mps_available": torch.backends.mps.is_available()},
               "phase_scope": "Phase 1 only; no scientific perturbation predictions before Gate 0"}
    start = time.perf_counter()
    def checkpoint():
        summary["elapsed_seconds"] = time.perf_counter() - start
        write_json(f"results/phase1/summary_{args.stage}{tag}.json", summary)
    def ensure_provenance(run):
        log(f"{run}: checking checkpoint provenance on CPU")
        rows = provenance_check(str(REPO / "multitask_ti_td" / "runs" / run), device="cpu")
        save_table(f"provenance_{run}", pd.DataFrame(rows))
        if not all(row["ok"] for row in rows):
            raise RuntimeError(f"Checkpoint provenance failed for {run}; no simulations of that run permitted.")
        return rows

    try:
        for run in args.runs:
            details = summary["runs"][run] = {}
            details["provenance"] = ensure_provenance(run)
            rd = str(REPO / "multitask_ti_td" / "runs" / run)
            net, bat, cfg, _ = load_nets(rd, device="cpu")
            net.eval()
            original_hash = state_dict_hash(net)
            if args.stage in ("checks", "all"):
                # A two-task, one-network timing pilot precedes the validation grid.
                pilot_net = net.extract(0)
                t0 = time.perf_counter()
                pilot_rows = []
                for j, task in enumerate(grid["phase1_pairs"][run][0]):
                    P = trials(bat, task, 200, 190000 + j)
                    u = render_inputs(pilot_net, bat, cfg, P, seed=190100+j, noise=False)
                    onset, offset = epoch_bounds(P, "pre")
                    R0, Z0 = pilot_net(u, noise=False)
                    R1, Z1 = chained_forward(pilot_net, u, onset, offset, noise=False)
                    pilot_rows.append({"task": task, "rate_max_abs_error": float((R0-R1).abs().max()),
                                       "output_max_abs_error": float((Z0-Z1).abs().max())})
                details["pilot"] = {"seconds": time.perf_counter()-t0, "trials_per_task": 200, "networks": 1, "rows": pilot_rows}
                log(f"{run}: one-pair/one-network pilot {details['pilot']['seconds']:.2f} s")
                chain_rows = []
                for j, task in enumerate(bat.names):
                    # Include no-go trials: chaining must cover every task's inputs.
                    P = trials(bat, task, args.chain_trials, 191000+j, respond_only=False)
                    u = render_inputs(net, bat, cfg, P, seed=191100+j, noise=False)
                    onset, offset = u.shape[2]//3, 2*u.shape[2]//3
                    R0, Z0 = net(u, noise=False)
                    R1, Z1 = chained_forward(net, u, onset, offset, noise=False)
                    er = (R0-R1).abs().amax(dim=(1,2,3)).cpu().numpy()
                    ez = (Z0-Z1).abs().amax(dim=(1,2,3)).cpu().numpy()
                    for k, seed in enumerate(net.seeds):
                        chain_rows.append(dict(run=run, seed=seed, task=task, n=args.chain_trials,
                                               rate_max_abs_error=float(er[k]), output_max_abs_error=float(ez[k]),
                                               passed=bool(max(er[k],ez[k]) < 1e-5)))
                    del R0, R1, Z0, Z1, u
                    if not chain_rows[-1]["passed"] or max(er.max(), ez.max()) >= 1e-5:
                        save_table(f"chaining_{run}", pd.DataFrame(chain_rows))
                        raise RuntimeError(f"Chaining tolerance failed: {run}, {task}")
                    log(f"{run}: chaining {j+1}/{len(bat.names)} {task}, max rate error {er.max():.3g}")
                chains = pd.DataFrame(chain_rows)
                save_table(f"chaining_{run}", chains)
                details["chaining"] = {"passed": bool(chains.passed.all() and args.chain_trials>=200),
                                       "network_task_rows": len(chains), "max_rate_error": float(chains.rate_max_abs_error.max()),
                                       "max_output_error": float(chains.output_max_abs_error.max())}

                # The stored reference (phase0.run) used eval_set(n=200, seed=777) with
                # unseeded noise. Reuse the same trials so only the noise differs. One
                # network-task row has a binomial SE of up to ~0.05 on 200 trials, so the
                # 0.03 stop rule applies to each task's mean over networks; rows are
                # reported with z = difference / SE for inspection.
                E = eval_set(bat, 200, seed=777, test=False)
                torch.manual_seed(192000)
                Z, _ = run_trials(net, bat, E, "cpu", noise=True, keep_rates=False, sigma_in=cfg["sigma_in"], chunk=200)
                pt, ok = perf_by_task(Z, E, bat.n_rules)
                reference = pd.read_csv(REPO / "multitask_ti_td" / "results" / "phase0" / run / "perf.csv")
                measured = pd.DataFrame([dict(seed=s,task=t,perf=pt[k,j],n=200) for k,s in enumerate(net.seeds) for j,t in enumerate(bat.names)])
                perf = measured.merge(reference.rename(columns={"perf":"reference_perf"}), on=["seed","task"], validate="one_to_one")
                perf["difference"] = perf.perf-perf.reference_perf
                perf["sampling_se"] = np.sqrt(perf.perf*(1-perf.perf)/200+perf.reference_perf*(1-perf.reference_perf)/200)
                with np.errstate(divide="ignore", invalid="ignore"):
                    perf["z"] = np.where(perf.sampling_se > 0, perf.difference/perf.sampling_se, np.nan)
                perf["row_over_003"] = perf.difference.abs()>0.03000001
                save_table(f"performance_{run}", perf)
                task_means = perf.groupby("task",as_index=False)[["perf","reference_perf","difference"]].mean()
                task_means["over_003"] = task_means.difference.abs()>0.03000001
                save_table(f"performance_task_means_{run}", task_means)
                details["performance"] = {"trials": "eval_set(n=200, seed=777), as stored; noise differs",
                                          "stop_rule": "|task mean over networks difference| > 0.03",
                                          "max_abs_difference":float(perf.difference.abs().max()),
                                          "max_abs_task_mean_difference":float(task_means.difference.abs().max()),
                                          "rows_over_003":int(perf.row_over_003.sum()),
                                          "rows_abs_z_over_3":int((perf.z.abs()>3).sum()),
                                          "tasks_over_003":task_means.loc[task_means.over_003,"task"].tolist(),
                                          "passed":bool(not task_means.over_003.any())}
                checkpoint()
                if task_means.over_003.any():
                    raise RuntimeError(f"{run}: task-mean performance differs by > 0.03 on {details['performance']['tasks_over_003']}. Stop for explanation; see performance_task_means_{run}.csv.")

                # Dose units (check 4), ceiling setting, decision window of the headline
                # pair's first task. Two per-unit SD definitions are compared:
                #   across = SD over all trials of the window-mean total input (includes tuning);
                #   within = per-step SD around the stimulus x own-choice cell mean.
                # A 10-unit group of each stored label is pulsed on its own; only the
                # targeted units are read (no behaviour or network results before Gate 0).
                # The same pulses, plus -1 SD and silencing, test that originals stay intact.
                pair = grid["phase1_pairs"][run][0]
                P = trials(bat, pair[0], args.dose_trials, 193000)
                u = render_inputs(net, bat, cfg, P, seed=193001, noise=True)
                onset, offset = epoch_bounds(P,"pre")
                torch.manual_seed(193002)
                R0,Z0 = net(u,noise=True)
                choice0 = behavior(Z0,P)["choice"]
                stim_code = np.unique(np.round(P["resp_dir"],6), return_inverse=True)[1]
                codes = stim_code[None]*2 + choice0.astype(int)
                sds = {"across": total_input_sd(net,u,R0,onset,offset,noise_seed=193002),
                       "within": within_condition_input_sd(net,u,R0,onset,offset,codes,noise_seed=193002)}
                stored,_ = load_stored_labels(run, pairs=[pair])
                label_of = {(int(s),int(n)):l for s,n,l in zip(stored.seed,stored.unit,stored.label)}
                unit_rows = [dict(run=run,task=pair[0],seed=s,unit=n,label=label_of[(int(s),n)],
                                  sd_across=float(sds["across"][k,n]),sd_within=float(sds["within"][k,n]))
                             for k,s in enumerate(net.seeds) for n in range(net.N) if (int(s),n) in label_of]
                units_sd = pd.DataFrame(unit_rows)
                units_sd["ratio_across_within"] = units_sd.sd_across/units_sd.sd_within
                save_table(f"dose_sd_units_{run}", units_sd)
                rng = np.random.default_rng(193003)
                groups = {}
                for k,s in enumerate(net.seeds):
                    for kind in ["TI","Int","TD","non-choice"]:
                        pool = [n for n in range(net.N) if label_of.get((int(s),n)) == kind]
                        groups[(k,kind)] = np.sort(rng.choice(pool,min(10,len(pool)),replace=False)) if pool else np.array([],int)
                dose_rows=[]
                for kind in ["TI","Int","TD","non-choice"]:
                    mask = torch.zeros(net.K,net.N)
                    for k in range(net.K):
                        mask[k,groups[(k,kind)]] = 1
                    for definition,dose in [("across",1.),("within",1.),("within",-1.),("silence",0.)]:
                        current = 0. if definition=="silence" else dose*sds[definition]
                        R1,_=chained_forward(net,u,onset,offset,current=current,mask=mask,silence=(definition=="silence"),noise=True,seed=193002)
                        effects=rate_change_fraction(R0,R1,choice0,onset,offset)
                        for k,s in enumerate(net.seeds):
                            for unit in groups[(k,kind)]:
                                def value(key):
                                    x=float(effects[key][k,unit]); return x if np.isfinite(x) else None
                                dose_rows.append(dict(run=run,task=pair[0],seed=s,unit=int(unit),label=kind,definition=definition,dose_sd=dose,
                                                      sd_across=float(sds["across"][k,unit]),sd_within=float(sds["within"][k,unit]),
                                                      current=0. if definition=="silence" else float(dose*sds[definition][k,unit]),
                                                      rate_change=value("rate_change"),choice_selectivity=value("selectivity"),
                                                      selectivity_fraction=value("fraction")))
                        del R1
                doses = pd.DataFrame(dose_rows)
                save_table(f"dose_units_{run}",doses)
                plus = doses[doses.dose_sd==1.].assign(abs_fraction=lambda d: d.selectivity_fraction.abs())
                summary_sd = (units_sd.groupby("label")[["sd_across","sd_within","ratio_across_within"]].median()
                              .join(units_sd.groupby("label").size().rename("n_units"))
                              .join(plus.pivot_table(index="label",columns="definition",values=["current","rate_change","abs_fraction"],aggfunc="median")
                                    .pipe(lambda t: t.set_axis([f"{a}_{b}_1sd" for a,b in t.columns],axis=1))))
                save_table(f"dose_summary_{run}",summary_sd.reset_index())
                details["dose_units"] = {"task":pair[0],"epoch":"pre","trials":int(len(P["T"])),
                                         "median_by_label":json.loads(summary_sd.reset_index().to_json(orient="records"))}
                fresh,_,_,_=load_nets(rd,device="cpu")
                hashes={"before":original_hash,"after":state_dict_hash(net),"fresh_load":state_dict_hash(fresh)}
                details["originals_untouched"]={**hashes,"passed":len(set(hashes.values()))==1}
                if not details["originals_untouched"]["passed"]:
                    raise RuntimeError("Original network changed in memory")
                del fresh,R0,Z0,u
            if args.stage in ("difficulty", "all"):
                if args.stage == "difficulty":
                    # The checks pass either alone or within a previous 'all' run.
                    priors=[json.loads(p.read_text()) for p in (ROOT/"results/phase1").glob("summary_*.json")
                            if p.stem in ("summary_checks","summary_all")]
                    if not any(p.get("status")=="passed" and run in p.get("runs",{}) for p in priors):
                        raise RuntimeError("Complete/explain all Phase 1 checks before difficulty calibration.")
                from .lib.difficulty import calibrate_and_validate, label_features
                pairs=grid["phase1_pairs"][run]
                tasks=list(dict.fromkeys(t for pair in pairs for t in pair))
                settings,calibration,validation=calibrate_and_validate(net,bat,cfg,tasks,mode=args.difficulty_mode,n_cal=args.calibration_trials,n_valid=args.validation_trials)
                save_table(f"calibration_{run}{tag}",calibration)
                save_table(f"difficulty_validation_{run}{tag}",validation)
                write_json(f"results/phase1/difficulty_settings_{run}{tag}.json",settings)
                stored,meta=load_stored_labels(run,pairs=pairs)
                write_json(f"results/phase1/label_metadata_{run}.json",meta)
                fresh_tables=[]; comparisons=[]
                for setting in ["ceiling","matched"]:
                    features=label_features(net,bat,cfg,tasks,settings if setting=="matched" else None,n=args.label_trials)
                    for a,b in pairs:
                        window=primary_window(a,b)
                        fresh=compute_pair_indices(features[a][window],features[b][window],features[a]["choice"],features[b]["choice"],task_a=a,task_b=b,seeds=net.seeds,run=run,window=window)
                        comparison=compare_to_stored(fresh,stored)
                        fresh["difficulty"]=setting; comparison["difficulty"]=setting
                        fresh_tables.append(fresh); comparisons.append(comparison)
                save_table(f"label_indices_{run}{tag}",pd.concat(fresh_tables,ignore_index=True))
                save_table(f"label_agreement_{run}{tag}",pd.concat(comparisons,ignore_index=True))
                details["difficulty"]={"mode":args.difficulty_mode,"tasks":tasks,"validation_rows":len(validation),"label_trials_per_task":args.label_trials}
            checkpoint()
        summary["status"]="passed"
    except Exception as exc:
        summary["status"]="stopped"
        summary["reason"]=f"{type(exc).__name__}: {exc}"
        log(summary["reason"])
        raise
    finally:
        checkpoint()
        summary["guard_passed"]=check()
        checkpoint()
        if not summary["guard_passed"]:
            raise RuntimeError("GUARD FAIL: stop all work; see _guard check artifact.")
    log("Phase 1 stage finished. Stop at Gate 0 before Phase 2.")


if __name__ == "__main__":
    main()
