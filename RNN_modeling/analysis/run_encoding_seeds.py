"""
run_encoding_seeds.py
=====================
Phase-5 TWO-AXIS driver (encoding type × context-dependence). Trains the encoding model, exports
with the export-time CD context-gate + shared-CI gain, runs the faithful GLM coupling readout, and
reports the gate: does the FRAGMENTED CD population (CD spread across encoding types, no longer one
co-active sensory block) keep CD←CD bounded and the global slope negative — including at N=256, where
the sensory-only-CD model failed (slope +0.75)?

    python RNN_modeling/analysis/run_encoding_seeds.py --seed 1 --n_units 96 --ci_shared_noise 0.7 --loo
"""
import argparse, csv, hashlib, os, shutil, subprocess, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RNN_ROOT = os.path.abspath(os.path.join(HERE, os.pardir))
GLM_ROOT = os.path.abspath(os.path.join(RNN_ROOT, os.pardir))
for p in (RNN_ROOT, GLM_ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)
import torch  # noqa: E402
torch.set_num_threads(int(os.environ.get("RNN_THREADS", "6")))
from rnn.task_behav import (BehavCrossModalTask, BehavTaskConfig, N_MOTOR, N_CORE,   # noqa: E402
                            IDX_VIS_EV, IDX_AUD_EV, IDX_PREVCH, IDX_PREVRW, IDX_GO, IDX_OUTCOME)
from rnn.train_behav import BehavTrainer, BehavTrainConfig                 # noqa: E402
from rnn.model_encoding import EncodingTwoAxisNetwork, EncodingModelConfig, _DEFAULT_TYPES  # noqa: E402
from readout.export_behav import BehavRNNSessionExporter                  # noqa: E402
from readout.export import ExportConfig                                    # noqa: E402
from readout.export_latent import balance_trials                          # noqa: E402
from readout.glm_readout import GLMReadout, ReadoutConfig                 # noqa: E402

RESULTS = os.path.join(RNN_ROOT, "results")
CKPT = os.path.join(RESULTS, "checkpoints")
CSV_PATH = os.path.join(RNN_ROOT, "report", "encoding_seed_metrics.csv")
_EXPORT_ONLY = ("ci_shared_gain", "ci_shared_drive", "ci_shared_cd_leak",
                "cd_gate_off", "cd_gate_spread", "cd_remap")  # export-time -> excluded from train hash


def type_channels(tc: BehavTaskConfig):
    """Map the behavioral task's input layout to per-encoding-type driving channels."""
    M_SPEED, M_STEER = N_CORE + 0, N_CORE + 1
    pbase = N_CORE + N_MOTOR; npf = tc.n_place_fields; sbase = pbase + npf; K = tc.n_stim_features
    place = list(range(pbase, pbase + npf)); stim = list(range(sbase, sbase + 2 * K))
    return {
        "kinematics": tuple([M_SPEED] + place),
        "choice":     (M_STEER, IDX_VIS_EV, IDX_AUD_EV),
        "outcome":    (IDX_OUTCOME, IDX_PREVRW),
        "sensory":    tuple([IDX_VIS_EV, IDX_AUD_EV] + stim),
        "mixed":      (IDX_VIS_EV, IDX_AUD_EV, M_STEER, IDX_OUTCOME),
    }, (IDX_GO, IDX_PREVCH)   # broadcast: go pulse + prev-choice belief


def build_cfg(a, tc):
    tchan, bcast = type_channels(tc)
    return EncodingModelConfig(
        n_units=a.n_units, n_inputs=tc.n_inputs, n_motor=N_MOTOR, g=a.g, g_ci=a.g_ci,
        recurrent_noise=a.recurrent_noise, type_specs=_DEFAULT_TYPES, type_channels=tchan,
        broadcast_channels=bcast, input_off_leak=a.input_off_leak, cd_gate_off=a.cd_gate_off,
        cd_gate_spread=a.cd_gate_spread, cd_remap=a.cd_remap,
        amp_ci_ci=a.amp_ci_ci, amp_cd_cd=a.amp_cd_cd, amp_cross=a.amp_cross,
        n_ci_shared=a.n_ci_shared, ci_shared_gain=a.ci_shared_gain,
        ci_shared_drive=a.ci_shared_drive, ci_shared_cd_leak=a.ci_shared_cd_leak,
        cd_baseline=a.cd_baseline, ci_baseline=a.ci_baseline,
        motor_readout_frac=a.motor_readout_frac,
        homogeneous=a.homogeneous, seed=a.seed)


def _train_hash(a, tc):
    d = {k: v for k, v in build_cfg(a, tc).__dict__.items() if k not in _EXPORT_ONLY}
    d.update({f"t_{k}": getattr(tc, k) for k in ("coh_scale", "distractor_gain", "n_stim_features",
                                                 "nuisance_gain", "input_noise", "motor_noise")})
    d["iters"] = a.iters
    return hashlib.sha1(repr(sorted(d.items(), key=lambda kv: kv[0])).encode()).hexdigest()[:8]


def _migrate_cfg(got: dict) -> dict:
    """Bring an older checkpoint's saved model_config up to the current field names.
    `ci_shared_noise` was SPLIT into `ci_shared_gain` (multiplicative, the old meaning) and
    `ci_shared_drive` (the new additive path) — without this shim every pre-split checkpoint
    raises TypeError on load and its training is stranded."""
    got = dict(got)
    if "ci_shared_noise" in got:
        got.setdefault("ci_shared_gain", got.pop("ci_shared_noise"))
    got.pop("ci_shared_noise", None)
    valid = set(EncodingModelConfig.__dataclass_fields__)
    dropped = [k for k in got if k not in valid]
    for k in dropped:
        got.pop(k)
    if dropped:
        print(f"  [ckpt migrate] dropped unknown config keys: {dropped}")
    return got


def get_model(a, tc, tag):
    ckpath = os.path.join(CKPT, f"{tag}.pt")
    want = build_cfg(a, tc).__dict__
    if os.path.exists(ckpath):
        ck = BehavTrainer.load_checkpoint(ckpath)
        got = _migrate_cfg(ck["model_config"])
        if all(got.get(k) == v for k, v in want.items() if k not in _EXPORT_ONLY and k != "type_channels"):
            got.update({k: want[k] for k in _EXPORT_ONLY}); got["type_channels"] = want["type_channels"]
            m = EncodingTwoAxisNetwork(EncodingModelConfig(**got))
            miss, _ = m.load_state_dict(ck["model_state"], strict=False)
            if not [k for k in miss if k.startswith("W_") or k in ("b", "b_out", "b_motor")]:
                m.eval(); print(f"loaded {tag}"); return m, ck.get("steady_acc", float("nan")), False
    m = EncodingTwoAxisNetwork(build_cfg(a, tc))
    tr = BehavTrainer(m, BehavCrossModalTask(tc, seed=a.seed), BehavTrainConfig(n_iterations=a.iters, seed=a.seed))
    print(f"=== training {tag} (N={a.n_units}, CD={int(m.is_cd.sum())}) ===")
    tr.train(verbose=True)
    steady = tr.evaluate(n_trials=120)["acc_steady"]
    tr.save_checkpoint(ckpath, extra={"steady_acc": steady})
    return m, steady, True


def _corr(x, y):
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3 or np.std(x[ok]) == 0 or np.std(y[ok]) == 0:
        return float("nan")
    return float(np.corrcoef(x[ok], y[ok])[0, 1])


def warm_loo_cache(rdtag, nshards, cpl_dir, fresh):
    """
    Populate the per-target LOO pkl cache in parallel, then let the in-process
    global_coupling_loo / block_coupling_loo read it with skip_existing=True.

    The per-target fits are independent and each cached to its own {prefix}_u{t}_full.pkl,
    so sharding only PRE-COMPUTES what the serial path would compute — combine output is
    unchanged (validated bit-identical on latent_v1_rec, 2026-07-16). Worth doing because
    the block LOO alone was 69% of an N=256 run and had no parallel path at all.

    `fresh` must be True whenever the net was retrained, so a stale cache keyed to the old
    checkpoint is discarded rather than silently reused (this mirrors the driver's own
    `skip = not retrained` rule, which we replace with skip_existing=True after warming).
    """
    dirs = [f"GLM_uni_coupling_loo", f"{cpl_dir}_ci_loo", f"{cpl_dir}_cd_loo"]
    if fresh:
        for d in dirs:
            p = os.path.join(RESULTS, "RNN", rdtag, d)
            if os.path.isdir(p):
                shutil.rmtree(p)
        print(f"  [shard] retrained -> cleared stale LOO cache ({len(dirs)} dirs)")
    env = dict(os.environ, OMP_NUM_THREADS="2")
    script = os.path.join(HERE, "loo_sharded.py")
    for route in ("global", "ci", "cd"):
        procs = [subprocess.Popen(
            [sys.executable, script, rdtag, "--route", route,
             "--shard", str(i), "--nshards", str(nshards)],
            env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            for i in range(nshards)]
        bad = 0
        for i, p in enumerate(procs):
            _, err = p.communicate()
            if p.returncode != 0:
                bad += 1
                print(f"  [shard] !! {route} shard {i} exited {p.returncode}: "
                      f"{err.decode()[-400:]}")
        if bad:
            # Do NOT proceed: the in-process LOO would silently refit the gaps serially,
            # producing a correct-but-slow run that hides a broken shard path.
            raise RuntimeError(f"{bad}/{nshards} {route} LOO shards failed — aborting")
        print(f"  [shard] {route} LOO cache warm ({nshards} shards)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--n_units", type=int, default=96)
    ap.add_argument("--iters", type=int, default=600)
    ap.add_argument("--g", type=float, default=1.2)
    ap.add_argument("--g_ci", type=float, default=0.0)
    ap.add_argument("--recurrent_noise", type=float, default=0.10)
    ap.add_argument("--amp_ci_ci", type=float, default=1.0)
    ap.add_argument("--amp_cd_cd", type=float, default=0.5)
    ap.add_argument("--amp_cross", type=float, default=0.25)
    ap.add_argument("--input_off_leak", type=float, default=0.10)
    ap.add_argument("--cd_gate_off", type=float, default=0.15)
    # >0 -> per-CD-unit gate drawn from Beta(mean=cd_gate_off), so context-dependence is GRADED
    # instead of binary. Targets the |CPI| shape: N=256 had 75% of responsive units at the extremes
    # and CD fraction 0.421 vs the real 0.138. Export-only (no retrain).
    ap.add_argument("--cd_gate_spread", type=float, default=0.0)
    # THE PAPER'S DEFINITION OF CD. The gate SILENCES a CD unit in its non-preferred context; the paper
    # says CD neurons are "captured in only one" context (FDE=0 there = UNPREDICTABLE) and Fig 2d shows
    # them ACTIVE in both with REVERSED tuning = REMAPPING. Silencing synchronises every CD unit of a
    # ctx_pref into one huge context-locked mode that owns the coupling PCs (CD<-CD 0.12-0.29 vs the
    # real 0.063); remapping gives each unit its OWN private unmodelled drive -> |CPI|~1 with NO shared
    # mode. 1.0 = full remap (paper-like), 0.0 = pure silencing (old). Export-only.
    ap.add_argument("--cd_remap", type=float, default=0.0)
    ap.add_argument("--cd_baseline", type=float, default=0.20)
    # cd_baseline is applied ONLY to CD units, which made CD the BRIGHTEST population (meanY CI/CD
    # 0.68) while real PPC has CD DIMMEST (1.67). Coupling scales with rate (in-model gain~meanY^0.233),
    # so this inflated CD coupling. Set ci_baseline to restore the data's CI>CD rate ordering.
    ap.add_argument("--ci_baseline", type=float, default=0.0)
    # THE V_beh LEVER: fraction of CI units projecting to the motor readout. 1.0 = the exported
    # movement is a clean linear readout of the WHOLE backbone -> 51% of CI deviance is GLM-legible
    # (real: 26%) -> CI coupling suppressed. <1.0 removes that free copy WITHOUT adding variance --
    # the only operation that lowers CI FDE and RAISES CI gain. Training knob.
    ap.add_argument("--motor_readout_frac", type=float, default=1.0)
    ap.add_argument("--n_ci_shared", type=int, default=3)
    # (1) MULTIPLICATIVE export gain on observed activity — the path every 2026-07-14 sweep drove.
    #     PROVEN BOUNDED AT BOTH ENDS at N=256: below, CI FDE floors at 0.357 (real 0.265) and
    #     responsiveness craters; above, the coupling COLLAPSES to negative gains. Cannot pass.
    #     (renamed from --ci_shared_noise; the shared name is how the additive path stayed invisible)
    ap.add_argument("--ci_shared_gain", type=float, default=0.7)
    # (2) ADDITIVE low-rank recurrent DRIVE on the CI backbone (export-only). THE UNTESTED PATH: it
    #     produced the target sign (-0.39) in the two-pop round WITHOUT the motor orthogonalization,
    #     which was written as the fix and then never called by any driver. Use WITH --orthog_ci_shared.
    ap.add_argument("--ci_shared_drive", type=float, default=0.0)
    ap.add_argument("--ci_shared_cd_leak", type=float, default=0.0)   # 0 = drive loads on CI only
    # Project the shared drive orthogonal to the motor readout so it perturbs CI WITHOUT moving
    # behaviour -> the exported movement cannot carry it -> the base GLM cannot regress it out.
    ap.add_argument("--orthog_ci_shared", action="store_true")
    ap.add_argument("--homogeneous", action="store_true")
    # Unmodeled "spontaneous" movement (task_behav m2/m3). Exported as movement.nuisance_* but NOT
    # modeled by the base GLM's velocity predictors -> at gain>0 it is an UNMODELED, context-invariant,
    # low-rank shared signal on the units that read out movement (the CI backbone). The two-pop build
    # set this to 0 as a design-review confound; the N=256 FDE diagnosis says the backbone's MISSING
    # unmodeled variance (CI FDE 0.477 vs real 0.265) is exactly why it cannot couple. In the train hash
    # -> changing it forces a retrain. Pair with --homogeneous to test confound-vs-mechanism.
    ap.add_argument("--nuisance_gain", type=float, default=0.0)
    ap.add_argument("--coh_scale", type=float, default=0.6)
    ap.add_argument("--n_stim_features", type=int, default=8)
    ap.add_argument("--n_streams", type=int, default=24)
    ap.add_argument("--loo", action="store_true")
    ap.add_argument("--shard_loo", type=int, default=1,
                    help="parallelise the per-target LOO refits across K processes "
                         "(24-core box: 8 measured 93%% efficient). 1 = serial, as before. "
                         "Output is unchanged — it only pre-fills the same pkl cache.")
    a = ap.parse_args()

    tc = BehavTaskConfig(distractor_gain=0.0, coh_scale=a.coh_scale, nuisance_gain=a.nuisance_gain,
                         n_stim_features=a.n_stim_features, input_noise=0.30)
    tag = f"enc_N{a.n_units}_s{a.seed}_{_train_hash(a, tc)}" + ("_homog" if a.homogeneous else "")
    model, steady, retrained = get_model(a, tc, tag)

    # --- ADDITIVE shared-CI drive (export-only). NOTE: no driver in this repo has ever done this —
    # enable_ci_shared/orthogonalize_ci_shared_against_motor were dead code in model_twopop too, so
    # injection+orthogonalization has never actually run. Orthogonalize BEFORE enabling: otherwise the
    # drive moves the motor output, the exported movement carries it, and the base GLM regresses it
    # straight back out (and closed-loop behaviour degrades — what sank this path in the two-pop round).
    if a.ci_shared_drive > 0:
        if a.orthog_ci_shared:
            model.orthogonalize_ci_shared_against_motor()
            print(f"  [ci_shared] drive={a.ci_shared_drive} n={a.n_ci_shared} "
                  f"cd_leak={a.ci_shared_cd_leak} ORTHOGONALIZED against motor")
        else:
            print(f"  [ci_shared] drive={a.ci_shared_drive} NOT orthogonalized "
                  f"(expect behaviour degradation + the drive regressed out as movement)")
        model.enable_ci_shared(True)

    # --- export (recurrent noise ON; CD context-gate + shared-CI gain applied inside) ---
    task_x = BehavCrossModalTask(BehavTaskConfig(**{**tc.__dict__}), seed=101)
    exp = BehavRNNSessionExporter(model, task_x, ExportConfig(
        target_deconv_mean=0.08, observation_noise="poisson", rollout_noise=True, seed=7))
    gdd = exp.build_glm_data_dict(n_streams=a.n_streams, n_trials=48, rng_seed=2,
                                  obs_rng=np.random.default_rng(3))
    gdd_b, per_cell, _ = balance_trials(gdd, keys=("context", "choice", "outcome"),
                                        rng=np.random.default_rng(0))
    print(f"balanced battery: {per_cell}/cell x8 = {len(gdd_b)} trials")

    # every export-only knob must appear here or two configs would share cached readout pkls
    rdtag = f"rd_{tag}_cs{a.ci_shared_gain}_cg{a.cd_gate_off}"
    if a.cd_gate_spread > 0:
        rdtag += f"_gs{a.cd_gate_spread}"
    if a.ci_shared_drive > 0:
        rdtag += f"_dr{a.ci_shared_drive}" + ("o" if a.orthog_ci_shared else "") \
                 + (f"_lk{a.ci_shared_cd_leak}" if a.ci_shared_cd_leak > 0 else "")
    if a.cd_remap > 0:
        rdtag += f"_rm{a.cd_remap}"
    # Print it: the readout tag is the ONLY string that identifies a run's full config
    # (encoding_seed_metrics.csv's `tag` column omits the cs/cg/rm knobs, so 22 rows there
    # share 9 tags and cannot be attributed to a configuration). Downstream tooling and
    # enc_batch.sh recover the rdtag from this line.
    print(f"readout tag: {rdtag}")
    rd = GLMReadout(RESULTS, mouse_ID="RNN", date=rdtag,
                    config=ReadoutConfig(include_velocity=True, audio_start_position=0.0))
    r = rd.fit(glm_data_dict=gdd_b, run_subpop=a.loo, verbose=False)
    resp = r["responsive"]; cpi = r["cpi"]; abscpi = np.abs(cpi); gain = r["coupling_gain"]
    ci = resp & (abscpi < 0.1); cd = resp & (abscpi >= 0.8)
    vis_cd = int(((cpi >= 0.8) & resp).sum()); aud_cd = int(((cpi <= -0.8) & resp).sum())
    ok = resp & np.isfinite(abscpi) & np.isfinite(gain)
    slope_naive = _corr(abscpi[ok], gain[ok])

    # structural: does the built-in CD (context axis) align with functional |CPI|? and encoding spread?
    is_cd_struct = model.cd_mask_structural(); enc = model.encoding_labels()
    align = _corr(is_cd_struct[resp].astype(float), abscpi[resp])   # want POSITIVE (built-in CD = high |CPI|)
    # of the functional CD units, what encoding types are they? (want spread, not all sensory)
    fcd = cd  # functional CD
    enc_of_fcd = enc[fcd]
    spread = {t: int((enc_of_fcd == t).sum()) for t in model.type_names}

    rng_lo = abscpi[resp].min() if resp.any() else float('nan')
    rng_hi = abscpi[resp].max() if resp.any() else float('nan')
    print(f"\n{tag}: responsive={int(resp.sum())}/{a.n_units} CI={int(ci.sum())} CD={int(cd.sum())} "
          f"(visCD={vis_cd} audCD={aud_cd})  |CPI|=[{rng_lo:.2f},{rng_hi:.2f}]  acc={steady:.3f}")
    print(f"  functional-CD encoding spread: {spread}  (want NOT all-sensory)")
    print(f"  align(structCD,|CPI|)={align:+.3f}  NAIVE slope={slope_naive:+.3f}")

    slope_loo = ci_loo = cd_loo = float("nan"); ci_ci = ci_cd = cd_cd = cd_ci = float("nan")
    if a.loo:
        skip = not retrained
        if a.shard_loo > 1:
            # Warming the cache in parallel makes skip_existing=True correct even on a
            # retrained net: warm_loo_cache() cleared the stale dirs first, so every pkl
            # it wrote is keyed to THIS checkpoint.
            warm_loo_cache(rd.date, a.shard_loo, rd.cfg.cpl_dir, fresh=retrained)
            skip = True
        print("  [gate 1] global LOO ...")
        loo = rd.global_coupling_loo(targets="responsive", skip_existing=skip, verbose=True)
        slope_loo = loo["corr_gain_abscpi"]; ci_loo = loo["ci_mean_gain"]; cd_loo = loo["cd_mean_gain"]
        if ci.sum() > 1 and cd.sum() > 1:
            print("  [gate 2] block LOO ...")
            blk = rd.block_coupling_loo(skip_existing=skip, verbose=True)
            ci_ci = blk["mean_gain_ci_on_ci"]; ci_cd = blk["mean_gain_cd_on_ci"]
            cd_cd = blk["mean_gain_cd_on_cd"]; cd_ci = blk["mean_gain_ci_on_cd"]
        print(f"\n  [gate 1] global LOO slope={slope_loo:+.4f} (want <0; data -0.27)  "
              f"CIgain={ci_loo:.4f} CDgain={cd_loo:.4f}")
        print(f"  [gate 2] CI<-CI {ci_ci:.4f} vs CI<-CD {ci_cd:.4f} ({ci_ci / ci_cd if ci_cd > 0 else float('inf'):.2f}x, want >1)"
              f" | CD<-CD {cd_cd:.4f} vs CD<-CI {cd_ci:.4f} ({cd_cd / cd_ci if cd_ci > 0 else float('inf'):.2f}x, want >1)")
        print(f"           CD<-CD={cd_cd:.4f} is THE number to watch (N=256 twopop failure: 0.289)")

    os.makedirs(os.path.dirname(CSV_PATH), exist_ok=True)
    row = dict(tag=tag, seed=a.seed, n_units=a.n_units, ci_shared_gain=a.ci_shared_gain,
               ci_shared_drive=a.ci_shared_drive, orthog=int(a.orthog_ci_shared),
               ci_shared_cd_leak=a.ci_shared_cd_leak,
               cd_gate_off=a.cd_gate_off, cd_gate_spread=a.cd_gate_spread, nuisance_gain=a.nuisance_gain,
               homogeneous=int(a.homogeneous), steady_acc=round(steady, 3),
               responsive=int(resp.sum()), ci=int(ci.sum()), cd=int(cd.sum()), vis_cd=vis_cd, aud_cd=aud_cd,
               align_structcd_abscpi=round(align, 4), slope_naive=round(slope_naive, 4),
               slope_loo=round(slope_loo, 4) if slope_loo == slope_loo else "",
               ci_gain_loo=round(ci_loo, 4) if ci_loo == ci_loo else "",
               cd_gain_loo=round(cd_loo, 4) if cd_loo == cd_loo else "",
               ci_on_ci=round(ci_ci, 4) if ci_ci == ci_ci else "",
               ci_on_cd=round(ci_cd, 4) if ci_cd == ci_cd else "",
               cd_on_cd=round(cd_cd, 4) if cd_cd == cd_cd else "",
               cd_on_ci=round(cd_ci, 4) if cd_ci == cd_ci else "",
               spread=";".join(f"{k}:{v}" for k, v in spread.items()), per_cell=per_cell)
    write_header = not os.path.exists(CSV_PATH); fields = list(row.keys()); existing = []
    if not write_header:
        with open(CSV_PATH) as f:
            existing = list(csv.DictReader(f))
    with open(CSV_PATH, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader()
        for e in existing:
            w.writerow({k: e.get(k, "") for k in fields})
        w.writerow(row)
    print(f"  -> appended to {CSV_PATH}")


if __name__ == "__main__":
    main()
