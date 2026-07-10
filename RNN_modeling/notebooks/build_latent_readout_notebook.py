"""
build_latent_readout_notebook.py
===============================
Generate 04_latent_navigation_readout.ipynb — the M2 GLM readout for the LATENT +
NAVIGATION network. Loads the checkpoints from notebook 03, exports each via the
closed-loop latent exporter, and runs the existing GLM pipeline -> CI/CD + coupling
+ feedforward negative control.

    python notebooks/build_latent_readout_notebook.py
"""
import os
from _nbbuild import make_notebook

HERE = os.path.dirname(os.path.abspath(__file__))

SETUP = '''\
import os, sys
import numpy as np
import matplotlib.pyplot as plt
NB_DIR = os.getcwd()
RNN_ROOT = os.path.abspath(os.path.join(NB_DIR, os.pardir))
GLM_ROOT = os.path.abspath(os.path.join(RNN_ROOT, os.pardir))
for p in (RNN_ROOT, GLM_ROOT):
    if p not in sys.path: sys.path.insert(0, p)
import torch; torch.set_num_threads(6)
from rnn.task_latent import LatentCrossModalTask, LatentTaskConfig
from rnn.model import RecurrentNetwork, ModelConfig
from rnn.train_latent import LatentTrainer
from readout.export_latent import LatentRNNSessionExporter
from readout.export import ExportConfig
from readout.glm_readout import GLMReadout, ReadoutConfig
import configs.latent_network as C
RESULTS = os.path.join(RNN_ROOT, "results")
CKPT_DIR = os.path.join(RESULTS, "checkpoints")

def load_net(tag):
    ck = LatentTrainer.load_checkpoint(os.path.join(CKPT_DIR, f"{C.DATE_TAG}_{tag}.pt"))
    model = RecurrentNetwork(ModelConfig(**ck["model_config"])); model.load_state_dict(ck["model_state"]); model.eval()
    task = LatentCrossModalTask(LatentTaskConfig(**{**ck["task_config"], "block_len_range": C.EXPORT_BLOCK}), seed=C.SEED+100)
    return model, task

model_rec, task_rec = load_net("recurrent")
model_ff,  task_ff  = load_net("feedforward")
print("loaded latent+navigation checkpoints | n_inputs:", C.MODEL.n_inputs,
      "| place fields:", C.TASK.n_place_fields)
'''

DIAG = '''\
# WHY navigation was needed. Decompose unit activity: within-trial temporal variance
# (position/stimulus tuning the GLM CAN model) vs cross-trial baseline (per-trial DC
# level the GLM cannot express). Compare place-fields vs a bare position ramp.
def baseline_fraction(model, task, mode):
    t = LatentCrossModalTask(LatentTaskConfig(**{**task.cfg.__dict__, "position_mode": mode,
        "block_len_range": C.EXPORT_BLOCK}), seed=7)
    # only valid if n_inputs matches the model; ramp has fewer channels, so pad-skip:
    if t.cfg.n_inputs != model.cfg.n_inputs:
        return None
    exp = LatentRNNSessionExporter(model, t, ExportConfig(observation_noise="none", rollout_noise=True, seed=7))
    gdd = exp.build_glm_data_dict(n_streams=8, n_trials=48, rng_seed=2)
    r = np.stack([gdd[i]["neural"]["deconv"] for i in range(len(gdd))])
    cv = r.mean(1).var(0); wv = r.mean(0).var(0); act = r.mean((0,1))
    a = act > act.max()*0.02
    return float(np.median(cv[a]/(cv[a]+wv[a]+1e-12)))
bf_rec = baseline_fraction(model_rec, task_rec, "placefields")
bf_ff  = baseline_fraction(model_ff,  task_ff,  "placefields")
print(f"cross-trial-baseline fraction (place-fields): recurrent={bf_rec:.2f}  feedforward={bf_ff:.2f}")
print("  (recall: with a bare position ramp this was ~0.96 -> units were pure DC offsets the")
print("   GLM's temporal bases cannot read; place-fields give GLM-readable position structure)")
'''

EXPORT_READ = '''\
def export_and_read(model, task, tag, subpop):
    exp = LatentRNNSessionExporter(model, task, ExportConfig(
        target_deconv_mean=C.TARGET_DECONV_MEAN, observation_noise="poisson",
        rollout_noise=True, seed=7))
    gdd = exp.build_glm_data_dict(n_streams=C.EXPORT_N_STREAMS, n_trials=C.EXPORT_N_TRIALS,
                                  rng_seed=2, obs_rng=np.random.default_rng(3))
    rd = GLMReadout(RESULTS, mouse_ID=C.MOUSE_ID, date=C.DATE_TAG+f"_{tag}", config=ReadoutConfig())
    return rd.fit(glm_data_dict=gdd, run_subpop=subpop, verbose=False)

res_rec = export_and_read(model_rec, task_rec, "rec", subpop=True)
res_ff  = export_and_read(model_ff,  task_ff,  "ff",  subpop=False)
def summ(r, name):
    resp = r["responsive"]
    print(f"  {name:11s}: responsive={resp.sum():3d} CI={r['ci_mask'].sum():3d} CD={r['cd_mask'].sum():3d} "
          f"| median coupling gain={np.median(r['coupling_gain'][resp]) if resp.any() else float('nan'):.3f}")
print("=== latent + navigation readout ==="); summ(res_rec, "recurrent"); summ(res_ff, "feedforward")
'''

CICD = '''\
r = res_rec; resp = r["responsive"]
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
ax[0].hist(r["cpi"][resp], bins=np.linspace(-1,1,21), color="tab:gray", edgecolor="k")
for v,c in [(-0.1,"b"),(0.1,"b"),(-0.8,"r"),(0.8,"r")]: ax[0].axvline(v,color=c,ls="--")
ax[0].set_xlabel("CPI"); ax[0].set_title("Recurrent: CPI distribution")
for a,r_,nm in [(ax[1],res_rec,"recurrent"),(ax[2],res_ff,"feedforward")]:
    rp=r_["responsive"]; cnt=[r_["ci_mask"].sum(), r_["cd_mask"].sum(), rp.sum()-r_["ci_mask"].sum()-r_["cd_mask"].sum()]
    a.bar(["CI","CD","other"], cnt, color=["tab:blue","tab:red","lightgray"], edgecolor="k")
    a.set_title(f"{nm}: composition"); a.set_ylabel("# units")
plt.tight_layout(); plt.show()
print(f"KEY CONTRAST — recurrent CD={res_rec['cd_mask'].sum()} vs feedforward CD={res_ff['cd_mask'].sum()}")
'''

JOINT = '''\
r = res_rec; resp = r["responsive"]
fig, ax = plt.subplots(figsize=(5.2,5))
ax.scatter(r["fde_visual"][resp], r["fde_audio"][resp], s=16, c="lightgray", label="responsive")
ax.scatter(r["fde_visual"][r["ci_mask"]], r["fde_audio"][r["ci_mask"]], s=26, c="tab:blue", label="CI")
ax.scatter(r["fde_visual"][r["cd_mask"]], r["fde_audio"][r["cd_mask"]], s=26, c="tab:red", label="CD")
lim = max(0.05, float(np.nanmax(r["fde_visual"][resp])) if resp.any() else 0.2)*1.05
ax.plot([0,lim],[0,lim],color="gray",ls=":"); ax.set_xlim(0,lim); ax.set_ylim(0,lim)
ax.set_xlabel("FDE visual"); ax.set_ylabel("FDE audio"); ax.set_title("Joint per-context FDE (CD guard)"); ax.legend()
plt.tight_layout(); plt.show()
'''

COUPLING = '''\
r = res_rec; resp = r["responsive"]
x = r["abs_cpi"][resp]; y = r["coupling_gain"][resp]
fig, ax = plt.subplots(figsize=(5.6,4)); ax.scatter(x,y,s=16,c="tab:purple",alpha=0.7)
if len(x)>2 and np.std(x)>0:
    b,a_=np.polyfit(x,y,1); xs=np.linspace(x.min(),x.max(),20); ax.plot(xs,a_+b*xs,"k--")
    ax.set_title(f"Coupling gain vs |CPI| (slope={b:.3f}, r={np.corrcoef(x,y)[0,1]:.2f})")
ax.set_xlabel("|CPI|"); ax.set_ylabel("coupling gain (nested ΔFDE)"); plt.tight_layout(); plt.show()
'''

SUBPOP = '''\
sp = res_rec["subpop"]
if sp is None:
    print("subpop unavailable (need >=1 CI and >=1 CD)")
else:
    r=res_rec; ci,cd=r["ci_mask"],r["cd_mask"]
    fig,ax=plt.subplots(figsize=(6,4)); w=0.35; xp=np.arange(2)
    cim=[np.median(sp["ci_coupling_gain"][m]) if m.any() else 0 for m in (ci,cd)]
    cdm=[np.median(sp["cd_coupling_gain"][m]) if m.any() else 0 for m in (ci,cd)]
    ax.bar(xp-w/2,cim,w,label="coupling to CI network",color="tab:blue")
    ax.bar(xp+w/2,cdm,w,label="coupling to CD network",color="tab:red")
    ax.set_xticks(xp); ax.set_xticklabels(["CI units","CD units"]); ax.set_ylabel("median ΔFDE")
    ax.set_title("Sub-population coupling (CI-net vs CD-net)"); ax.legend(); plt.tight_layout(); plt.show()
'''

P1_SETUP = '''\
# PHASE 1 — analysis hardening. Fast items (§1.1 block coupling, §1.4 dimensionality)
# are recomputed live from the pkls export_and_read just wrote; the slow items
# (§1.2 canonical lesion, §1.3 per-context CD fits) are loaded from the driver's
# saved results — run `python analysis/phase1_hardening.py` once to (re)generate them.
import pickle
from readout.glm_readout import GLMReadout, ReadoutConfig
rd_rec = GLMReadout(RESULTS, mouse_ID=C.MOUSE_ID, date=C.DATE_TAG+"_rec", config=ReadoutConfig())
rd_ff  = GLMReadout(RESULTS, mouse_ID=C.MOUSE_ID, date=C.DATE_TAG+"_ff",  config=ReadoutConfig())
P1_PKL = os.path.join(RNN_ROOT, "report", "phase1_results.pkl")
P1 = None
if os.path.exists(P1_PKL):
    with open(P1_PKL, "rb") as f: P1 = pickle.load(f)
    print("loaded", P1_PKL)
else:
    print("NO phase1_results.pkl — run  python analysis/phase1_hardening.py  for §1.2/§1.3 panels")
'''

P1_BLOCK = '''\
# §1.1 backbone(CI)/periphery(CD) block coupling. The RAW block_coupling reads the
# shared-PCA subpop pkls but is CONFOUNDED by self-prediction (the target unit is in
# its own class PCA), inflating the diagonal. The regression check locks the raw
# (leaky) numbers; the trustworthy result is block_coupling_loo (leave-target-out).
bc = rd_rec.block_coupling(verbose=True)
_exp = dict(mean_gain_ci_on_ci=0.209, mean_gain_cd_on_ci=0.039, mean_gain_ci_on_cd=0.089,
            mean_gain_cd_on_cd=0.434, corr_abscpi_gain_ci=-0.202, corr_abscpi_gain_cd=0.838)
for k,v in _exp.items(): assert abs(bc[k]-v) < 0.005, (k, bc[k], v)
print("RAW (leaky) reproduces: CI %.1fx / CD %.1fx  <-- self-prediction artifact"%(bc["diag_ratio_ci"], bc["diag_ratio_cd"]))
# leakage-corrected: prefer the driver's cached result; else recompute (24 refits, ~4 min)
bl = P1.get("block_loo") if P1 else None
if bl is None:
    bl = rd_rec.block_coupling_loo(verbose=True)
print("CORRECTED (leave-target-out): CI %.2fx (backbone gone) / CD %.2fx (weak periphery) | corr(|CPI|,CInet)=%+.2f corr(|CPI|,CDnet)=%+.2f"%(
    bl["diag_ratio_ci"], bl["diag_ratio_cd"], bl["corr_abscpi_gain_ci"], bl["corr_abscpi_gain_cd"]))
xp=np.arange(2); w=0.36
fig,ax=plt.subplots(1,2,figsize=(11,4.4),sharey=True)
for a,blk,ttl in [(ax[0],bc,"RAW (self-inclusive PCA)"),(ax[1],bl,"CORRECTED (leave-target-out)")]:
    B=blk["block_matrix"]; E=blk["block_matrix_sem"]
    a.bar(xp-w/2,B[:,0],w,yerr=E[:,0],color="tab:blue",label="CI-net source",capsize=3)
    a.bar(xp+w/2,B[:,1],w,yerr=E[:,1],color="tab:red",label="CD-net source",capsize=3)
    a.set_xticks(xp); a.set_xticklabels(["CI units","CD units"]); a.legend(fontsize=8)
    a.set_title("%s\\nCI %.2fx / CD %.2fx"%(ttl, blk["diag_ratio_ci"], blk["diag_ratio_cd"]), fontsize=9)
ax[0].set_ylabel("mean coupling gain (ΔFDE)")
plt.tight_layout(); plt.show()
print("The 5x double dissociation is a SELF-PREDICTION artifact; corrected it largely collapses.")
print("Coupling is also DIRECTIONAL evidence — magnitudes inflated vs data (~0.06-0.09).")
'''

P1_DIM = '''\
# §1.4 hidden-activity dimensionality (participation ratio + k90), rec vs feedforward
dr = rd_rec.hidden_dimensionality(); df = rd_ff.hidden_dimensionality()
drr = rd_rec.hidden_dimensionality(responsive_only=True); dfr = rd_ff.hidden_dimensionality(responsive_only=True)
print("all-128:   PR rec=%.1f ff=%.1f | k90 rec=%d ff=%d"%(dr["participation_ratio"],df["participation_ratio"],dr["k90"],df["k90"]))
print("responsive: PR rec=%.1f ff=%.1f  (fairer population)"%(drr["participation_ratio"],dfr["participation_ratio"]))
fig,ax=plt.subplots(1,2,figsize=(8,3.8))
ax[0].bar(["rec","ff"],[dr["participation_ratio"],df["participation_ratio"]],color=["tab:green","tab:gray"],edgecolor="k"); ax[0].set_title("participation ratio (all 128)")
ax[1].bar(["rec","ff"],[dr["k90"],df["k90"]],color=["tab:green","tab:gray"],edgecolor="k"); ax[1].set_title("k90")
plt.tight_layout(); plt.show()
print("recurrent LOWER-D than feedforward — consistent with Kong. CAVEATS: gap is de-noising-")
print("specific (raw-deconv PR ~62 for BOTH), and this is a SINGLE seed (monotonicity needs the sweep).")
'''

P1_LESION = '''\
# §1.2 nested coupling gain vs canonical network_pc lesion (loaded from driver pkl)
if P1 and "lesion" in P1:
    l=P1["lesion"]; resp=l["responsive"]; x=l["nested_gain"][resp]; y=l["lesion_gain"][resp]
    print("corr(nested, canonical)=%.3f (partial, ctrl shared FDE_cpl=%.2f) | Bland-Altman bias=%+.3f SD=%.3f"%(
        l["corr"], l.get("partial_corr", float("nan")), l["ba_mean_diff"], l["ba_sd_diff"]))
    fig,ax=plt.subplots(1,2,figsize=(10,4))
    ax[0].scatter(x,y,s=24,c="tab:purple",edgecolor="k",lw=0.3); lim=max(0.02,float(np.nanmax(np.r_[x,y]))*1.05)
    ax[0].plot([0,lim],[0,lim],":",color="gray"); ax[0].set_xlim(0,lim); ax[0].set_ylim(0,lim)
    ax[0].set_xlabel("nested ΔFDE"); ax[0].set_ylabel("canonical Σ network_pc lesion ΔFDE"); ax[0].set_title("r=%.3f"%l["corr"])
    d=x-y; m=(x+y)/2; ax[1].scatter(m,d,s=24,c="tab:purple",edgecolor="k",lw=0.3)
    for yy,ls in [(l["ba_mean_diff"],"-"),(l["ba_loa"][0],"--"),(l["ba_loa"][1],"--")]: ax[1].axhline(yy,ls=ls,color="k",lw=0.8)
    ax[1].set_xlabel("mean of gains"); ax[1].set_ylabel("nested - canonical"); ax[1].set_title("Bland-Altman")
    plt.tight_layout(); plt.show()
else:
    print("no lesion results — run  python analysis/phase1_hardening.py")
'''

P1_WEAKSTRONG = '''\
# §1.3 weak-form (silent in non-preferred ctx) vs strong-form/remapping CD (from driver pkl)
if P1 and "ws" in P1:
    w=P1["ws"]; print("CD=%d = weak %d + candidate-remap %d (CV-robust %d) | ratio-artifact flags=%d"%(
        w["n_cd"], w["n_weak_cd"], w["n_strong_cd"], w.get("n_strong_robust_cd",0), w["n_artifact"]))
    cd_idx=np.where(w["cd_mask"])[0]; npf=w["fde_nonpref_fit"][cd_idx]; pf=w["fde_pref_fit"][cd_idx]
    order=np.argsort(npf); strong=w["strong_cd_mask"][cd_idx][order]
    fig,ax=plt.subplots(figsize=(6.8,4))
    ax.bar(np.arange(len(cd_idx)),pf[order],color="lightsteelblue",label="preferred-ctx fit FDE")
    ax.bar(np.arange(len(cd_idx)),npf[order],color=np.where(strong,"tab:red","lightgray"),
           edgecolor="k",lw=0.3,label="non-preferred-ctx fit FDE")
    ax.axhline(0.1,ls="--",color="k"); ax.set_xlabel("CD unit (sorted)"); ax.set_ylabel("FDE (per-context fit)")
    ax.legend(fontsize=8); ax.set_title("weak vs strong-form CD"); plt.tight_layout(); plt.show()
else:
    print("no weak/strong results — run  python analysis/phase1_hardening.py")
'''

SUMMARY = '''\
resp_r=res_rec["responsive"]; resp_f=res_ff["responsive"]
checks = {
    "navigation makes units GLM-readable (responsive > 20)": resp_r.sum() > 20,
    "recurrent produces CD units": res_rec["cd_mask"].sum() > 0,
    "feedforward negative control has FAR fewer CD units":
        res_ff["cd_mask"].sum() < max(1, res_rec["cd_mask"].sum()//2),
    "recurrent coupling > feedforward coupling":
        (np.median(res_rec["coupling_gain"][resp_r]) if resp_r.any() else 0) >
        (np.median(res_ff["coupling_gain"][resp_f]) if resp_f.any() else 0),
}
print("M2-LATENT+NAVIGATION DONE CRITERIA")
for k,v in checks.items(): print(f"  [{'PASS' if v else 'CHECK'}] {k}")
'''


def build():
    cells = [
        ('md', "# 04 — Latent + navigation GLM readout (M2, faithful task)\\n\\n"
               "Reads the latent (regime ii) network through the **existing** GLM pipeline. The "
               "navigation axis uses **place-field** position inputs so units carry localized, "
               "position-locked temporal structure — the strong within-trial signal real PPC units "
               "have and that the GLM's position/choice-spatial predictors read. Without it the "
               "near-threshold latent units are pure per-trial DC offsets (~96% of variance) the GLM "
               "cannot express, so ~no units pass the responsive filter."),
        ('code', SETUP),
        ('md', "## Why navigation: per-trial DC offset vs within-trial temporal structure"),
        ('code', DIAG),
        ('md', "## Export (closed-loop) + GLM readout, recurrent vs feedforward"),
        ('code', EXPORT_READ),
        ('md', "## CI/CD composition — the key recurrent-vs-feedforward contrast"),
        ('code', CICD),
        ('md', "## Joint per-context FDE (CD ratio-artifact guard)"),
        ('code', JOINT),
        ('md', "## Coupling gain vs |CPI|"),
        ('code', COUPLING),
        ('md', "## CI-network vs CD-network sub-population coupling"),
        ('code', SUBPOP),
        ('md', "## M2 (latent + navigation) done criteria"),
        ('code', SUMMARY),
        ('md', "# Phase 1 — analysis hardening\\n\\n"
               "Four hardening panels added before the recurrence sweep (M3). An adversarial "
               "audit caught a **self-prediction confound** in the §1.1 block-coupling test "
               "(the target unit was in its own class's coupling PCA); the corrected "
               "leave-target-out result (`block_coupling_loo`) shows the apparent 5× double "
               "dissociation largely **collapses** at this single dense recurrence level. "
               "The block coupling (§1.1) and dimensionality (§1.4) are recomputed live; the "
               "canonical lesion (§1.2), per-context CD split (§1.3), and the cached "
               "leave-target-out fits load from `report/phase1_results.pkl` (produced by "
               "`analysis/phase1_hardening.py` — re-fits GLMs, ~35 min, kept out of the notebook)."),
        ('code', P1_SETUP),
        ('md', "## §1.1 Backbone(CI)/periphery(CD) block-coupling double dissociation"),
        ('code', P1_BLOCK),
        ('md', "## §1.4 Hidden-activity dimensionality (participation ratio, k90)"),
        ('code', P1_DIM),
        ('md', "## §1.2 Nested coupling gain vs canonical network_pc lesion"),
        ('code', P1_LESION),
        ('md', "## §1.3 Weak-form vs strong-form (remapping) CD"),
        ('code', P1_WEAKSTRONG),
    ]
    make_notebook(cells, os.path.join(HERE, "04_latent_navigation_readout.ipynb"))


if __name__ == '__main__':
    build()
