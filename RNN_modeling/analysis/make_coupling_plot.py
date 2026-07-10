"""Reproduce the biological coupling plot on the BALANCED battery:
y = ΔFDE (coupling - base), x = |CPI|. Negative slope => CD less coupled than CI
(the real-data finding, r_data = -0.27)."""
import os, sys, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
RNN_ROOT = os.path.abspath("RNN_modeling"); GLM_ROOT = os.path.abspath(".")
for p in (RNN_ROOT, GLM_ROOT):
    if p not in sys.path: sys.path.insert(0, p)
import torch; torch.set_num_threads(4)
from rnn.task_latent import LatentCrossModalTask, LatentTaskConfig
from rnn.model import RecurrentNetwork, ModelConfig
from rnn.train_latent import LatentTrainer
from readout.export_latent import LatentRNNSessionExporter, balance_trials
from readout.export import ExportConfig
from readout.glm_readout import GLMReadout, ReadoutConfig
import configs.latent_network as C

CKPT = os.path.join(RNN_ROOT, "results", "checkpoints"); RESULTS = os.path.join(RNN_ROOT, "results")
TAG = sys.argv[1] if len(sys.argv) > 1 else "latent_v2sym_recurrent"
ck = LatentTrainer.load_checkpoint(os.path.join(CKPT, f"{TAG}.pt"))
model = RecurrentNetwork(ModelConfig(**ck["model_config"])); model.load_state_dict(ck["model_state"]); model.eval()
task = LatentCrossModalTask(LatentTaskConfig(**{**ck["task_config"], "block_len_range": C.EXPORT_BLOCK}), seed=C.SEED+100)
exp = LatentRNNSessionExporter(model, task, ExportConfig(
    target_deconv_mean=C.TARGET_DECONV_MEAN, observation_noise="poisson", rollout_noise=True, seed=7))
gdd = exp.build_glm_data_dict(n_streams=24, n_trials=C.EXPORT_N_TRIALS, rng_seed=2, obs_rng=np.random.default_rng(3))
gdd_b, per_cell, _ = balance_trials(gdd, keys=("context", "choice", "outcome"), rng=np.random.default_rng(0))
print(f"balanced battery: {per_cell}/cell x8 = {len(gdd_b)} trials")
rd = GLMReadout(RESULTS, mouse_ID="RNN", date="plot_bal", config=ReadoutConfig())
r = rd.fit(glm_data_dict=gdd_b, run_subpop=False, verbose=False)
resp = r["responsive"]; cpi = np.abs(r["cpi"])[resp]; gain = r["coupling_gain"][resp]
rr = float(np.corrcoef(cpi, gain)[0, 1])
b, a = np.polyfit(cpi, gain, 1)
# binned mean
bins = np.linspace(0, 1, 11); bc = 0.5*(bins[:-1]+bins[1:])
idx = np.digitize(cpi, bins)-1
bm = np.array([gain[idx==k].mean() if (idx==k).any() else np.nan for k in range(10)])
bs = np.array([gain[idx==k].std()/max(1,np.sqrt((idx==k).sum())) if (idx==k).any() else np.nan for k in range(10)])

fig, ax = plt.subplots(figsize=(6.4, 5))
ax.scatter(cpi, gain, s=22, c="0.6", alpha=0.5, edgecolor="none", zorder=1)
m = ~np.isnan(bm)
ax.fill_between(bc[m], (bm-bs)[m], (bm+bs)[m], color="0.8", zorder=2)
ax.plot(bc[m], bm[m], "-o", color="0.15", lw=2.5, ms=7, zorder=3)
xs = np.linspace(0, 1, 20); ax.plot(xs, a+b*xs, "--", color="#e8613c", lw=2, zorder=4)
ax.text(0.97, 0.95, f"r = {rr:.2f}", transform=ax.transAxes, ha="right", va="top", fontsize=17)
ax.set_xlabel("|CPI|   (0 = invariant, 1 = dependent)", fontsize=13)
ax.set_ylabel("ΔFDE (coupling − base)", fontsize=13)
ax.set_title(f"Model: coupling vs context preference\n(balanced battery, {TAG.replace('latent_','')})", fontsize=13)
ax.set_xlim(0, 1); ax.set_ylim(bottom=0); ax.spines[["top","right"]].set_visible(False)
plt.tight_layout()
out = os.path.join(RNN_ROOT, "report", "fig_coupling_vs_cpi_balanced.png")
plt.savefig(out, dpi=140); print(f"\nr(ΔFDE, |CPI|) = {rr:+.3f}  slope={b:+.4f}  (data r=-0.27; negative = CD<CI = biological)")
print("CI(|CPI|<0.1) mean gain=%.3f  CD(|CPI|>=0.8) mean gain=%.3f" % (
    gain[cpi<0.1].mean() if (cpi<0.1).any() else float('nan'),
    gain[cpi>=0.8].mean() if (cpi>=0.8).any() else float('nan')))
print("wrote", out)
