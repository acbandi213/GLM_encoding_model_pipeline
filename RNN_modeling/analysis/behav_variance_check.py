"""
behav_variance_check.py
=======================
The A2 mechanism gate for the behavioral-variance-dominance model: train the closed-loop
behavioral net, then decompose its population activity variance. The hypothesis (the whole
Phase-4 pivot) requires the DOMINANT shared modes to be context-INVARIANT BEHAVIOR
(movement / choice / outcome), NOT context. This is checked directly from the hidden
activity — no GLM readout needed — so it gates whether to build the full coupling readout.

Reports, over a held-out rollout:
  * variance of the population activity linearly explained by MOVEMENT vs by CONTEXT;
  * for the top PCs (dominant shared modes): variance explained, and whether each is
    movement-encoding (R^2 on the motor traces) or context-encoding (R^2 on context).

    python RNN_modeling/analysis/behav_variance_check.py --n_units 128 --iters 1200 --behav_gain 1.0
"""
import argparse, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RNN_ROOT = os.path.abspath(os.path.join(HERE, os.pardir))
GLM_ROOT = os.path.abspath(os.path.join(RNN_ROOT, os.pardir))
for p in (RNN_ROOT, GLM_ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)
import torch  # noqa: E402
torch.set_num_threads(6)
from rnn.model_ppc import PPCRecurrentNetwork, PPCModelConfig                # noqa: E402
from rnn.task_behav import BehavCrossModalTask, BehavTaskConfig, N_MOTOR, CTX_VISUAL  # noqa: E402
from rnn.train_behav import BehavTrainer, BehavTrainConfig                   # noqa: E402


def _r2_multi(Y, X):
    """Fraction of total variance of Y (n,d) linearly explained by design X (n,k)."""
    Xc = np.column_stack([np.ones(len(X)), X])
    beta, *_ = np.linalg.lstsq(Xc, Y, rcond=None)
    resid = Y - Xc @ beta
    ss_res = (resid ** 2).sum(); ss_tot = ((Y - Y.mean(0)) ** 2).sum()
    return 1.0 - ss_res / (ss_tot + 1e-12)


@torch.no_grad()
def rollout_collect(model, task, n_trials=120, eval_B=64):
    model.eval(); task.reset(eval_B)
    prev_choice = np.zeros(eval_B, np.float32); prev_reward = np.zeros(eval_B, np.float32)
    T = task.cfg.n_timesteps
    H, MOT, POS, CTX = [], [], [], []
    for _ in range(n_trials):
        meta = task.new_trial(prev_choice, prev_reward)
        h = model.init_hidden(eval_B); motor_prev = None; W_eff_T = model.effective_W_rec().T
        hh, mm, pp = [], [], []
        for t in range(T):
            x = task.input_at(motor_prev, 0.0)
            h = model.step(torch.tensor(x), h, noise=True, W_eff_T=W_eff_T)
            motor = model.motor_readout(h).cpu().numpy()
            motor_prev = motor
            hh.append(h.cpu().numpy()); mm.append(motor); pp.append(task._pos.copy())
        choice, reward = task.choice_and_reward()
        prev_choice = (2 * choice - 1).astype(np.float32); prev_reward = (2 * reward - 1).astype(np.float32)
        H.append(np.stack(hh, 1)); MOT.append(np.stack(mm, 1)); POS.append(np.stack(pp, 1))
        CTX.append(np.repeat(meta['context'][:, None], T, axis=1))
    # (trials, B, T, .) -> (samples, .)
    def flat(a): return np.concatenate(a, 0).reshape(-1, a[0].shape[-1]) if a[0].ndim == 3 else np.concatenate(a, 0).reshape(-1)
    Hs = np.concatenate(H, 0).reshape(-1, H[0].shape[-1])
    Mot = np.concatenate(MOT, 0).reshape(-1, N_MOTOR)
    Pos = np.concatenate(POS, 0).reshape(-1)
    Ctx = np.concatenate(CTX, 0).reshape(-1)
    return Hs, Mot, Pos, Ctx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_units", type=int, default=128)
    ap.add_argument("--iters", type=int, default=1200)
    ap.add_argument("--behav_gain", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--save", action="store_true", help="save a checkpoint for the export/readout stage")
    a = ap.parse_args()

    tc = BehavTaskConfig(behav_gain=a.behav_gain)
    ckpath = os.path.join(RNN_ROOT, "results", "checkpoints",
                          f"behav_N{a.n_units}_bg{a.behav_gain}_s{a.seed}.pt")
    model = PPCRecurrentNetwork(PPCModelConfig(
        n_units=a.n_units, n_inputs=tc.n_inputs, coupling_mode='homogeneous',
        n_motor=N_MOTOR, seed=a.seed))
    tr = BehavTrainer(model, BehavCrossModalTask(tc, seed=a.seed),
                      BehavTrainConfig(n_iterations=a.iters, seed=a.seed))
    if a.save and os.path.exists(ckpath):
        ck = BehavTrainer.load_checkpoint(ckpath)
        model.load_state_dict(ck["model_state"]); model.eval()
        print(f"loaded existing {ckpath}")
        ev = {"acc_steady": ck.get("steady_acc", float("nan"))}
    else:
        print(f"=== training behavioral net N={a.n_units} behav_gain={a.behav_gain} seed={a.seed} ===")
        tr.train(verbose=True)
        ev = tr.evaluate(n_trials=120)
        if a.save:
            tr.save_checkpoint(ckpath, extra={"steady_acc": ev["acc_steady"]})
    print(f"  steady-state accuracy = {ev['acc_steady']:.3f}")

    H, Mot, Pos, Ctx = rollout_collect(model, BehavCrossModalTask(tc, seed=a.seed + 50))
    # movement design = motor traces + self-paced position (all context-invariant behavior)
    move = np.column_stack([Mot, Pos])
    ctx_ind = (Ctx == CTX_VISUAL).astype(float)[:, None]
    Hc = H - H.mean(0)

    r2_move = _r2_multi(Hc, move - move.mean(0))
    r2_ctx = _r2_multi(Hc, ctx_ind - ctx_ind.mean(0))
    print("\n=== A2 VARIANCE DECOMPOSITION (population activity) ===")
    print(f"  variance explained by MOVEMENT (motor+position): {r2_move*100:5.1f}%   <- want DOMINANT")
    print(f"  variance explained by CONTEXT:                   {r2_ctx*100:5.1f}%   <- want small")

    # top PCs: are the dominant shared modes movement or context?
    U, S, Vt = np.linalg.svd(Hc, full_matrices=False)
    varexp = (S ** 2) / (S ** 2).sum()
    scores = U[:, :6] * S[:6]
    print("\n  dominant shared modes (top PCs):  PC  var%   R2_movement  R2_context")
    for k in range(6):
        pk = scores[:, k:k+1]
        r2m = _r2_multi(pk, move - move.mean(0)); r2c = _r2_multi(pk, ctx_ind - ctx_ind.mean(0))
        tag = "MOVEMENT" if r2m > r2c else "context"
        print(f"    PC{k+1}: {varexp[k]*100:5.1f}%   {r2m:6.3f}      {r2c:6.3f}   -> {tag}")
    print(f"\n  VERDICT: {'PASS — movement dominates the shared modes' if r2_move > 3*max(r2_ctx,1e-3) and r2_move > 0.3 else 'CHECK — movement does not clearly dominate'}")


if __name__ == "__main__":
    main()
