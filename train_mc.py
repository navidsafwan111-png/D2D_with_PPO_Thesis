"""
train_mc.py -- Phase M3: train the 7-cell joint agent.

    python train_mc.py --smoke                                   # minutes, checks every stage
    python train_mc.py --mode shared --seed 0 --out results/mc_s0
    python train_mc.py --mode fedavg --seed 0 --out results/mc_fed_s0

PIPELINE
  1. Demonstrations: a teacher rule (default coord_rule, --teacher) decides at
     every gNB of randomly drawn 7-cell networks (joint_env_mc.TRAIN_GRID).
  2. Behaviour cloning: the actor imitates the teacher, the critic learns the
     discounted return (train_v2.behaviour_clone). Saved as <out>_bc.zip.
  3. Reinforcement learning with MaskablePPO, either
       --mode shared   one policy, every gNB's decisions are training samples
                       (parameter sharing; decentralised execution). Cheap:
                       every simulated decision is a sample.
       --mode fedavg   federated averaging. In each round every cell b trains
                       its own copy of the global model on an environment in
                       which only ITS decisions are samples and the other six
                       cells act with the frozen global model; the seven
                       copies are then averaged (FedAvg, equal weights) into
                       the next global model. Each gNB trains only on its own
                       cell's experience, but each local sample costs a whole
                       network's worth of simulation (about 6x the shared
                       mode per sample).
  4. Checkpoint selection on validation networks (seeds >= 1000; the test
     seeds of the sweeps are 0..9) by UTILITY, the same trade-off the reward
     uses: U = sum rate - price x violations, price = --viol-price Mbps per
     violation (default 10 x lam, i.e. what the reward charges). Score =
     1 + mean over validation networks of (U_agent - U_teacher) / rate_teacher,
     so 1.0 = as good as the teacher, and fewer violations count as a gain.

The reward's violation weight --lam sets the rate/violation trade-off the
agent is trained for (see joint_env_mc.py). Train several --lam values to get
a learned trade-off curve to compare with the rules' margin curve.

OUTPUT  <out>_best.zip (use this), <out>_final.zip, <out>_bc.zip,
        <out>_val.csv, <out>_config.json
REQUIREMENTS  stable-baselines3>=2.2, sb3-contrib>=2.2, torch (CPU is fine).
"""
import argparse
import json
import os
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from joint_env_mc import TRAIN_GRID, TEACHERS, D2DMultiCellEnv, mc_cfg

GRIDS = {
    "full": TRAIN_GRID,
    "small": dict(n_pairs=(70, 140), rmin=(5.0, 10.0), speed=(1.0, 5.0, 10.0)),
}

VAL_POINTS = {
    "M70 R5 v1":   dict(n_pairs=70, rmin=5.0, speed=1.0),
    "M140 R10 v1": dict(n_pairs=140, rmin=10.0, speed=1.0),
    "M210 R5 v1":  dict(n_pairs=210, rmin=5.0, speed=1.0),
    "M140 R5 v10": dict(n_pairs=140, rmin=5.0, speed=10.0),
    "M210 R10 v5": dict(n_pairs=210, rmin=10.0, speed=5.0),
}


def env_kwargs(args, learner_cells=None, background=None):
    return dict(grid=GRIDS[args.grid], learner_cells=learner_cells,
                background=background or args.teacher, lam=args.lam,
                cand_qos=args.cand_qos, episode_epochs=args.episode_epochs)


def _mask_fn(env):
    return env.unwrapped.action_masks()


def make_env(kw, seed):
    def _f():
        from sb3_contrib.common.wrappers import ActionMasker
        from stable_baselines3.common.monitor import Monitor
        env = D2DMultiCellEnv(seed=seed, **kw)
        env = Monitor(env)
        env = ActionMasker(env, _mask_fn)
        env.reset(seed=seed)
        return env
    return _f


def make_venv(kw, n_envs, base_seed):
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
    fns = [make_env(kw, base_seed + i) for i in range(n_envs)]
    return SubprocVecEnv(fns) if n_envs > 1 else DummyVecEnv(fns)


def new_model(args, venv):
    from sb3_contrib import MaskablePPO
    return MaskablePPO(
        "MlpPolicy", venv, learning_rate=args.lr, n_steps=args.n_steps,
        batch_size=args.batch, n_epochs=args.ppo_epochs, gamma=args.gamma,
        gae_lambda=0.95, clip_range=args.clip, ent_coef=args.ent, vf_coef=0.5,
        max_grad_norm=0.5, target_kl=args.target_kl,
        policy_kwargs=dict(net_arch=dict(pi=[256, 256], vf=[256, 256])),
        seed=args.seed, device="cpu", verbose=0)


# --------------------------------------------------------------------------- #
# 1. demonstrations
# --------------------------------------------------------------------------- #
def _collect(job):
    kw, seed, n, gamma, teacher = job
    from multicell import DEFER
    from joint_env_mc import N_SLOT
    env = D2DMultiCellEnv(seed=seed, **kw)
    obs, _ = env.reset(seed=seed)
    O, MK, A, R, D = [], [], [], [], []
    t = TEACHERS[teacher]
    while len(A) < n:
        mask = env.action_masks()
        a = t(env._point[2])
        a = N_SLOT if a == DEFER else a
        O.append(obs)
        MK.append(mask)
        A.append(a)
        obs, r, term, trunc, _ = env.step(a)
        R.append(r)
        D.append(term or trunc)
        if term or trunc:
            obs, _ = env.reset()
    G = np.zeros(len(R), dtype=np.float32)
    g = 0.0
    for i in reversed(range(len(R))):
        if D[i]:
            g = 0.0
        g = R[i] + gamma * g
        G[i] = g
    return (np.asarray(O, np.float32), np.asarray(MK, bool), np.asarray(A, np.int64), G)


def collect_demos(args):
    kw = env_kwargs(args)
    per = int(np.ceil(args.bc_decisions / args.n_envs))
    jobs = [(kw, 70_000 + 97 * args.seed + i, per, args.gamma, args.teacher)
            for i in range(args.n_envs)]
    t0 = time.time()
    with Pool(args.n_envs) as pool:
        parts = pool.map(_collect, jobs)
    data = [np.concatenate([p[j] for p in parts]) for j in range(4)]
    print(f"  {len(data[2])} teacher decisions in {time.time() - t0:.0f}s "
          f"(DEFER share {np.mean(data[2] == data[1].shape[1] - 1):.0%})", flush=True)
    return data


# --------------------------------------------------------------------------- #
# 4. validation
# --------------------------------------------------------------------------- #
def _val_teacher(job):
    from joint_env_mc import run_mc_episode, teacher_policy
    name, ov, seed, epochs, teacher, cand_qos = job
    cfg = mc_cfg(ov["n_pairs"], ov["rmin"], ov["speed"], seed, epochs)
    recs = run_mc_episode(cfg, teacher_policy(teacher), cand_qos=cand_qos)
    return name, seed, np.mean([r["sum_rate_mbps"] for r in recs]), \
        np.mean([r["n_violations"] for r in recs])


def _val_model(job):
    from sb3_contrib import MaskablePPO
    from joint_env_mc import model_policy, run_mc_episode
    name, ov, seed, epochs, path, cand_qos = job
    model = MaskablePPO.load(path, device="cpu")
    cfg = mc_cfg(ov["n_pairs"], ov["rmin"], ov["speed"], seed, epochs)
    recs = run_mc_episode(cfg, model_policy(model), cand_qos=cand_qos)
    return name, seed, np.mean([r["sum_rate_mbps"] for r in recs]), \
        np.mean([r["n_violations"] for r in recs])


class Validator:
    """Scores a saved model on the validation networks against the teacher,
    in parallel worker processes."""

    def __init__(self, args):
        self.args = args
        self.jobs = [(n, ov, 1000 + s, args.val_epochs)
                     for n, ov in VAL_POINTS.items() for s in range(args.val_seeds)]
        with Pool(min(args.n_envs, len(self.jobs))) as pool:
            res = pool.map(_val_teacher, [j + (args.teacher, args.cand_qos) for j in self.jobs])
        self.ref = {(n, s): (r, v) for n, s, r, v in res}
        tot = np.mean([r for r, _ in self.ref.values()]), np.mean([v for _, v in self.ref.values()])
        print(f"  teacher on validation: {tot[0]:.1f} Mbps, {tot[1]:.2f} violations/epoch",
              flush=True)

    def score(self, model):
        path = f"{self.args.out}_valtmp"
        model.save(path)
        with Pool(min(self.args.n_envs, len(self.jobs))) as pool:
            res = pool.map(_val_model, [j + (path + ".zip", self.args.cand_qos) for j in self.jobs])
        price = self.args.viol_price
        ratios, vr, du = [], [], []
        for n, s, r, v in res:
            rr, rv = self.ref[(n, s)]
            ratios.append(r / max(rr, 1e-9))
            vr.append((v + 0.1) / (rv + 0.1))
            du.append(((r - price * v) - (rr - price * rv)) / max(rr, 1e-9))
        ratio, viol = float(np.mean(ratios)), float(np.mean(vr))
        return 1.0 + float(np.mean(du)), ratio, viol


# --------------------------------------------------------------------------- #
# 3b. federated averaging
# --------------------------------------------------------------------------- #
def fedavg_state(states, weights):
    """Weighted average of policy state_dicts (all tensors are float)."""
    w = np.asarray(weights, dtype=float)
    w = w / w.sum()
    avg = {}
    for key in states[0]:
        avg[key] = sum(float(wi) * st[key] for wi, st in zip(w, states))
    return avg


def train_fedavg(args, global_model, validator, out):
    import pandas as pd
    from sb3_contrib import MaskablePPO
    n_cells = 7
    rows, best = [], -np.inf
    gpath = f"{out}_global"
    s, ratio, viol = validator.score(global_model)
    rows.append(dict(round=0, timesteps=0, score=s, sum_rate_vs_teacher=ratio,
                     violations_vs_teacher=viol))
    best = s
    global_model.save(f"{out}_best")
    print(f"  [val] round 0: sum rate {ratio:.1%} of teacher, violations x{viol:.2f} "
          f"score {s:.3f}  <- best, saved", flush=True)
    steps = 0
    for rnd in range(1, args.rounds + 1):
        t0 = time.time()
        global_model.save(gpath)
        states = []
        for b in range(n_cells):
            kw = env_kwargs(args, learner_cells={b}, background=f"model:{gpath}.zip")
            venv = make_venv(kw, args.n_envs, 1_000_000 * (args.seed + 1) + 10_000 * rnd + 100 * b)
            local = new_model(args, venv)
            local.policy.load_state_dict(global_model.policy.state_dict())
            if rnd == 1 and args.critic_warmup > 0:
                _train_critic_only(local, args.critic_warmup)
            local.learn(total_timesteps=args.local_steps, reset_num_timesteps=True)
            states.append({k: v.detach().clone() for k, v in local.policy.state_dict().items()})
            venv.close()
        global_model.policy.load_state_dict(fedavg_state(states, [1.0] * n_cells))
        steps += n_cells * args.local_steps
        s, ratio, viol = validator.score(global_model)
        flag = ""
        if s > best:
            best = s
            global_model.save(f"{out}_best")
            flag = "  <- best, saved"
        rows.append(dict(round=rnd, timesteps=steps, score=s, sum_rate_vs_teacher=ratio,
                         violations_vs_teacher=viol))
        pd.DataFrame(rows).to_csv(f"{out}_val.csv", index=False)
        print(f"  [val] round {rnd}: sum rate {ratio:.1%} of teacher, violations x{viol:.2f} "
              f"score {s:.3f}  ({(time.time() - t0) / 60:.0f} min){flag}", flush=True)
    return global_model


def _train_critic_only(model, steps):
    """Fit the critic with the actor frozen (same idea as train_v2's
    --critic-warmup), so the first policy updates see sensible advantages."""
    pol = model.policy
    actor = list(pol.mlp_extractor.policy_net.parameters()) + list(pol.action_net.parameters())
    for p in actor:
        p.requires_grad_(False)
    model.learn(total_timesteps=steps, reset_num_timesteps=True)
    for p in actor:
        p.requires_grad_(True)


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["shared", "fedavg"], default="shared")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--n-envs", type=int, default=max(1, (os.cpu_count() or 2) - 1), dest="n_envs")
    ap.add_argument("--grid", choices=list(GRIDS), default="full")
    ap.add_argument("--episode-epochs", type=int, default=3, dest="episode_epochs")
    ap.add_argument("--teacher", choices=list(TEACHERS), default="coord")
    ap.add_argument("--cand-qos", choices=["local", "global"], default="local", dest="cand_qos")
    ap.add_argument("--lam", type=float, default=3.0,
                    help="violation weight in the reward: a full violation costs as much "
                         "as lam x 10 Mbps of sum rate")
    ap.add_argument("--viol-price", type=float, default=None, dest="viol_price",
                    help="Mbps per violation in the checkpoint-selection utility "
                         "(default 10 x lam, the reward's own price)")
    ap.add_argument("--bc-decisions", type=int, default=150_000, dest="bc_decisions")
    ap.add_argument("--bc-epochs", type=int, default=8, dest="bc_epochs")
    ap.add_argument("--bc-lr", type=float, default=3e-4, dest="bc_lr",
                    help="learning rate of the imitation stage only")
    ap.add_argument("--init", default=None, help="start from this saved model; skips imitation")
    ap.add_argument("--soften", type=float, default=1.0,
                    help="scale the actor's output layer by this factor before PPO "
                         "(< 1 = less certain imitation start, more exploration; e.g. 0.3)")
    ap.add_argument("--critic-warmup", type=int, default=200_000, dest="critic_warmup")
    # shared mode
    ap.add_argument("--timesteps", type=int, default=2_000_000)
    ap.add_argument("--val-every", type=int, default=250_000, dest="val_every")
    # fedavg mode
    ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument("--local-steps", type=int, default=30_000, dest="local_steps")
    # PPO
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--n-steps", type=int, default=1024, dest="n_steps")
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--ppo-epochs", type=int, default=4, dest="ppo_epochs")
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--clip", type=float, default=0.1)
    ap.add_argument("--ent", type=float, default=0.001)
    ap.add_argument("--target-kl", type=float, default=0.01, dest="target_kl")
    ap.add_argument("--val-seeds", type=int, default=2, dest="val_seeds")
    ap.add_argument("--val-epochs", type=int, default=2, dest="val_epochs")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        args.timesteps, args.bc_decisions, args.bc_epochs = 2048, 6000, 10
        args.n_steps, args.batch, args.val_every = 256, 256, 1024
        args.val_seeds, args.val_epochs, args.episode_epochs = 1, 1, 1
        args.grid, args.n_envs, args.critic_warmup = "small", min(args.n_envs, 2), 512
        args.rounds, args.local_steps = 1, 512
        global VAL_POINTS
        VAL_POINTS = {"M70 R5 v1": VAL_POINTS["M70 R5 v1"]}
    if args.viol_price is None:
        args.viol_price = 10.0 * args.lam
    tag = "mc_fed" if args.mode == "fedavg" else "mc"
    args.out = args.out or f"results/{tag}_s{args.seed}" + ("_smoke" if args.smoke else "")
    out = args.out
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(vars(args), open(f"{out}_config.json", "w"), indent=2)

    from sb3_contrib import MaskablePPO
    print(f"7-cell training ({args.mode}), seed {args.seed}, lam={args.lam} "
          f"(selection price {args.viol_price:g} Mbps/violation), teacher={args.teacher}, "
          f"candidates qos={args.cand_qos}, grid={args.grid}, {args.n_envs} envs", flush=True)

    venv = make_venv(env_kwargs(args), args.n_envs, 10_000 * (args.seed + 1))
    model = new_model(args, venv)
    if args.init:
        src = MaskablePPO.load(args.init, device="cpu")
        model.policy.load_state_dict(src.policy.state_dict())
        print(f"\n[1-2/4] initialised from {args.init}", flush=True)
    else:
        print(f"\n[1/4] demonstrations from the {args.teacher} rule", flush=True)
        data = collect_demos(args)
        print("\n[2/4] behaviour cloning", flush=True)
        from train_v2 import behaviour_clone
        # Imitation needs a much larger step than the careful PPO updates:
        # with the PPO rate (3e-5) the actor barely moves and ends up always
        # choosing DEFER, the most common teacher action. PPO resets the rate
        # to --lr itself at its first update.
        for g in model.policy.optimizer.param_groups:
            g["lr"] = args.bc_lr
        behaviour_clone(model, data, args.bc_epochs)
        for g in model.policy.optimizer.param_groups:
            g["lr"] = args.lr
        defer_share = float(np.mean(data[2] == data[1].shape[1] - 1))
        print(f"  (always choosing DEFER would agree {defer_share:.1%} of the time; "
              f"imitation has worked only if the agreement above is clearly higher)",
              flush=True)
        model.save(f"{out}_bc")

    if args.soften != 1.0:
        # Imitation drives the actor to near-certainty (NLL ~0.002, i.e. the
        # teacher's action has probability ~0.998), so PPO never tries
        # anything else and cannot improve. Scaling the last actor layer
        # keeps the teacher's ranking but makes the policy explore.
        import torch as th
        with th.no_grad():
            model.policy.action_net.weight.mul_(args.soften)
            model.policy.action_net.bias.mul_(args.soften)
        print(f"  actor logits scaled by {args.soften} so that PPO explores", flush=True)

    print("\n[3/4] validation reference (teacher on validation networks)", flush=True)
    validator = Validator(args)
    t0 = time.time()
    if args.mode == "shared":
        print("\n[4/4] PPO, one shared policy at every gNB", flush=True)
        from train_v2 import make_callback
        model.learn(total_timesteps=args.timesteps, callback=make_callback(args, validator, out))
        venv.close()
    else:
        venv.close()
        print(f"\n[4/4] FedAvg: {args.rounds} rounds x 7 cells x {args.local_steps:,} local steps",
              flush=True)
        model = train_fedavg(args, model, validator, out)
    model.save(f"{out}_final")
    print(f"\ndone in {(time.time() - t0) / 3600:.2f} h -> {out}_best.zip (use this), "
          f"{out}_final.zip, {out}_val.csv")


if __name__ == "__main__":
    main()
