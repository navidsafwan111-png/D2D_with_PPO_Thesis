"""
train_v2.py -- train the v2 single-cell joint agent (Phase 2 of the upgrade).

    python train_v2.py --smoke                       # 2-5 min end-to-end check
    python train_v2.py --seed 0 --out results/v2_s0  # full run

PIPELINE
  1. Demonstrations: the marginal-gain rule (runner_v2.marginal_rule) plays
     the training distribution in parallel worker processes; its decisions,
     action masks and rewards are recorded.
  2. Warm start (behaviour cloning): the actor is trained to imitate the rule
     and the critic to predict the discounted return. PPO therefore starts
     from the rule's performance instead of from a random policy -- the main
     cause of v1's seed-to-seed spread (one seed reached only 78%).
  3. PPO fine-tuning with action masking (sb3-contrib MaskablePPO) on parallel
     environments, with domain randomisation over M, K, speed and R_min, so
     the policy sees every operating point it is evaluated on (v1 saw only
     M=60, v=10).
  4. Model selection on VALIDATION networks (seeds >= 1000, never the 0..9
     test seeds of the sweeps). The checkpoint with the best validation score
     is saved as <out>_best.zip; <out>_final.zip is the last one. The warm-
     started model is validated first, so _best is never worse on validation
     than the imitation of the rule.

CONSERVATIVE FINE-TUNING FROM A SAVED WARM START (recommended after run 1)
    python train_v2.py --seed 0 --init results/v2_s0_bc --out results/v2_s0_ft \
        --critic-warmup 300000 --lr 1e-5 --clip 0.05 --ent 0 --target-kl 0.005 \
        --ppo-epochs 3 --timesteps 1200000 --val-every 250000
  Run 1 (default settings) drifted AWAY from the rule (99.9% -> 79% of it in
  2.5M steps): the critic was still poor after imitation (MSE 7.5), so the
  advantages were noisy and PPO's steps plus the entropy bonus walked the
  policy off its good start. --init loads the imitation model (no new
  demonstrations), --critic-warmup trains ONLY the critic for that many steps
  (actor frozen), and the small lr / clip / KL limit / zero entropy keep each
  policy update close to the start. Checkpoint selection is unchanged: _best
  is only replaced by a model that scores higher on validation.

OUTPUT  <out>_best.zip, <out>_final.zip, <out>_bc.zip, <out>_val.csv, <out>_config.json

REQUIREMENTS  stable-baselines3>=2.2, sb3-contrib>=2.2, torch (CPU is fine).
"""
import argparse
import json
import os
import time
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from config import paper_config
from sweeps import TRAIN_REFERENCE

GRIDS = {
    # every operating point of the evaluation sweeps
    "full": dict(train_pairs=(20, 40, 60, 80, 100, 120, 140, 160),
                 train_cues=(10, 20, 40, 60, 80, 100),
                 train_speeds=(1.0, 5.0, 10.0, 20.0, 30.0),
                 train_rmin=(5.0, 10.0, 15.0)),
    # cheaper: the large-K / large-M corners are rarer
    "light": dict(train_pairs=(20, 40, 60, 80, 120, 160),
                  train_cues=(10, 20, 40, 100),
                  train_speeds=(1.0, 5.0, 10.0, 30.0),
                  train_rmin=(5.0, 10.0, 15.0)),
}

# validation points: one per regime, incl. one large speed-sweep point
VAL_POINTS = {
    "M20 K10 R5 v1":    dict(n_pairs=20, n_cues=10, rmin_cue_mbps=5.0, ue_speed=1.0),
    "M60 K10 R10 v1":   dict(n_pairs=60, n_cues=10, rmin_cue_mbps=10.0, ue_speed=1.0),
    "M120 K10 R5 v1":   dict(n_pairs=120, n_cues=10, rmin_cue_mbps=5.0, ue_speed=1.0),
    "M20 K60 R10 v1":   dict(n_pairs=20, n_cues=60, rmin_cue_mbps=10.0, ue_speed=1.0),
    "M60 K20 R10 v10":  dict(n_pairs=60, n_cues=20, rmin_cue_mbps=10.0, ue_speed=10.0),
    "M60 K20 R5 v30":   dict(n_pairs=60, n_cues=20, rmin_cue_mbps=5.0, ue_speed=30.0),
    "M160 K100 R10 v10": dict(n_pairs=160, n_cues=100, rmin_cue_mbps=10.0, ue_speed=10.0),
}


def train_cfg(args):
    cfg = paper_config(n_steps=args.episode_epochs, seed=args.seed, **TRAIN_REFERENCE)
    return replace(cfg, joint_agent=True, randomize_train=True, **GRIDS[args.grid])


def env_kwargs(args):
    return dict(reward_mode=args.reward, rank_by="gain")


# --------------------------------------------------------------------------- #
# environments
# --------------------------------------------------------------------------- #
def _mask_fn(env):
    return env.unwrapped.action_masks()


def make_env(cfg, kw, seed):
    def _f():
        from sb3_contrib.common.wrappers import ActionMasker
        from stable_baselines3.common.monitor import Monitor
        from joint_env_v2 import D2DJointEnvV2
        env = D2DJointEnvV2(cfg=replace(cfg, seed=seed), **kw)
        env = Monitor(env)
        env = ActionMasker(env, _mask_fn)
        env.reset(seed=seed)
        return env
    return _f


# --------------------------------------------------------------------------- #
# 1. demonstrations from the marginal-gain rule
# --------------------------------------------------------------------------- #
def _collect(job):
    cfg, kw, seed, n, gamma = job
    from joint_env_v2 import D2DJointEnvV2
    from runner_v2 import marginal_rule
    env = D2DJointEnvV2(cfg=replace(cfg, seed=seed), **kw)
    obs, _ = env.reset(seed=seed)
    O, MK, A, R, D = [], [], [], [], []
    while len(A) < n:
        mask = env.action_masks()
        a = marginal_rule(obs, mask, env)
        O.append(obs)
        MK.append(mask)
        A.append(a)
        obs, r, term, trunc, _ = env.step(a)
        R.append(r)
        D.append(term or trunc)
        if term or trunc:
            obs, _ = env.reset()                      # unseeded: fresh random point
    G = np.zeros(len(R), dtype=np.float32)
    g = 0.0
    for i in reversed(range(len(R))):
        if D[i]:
            g = 0.0
        g = R[i] + gamma * g
        G[i] = g
    return (np.asarray(O, np.float32), np.asarray(MK, bool),
            np.asarray(A, np.int64), G)


def collect_demos(args, cfg):
    kw = env_kwargs(args)
    per = int(np.ceil(args.bc_decisions / args.n_envs))
    jobs = [(cfg, kw, 50_000 + 97 * args.seed + i, per, args.gamma) for i in range(args.n_envs)]
    t0 = time.time()
    with Pool(args.n_envs) as pool:
        parts = pool.map(_collect, jobs)
    data = [np.concatenate([p[j] for p in parts]) for j in range(4)]
    print(f"  {len(data[2])} rule decisions in {time.time() - t0:.0f}s "
          f"(DEFER share {np.mean(data[2] == data[1].shape[1] - 1):.0%})", flush=True)
    return data


# --------------------------------------------------------------------------- #
# 2. behaviour cloning warm start
# --------------------------------------------------------------------------- #
def behaviour_clone(model, data, epochs, batch=512):
    import torch as th
    import torch.nn.functional as F
    O, MK, A, G = data
    pol = model.policy
    pol.set_training_mode(True)
    dev = pol.device
    obs, msk = th.as_tensor(O, device=dev), th.as_tensor(MK, device=dev)
    act, ret = th.as_tensor(A, device=dev), th.as_tensor(G, device=dev)
    n = len(A)
    for ep in range(epochs):
        perm = th.randperm(n, device=dev)
        tot_pi = tot_v = 0.0
        for idx in perm.split(batch):
            values, logp, _ = pol.evaluate_actions(obs[idx], act[idx], action_masks=msk[idx])
            loss_pi = -logp.mean()
            loss_v = F.mse_loss(values.flatten(), ret[idx])
            loss = loss_pi + 0.5 * loss_v
            pol.optimizer.zero_grad()
            loss.backward()
            th.nn.utils.clip_grad_norm_(pol.parameters(), 0.5)
            pol.optimizer.step()
            tot_pi += float(loss_pi.detach()) * len(idx)
            tot_v += float(loss_v.detach()) * len(idx)
        with th.no_grad():
            agree = []
            for idx in th.arange(n, device=dev).split(4096):
                dist = pol.get_distribution(obs[idx], action_masks=msk[idx].cpu().numpy())
                agree.append((dist.distribution.probs.argmax(-1) == act[idx]).float())
            acc = float(th.cat(agree).mean())
        print(f"  BC epoch {ep + 1}/{epochs}: actor NLL {tot_pi / n:.3f}, "
              f"critic MSE {tot_v / n:.3f}, agreement with rule {acc:.1%}", flush=True)
    pol.set_training_mode(False)


# --------------------------------------------------------------------------- #
# 4. validation and checkpoint selection
# --------------------------------------------------------------------------- #
def _val_rule(job):
    from config import paper_config as pc
    from runner_v2 import marginal_rule, run_v2_episode
    name, ov, seed, epochs = job
    cfg = replace(pc(n_steps=epochs, seed=seed, **ov), joint_agent=True)
    recs = run_v2_episode(cfg, marginal_rule)
    return name, seed, np.mean([r["sum_rate_mbps"] for r in recs]), \
        np.mean([r["n_violations"] for r in recs])


class Validator:
    def __init__(self, args):
        self.jobs = [(n, ov, 1000 + s, args.val_epochs)
                     for n, ov in VAL_POINTS.items() for s in range(args.val_seeds)]
        with Pool(min(args.n_envs, len(self.jobs))) as pool:
            res = pool.map(_val_rule, self.jobs)
        self.rule = {(n, s): (r, v) for n, s, r, v in res}

    def score(self, model):
        from config import paper_config as pc
        from runner_v2 import model_policy, run_v2_episode
        ratios, vr = [], []
        for name, ov, seed, epochs in self.jobs:
            cfg = replace(pc(n_steps=epochs, seed=seed, **ov), joint_agent=True)
            recs = run_v2_episode(cfg, model_policy(model))
            r = np.mean([x["sum_rate_mbps"] for x in recs])
            v = np.mean([x["n_violations"] for x in recs])
            rr, rv = self.rule[(name, seed)]
            ratios.append(r / max(rr, 1e-9))
            vr.append((v + 0.1) / (rv + 0.1))
        ratio, viol = float(np.mean(ratios)), float(np.mean(vr))
        # sum rate first; violations above the rule's are penalised
        return ratio - 0.10 * max(0.0, viol - 1.0), ratio, viol


def make_callback(args, validator, out):
    from stable_baselines3.common.callbacks import BaseCallback

    class ValCallback(BaseCallback):
        def __init__(self):
            super().__init__()
            self.best = -np.inf
            self.last = 0
            self.rows = []
            self.frozen = False

        def _actor_params(self):
            pol = self.model.policy
            return list(pol.mlp_extractor.policy_net.parameters()) + \
                list(pol.action_net.parameters())

        def _set_actor_frozen(self, frozen):
            for prm in self._actor_params():
                prm.requires_grad_(not frozen)
            self.frozen = frozen

        def _evaluate(self):
            t0 = time.time()
            s, ratio, viol = validator.score(self.model)
            self.rows.append(dict(timesteps=self.num_timesteps, score=s,
                                  sum_rate_vs_rule=ratio, violations_vs_rule=viol))
            import pandas as pd
            pd.DataFrame(self.rows).to_csv(f"{out}_val.csv", index=False)
            flag = ""
            if s > self.best:
                self.best = s
                self.model.save(f"{out}_best")
                flag = "  <- best, saved"
            print(f"  [val] t={self.num_timesteps:>9d}  sum rate {ratio:.1%} of rule, "
                  f"violations x{viol:.2f}  score {s:.3f} ({time.time() - t0:.0f}s){flag}",
                  flush=True)

        def _on_training_start(self):
            self._evaluate()
            if args.critic_warmup > 0:
                self._set_actor_frozen(True)
                print(f"  critic warm-up: actor frozen for the first "
                      f"{args.critic_warmup:,} steps", flush=True)

        def _on_step(self):
            if self.frozen and self.num_timesteps >= args.critic_warmup:
                self._set_actor_frozen(False)
                self.last = self.num_timesteps
                print(f"  critic warm-up done at t={self.num_timesteps:,}: "
                      f"actor unfrozen", flush=True)
            if not self.frozen and self.num_timesteps - self.last >= args.val_every:
                self.last = self.num_timesteps
                self._evaluate()
            return True

    return ValCallback()


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--timesteps", type=int, default=3_000_000)
    ap.add_argument("--n-envs", type=int, default=max(1, (os.cpu_count() or 2) - 1), dest="n_envs")
    ap.add_argument("--grid", choices=list(GRIDS), default="full")
    ap.add_argument("--episode-epochs", type=int, default=10, dest="episode_epochs")
    ap.add_argument("--reward", choices=["gain", "own"], default="gain")
    ap.add_argument("--bc-decisions", type=int, default=200_000, dest="bc_decisions")
    ap.add_argument("--bc-epochs", type=int, default=8, dest="bc_epochs")
    ap.add_argument("--no-bc", action="store_true", dest="no_bc")
    ap.add_argument("--init", default=None,
                    help="start from this saved MaskablePPO model (e.g. results/v2_s0_bc); "
                         "skips demonstrations and imitation")
    ap.add_argument("--critic-warmup", type=int, default=0, dest="critic_warmup",
                    help="train only the critic (actor frozen) for this many steps first")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--n-steps", type=int, default=1024, dest="n_steps")
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--ppo-epochs", type=int, default=5, dest="ppo_epochs")
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--clip", type=float, default=0.15)
    ap.add_argument("--ent", type=float, default=0.003)
    ap.add_argument("--target-kl", type=float, default=0.02, dest="target_kl")
    ap.add_argument("--val-every", type=int, default=500_000, dest="val_every")
    ap.add_argument("--val-seeds", type=int, default=2, dest="val_seeds")
    ap.add_argument("--val-epochs", type=int, default=2, dest="val_epochs")
    ap.add_argument("--smoke", action="store_true",
                    help="tiny run that exercises every stage (a few minutes)")
    args = ap.parse_args()
    if args.smoke:
        args.timesteps, args.bc_decisions, args.bc_epochs = 4096, 3000, 2
        args.n_steps, args.batch, args.val_every = 256, 256, 2048
        args.val_seeds, args.val_epochs, args.episode_epochs = 1, 1, 2
        args.grid, args.n_envs = "light", min(args.n_envs, 2)
    out = args.out or f"results/v2_s{args.seed}" + ("_smoke" if args.smoke else "")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(vars(args), open(f"{out}_config.json", "w"), indent=2)

    from sb3_contrib import MaskablePPO
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

    cfg = train_cfg(args)
    kw = env_kwargs(args)
    print(f"v2 training, seed {args.seed}: {args.timesteps:,} steps on {args.n_envs} envs, "
          f"grid={args.grid}, reward={args.reward}", flush=True)
    fns = [make_env(cfg, kw, 10_000 * (args.seed + 1) + i) for i in range(args.n_envs)]
    venv = SubprocVecEnv(fns) if args.n_envs > 1 else DummyVecEnv(fns)

    model = MaskablePPO(
        "MlpPolicy", venv, learning_rate=args.lr, n_steps=args.n_steps,
        batch_size=args.batch, n_epochs=args.ppo_epochs, gamma=args.gamma,
        gae_lambda=0.95, clip_range=args.clip, ent_coef=args.ent, vf_coef=0.5,
        max_grad_norm=0.5, target_kl=args.target_kl,
        policy_kwargs=dict(net_arch=dict(pi=[256, 256], vf=[256, 256])),
        seed=args.seed, device="cpu", verbose=0)

    if args.init:
        src = MaskablePPO.load(args.init, device="cpu")
        model.policy.load_state_dict(src.policy.state_dict())
        print(f"\n[1-2/4] initialised from {args.init} (no new demonstrations)", flush=True)
    elif not args.no_bc:
        print("\n[1/4] collecting demonstrations from the marginal-gain rule", flush=True)
        data = collect_demos(args, cfg)
        print("\n[2/4] behaviour cloning warm start", flush=True)
        behaviour_clone(model, data, args.bc_epochs)
        model.save(f"{out}_bc")

    print("\n[3/4] validation baseline (rule on validation networks)", flush=True)
    validator = Validator(args)
    print("\n[4/4] PPO fine-tuning", flush=True)
    t0 = time.time()
    model.learn(total_timesteps=args.timesteps, callback=make_callback(args, validator, out))
    model.save(f"{out}_final")
    venv.close()
    print(f"\ndone in {(time.time() - t0) / 3600:.2f} h -> {out}_best.zip (use this), "
          f"{out}_final.zip, {out}_val.csv")


if __name__ == "__main__":
    main()
