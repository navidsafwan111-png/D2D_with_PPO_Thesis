"""
fed_ppo.py — Federated PPO: one agent per cell, FedAvg between them.

=========================================================================
THE ARCHITECTURE
=========================================================================
    cell 0 ── PPO_0 ─┐
    cell 1 ── PPO_1 ─┤
      ...            ├──► FedAvg ──► global weights ──► broadcast back
    cell 6 ── PPO_6 ─┘

Each cell's agent trains ONLY on its own cell's observations. It never sees
another cell's channel gains, user positions or traffic. Every so often the
agents' WEIGHTS (not their data) are averaged into a global model, which is
then broadcast back to everyone. That is FedAvg, and it is the whole privacy
argument of your thesis: what crosses the network is a few hundred kilobytes
of neural-network parameters, never a user's trajectory or CSI.

WHY WEIGHTED AVERAGING, NOT A PLAIN MEAN
Cells are not equally busy. A cell that happened to serve 30 D2D pairs this
round has seen far more experience than one that served 4, and a plain mean
would give the quiet cell equal say. We weight each cell's contribution by how
many environment steps it actually trained on, which is standard FedAvg
(McMahan et al.) and matches what the F-MADDQN paper does with its `pi_k`
coefficients in eq. (19). Set `weighted=False` to get the plain mean if you
want that ablation for your report — it is a one-line change and a legitimate
experiment.

WHAT GETS AVERAGED
All of it: policy network, value network, and the feature extractor. They are
just tensors in a PyTorch state_dict. Integer buffers (step counters and the
like) are left alone — averaging them is meaningless and can corrupt state.

ONE MODEL OUT
Training ends with a single global model. That is the model `run_sweeps.py`
then evaluates zero-shot at every sweep point of every figure. Training a
separate model per sweep point would be ~550 training runs; it is also a
weaker claim. "One federated policy generalises across M, K, speed and R_min"
beats "we trained a specialist for each configuration."
"""

import copy
from pathlib import Path

import numpy as np
import torch

from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor

from config import SimConfig
from d2d_env import D2DModeSelectionEnv


# --------------------------------------------------------------------------
def fedavg(state_dicts, weights=None):
    """
    Average a list of PyTorch state_dicts.

    `weights` are per-client importance (e.g. number of training steps). They
    are normalised internally, so pass raw counts.

    Integer tensors are taken from the first client rather than averaged:
    they are counters and buffers, not learned parameters, and averaging them
    produces nonsense (a "mean step count" is not a step count).
    """
    n = len(state_dicts)
    if n == 0:
        raise ValueError("fedavg got no state dicts")
    if weights is None:
        weights = np.ones(n)
    weights = np.asarray(weights, dtype=float)
    if weights.sum() <= 0:
        weights = np.ones(n)
    weights = weights / weights.sum()

    out = copy.deepcopy(state_dicts[0])
    for key in out.keys():
        ref = state_dicts[0][key]
        if not torch.is_floating_point(ref):
            continue                          # counters/buffers: leave as-is
        acc = torch.zeros_like(ref, dtype=torch.float64)
        for w, sd in zip(weights, state_dicts):
            acc += float(w) * sd[key].to(torch.float64)
        out[key] = acc.to(ref.dtype)
    return out


# --------------------------------------------------------------------------
class FederatedPPO:
    """One PPO per cell, periodically averaged into a shared global policy."""

    def __init__(self, cfg: SimConfig, seed=0, verbose=0, **ppo_kwargs):
        self.cfg = cfg
        self.seed = seed
        self.n_cells = cfg.n_cells
        self.verbose = verbose

        defaults = dict(
            learning_rate=3e-4,
            # n_steps is per-cell rollout length between gradient updates.
            # SB3's default 2048 left each cell with only ~1 update per
            # federated round (400k steps / 20 rounds / 7 cells = 2857 steps),
            # i.e. ~20 updates for the whole run. 512 gives ~5 per round.
            n_steps=512,
            batch_size=128,
            n_epochs=10,
            gamma=0.99,
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=0.01,
            vf_coef=0.5,
            max_grad_norm=0.5,
            policy_kwargs=dict(net_arch=[128, 128]),
        )
        defaults.update(ppo_kwargs)

        self.agents = []
        self.envs = []
        for b in range(self.n_cells):
            env_cls = D2DModeSelectionEnv
            if getattr(cfg, "joint_agent", False):
                from joint_env import D2DJointEnv
                env_cls = D2DJointEnv
            env = Monitor(env_cls(cfg=cfg, cell_id=b))
            env.reset(seed=seed + b)
            model = PPO("MlpPolicy", env, seed=seed + b, verbose=0, **defaults)
            self.envs.append(env)
            self.agents.append(model)

        # Everyone starts from the SAME weights. Without this, round 1 averages
        # seven independently-initialised networks, which is close to averaging
        # noise and wastes the first several rounds.
        self._broadcast(self.agents[0].policy.state_dict())

    # ---------------------------------------------------------------- core
    def _broadcast(self, global_state):
        for agent in self.agents:
            agent.policy.load_state_dict(copy.deepcopy(global_state))

    def learn(self, total_timesteps, rounds=20, weighted=True, log_every=1):
        """
        Train for `rounds` federated rounds.

        Each round every cell trains locally for `total_timesteps // rounds //
        n_cells` steps, then weights are averaged and broadcast back.

        More rounds = tighter synchronisation but less local specialisation
        per round; fewer rounds = more specialisation but more drift before
        merging. This is the main federated hyperparameter worth sweeping for
        your report.
        """
        per_round = max(1, total_timesteps // max(1, rounds) // max(1, self.n_cells))
        history = []

        for r in range(rounds):
            states, sizes = [], []
            for b, agent in enumerate(self.agents):
                agent.learn(total_timesteps=per_round,
                            reset_num_timesteps=False,
                            progress_bar=False)
                states.append(copy.deepcopy(agent.policy.state_dict()))
                # Weight by experience actually gathered in this cell.
                sizes.append(self._experience_of(b, per_round))

            global_state = fedavg(states, weights=sizes if weighted else None)
            self._broadcast(global_state)

            stats = self._round_stats(r, sizes)
            history.append(stats)
            if self.verbose and (r % log_every == 0):
                print(f"  round {r + 1:3d}/{rounds}  "
                      f"steps/cell={per_round}  "
                      f"mean_sum_rate={stats['mean_sum_rate_mbps']:.2f} Mbps  "
                      f"mean_viol={stats['mean_violations']:.2f}")

        self.global_state = global_state
        return history

    def _experience_of(self, cell_id, per_round):
        """
        How much real experience cell `cell_id` contributed this round.

        We use the number of D2D pairs it was actually responsible for, scaled
        by the steps it ran: a cell with no pairs contributes nothing useful
        and should not dilute the average. This is the `pi_k` weight of the
        F-MADDQN paper's eq. (19), made concrete.
        """
        env = self.envs[cell_id].unwrapped
        n_pairs = len(getattr(env, "pair_list", [])) or 0
        return max(1, n_pairs) * per_round

    def _round_stats(self, r, sizes):
        rates, viols = [], []
        for env in self.envs:
            log = getattr(env.unwrapped, "epoch_log", [])
            if log:
                rates.append(np.mean([e["sum_rate"] for e in log[-20:]]) / 1e6)
                viols.append(np.mean([e["n_violations"] for e in log[-20:]]))
        return {
            "round": r,
            "mean_sum_rate_mbps": float(np.mean(rates)) if rates else float("nan"),
            "mean_violations": float(np.mean(viols)) if viols else float("nan"),
            "client_weights": list(map(float, sizes)),
        }

    # ---------------------------------------------------------------- io
    def save(self, path):
        """
        Save the GLOBAL model — one file, the artefact everything downstream
        evaluates. Per-cell models are intermediate state and are not saved;
        after the final aggregation they are all identical to the global one
        anyway.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.agents[0].policy.load_state_dict(self.global_state)
        self.agents[0].save(str(path))
        return str(path) + ".zip"

    @staticmethod
    def load(path):
        """Load the global model for evaluation."""
        return PPO.load(str(path))
