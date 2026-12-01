"""
runner.py — episode drivers that do NOT depend on Gymnasium.

Keeping this separate matters for two reasons:
  1. You can develop and unit-test the whole physics + baseline stack before
     installing any RL library.
  2. `evaluate.py` can compare a trained policy against the baselines using
     one shared loop, which is what makes the comparison honest.
"""

import numpy as np

from network import D2DNetwork


def run_baseline_episode(cfg, scheme_fn, seed=None):
    """
    Run one full episode under a fixed (non-learned) scheme.

    Uses the SAME D2DNetwork class, seed handling and evaluate() call as the
    Gym environment, so results are directly comparable. This function is the
    concrete implementation of your roadmap's "isolate variables: identical
    random seed, channel realisations and mobility trajectories".
    """
    rng = np.random.default_rng(seed if seed is not None else cfg.seed)
    net = D2DNetwork(cfg, rng=rng)
    records = []
    for epoch in range(cfg.n_steps):
        assignment = scheme_fn(net)
        result = net.evaluate(assignment)
        records.append(_record(epoch, result, net))
        net.commit_modes(assignment.modes)
        net.advance_slot()
    return records


def run_policy_episode(cfg, env, model, deterministic=True):
    """
    Run one full episode under a trained Stable-Baselines3 policy.

    `env` must already be reset with the seed you want. Returns the same record
    schema as run_baseline_episode, so both feed the same DataFrame.
    """
    obs, _ = env.reset(seed=cfg.seed)
    records = []
    done = False
    while not done:
        action, _ = model.predict(obs, deterministic=deterministic)
        obs, _, terminated, truncated, info = env.step(action)
        if "sum_rate_mbps" in info:
            records.append({
                "epoch": info["epoch"],
                "sum_rate_mbps": info["sum_rate_mbps"],
                "n_violations": info["n_violations"],
                "n_mode_changes": info["n_mode_changes"],
                "mean_cue_mbps": np.nan,
                "csi_rho": info["csi_rho"],
            })
        done = terminated or truncated
    return records


def run_policy_episode_multicell(cfg, env, model, deterministic=True):
    """
    Run one full episode with the trained policy acting in EVERY cell.

    This is the evaluation counterpart of `run_baseline_episode` and is built
    the same way: ONE network (same seed, so same users, channels and
    trajectories as the baselines), ONE assignment per epoch covering all
    cells, scored by the SAME `net.evaluate()` call.

    Each epoch, cell by cell, the policy picks a mode for every pair that
    cell serves -- seeing only that pair's local observation, exactly as in
    federated training -- and the deterministic controller resolves relay and
    RB within the pair's own cell. Pairs in different cells therefore share
    the network and interfere with each other, as they do for greedy.

    FIX (bug #12): the previous evaluation scored PPO on the centre cell only
    while every baseline was summed over all 7 cells, so PPO appeared to reach
    ~1/7 (12-14%) of JMSRA at every sweep point. With n_cells=1 the two
    procedures are identical.
    """
    from network import Assignment
    env.reset(seed=cfg.seed)
    net = env.net
    records = []
    for epoch in range(cfg.n_steps):
        assignment = Assignment(cfg.n_pairs)
        env.assignment = assignment
        for b in range(cfg.n_cells):
            env.cell_id = b
            env._refresh_pair_list()
            for i, m in enumerate(list(env.pair_list)):
                env.cursor = i
                obs = env._observe()
                action, _ = model.predict(obs, deterministic=deterministic)
                mode = int(action)
                out = env.controller.resolve(net, assignment, int(m), mode)
                if not out["feasible"]:
                    out = env.controller.fallback(net, assignment, int(m))
                    mode = out["mode"]
                if out["feasible"]:
                    assignment.set(int(m), mode, out["relay"], out["cue"])
        result = net.evaluate(assignment)
        records.append(_record(epoch, result, net))
        net.commit_modes(assignment.modes)
        net.advance_slot()
    return records


def _jain(x):
    """Jain's fairness index over ALL D2D pairs (unserved pairs count as 0)."""
    x = np.asarray(x, dtype=float)
    s2 = float((x * x).sum())
    return float(x.sum() ** 2 / (len(x) * s2)) if s2 > 0 else 0.0


def _record(epoch, result, net):
    rates = result["d2d_rates"]
    return {
        "epoch": epoch,
        "served_pairs": int(np.sum(np.asarray(rates) > 0)),
        "jain": _jain(rates),
        "sum_rate_mbps": result["sum_rate"] / 1e6,
        "n_violations": result["n_violations"],
        "n_outage": result["n_outage"],
        "n_mode_changes": result["n_mode_changes"],
        "overhead_rb": result.get("overhead_rb", 0),
        "mean_cue_mbps": float(result["cue_rates"].mean() / 1e6),
        "csi_rho": net.csi_reliability,
    }
