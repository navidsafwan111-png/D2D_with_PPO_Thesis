"""Evaluation loop for the joint agent, mirroring runner.run_policy_episode_multicell."""
import numpy as np
from network import Assignment
from runner import _record


def run_joint_policy_episode_multicell(cfg, env, model, deterministic=True):
    """The joint policy decides in EVERY cell of ONE shared network, and is
    scored by the same net.evaluate() the baselines are scored by."""
    env.reset(seed=cfg.seed)
    net = env.net
    records = []
    for epoch in range(cfg.n_steps):
        assignment = Assignment(cfg.n_pairs)
        env.assignment = assignment
        for b in range(cfg.n_cells):
            env.cell_id = b
            env._refresh_pair_list()
            env.pair_list = list(env.pair_list)
            # Index loop, not a snapshot: _maybe_reorder rewrites each round's
            # segment in place, exactly as it does during training.
            for i in range(len(env.pair_list)):
                env.cursor = i
                env._maybe_reorder(i)
                m = int(env.pair_list[i])
                env._m = int(m)
                env._cands = env._build_candidates(int(m))
                if not env._cands:
                    continue
                obs = env._observe()
                a, _ = model.predict(obs, deterministic=deterministic)
                a = int(a)
                if a < len(env._cands):
                    c = env._cands[a]
                    assignment.set(int(m), c["mode"], c["relay"], c["cue"])
        result = net.evaluate(assignment)
        records.append(_record(epoch, result, net))
        net.commit_modes(assignment.modes)
        net.advance_slot()
    return records
