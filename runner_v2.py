"""
runner_v2.py -- evaluation for the v2 single-cell joint environment.

Evaluation calls env.step() -- exactly the loop used in training -- so there
is no separate re-implementation that can drift from it (v1's joint_runner.py
did, e.g. its episode-progress input was always 0).

A "policy" here is any callable  policy(obs, mask, env) -> action index.
Rule policies (no learning) and a trained MaskablePPO model share the
interface, so they run through the identical code path.
"""
import numpy as np

from joint_env_v2 import D2DJointEnvV2
from runner import _record


# --------------------------------------------------------------------------- #
# rule policies (no learning)
# --------------------------------------------------------------------------- #
def marginal_rule(obs, mask, env):
    """Serve the candidate with the largest estimated marginal network gain,
    if that gain is positive; otherwise DEFER. Requires rank_by='gain'
    (candidate 0 is then the largest gain)."""
    c = env._cands
    if c and c[0].get("gain", 0.0) > 0.0:
        return 0
    return env.n_candidates                                 # DEFER


def rate_rule(obs, mask, env):
    """v1's ranking rule on the corrected (full-allocation) candidate list:
    always serve the candidate with the highest estimated OWN rate."""
    c = env._cands
    if not c:
        return env.n_candidates
    return int(np.argmax([x["rate"] for x in c]))


def model_policy(model, deterministic=True):
    """Wrap a MaskablePPO (sb3-contrib) model as a policy."""
    def _act(obs, mask, env):
        a, _ = model.predict(obs, action_masks=mask, deterministic=deterministic)
        return int(a)
    return _act


RULES = {"marginal_rule": marginal_rule, "rate_rule": rate_rule}


# --------------------------------------------------------------------------- #
def run_v2_episode(cfg, policy, rank_by="gain", seed=None):
    """One evaluation episode on the network of `seed` (default cfg.seed) --
    the same network run_baseline_episode() builds for that seed."""
    env = D2DJointEnvV2(cfg=cfg, cell_id=0, rank_by=rank_by, compute_reward=False)
    obs, _ = env.reset(seed=cfg.seed if seed is None else seed)
    done = False
    while not done:
        a = policy(obs, env.action_masks(), env)
        obs, _, term, trunc, _ = env.step(a)
        done = term or trunc
    return [_record(i, res, env.net) for i, res in enumerate(env.epoch_log)]
