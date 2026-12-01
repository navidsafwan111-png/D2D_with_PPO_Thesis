"""
smoke_test_v2.py -- checks for the v2 upgrade. Run before any long job:

    python smoke_test_v2.py

Ends with "ALL V2 CHECKS PASSED". The MaskablePPO check runs only when
sb3-contrib is installed (it is needed for training anyway).
"""
import sys
from dataclasses import replace

import numpy as np

from baselines import BASELINES, greedy_jmsra
from config import paper_config
from joint_env import D2DJointEnv
from joint_env_v2 import D2DJointEnvV2
from network import D2DNetwork
from reward import effective_rmin
from runner import run_baseline_episode
from runner_v2 import marginal_rule, rate_rule, run_v2_episode

FAILS = []


def check(name, ok, detail=""):
    print(("  [ok]   " if ok else "  [FAIL] ") + name + ("" if ok else f"  <- {detail}"))
    if not ok:
        FAILS.append(name)


print("\n1. JMSRA variants")
alloc = {"greedy_jmsra": [], "jmsra_literal": [], "jmsra_legacy": []}
rate = {k: [] for k in alloc}
for seed in range(3):
    cfg = paper_config(n_steps=1, seed=seed, n_pairs=40, n_cues=20, rmin_cue_mbps=5.0)
    for name in alloc:
        net = D2DNetwork(cfg, rng=np.random.default_rng(seed))
        a = BASELINES[name](net)
        per_pair = np.bincount([p for (p, _, _, _) in a.allocations()], minlength=cfg.n_pairs)
        alloc[name].append(per_pair.max())
        rate[name].append(net.evaluate(a)["sum_rate"])
check("literal JMSRA gives each pair at most one CUE", max(alloc["jmsra_literal"]) <= 1,
      str(alloc["jmsra_literal"]))
check("consistent JMSRA uses multi-CUE reuse", max(alloc["greedy_jmsra"]) >= 2,
      str(alloc["greedy_jmsra"]))
check("consistent JMSRA >= legacy JMSRA on average",
      np.mean(rate["greedy_jmsra"]) >= np.mean(rate["jmsra_legacy"]),
      f"{np.mean(rate['greedy_jmsra']):.3g} vs {np.mean(rate['jmsra_legacy']):.3g}")

print("\n1b. fast QoS check is bit-identical to cue_rate")
cfg = paper_config(n_steps=1, seed=4, n_pairs=40, n_cues=20, rmin_cue_mbps=5.0)
net = D2DNetwork(cfg, rng=np.random.default_rng(4))
al = greedy_jmsra(net).allocations()
cache = net.cue_check_cache()
diff = 0
for k in range(cfg.n_cues):
    cands = [(m, mode, (m + 1) % cfg.n_pairs if mode == cfg.MODE_RM else -1)
             for m in range(0, cfg.n_pairs, 3) for mode in (cfg.MODE_DM, cfg.MODE_RM, cfg.MODE_CM)]
    fast = net.cue_rates_if_added(k, al, cands, cache=cache)
    slow = [net.cue_rate(k, al + [(m, mode, r, k)]) for (m, mode, r) in cands]
    diff += int(np.sum(fast != np.asarray(slow)))
check("cue_rates_if_added == cue_rate for every CUE and candidate", diff == 0, f"{diff} mismatches")

print("\n2. v2 environment invariants")


class Probe(D2DJointEnvV2):
    """Records what was paid during each epoch, before the epoch closes."""
    def _close_epoch(self, info):
        self.paid_log.append(self._paid)
        return super()._close_epoch(info)


for ov in [dict(n_pairs=20, n_cues=10, rmin_cue_mbps=5.0),
           dict(n_pairs=60, n_cues=10, rmin_cue_mbps=10.0),
           dict(n_pairs=40, n_cues=40, rmin_cue_mbps=15.0, ue_speed=10.0)]:
    cfg = replace(paper_config(n_steps=2, seed=3, **ov), joint_agent=True)
    env = Probe(cfg=cfg)
    env.paid_log = []
    obs, _ = env.reset(seed=3)
    rmin_eff = effective_rmin(cfg.rmin_cue_bps, cfg.qos_margin)
    shape_ok = mask_ok = qos_ok = True
    done, ret = False, 0.0
    while not done:
        mask = env.action_masks()
        shape_ok &= obs.shape == (95,)
        mask_ok &= bool(mask[-1]) and int(mask.sum()) == len(env._cands) + 1
        a = marginal_rule(obs, mask, env)
        obs, r, term, trunc, _ = env.step(a)
        ret += r
        done = term or trunc
        al = env.assignment.allocations()
        if al:
            qos_ok &= env.net.cue_rate(al[-1][3], al, use_actual=False) >= rmin_eff - 1e-6
    tag = f"M{ov['n_pairs']} K{ov['n_cues']}"
    check(f"{tag}: observation is 95-dimensional", shape_ok)
    check(f"{tag}: action mask = candidates + DEFER", mask_ok)
    check(f"{tag}: every commit keeps its CUE >= eta*R_min (estimated CSI, all allocations)",
          qos_ok)
    sums = [e["sum_rate"] for e in env.epoch_log]
    rel = [abs(p - s) / max(s, 1.0) for p, s in zip(env.paid_log, sums)]
    check(f"{tag}: per-step gains add up to the epoch sum rate (within 15%)",
          max(rel) < 0.15, f"relative gaps {np.round(rel, 3)}")

print("\n3. evaluation uses the same networks as the baselines")
cfg = paper_config(n_steps=2, seed=7, n_pairs=20, n_cues=10, rmin_cue_mbps=5.0)
env = D2DJointEnvV2(cfg=replace(cfg, joint_agent=True), compute_reward=False)
env.reset(seed=7)
net = D2DNetwork(cfg, rng=np.random.default_rng(7))
check("v2 env and run_baseline_episode build the same network for a seed",
      np.allclose(env.net.src_pos, net.src_pos) and np.allclose(env.net.cue_pos, net.cue_pos))
recs = run_v2_episode(replace(cfg, joint_agent=True), marginal_rule)
check("run_v2_episode returns one record per epoch with fairness fields",
      len(recs) == 2 and all("served_pairs" in r and "jain" in r for r in recs))
j = np.mean([r["sum_rate_mbps"] for r in run_baseline_episode(cfg, greedy_jmsra, seed=7)])
m = np.mean([r["sum_rate_mbps"] for r in recs])
rr = np.mean([r["sum_rate_mbps"] for r in run_v2_episode(replace(cfg, joint_agent=True), rate_rule)])
print(f"         (info) M20 K10 R5, seed 7: JMSRA {j:.1f}, marginal rule {m:.1f}, "
      f"rate rule {rr:.1f} Mbps")

print("\n4. v1 pipeline still runs (old models)")
try:
    cj = replace(paper_config(n_steps=1, seed=0, n_pairs=20, n_cues=10), joint_agent=True)
    e1 = D2DJointEnv(cfg=cj)
    o, _ = e1.reset(seed=0)
    check("v1 joint env observation is still 70-dimensional", o.shape == (70,))
except Exception as ex:                                    # pragma: no cover
    check("v1 joint env still runs", False, repr(ex))

print("\n5. MaskablePPO interface (needs sb3-contrib)")
try:
    from sb3_contrib import MaskablePPO
    from sb3_contrib.common.wrappers import ActionMasker
except ImportError:
    print("  [skip] sb3-contrib not installed: pip install sb3-contrib")
else:
    cfg = replace(paper_config(n_steps=1, seed=0, n_pairs=20, n_cues=10), joint_agent=True)
    env = ActionMasker(D2DJointEnvV2(cfg=cfg), lambda e: e.unwrapped.action_masks())
    model = MaskablePPO("MlpPolicy", env, n_steps=64, batch_size=32, device="cpu", seed=0)
    model.learn(128)
    obs, _ = env.reset(seed=1)
    bad = 0
    for _ in range(100):
        mask = env.unwrapped.action_masks()
        a, _ = model.predict(obs, action_masks=mask, deterministic=False)
        bad += int(not mask[int(a)])
        obs, r, term, trunc, _ = env.step(int(a))
        if term or trunc:
            obs, _ = env.reset()
    check("MaskablePPO never picks a masked action", bad == 0, f"{bad} masked picks")

print()
if FAILS:
    print(f"{len(FAILS)} CHECK(S) FAILED: " + ", ".join(FAILS))
    sys.exit(1)
print("ALL V2 CHECKS PASSED")
