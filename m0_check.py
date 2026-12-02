"""
m0_check.py -- Phase M0 of the multi-cell plan: is there anything left for a
learning agent to gain in the 7-cell network, and where?

    python m0_check.py --workers 7                    # full grid (about 1-2 h)
    python m0_check.py --quick --workers 7            # 4 points, 2 seeds (minutes)

Compares, on the SAME networks (same seed -> same users, channels, motion):

  greedy_jmsra   JMSRA, each pair reusing only its own cell's CUEs
  jmsra_plus     JMSRA + second admission pass (multi-cell variant)
  local_rule     per-cell marginal-gain rule, distributed ("sync"): each gNB
                 sees the network as it was at the end of the previous
                 allocation round, plus its own new commits
  coord_rule     same information, but values the WHOLE network's sum rate
                 and refuses candidates that break a neighbour cell's CUE
  oracle_rule    one central controller that sees every commit (upper-bound
                 information; not realisable in a distributed network)

Physics: SimConfig defaults with n_cells = 7 (the thesis's multi-cell model:
R = 500 m, dual-slope D2D path loss, power control, 8 dB shadowing,
relay power split). See multicell.py for the information model.

  coord_rule@E   coord_rule with QoS margin eta = E instead of 1.3 (moving
                 points only): how much sum rate a UNIFORM safety margin costs
                 per violation avoided. A learning agent is only worth it if it
                 beats this trade-off curve.

  coord_rule#T   coord_rule that commits only if the estimated gain exceeds
                 T Mbps (--thresholds): the cheap way to buy fewer violations
  coord_teacher  coord_rule acting through the AGENT's interface (joint_env_mc):
                 checks that the agent's candidate list loses nothing
  --models NAME=PATH   a trained 7-cell agent (train_mc.py) at every gNB,
                 e.g. --models ppo_mc=results/mc_s0_best

Output: results/m0_<tag>.csv (one row per network x epoch x scheme) and a
table of means per operating point, as % of greedy JMSRA.
"""
import argparse
import itertools
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from baselines import BASELINES
from config import SimConfig
from multicell import mc_scheme
from runner import run_baseline_episode

SCHEMES = ["greedy_jmsra", "jmsra_plus", "local_rule", "coord_rule", "oracle_rule"]

FULL = dict(n_pairs=[70, 140, 210, 280, 350], rmin=[5.0, 10.0], speed=[1.0, 10.0])
QUICK = dict(n_pairs=[70, 210], rmin=[5.0], speed=[1.0, 10.0])


def cues_for(m):
    """K grows with M (one CUE per three pairs, at least 2 per cell)."""
    return max(14, int(round(m / 3)))


_MODELS = {}


def _model(path):
    if path not in _MODELS:                       # load once per worker process
        from sb3_contrib import MaskablePPO
        _MODELS[path] = MaskablePPO.load(path, device="cpu")
    return _MODELS[path]


def job(args):
    m, rmin, speed, seed, epochs, scheme = args[:6]
    models = args[6] if len(args) > 6 else {}
    base, _, eta = scheme.partition("@")          # e.g. coord_rule@2.0 = margin 2.0
    base, _, tau = base.partition("#")            # e.g. coord_rule#2 = min. gain 2 Mbps
    extra = dict(qos_margin=float(eta)) if eta else {}
    cfg = SimConfig(n_cells=7, n_steps=epochs, seed=seed, n_pairs=m, n_cues=cues_for(m),
                    rmin_cue_mbps=rmin, ue_speed=speed, **extra)
    t = time.time()
    if base in models:                            # a trained agent at every gNB
        from joint_env_mc import model_policy, run_mc_episode
        recs = run_mc_episode(cfg, model_policy(_model(models[base])))
    elif base in ("coord_teacher", "local_teacher"):
        from joint_env_mc import run_mc_episode, teacher_policy
        recs = run_mc_episode(cfg, teacher_policy(base.split("_")[0]))
    else:
        if tau:
            from multicell import threshold_rule
            fn = mc_scheme(base, policy=threshold_rule(float(tau) * 1e6))
        else:
            fn = BASELINES[base] if base in BASELINES else mc_scheme(base)
        recs = run_baseline_episode(cfg, fn)
    dt = (time.time() - t) / epochs
    for r in recs:
        r.update(n_pairs=m, n_cues=cfg.n_cues, rmin=rmin, speed=speed, seed=seed,
                 scheme=scheme, sec_per_epoch=dt)
    return recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--seeds", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--schemes", nargs="*", default=SCHEMES)
    ap.add_argument("--models", nargs="*", default=[],
                    help="trained agents as name=path, e.g. ppo_mc=results/mc_s0_best "
                         "(evaluated at every gNB on the same networks)")
    ap.add_argument("--thresholds", nargs="*", type=float, default=[],
                    help="extra coord_rule runs that commit only if the estimated gain "
                         "exceeds this many Mbps (all points), e.g. --thresholds 1 2 4")
    ap.add_argument("--margins", nargs="*", type=float, default=[1.5, 1.7, 2.0],
                    help="extra coord_rule runs with these QoS margins eta, at v > 1 "
                         "only: the price of buying fewer violations with a uniform margin")
    a = ap.parse_args()
    grid = QUICK if a.quick else FULL
    seeds = a.seeds or (2 if a.quick else 5)
    tag = a.tag or ("quick" if a.quick else "full")
    points = list(itertools.product(grid["n_pairs"], grid["rmin"], grid["speed"]))
    models = dict(x.split("=", 1) for x in a.models)
    a.schemes = list(a.schemes) + [n for n in models if n not in a.schemes]
    jobs = [(m, r, v, s, a.epochs, sc, models) for (m, r, v) in points
            for s in range(seeds) for sc in a.schemes]
    jobs += [(m, r, v, s, a.epochs, f"coord_rule@{e:g}") for (m, r, v) in points if v > 1.0
             for s in range(seeds) for e in a.margins]
    jobs += [(m, r, v, s, a.epochs, f"coord_rule#{t:g}") for (m, r, v) in points
             for s in range(seeds) for t in a.thresholds]
    # biggest jobs first so the pool does not end on one long straggler
    jobs.sort(key=lambda j: -j[0])
    print(f"M0: {len(points)} operating points x {seeds} networks x {a.epochs} epochs; "
          f"{len(jobs)} jobs on {a.workers} workers", flush=True)
    rows, t0 = [], time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        futs = [ex.submit(job, j) for j in jobs]
        for i, f in enumerate(as_completed(futs), 1):
            rows.extend(f.result())
            if i % max(1, len(jobs) // 20) == 0 or i == len(jobs):
                el = time.time() - t0
                print(f"  {i}/{len(jobs)} done, {el / 60:.1f} min, eta {el / i * (len(jobs) - i) / 60:.1f} min",
                      flush=True)
    df = pd.DataFrame(rows)
    Path("results").mkdir(exist_ok=True)
    out = Path("results") / f"m0_{tag}.csv"
    df.to_csv(out, index=False)

    # per network: mean over epochs; then % of JMSRA on the same network
    keys = ["n_pairs", "rmin", "speed", "seed"]
    net = df.groupby(keys + ["scheme"]).agg(
        sum_rate=("sum_rate_mbps", "mean"), viol=("n_violations", "mean"),
        served=("served_pairs", "mean"), sec=("sec_per_epoch", "mean")).reset_index()
    ref = net[net.scheme == "greedy_jmsra"].set_index(keys)["sum_rate"]
    net["pct_jmsra"] = 100.0 * net["sum_rate"] / net.set_index(keys).index.map(ref).values
    tab = net.groupby(["n_pairs", "rmin", "speed", "scheme"]).agg(
        mbps=("sum_rate", "mean"), pct_jmsra=("pct_jmsra", "mean"), viol=("viol", "mean"),
        served=("served", "mean"), sec=("sec", "mean")).round(1)
    pd.set_option("display.width", 160)
    pd.set_option("display.max_rows", 500)
    print("\nPer operating point (mean over networks; % of greedy JMSRA on the same network):\n")
    print(tab.to_string())

    piv = net.pivot_table(index=keys, columns="scheme", values="sum_rate")
    if {"local_rule", "coord_rule", "oracle_rule"} <= set(piv.columns):
        g = pd.DataFrame({
            "coord vs local %": 100 * (piv.coord_rule / piv.local_rule - 1),
            "oracle vs local %": 100 * (piv.oracle_rule / piv.local_rule - 1),
            "oracle vs coord %": 100 * (piv.oracle_rule / piv.coord_rule - 1),
        }).groupby(["n_pairs", "rmin", "speed"]).mean().round(1)
        print("\nGaps between the information levels (sum rate, mean over networks):\n")
        print(g.to_string())
    print(f"\nwrote {out}  ({(time.time() - t0) / 60:.1f} min)")


if __name__ == "__main__":
    main()
