"""
run_sweeps.py — execute the figure sweeps and write results to CSV.

    python run_sweeps.py --figures fig9 --seeds 5              # one figure
    python run_sweeps.py --seeds 10                            # all seven
    python run_sweeps.py --model results/fed_ppo --seeds 10    # include PPO
    python run_sweeps.py --cells 7 --tag multicell             # the 7-cell run

OUTPUT
    results/raw_<tag>.csv       one row per (figure, panel, x, scheme, seed,
                                epoch) — keep this, it is the evidence
    results/summary_<tag>.csv   aggregated, ready for make_figures.py

=========================================================================
TWO-STAGE AGGREGATION — the part people get wrong
=========================================================================
Collapse epochs WITHIN a seed first, then take statistics ACROSS seeds. The
100 epochs of one episode are strongly correlated (same users, same
trajectories), so treating them as 100 independent samples shrinks your error
bars by roughly sqrt(100) = 10x and produces confidence intervals that are
simply false. `summarise()` below does it in the right order.

=========================================================================
COMPUTE
=========================================================================
Greedy is O(K*M^2/2) per epoch. At Fig 7/11's M=160, K=100 that is ~1.3M
operations per epoch, times epochs, times seeds, times every scheme. Start
with `--figures fig5 --seeds 3 --epochs 20` to time one small figure before
launching all seven, and scale from there. `--quick` halves everything for a
smoke run.

=========================================================================
v2 UPGRADE (single cell, --paper-env)
=========================================================================
    python run_sweeps.py --paper-env --figures fig5 fig6 fig10 --seeds 10 --epochs 10 \
        --schemes greedy_jmsra proposed_ms proposed_ms_ra wo_relaying distance_based \
                  conventional marginal_rule ppo_v2 \
        --v2-model results/v2_s0_best --workers 7 --tag v2_cheap

  greedy_jmsra   now the CONSISTENT multi-CUE JMSRA (strongest variant)
  jmsra_literal  Algorithm 1 as printed;  jmsra_legacy  the pre-v2 code
  marginal_rule  v2 candidate list, serve iff marginal network gain > 0
  rate_rule      v2 candidate list, always serve the highest own rate
  ppo_v2         a MaskablePPO model from train_v2.py (--v2-model)
--workers N runs N networks in parallel (one CPU core each).
--seed-start S runs seeds S..S+seeds-1 (split a sweep across PCs, then join
the raw CSVs with combine_runs.py).
"""

import argparse
from dataclasses import replace
import time
from pathlib import Path

import numpy as np
import pandas as pd

from config import SimConfig, paper_config
from baselines import BASELINES
from runner import run_baseline_episode
from sweeps import FIGURES, iter_points, total_points

RESULTS = Path("results")
RESULTS.mkdir(exist_ok=True)


# Run only when named with --schemes; never part of the default figure lists.
EXTRA_SCHEMES = ("top_candidate", "jmsra_literal", "jmsra_legacy",
                 "marginal_rule", "rate_rule", "ppo_v2")



def _load_models(paths):
    models = {}
    for name, (kind, path) in (paths or {}).items():
        if kind == "fed":
            from fed_ppo import FederatedPPO
            models[name] = FederatedPPO.load(path)
        else:
            from sb3_contrib import MaskablePPO
            models[name] = MaskablePPO.load(path, device="cpu")
    return models


_WORKER_MODELS = {}


def _worker_init(paths):
    global _WORKER_MODELS
    _WORKER_MODELS = _load_models(paths)


def run_point(cfg, scheme, seed, models=None):
    """Run one episode of one scheme at one configuration.

    `models` maps scheme name -> trained policy: "ppo" is the Phase II
    mode-only agent, "ppo_joint" the agent that also picks relay and resource
    block. A scheme with no model loaded yields no rows, so a sweep can be run
    with either, both or neither.
    """
    models = models or {}
    if scheme == "ppo":
        model = models.get("ppo")
        if model is None:
            return []
        from d2d_env import D2DModeSelectionEnv
        from runner import run_policy_episode_multicell
        # The policy acts in EVERY cell of one shared network and is scored
        # over the whole network, exactly like the baselines (bug #12).
        env = D2DModeSelectionEnv(cfg=cfg, cell_id=0)
        return run_policy_episode_multicell(cfg, env, model)
    if scheme == "ppo_joint":
        model = models.get("ppo_joint")
        if model is None:
            return []
        from joint_env import D2DJointEnv
        from joint_runner import run_joint_policy_episode_multicell
        env = D2DJointEnv(cfg=cfg, cell_id=0)
        return run_joint_policy_episode_multicell(cfg, env, model)
    if scheme in ("marginal_rule", "rate_rule", "ppo_v2"):
        if cfg.n_cells != 1:
            raise SystemExit("v2 schemes are single-cell: use --paper-env --cells 1")
        from runner_v2 import RULES, model_policy, run_v2_episode
        cj = replace(cfg, joint_agent=True)
        if scheme == "ppo_v2":
            model = models.get("ppo_v2")
            if model is None:
                return []
            return run_v2_episode(cj, model_policy(model), seed=seed)
        return run_v2_episode(cj, RULES[scheme], seed=seed)
    if scheme == "top_candidate":
        # The agent's own action space with NO learning: always take the
        # best-ranked candidate. Same environment, same shortlist, same
        # best-option-first ordering as the learned policy, so the gap between
        # the two is exactly what training contributes.
        from joint_env import D2DJointEnv
        from joint_runner import run_joint_policy_episode_multicell

        class _TopCandidate:
            def predict(self, obs, deterministic=True):
                return 0, None

        cj = replace(cfg, joint_agent=True)
        env = D2DJointEnv(cfg=cj, cell_id=0)
        return run_joint_policy_episode_multicell(cj, env, _TopCandidate())
    return run_baseline_episode(cfg, BASELINES[scheme], seed=seed)


def _point_task(job):
    figure_key, panel, x, overrides, seed, epochs, n_cells, paper_env, schemes = job
    cfg = (paper_config(n_steps=epochs, seed=seed, **overrides) if paper_env
           else SimConfig(n_cells=n_cells, n_steps=epochs, seed=seed, **overrides))
    rows = []
    for scheme in schemes:
        for rec in run_point(cfg, scheme, seed, models=_WORKER_MODELS):
            rows.append({**rec, "figure": figure_key, "scheme": scheme,
                         "panel": panel, "x": x, "seed": seed})
    return rows


def collect_parallel(figure_key, seeds, epochs, n_cells, model_paths, workers,
                     paper_env=False, only_schemes=None, seed_start=0):
    """Same rows as collect(), with (point, seed) tasks spread over processes."""
    from multiprocessing import Pool
    spec = FIGURES[figure_key]
    schemes = spec["schemes"]
    if only_schemes:
        schemes = [x for x in schemes if x in only_schemes]
        schemes += [x for x in only_schemes if x in EXTRA_SCHEMES and x not in schemes]
    jobs = [(figure_key, panel, x, overrides, seed, epochs, n_cells, paper_env, schemes)
            for panel, x, overrides in iter_points(figure_key)
            for seed in range(seed_start, seed_start + seeds)]
    rows, t0 = [], time.time()
    with Pool(workers, initializer=_worker_init, initargs=(model_paths,)) as pool:
        for i, r in enumerate(pool.imap_unordered(_point_task, jobs), 1):
            rows += r
            if i % max(1, len(jobs) // 20) == 0 or i == len(jobs):
                el = time.time() - t0
                print(f"    {figure_key}: {i}/{len(jobs)} networks  elapsed {el:.0f}s  "
                      f"eta {el / i * (len(jobs) - i):.0f}s", flush=True)
    return pd.DataFrame(rows)


def collect(figure_key, seeds, epochs, n_cells, models=None, verbose=True,
            paper_env=False,
            only_schemes=None, seed_start=0):
    spec = FIGURES[figure_key]
    rows = []
    n_pts = len(spec["panelvalues"]) * len(spec["xvalues"])
    done = 0
    t0 = time.time()

    for panel, x, overrides in iter_points(figure_key):
        for seed in range(seed_start, seed_start + seeds):
            cfg = (paper_config(n_steps=epochs, seed=seed, **overrides) if paper_env
                       else SimConfig(n_cells=n_cells, n_steps=epochs, seed=seed, **overrides))
            schemes = spec["schemes"]
            if only_schemes:
                schemes = [x for x in schemes if x in only_schemes]
                # schemes outside the figure's own list run only when named
                schemes += [x for x in only_schemes if x in EXTRA_SCHEMES and x not in schemes]
            for scheme in schemes:
                for rec in run_point(cfg, scheme, seed, models=models):
                    rows.append({
                        **rec,
                        "figure": figure_key,
                        "scheme": scheme,
                        "panel": panel,
                        "x": x,
                        "seed": seed,
                    })
        done += 1
        if verbose:
            el = time.time() - t0
            eta = el / done * (n_pts - done)
            print(f"    {figure_key}: {done}/{n_pts} points  "
                  f"elapsed {el:.0f}s  eta {eta:.0f}s", flush=True)
    return pd.DataFrame(rows)


def summarise(df):
    """Epochs -> per-seed means -> across-seed statistics. Order matters."""
    extra = [c for c in ("served_pairs", "jain") if c in df.columns]
    per_seed = (
        df.groupby(["figure", "scheme", "panel", "x", "seed"])
          .agg(sum_rate_mbps=("sum_rate_mbps", "mean"),
               n_violations=("n_violations", "mean"),
               n_mode_changes=("n_mode_changes", "mean"),
               **{c: (c, "mean") for c in extra})
          .reset_index()
    )
    agg = dict(sum_mean=("sum_rate_mbps", "mean"),
               sum_std=("sum_rate_mbps", "std"),
               viol_mean=("n_violations", "mean"),
               viol_std=("n_violations", "std"),
               change_mean=("n_mode_changes", "mean"),
               n_seeds=("seed", "nunique"))
    if "served_pairs" in extra:
        agg.update(served_mean=("served_pairs", "mean"), served_std=("served_pairs", "std"))
    if "jain" in extra:
        agg.update(jain_mean=("jain", "mean"), jain_std=("jain", "std"))
    return per_seed.groupby(["figure", "scheme", "panel", "x"]).agg(**agg).reset_index()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--figures", nargs="*", default=list(FIGURES),
                   help="which figures to run (default: all seven)")
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--cells", type=int, default=1, choices=[1, 7])
    p.add_argument("--paper-env", action="store_true", dest="paper_env",
                   help="evaluate in the reference paper's Table III "
                        "environment (single cell). Must match how the model "
                        "was trained.")
    p.add_argument("--joint-model", type=str, default=None, dest="joint_model",
                   help="path to a JOINT agent (mode + relay + RB) trained with "
                        "train_fed.py --joint; evaluated as scheme 'ppo_joint'")
    p.add_argument("--model", type=str, default=None,
                   help="path to the trained federated model (without .zip)")
    p.add_argument("--tag", type=str, default=None)
    p.add_argument("--schemes", nargs="*", default=None,
                   help="run ONLY these schemes (e.g. after fixing one baseline). "
                        "Combine with merge_results.py to swap them into an "
                        "existing tag instead of rerunning everything.")
    p.add_argument("--v2-model", type=str, default=None, dest="v2_model",
                   help="path to a MaskablePPO model from train_v2.py; "
                        "evaluated as scheme 'ppo_v2' (needs --paper-env)")
    p.add_argument("--workers", type=int, default=1,
                   help="parallel worker processes (one network each)")
    p.add_argument("--seed-start", type=int, default=0, dest="seed_start")
    p.add_argument("--quick", action="store_true",
                   help="halve seeds and epochs for a fast smoke run")
    args = p.parse_args()

    if args.quick:
        args.seeds = max(2, args.seeds // 2)
        args.epochs = max(10, args.epochs // 2)

    tag = args.tag or (f"{args.cells}cell" + ("_ppo" if (args.model or args.joint_model) else ""))

    model_paths = {}
    if args.model:
        model_paths["ppo"] = ("fed", args.model)
    if args.joint_model:
        model_paths["ppo_joint"] = ("fed", args.joint_model)
    if args.v2_model:
        model_paths["ppo_v2"] = ("maskable", args.v2_model)
    models = _load_models(model_paths) if args.workers <= 1 else {}
    for name, (_, path) in model_paths.items():
        print(f"Model '{name}' <- {path}")

    print(f"Running {len(args.figures)} figure(s), "
          f"{total_points(args.figures)} sweep points, "
          f"{args.seeds} seeds, {args.epochs} epochs, n_cells={args.cells}")

    frames = []
    for key in args.figures:
        print(f"\n=== {key}: {FIGURES[key]['title']} ===")
        if args.workers > 1:
            frames.append(collect_parallel(key, args.seeds, args.epochs, args.cells,
                                           model_paths, args.workers,
                                           paper_env=args.paper_env,
                                           only_schemes=args.schemes,
                                           seed_start=args.seed_start))
        else:
            frames.append(collect(key, args.seeds, args.epochs, args.cells, models=models,
                                  paper_env=args.paper_env,
                                  only_schemes=args.schemes,
                                  seed_start=args.seed_start))

    raw = pd.concat(frames, ignore_index=True)
    raw.to_csv(RESULTS / f"raw_{tag}.csv", index=False)
    summary = summarise(raw)
    summary.to_csv(RESULTS / f"summary_{tag}.csv", index=False)

    print(f"\nWrote results/raw_{tag}.csv and results/summary_{tag}.csv")
    print(f"Now run:  python make_figures_v2.py --tag {tag} --also-violations --also-fairness")


if __name__ == "__main__":
    main()
