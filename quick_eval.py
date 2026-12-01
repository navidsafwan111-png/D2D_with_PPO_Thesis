"""
quick_eval.py -- fast, paired comparison of schemes on a few diagnostic points.

Use it to decide BEFORE launching the long sweeps (minutes, not hours):

    python quick_eval.py                                   # baselines + rules
    python quick_eval.py --models s0=results/v2_s0_best    # + a trained v2 agent
    python quick_eval.py --set heavy --seeds 5 --epochs 3  # the M=160, K=100 points

Every scheme runs on the SAME networks (same seeds), so differences are paired.
Output: % of the reference scheme (default: greedy_jmsra, the consistent
multi-CUE JMSRA), with + / - for a significant win / loss (paired two-sided
t-test, 5%), mean QoS violations per epoch, and mean served pairs.
Results are also written to results/quick_<tag>.csv.

Scheme names: any key of baselines.BASELINES (greedy_jmsra, jmsra_literal,
jmsra_legacy, wo_relaying, proposed_ms, ...), the v2 rules marginal_rule and
rate_rule, and one entry per --models NAME=PATH (a MaskablePPO .zip).
"""
import argparse
import os
import time
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

POINTS = {
    "diag": {
        "light  M20 K10 R5 v1":    dict(n_pairs=20, n_cues=10, rmin_cue_mbps=5.0, ue_speed=1.0),
        "light  M20 K40 R10 v1":   dict(n_pairs=20, n_cues=40, rmin_cue_mbps=10.0, ue_speed=1.0),
        "medium M60 K10 R10 v1":   dict(n_pairs=60, n_cues=10, rmin_cue_mbps=10.0, ue_speed=1.0),
        "cong.  M120 K10 R5 v1":   dict(n_pairs=120, n_cues=10, rmin_cue_mbps=5.0, ue_speed=1.0),
        "cong.  M160 K10 R15 v1":  dict(n_pairs=160, n_cues=10, rmin_cue_mbps=15.0, ue_speed=1.0),
        "mobile M60 K20 R10 v10":  dict(n_pairs=60, n_cues=20, rmin_cue_mbps=10.0, ue_speed=10.0),
        "mobile M60 K20 R5 v30":   dict(n_pairs=60, n_cues=20, rmin_cue_mbps=5.0, ue_speed=30.0),
    },
    "heavy": {
        "speed  M160 K100 R5 v1":  dict(n_pairs=160, n_cues=100, rmin_cue_mbps=5.0, ue_speed=1.0),
        "speed  M160 K100 R10 v10": dict(n_pairs=160, n_cues=100, rmin_cue_mbps=10.0, ue_speed=10.0),
        "speed  M160 K100 R15 v30": dict(n_pairs=160, n_cues=100, rmin_cue_mbps=15.0, ue_speed=30.0),
    },
}
DEFAULT_SCHEMES = ["greedy_jmsra", "jmsra_legacy", "jmsra_literal", "rate_rule", "marginal_rule"]

_MODELS = {}


def _init(models):
    global _MODELS
    _MODELS = {}
    if models:
        from sb3_contrib import MaskablePPO
        for name, path in models.items():
            _MODELS[name] = MaskablePPO.load(path, device="cpu")


def run_scheme(scheme, cfg, seed):
    """Records of one episode of `scheme` on the network of `seed`."""
    from baselines import BASELINES
    from runner import run_baseline_episode
    from runner_v2 import RULES, run_v2_episode, model_policy
    if scheme in BASELINES:
        return run_baseline_episode(cfg, BASELINES[scheme], seed=seed)
    cj = replace(cfg, joint_agent=True)
    if scheme in RULES:
        return run_v2_episode(cj, RULES[scheme], seed=seed)
    if scheme in _MODELS:
        return run_v2_episode(cj, model_policy(_MODELS[scheme]), seed=seed)
    raise SystemExit(f"unknown scheme {scheme!r}")


def _task(args):
    point, ov, seed, epochs, schemes = args
    from config import paper_config
    cfg = paper_config(n_steps=epochs, seed=seed, **ov)
    rows = []
    for s in schemes:
        t0 = time.time()
        recs = run_scheme(s, cfg, seed)
        rows.append(dict(point=point, seed=seed, scheme=s,
                         sum=np.mean([r["sum_rate_mbps"] for r in recs]),
                         viol=np.mean([r["n_violations"] for r in recs]),
                         served=np.mean([r["served_pairs"] for r in recs]),
                         jain=np.mean([r["jain"] for r in recs]),
                         sec_per_epoch=(time.time() - t0) / max(1, len(recs))))
    return rows


def table(d, ref):
    from scipy import stats
    out = []
    schemes = list(dict.fromkeys(d.scheme))
    for pt, g in d.groupby("point", sort=False):
        r = g[g.scheme == ref].sort_values("seed")
        row = {"point": pt, f"{ref} (Mbps)": round(r["sum"].mean(), 1)}
        for s in schemes:
            a = g[g.scheme == s].sort_values("seed")
            pct = 100 * a["sum"].mean() / max(r["sum"].mean(), 1e-9)
            tag = ""
            if s != ref and len(a) > 1:
                diff = a["sum"].values - r["sum"].values
                if np.any(diff != 0):
                    p = stats.ttest_rel(a["sum"].values, r["sum"].values).pvalue
                    tag = "+" if (p < 0.05 and pct > 100) else ("-" if p < 0.05 else "=")
            row[s] = f"{pct:5.1f}%{tag} v{a.viol.mean():.2f} n{a.served.mean():.0f}"
        out.append(row)
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=list(POINTS), default="diag")
    ap.add_argument("--schemes", nargs="*", default=None)
    ap.add_argument("--models", nargs="*", default=[], help="NAME=PATH of MaskablePPO models")
    ap.add_argument("--ref", default="greedy_jmsra")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--seed-start", type=int, default=0, dest="seed_start")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--tag", default=None)
    a = ap.parse_args()

    models = dict(x.split("=", 1) for x in a.models)
    schemes = (a.schemes or DEFAULT_SCHEMES) + [n for n in models if n not in (a.schemes or [])]
    if a.ref not in schemes:
        schemes = [a.ref] + schemes
    tasks = [(pt, ov, s, a.epochs, schemes) for pt, ov in POINTS[a.set].items()
             for s in range(a.seed_start, a.seed_start + a.seeds)]
    print(f"{len(tasks)} (point, network) tasks x {len(schemes)} schemes on {a.workers} workers")
    t0 = time.time()
    rows = []
    if a.workers > 1:
        with Pool(a.workers, initializer=_init, initargs=(models,)) as pool:
            for i, r in enumerate(pool.imap_unordered(_task, tasks), 1):
                rows += r
                if i % max(1, len(tasks) // 10) == 0:
                    print(f"  {i}/{len(tasks)} done, {time.time() - t0:.0f}s", flush=True)
    else:
        _init(models)
        for t in tasks:
            rows += _task(t)
    d = pd.DataFrame(rows)
    Path("results").mkdir(exist_ok=True)
    tag = a.tag or f"{a.set}_{a.seeds}x{a.epochs}"
    d.to_csv(f"results/quick_{tag}.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print("\n% of", a.ref, "(+/- significant at 5%, = tie), v = violations/epoch, n = served pairs\n")
    print(table(d, a.ref).to_string(index=False))
    sp = d.groupby("scheme").sec_per_epoch.mean().round(2)
    print("\nseconds per epoch:", dict(sp))
    print(f"\nwrote results/quick_{tag}.csv  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
