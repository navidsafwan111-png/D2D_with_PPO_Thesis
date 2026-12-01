"""
seed_table.py -- the numbers for the report's claim, and the seed-spread table.

    python seed_table.py --main final_cheap --other final_seed2

`--main`  : a results tag holding joint PPO (main model) AND greedy JMSRA.
`--other` : a results tag holding joint PPO from a second trained model, run on
            the SAME networks (same seeds, same epochs).

WHAT IS COUNTED
Figures 5, 6 and 10 list 51 points but only 39 DISTINCT operating points
(M, K, speed, R_min): every point of Fig. 5 reappears in Fig. 6, and three
Fig. 10 points reappear there too. Identical configurations run on identical
networks give identical numbers, so counting them twice would over-weight the
duplicates. Everything here is computed on distinct operating points.

For each model it reports
  * sum rate as a percentage of JMSRA (mean over points, and ratio of totals)
  * how many points reach JMSRA, and how many differ from it significantly
    (paired over network seeds, two-sided 5% t-test) -- a "tie" means the gap
    is within seed-to-seed noise
  * how many points have QoS violations no higher than JMSRA's
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from sweeps import iter_points

RESULTS = Path("results")
FIGS = ("fig5", "fig6", "fig10")

# two-sided 5% critical values of Student's t, by degrees of freedom
_T = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571,
      6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228}


def _tcrit(df):
    return _T.get(df, 2.2 if df <= 20 else 1.96)


def _cfg_key(fig, panel, x):
    for p, xv, ov in iter_points(fig):
        if p == panel and xv == x:
            return (int(ov["n_pairs"]), int(ov["n_cues"]),
                    float(ov["ue_speed"]), float(ov["rmin_cue_mbps"]))
    raise KeyError((fig, panel, x))


def per_seed(raw, scheme, figs=FIGS):
    d = raw[raw.figure.isin(figs) & (raw.scheme == scheme)].copy()
    if d.empty:
        raise SystemExit(f"no '{scheme}' rows for {sorted(figs)} in that results file")
    d["cfg"] = [_cfg_key(f, p, x) for f, p, x in zip(d.figure, d.panel, d.x)]
    # epochs -> one number per (operating point, seed); duplicates across
    # figures are identical, so averaging them just collapses them
    return d.groupby(["cfg", "seed"])[["sum_rate_mbps", "n_violations"]].mean()


def compare(J, P):
    if not J.index.equals(P.index):
        raise SystemExit("the two runs do not cover the same operating points and "
                         "seeds -- rerun with identical --seeds and --figures")
    rows = []
    for cfg in sorted(set(i[0] for i in J.index)):
        j = J.loc[cfg]; p = P.loc[cfg]
        d = (p.sum_rate_mbps - j.sum_rate_mbps).values
        n = len(d)
        sd = d.std(ddof=1) if n > 1 else 0.0
        if sd == 0:
            verdict = 0 if d.mean() == 0 else int(np.sign(d.mean()))
        else:
            t = d.mean() / (sd / np.sqrt(n))
            verdict = int(np.sign(d.mean())) if abs(t) > _tcrit(n - 1) else 0
        rows.append(dict(cfg=cfg, jmsra=j.sum_rate_mbps.mean(), ppo=p.sum_rate_mbps.mean(),
                         jmsra_viol=j.n_violations.mean(), ppo_viol=p.n_violations.mean(),
                         verdict=verdict, n_seeds=n))
    return pd.DataFrame(rows)


def summarise(name, t):
    ok = t[t.jmsra > 0]
    ratio = ok.ppo / ok.jmsra * 100
    return dict(
        model=name, points=len(t),
        pct_of_jmsra_mean=ratio.mean(),
        pct_of_jmsra_totals=100 * t.ppo.sum() / t.jmsra.sum(),
        pct_of_jmsra_min=ratio.min(), pct_of_jmsra_max=ratio.max(),
        reach_jmsra=int((t.ppo >= t.jmsra).sum()),
        sig_better=int((t.verdict > 0).sum()),
        tie=int((t.verdict == 0).sum()),
        sig_worse=int((t.verdict < 0).sum()),
        viol_not_higher=int((t.ppo_viol <= t.jmsra_viol + 1e-9).sum()),
        mean_viol_diff=float((t.ppo_viol - t.jmsra_viol).mean()),
        n_seeds=int(t.n_seeds.iloc[0]),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--main", required=True)
    ap.add_argument("--other", required=True)
    ap.add_argument("--other-scheme", default="ppo_joint",
                    help="scheme to read from --other: ppo_joint (a second trained "
                         "model) or top_candidate (the no-learning heuristic)")
    ap.add_argument("--other-name", default="second model")
    ap.add_argument("--figs", nargs="*", default=list(FIGS),
                    help="figures to pool (default fig5 fig6 fig10); use fig7 "
                         "for the speed sweep")
    a = ap.parse_args()

    figs = tuple(a.figs)
    main_raw = pd.read_csv(RESULTS / f"raw_{a.main}.csv")
    other_raw = pd.read_csv(RESULTS / f"raw_{a.other}.csv")
    J = per_seed(main_raw, "greedy_jmsra", figs)
    tabs = {"main model": compare(J, per_seed(main_raw, "ppo_joint", figs)),
            a.other_name: compare(J, per_seed(other_raw, a.other_scheme, figs))}
    out = pd.DataFrame([summarise(k, v) for k, v in tabs.items()])
    out.to_csv(RESULTS / "seed_table.csv", index=False)

    n = int(out.points.iloc[0]); s = int(out.n_seeds.iloc[0])
    print(f"\nJoint PPO vs JMSRA on {n} distinct operating points "
          f"({', '.join(figs)}; {s} network seeds)\n")
    hdr = f"{'':14s} {'% of JMSRA':>11s} {'(ratio of':>10s} {'reach':>7s} {'sig.':>6s} {'tie':>5s} {'sig.':>6s} {'viol <=':>9s}"
    print(hdr)
    print(f"{'':14s} {'mean/point':>11s} {'totals)':>10s} {'JMSRA':>7s} {'better':>6s} {'':>5s} {'worse':>6s} {'JMSRA':>9s}")
    for _, r in out.iterrows():
        print(f"{r.model:14s} {r.pct_of_jmsra_mean:10.1f}% {r.pct_of_jmsra_totals:9.1f}% "
              f"{r.reach_jmsra:4d}/{n:<2d} {r.sig_better:6d} {r.tie:5d} {r.sig_worse:6d} "
              f"{r.viol_not_higher:6d}/{n}")
    lo = out.pct_of_jmsra_mean.min(); hi = out.pct_of_jmsra_mean.max()
    print(f"\nRange across the two trained models: {lo:.1f}% - {hi:.1f}% of JMSRA (mean per point).")
    print("Saved results/seed_table.csv")


if __name__ == "__main__":
    main()
