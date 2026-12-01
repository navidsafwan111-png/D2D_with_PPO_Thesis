"""
compare_table.py -- the claim table for the report/paper, from raw sweep CSVs.

    python compare_table.py --tags v2_cheap
    python compare_table.py --tags v2_cheap --extra ppo_v2_s1=v2_seed1 ppo_v2_s2=v2_seed2
    python compare_table.py --tags v2_heavy --figs fig7 fig11

For every scheme versus the reference (default greedy_jmsra = consistent
multi-CUE JMSRA), on DISTINCT operating points only (Figs. 5/6/10 share
points; identical configurations on identical networks are counted once):
  * sum rate as % of the reference: mean of per-point ratios, and ratio of totals
  * B/T/W: points significantly better / tied / worse (paired over network
    seeds, two-sided t-test, 5%)
  * points with QoS violations no higher than the reference
  * mean served pairs and Jain fairness index (if present in the CSV)
and, for low-speed figures, the same split by load (D2D pairs per CUE).

--extra NAME=TAG takes the 'ppo_v2' rows of results/raw_TAG.csv and renames
them NAME (e.g. additional training seeds run on the same networks).
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from sweeps import iter_points

RESULTS = Path("results")


def cfg_key(fig, panel, x):
    for p, xv, ov in iter_points(fig):
        if p == panel and xv == x:
            return (int(ov["n_pairs"]), int(ov["n_cues"]),
                    float(ov["ue_speed"]), float(ov["rmin_cue_mbps"]))
    raise KeyError((fig, panel, x))


def per_seed(raw):
    cols = [c for c in ("sum_rate_mbps", "n_violations", "served_pairs", "jain") if c in raw]
    d = raw.copy()
    d["cfg"] = [cfg_key(f, p, x) for f, p, x in zip(d.figure, d.panel, d.x)]
    return d.groupby(["scheme", "cfg", "seed"])[cols].mean().reset_index()


def load_group(cfg):
    ratio = cfg[0] / cfg[1]
    return "light (<=2/CUE)" if ratio <= 2 else ("medium (3-6)" if ratio <= 6 else "congested (>6)")


def compare(ps, scheme, ref):
    a = ps[ps.scheme == scheme].set_index(["cfg", "seed"])
    r = ps[ps.scheme == ref].set_index(["cfg", "seed"])
    common = a.index.intersection(r.index)
    a, r = a.loc[common], r.loc[common]
    rows = []
    for cfg in sorted({c for c, _ in common}):
        x, y = a.loc[cfg], r.loc[cfg]
        ratio = x.sum_rate_mbps.mean() / max(y.sum_rate_mbps.mean(), 1e-9)
        diff = x.sum_rate_mbps.values - y.sum_rate_mbps.values
        if len(diff) > 1 and np.any(diff != 0):
            p = stats.ttest_rel(x.sum_rate_mbps.values, y.sum_rate_mbps.values).pvalue
            sig = "B" if (p < 0.05 and ratio > 1) else ("W" if p < 0.05 else "T")
        else:
            sig = "T"
        rows.append(dict(cfg=cfg, ratio=ratio, sig=sig,
                         sum=x.sum_rate_mbps.mean(), ref_sum=y.sum_rate_mbps.mean(),
                         viol_ok=x.n_violations.mean() <= y.n_violations.mean() + 1e-12,
                         viol=x.n_violations.mean(), ref_viol=y.n_violations.mean(),
                         served=x.served_pairs.mean() if "served_pairs" in x else np.nan,
                         ref_served=y.served_pairs.mean() if "served_pairs" in y else np.nan,
                         jain=x.jain.mean() if "jain" in x else np.nan,
                         ref_jain=y.jain.mean() if "jain" in y else np.nan))
    return pd.DataFrame(rows)


def summary_row(name, c):
    return {"scheme": name, "points": len(c),
            "% ref (mean)": round(100 * c.ratio.mean(), 1),
            "% ref (totals)": round(100 * c["sum"].sum() / c.ref_sum.sum(), 1),
            "B/T/W": f"{(c.sig == 'B').sum()}/{(c.sig == 'T').sum()}/{(c.sig == 'W').sum()}",
            "viol<=ref": f"{int(c.viol_ok.sum())}/{len(c)}",
            "viol": round(c.viol.mean(), 2), "ref viol": round(c.ref_viol.mean(), 2),
            "served": round(c.served.mean(), 1), "ref served": round(c.ref_served.mean(), 1),
            "Jain": round(c.jain.mean(), 3), "ref Jain": round(c.ref_jain.mean(), 3)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="+", required=True)
    ap.add_argument("--extra", nargs="*", default=[])
    ap.add_argument("--ref", default="greedy_jmsra")
    ap.add_argument("--figs", nargs="*", default=["fig5", "fig6", "fig10"])
    ap.add_argument("--schemes", nargs="*", default=None)
    a = ap.parse_args()

    raw = pd.concat([pd.read_csv(RESULTS / f"raw_{t}.csv") for t in a.tags], ignore_index=True)
    for spec in a.extra:
        name, tag = spec.split("=", 1)
        e = pd.read_csv(RESULTS / f"raw_{tag}.csv")
        e = e[e.scheme == "ppo_v2"].copy()
        e["scheme"] = name
        raw = pd.concat([raw, e], ignore_index=True)
    raw = raw[raw.figure.isin(a.figs)]
    if a.ref not in set(raw.scheme):
        raise SystemExit(f"reference scheme {a.ref!r} not in the data")
    ps = per_seed(raw)
    schemes = a.schemes or [s for s in dict.fromkeys(ps.scheme) if s != a.ref]

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(f"Distinct operating points of {a.figs}; reference = {a.ref}\n")
    rows, by_load = [], []
    for s in schemes:
        c = compare(ps, s, a.ref)
        if c.empty:
            continue
        rows.append(summary_row(s, c))
        if not any(f in ("fig7", "fig11") for f in a.figs):
            c["load"] = [load_group(k) for k in c.cfg]
            for g, cc in c.groupby("load"):
                by_load.append({**summary_row(s, cc), "load": g})
    print(pd.DataFrame(rows).to_string(index=False))
    if by_load:
        print("\nBy load (D2D pairs per CUE):\n")
        cols = ["load", "scheme", "points", "% ref (mean)", "B/T/W", "viol<=ref", "served", "ref served"]
        print(pd.DataFrame(by_load)[cols].sort_values(["load", "scheme"]).to_string(index=False))
    out = RESULTS / f"claims_{'_'.join(a.tags)}_{'_'.join(a.figs)}.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
