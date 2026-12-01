"""
check_results.py — read the summary CSVs and flag anything suspicious.

    python check_results.py --tag 1cell_full
    python check_results.py --tag 1cell_full --tag 7cell_ppo   # check several

WHY THIS EXISTS
`run_sweeps.py` completing without a crash tells you the code ran. It tells
you NOTHING about whether the numbers inside `summary_*.csv` are actually
sane — a silent unit error, a scheme that's accidentally serving zero pairs,
or (the specific bug this project spent a whole session chasing) a method
that only matches a baseline's sum rate by quietly violating QoS more often,
all produce a CSV that opens fine and looks like a normal table. This script
is the difference between "the pipeline ran" and "I looked at what it
produced."

Run this on every tag before you trust a figure enough to put it in a chapter.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

RESULTS = Path("results")


def load(tag):
    path = RESULTS / f"summary_{tag}.csv"
    if not path.exists():
        print(f"  [MISSING] {path} — run run_sweeps.py --tag {tag} first")
        return None
    return pd.read_csv(path)


def check_basic_sanity(df, tag):
    print(f"\n=== {tag}: basic sanity ===")
    ok = True

    n_nan = df[["sum_mean", "viol_mean", "change_mean"]].isna().sum().sum()
    if n_nan:
        print(f"  [WARN] {n_nan} NaN values in sum/viol/change columns "
              f"— usually means a scheme produced zero episodes for some "
              f"sweep point (e.g. --model omitted so 'ppo' rows are empty).")
        ok = False
    else:
        print("  [ok] no NaNs in sum_mean / viol_mean / change_mean")

    neg_rate = df[df.sum_mean < 0]
    if len(neg_rate):
        print(f"  [FAIL] {len(neg_rate)} rows have NEGATIVE sum rate — this "
              f"is not physically possible and means something upstream is "
              f"broken (a units bug, a sign error). Do not trust this tag "
              f"until fixed.")
        ok = False
    else:
        print("  [ok] no negative sum rates")

    neg_viol = df[df.viol_mean < 0]
    if len(neg_viol):
        print(f"  [FAIL] {len(neg_viol)} rows have negative violation counts "
              f"— counts cannot be negative.")
        ok = False
    else:
        print("  [ok] no negative violation counts")

    low_seeds = df[df.n_seeds < 3] if "n_seeds" in df else pd.DataFrame()
    if len(low_seeds):
        print(f"  [WARN] {len(low_seeds)} rows ran on fewer than 3 seeds — "
              f"error bars on these are not meaningful. Check you passed "
              f"--seeds 10, not a leftover small value from a test run.")
    return ok


def check_ablation_ordering(df, tag):
    """
    Figs. 5-7: JMSRA should (usually) beat its own ablations, since JMSRA is
    the least-restricted version of the same algorithm. This is a SHOULD, not
    a MUST — greedy is a heuristic, not an optimum, so occasional small
    exceptions are real and are documented in the README's "known behaviour"
    section. Flag it, don't assume it means the code is broken.
    """
    fig_rows = df[df.figure.isin(["fig5", "fig6", "fig7"])]
    if fig_rows.empty:
        return
    print(f"\n=== {tag}: ablation ordering (Figs. 5-7) ===")
    violations = 0
    total = 0
    for (fig, panel, x), grp in fig_rows.groupby(["figure", "panel", "x"]):
        g = grp[grp.scheme == "greedy_jmsra"]
        ms = grp[grp.scheme == "proposed_ms"]
        if g.empty or ms.empty:
            continue
        total += 1
        if g.sum_mean.iloc[0] < ms.sum_mean.iloc[0]:
            violations += 1
    if total == 0:
        print("  (no matching rows to compare)")
        return
    frac = violations / total
    if frac > 0.15:
        print(f"  [WARN] greedy_jmsra loses to proposed_ms in {violations}/{total} "
              f"({frac:.0%}) sweep points. A FEW exceptions are expected "
              f"(greedy is a heuristic); this many suggests something is off "
              f"— check the seed/epoch count is not too low for this tag.")
    else:
        print(f"  [ok] greedy_jmsra beats proposed_ms in {total - violations}/{total} "
              f"points ({1 - frac:.0%}) — occasional exceptions are expected")


def check_ppo_vs_greedy(df, tag):
    """
    THE check this whole bug-fixing session was about. Print, side by side,
    every sweep point where PPO's sum rate is close to or above greedy's, and
    show whether it got there by causing MORE QoS violations. A sum-rate win
    that costs more violations is not a win — say so explicitly rather than
    letting a summary table imply otherwise.
    """
    agents = [a for a in ("ppo", "ppo_joint") if a in df.scheme.unique()]
    if not agents:
        print(f"\n=== {tag}: PPO vs greedy — SKIPPED (no 'ppo'/'ppo_joint' rows; "
              f"did you pass --model / --joint-model?) ===")
        return
    print(f"\n=== {tag}: PPO vs greedy — sum rate AND violations together ===")
    rows = []
    for (fig, panel, x), grp in df.groupby(["figure", "panel", "x"]):
        p = grp[grp.scheme.isin(agents)]
        g = grp[grp.scheme == "greedy_jmsra"]
        if p.empty or g.empty:
            continue
        rows.append({
            "figure": fig, "panel": panel, "x": x,
            "ppo_sum": p.sum_mean.iloc[0], "greedy_sum": g.sum_mean.iloc[0],
            "ppo_viol": p.viol_mean.iloc[0], "greedy_viol": g.viol_mean.iloc[0],
        })
    if not rows:
        print("  (no matching points)")
        return
    out = pd.DataFrame(rows)
    out["sum_ratio"] = out.ppo_sum / out.greedy_sum.replace(0, np.nan)
    out["viol_delta"] = out.ppo_viol - out.greedy_viol

    close_or_ahead = out[out.sum_ratio >= 0.9]
    print(f"  {len(close_or_ahead)}/{len(out)} points where PPO reaches "
          f"at least 90% of greedy's sum rate.")
    suspect = close_or_ahead[close_or_ahead.viol_delta > 0.2]
    if len(suspect):
        print(f"  [WARN] {len(suspect)} of those points have PPO causing "
              f"MORE violations than greedy (delta > 0.2/epoch). This is "
              f"exactly the failure mode reward.py's qos_deficit_penalty was "
              f"written to prevent — inspect these specifically:")
        print(suspect[["figure", "panel", "x", "sum_ratio", "viol_delta"]]
              .round(3).to_string(index=False))
    else:
        print("  [ok] no sign of PPO buying sum rate with extra QoS violations")


def check_speed_degradation(df, tag):
    """
    Figs. 7/11: every scheme's sum rate should fall as speed rises (staler
    CSI, more interference churn). A scheme that does NOT degrade with speed
    is either remarkably robust (worth a sentence in the thesis either way)
    or, more likely, not actually reacting to the mobility parameter at all —
    check that ue_speed is really being threaded through before believing the
    robust reading.
    """
    fig_rows = df[df.figure.isin(["fig7", "fig11"])]
    if fig_rows.empty:
        return
    print(f"\n=== {tag}: sum rate vs speed (Figs. 7/11) ===")
    for scheme, grp in fig_rows.groupby("scheme"):
        by_speed = grp.groupby("x").sum_mean.mean()
        if len(by_speed) < 2:
            continue
        lo, hi = by_speed.iloc[0], by_speed.iloc[-1]
        direction = "falls" if hi < lo else "does NOT fall"
        flag = "" if hi < lo else "  <- check this"
        print(f"  {scheme:16s} {lo:8.1f} -> {hi:8.1f} Mbps as speed rises "
              f"({direction}){flag}")


def check_qos_sensitivity(df, tag):
    """
    In figures whose panels are R_min values, every QoS-respecting scheme must
    give DIFFERENT numbers in different panels -- a tighter R_min leaves less
    room for D2D reuse. A scheme whose curve is identical in every R_min panel
    is not reading R_min at all, i.e. it is ignoring constraint (9h). That is
    exactly the bug found in distance_based/conventional during Step 2.
    """
    try:
        from sweeps import FIGURES
    except ImportError:
        return
    rmin_figs = [k for k, v in FIGURES.items() if v.get("panelvar") == "rmin_cue_mbps"]
    rows = df[df.figure.isin(rmin_figs)]
    if rows.empty:
        return
    print(f"\n=== {tag}: schemes must react to R_min (constraint 9h) ===")
    bad = []
    for (fig, scheme), grp in rows.groupby(["figure", "scheme"]):
        piv = grp.pivot_table(index="x", columns="panel", values="sum_mean")
        if piv.shape[1] < 2:
            continue
        spread = (piv.max(axis=1) - piv.min(axis=1)).abs().max()
        if spread < 1e-6:
            bad.append((fig, scheme))
    if bad:
        for fig, scheme in bad:
            print(f"  [FAIL] {fig}/{scheme}: identical sum rate in every R_min "
                  f"panel -- this scheme is ignoring the CUE QoS constraint")
    else:
        print("  [ok] every scheme's sum rate changes with R_min")
    return not bad


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tag", action="append", required=True,
                   help="pass once per tag you want checked")
    args = p.parse_args()

    any_fail = False
    for tag in args.tag:
        df = load(tag)
        if df is None:
            any_fail = True
            continue
        ok = check_basic_sanity(df, tag)
        any_fail = any_fail or not ok
        qos_ok = check_qos_sensitivity(df, tag)
        any_fail = any_fail or (qos_ok is False)
        check_ablation_ordering(df, tag)
        check_ppo_vs_greedy(df, tag)
        check_speed_degradation(df, tag)

    print("\n" + "=" * 60)
    print("Done. [FAIL] lines need fixing before you trust these numbers."
          " [WARN] lines are worth a look, not necessarily a problem.")
    if any_fail:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
