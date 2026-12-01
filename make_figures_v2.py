"""
make_figures_v2.py -- Figs. 5-11 from a summary CSV, including the v2 schemes.

    python make_figures_v2.py --tag v2_base_cheap v2_ppo_s0_cheap --name v2_cheap \
                              --figures fig5 fig6 fig8 fig9 fig10 --also-violations --also-fairness

Several tags are merged (e.g. baselines from one run, the trained model from
another, on the same networks); --name sets the output suffix.

Each figure is a row of panels exactly like the reference paper. Bands are 95%
confidence intervals of the mean across networks (--band std or none to
change). Statistics are across networks, never across epochs.
--also-fairness additionally plots the number of served D2D pairs.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from sweeps import FIGURES

RESULTS = Path("results")

STYLE = {
    "ppo_v2":         dict(label="Joint PPO v2 (ours)",        color="#d62728", marker="D"),
    "marginal_rule":  dict(label="Marginal-gain rule (ours, no learning)", color="#555555",
                           marker="x", linestyle=":"),
    "greedy_jmsra":   dict(label="Proposed JMSRA [ref]",       color="#1f77b4", marker="o"),
    "jmsra_literal":  dict(label="JMSRA, Alg. 1 literal",      color="#1f77b4", marker="o",
                           linestyle="--"),
    "jmsra_legacy":   dict(label="JMSRA, pre-v2 code",         color="#aec7e8", marker="o",
                           linestyle="--"),
    "rate_rule":      dict(label="Own-rate ranking rule",      color="#bcbd22", marker="*",
                           linestyle=":"),
    "proposed_ms":    dict(label="Proposed MS",                color="#2ca02c", marker="s"),
    "proposed_ms_ra": dict(label="Proposed MS-RA",             color="#9467bd", marker="^"),
    "wo_relaying":    dict(label="w/o Relaying",               color="#17becf", marker="s",
                           linestyle="--"),
    "distance_based": dict(label="Distance-based MS",          color="#ff7f0e", marker="v"),
    "conventional":   dict(label="Conventional MS",            color="#8c564b", marker="P"),
    "ppo_joint":      dict(label="Joint PPO v1",               color="#e377c2", marker="d"),
    "jmsra_plus":     dict(label="JMSRA+",                     color="#7f7f7f", marker="o"),
    "top_candidate":  dict(label="Top candidate (v1)",         color="#7f7f7f", marker="x"),
}
ZORDER = {"ppo_v2": 6, "marginal_rule": 5, "greedy_jmsra": 4}

# Figure pairs with IDENTICAL operating points (only the benchmark set
# differs). Schemes that appear in both are run once and shared, which halves
# the cost of the slow speed sweep.
PARTNERS = [("fig5", "fig8"), ("fig6", "fig9"), ("fig7", "fig11")]
SHARED = ["ppo_v2", "marginal_rule", "rate_rule", "greedy_jmsra", "jmsra_literal",
          "jmsra_legacy", "ppo_joint"]


def share_partner_rows(s):
    add = []
    for a, b in PARTNERS:
        for src, dst in ((a, b), (b, a)):
            have = set(zip(s[s.figure == dst].scheme, s[s.figure == dst].panel,
                           s[s.figure == dst].x))
            rows = s[(s.figure == src) & s.scheme.isin(SHARED)]
            rows = rows[[(sc, p, x) not in have for sc, p, x in zip(rows.scheme, rows.panel, rows.x)]]
            if len(rows):
                add.append(rows.assign(figure=dst))
    return pd.concat([s] + add, ignore_index=True) if add else s


def plot(summary, key, metric, std, ylabel, suffix, band, exclude, title):
    spec = FIGURES[key]
    sub = summary[(summary.figure == key) & (~summary.scheme.isin(exclude))]
    if sub.empty or metric not in sub:
        print(f"  {key}: no data for {metric}, skipped")
        return
    panels = spec["panelvalues"]
    fig, axes = plt.subplots(1, len(panels), figsize=(4.4 * len(panels), 4.2), squeeze=False)
    handles = {}
    order = sorted(sub.scheme.unique(), key=lambda s: list(STYLE).index(s) if s in STYLE else 99)
    for ax, panel in zip(axes[0], panels):
        block = sub[sub.panel == panel]
        for scheme in order:
            row = block[block.scheme == scheme].sort_values("x")
            if row.empty:
                continue
            st = STYLE.get(scheme, dict(label=scheme, color=None, marker="o"))
            z = ZORDER.get(scheme, 3)
            (h,) = ax.plot(row["x"], row[metric], marker=st["marker"], color=st["color"],
                           linestyle=st.get("linestyle", "-"), label=st["label"],
                           linewidth=1.8, markersize=5, zorder=z)
            handles.setdefault(st["label"], h)
            if band != "none" and std in row:
                err = row[std].fillna(0.0)
                if band == "ci":
                    err = 1.96 * err / row["n_seeds"].clip(lower=1) ** 0.5
                ax.fill_between(row["x"], (row[metric] - err).clip(lower=0.0),
                                row[metric] + err, color=st["color"], alpha=0.13,
                                zorder=z - 1, linewidth=0)
        ax.set_xlabel(spec["xlabel"])
        ax.set_title(f"{spec['panellabel']} = {panel}", fontsize=10)
        ax.set_ylim(bottom=0)
        ax.grid(alpha=0.3)
    axes[0][0].set_ylabel(ylabel)
    fig.legend(list(handles.values()), list(handles.keys()), loc="lower center",
               ncol=min(4, len(handles)), fontsize=9, frameon=False)
    fig.suptitle(title, fontsize=12)
    rows_legend = (len(handles) + 3) // 4
    fig.tight_layout(rect=[0, 0.05 + 0.04 * rows_legend, 1, 0.94])
    out = RESULTS / f"{key}{suffix}.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    print(f"  wrote {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", nargs="+", required=True)
    ap.add_argument("--name", default=None, help="output suffix (default: first tag)")
    ap.add_argument("--figures", nargs="*", default=list(FIGURES))
    ap.add_argument("--also-violations", action="store_true")
    ap.add_argument("--also-fairness", action="store_true")
    ap.add_argument("--band", choices=["ci", "std", "none"], default="ci")
    ap.add_argument("--exclude", nargs="*", default=["jmsra_plus"])
    a = ap.parse_args()
    frames = []
    for tag in a.tag:
        path = RESULTS / f"summary_{tag}.csv"
        if not path.exists():
            raise SystemExit(f"{path} not found -- run run_sweeps.py --tag {tag} first")
        frames.append(pd.read_csv(path))
    s = pd.concat(frames, ignore_index=True).drop_duplicates(["figure", "scheme", "panel", "x"])
    s = share_partner_rows(s)
    name = a.name or a.tag[0]
    for key in a.figures:
        t = FIGURES[key]["title"]
        plot(s, key, "sum_mean", "sum_std", "D2D sum rate (Mbps)", f"_{name}",
             a.band, a.exclude, t)
        if a.also_violations:
            plot(s, key, "viol_mean", "viol_std", "CUE QoS violations caused / epoch",
                 f"_{name}_viol", a.band, a.exclude, t.replace("Sum rate", "CUE QoS violations"))
        if a.also_fairness:
            plot(s, key, "served_mean", "served_std", "Served D2D pairs / epoch",
                 f"_{name}_served", a.band, a.exclude, t.replace("Sum rate", "Served D2D pairs"))


if __name__ == "__main__":
    main()
