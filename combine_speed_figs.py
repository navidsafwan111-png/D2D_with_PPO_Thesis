"""
combine_speed_figs.py -- build fig11 from fig7's shared schemes.

fig7 and fig11 use IDENTICAL configurations (M=160, K=100, the same five
speeds, the same R_min panels, the same seeds). The schemes they share --
the joint PPO, greedy JMSRA and JMSRA+ -- therefore produce identical numbers
in both, and simulating them twice costs about six hours for nothing.

    python run_sweeps.py ... --figures fig7 --tag speed7
    python run_sweeps.py ... --figures fig11 \
        --schemes wo_relaying distance_based conventional --tag speed11
    python combine_speed_figs.py --fig7 speed7 --fig11 speed11 --out joint_heavy

The script copies fig7's rows for the shared schemes into fig11, checks the
seeds and epoch counts match, and writes one tag holding both figures.
"""
import argparse
from pathlib import Path

import pandas as pd

from run_sweeps import summarise
from sweeps import FIGURES

RESULTS = Path("results")
SHARED = ["ppo_joint", "ppo", "greedy_jmsra", "jmsra_plus"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--fig7", required=True, help="tag of the full fig7 run")
    p.add_argument("--fig11", required=True, help="tag of the fig11 run (extra schemes only)")
    p.add_argument("--out", required=True, help="tag to write")
    a = p.parse_args()

    # the reuse is only valid if the two figures really are the same sweep
    f7, f11 = FIGURES["fig7"], FIGURES["fig11"]
    for key in ("xvar", "xvalues", "panelvar", "panelvalues", "fixed"):
        if f7.get(key) != f11.get(key):
            raise SystemExit(f"fig7 and fig11 differ in '{key}' -- reuse is NOT valid")

    r7 = pd.read_csv(RESULTS / f"raw_{a.fig7}.csv")
    r11 = pd.read_csv(RESULTS / f"raw_{a.fig11}.csv")
    r7 = r7[r7.figure == "fig7"]
    r11 = r11[r11.figure == "fig11"]
    if sorted(r7.seed.unique()) != sorted(r11.seed.unique()):
        raise SystemExit("seed sets differ between the two runs -- rerun with the same --seeds")
    if r7.epoch.max() != r11.epoch.max():
        raise SystemExit("epoch counts differ between the two runs -- rerun with the same --epochs")

    reuse = r7[r7.scheme.isin(SHARED)].copy()
    reuse["figure"] = "fig11"
    clash = set(reuse.scheme) & set(r11.scheme)
    if clash:
        raise SystemExit(f"fig11 run already contains {sorted(clash)}; drop them from --schemes")

    out = pd.concat([r7, r11, reuse], ignore_index=True)
    out.to_csv(RESULTS / f"raw_{a.out}.csv", index=False)
    summarise(out).to_csv(RESULTS / f"summary_{a.out}.csv", index=False)
    print("fig11 now includes (copied from fig7):", sorted(reuse.scheme.unique()))
    print(f"Wrote results/raw_{a.out}.csv and results/summary_{a.out}.csv")
    print(f"Now run:  python check_results.py --tag {a.out}")


if __name__ == "__main__":
    main()
