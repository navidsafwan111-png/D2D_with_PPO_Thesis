"""
merge_results.py -- replace some schemes' rows in an existing result tag.

Use this when ONE baseline was fixed and you do not want to rerun every other
scheme (greedy JMSRA is by far the most expensive and did not change):

    python run_sweeps.py --cells 1 --seeds 10 --epochs 30 \\
        --figures fig7 fig11 --schemes distance_based conventional \\
        --tag 1cell_heavy_fix
    python merge_results.py --base 1cell_heavy --patch 1cell_heavy_fix \\
        --out 1cell_heavy_v2

Every (figure, scheme) pair present in the PATCH replaces the same pair in
BASE; everything else in BASE is kept untouched. Summary statistics are then
recomputed from the merged RAW file with the same two-stage aggregation as
run_sweeps.py, so the result is identical to having run everything at once.

SAFETY: the patch must use the same seeds and epoch count as the base,
otherwise the merged figure would compare schemes under different conditions.
This script checks both and refuses to merge on a mismatch.
"""

import argparse
from pathlib import Path

import pandas as pd

from run_sweeps import summarise

RESULTS = Path("results")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", required=True, help="existing tag to update")
    p.add_argument("--patch", required=True, help="tag holding the re-run schemes")
    p.add_argument("--out", required=True, help="new tag to write (base is not modified)")
    args = p.parse_args()

    base = pd.read_csv(RESULTS / f"raw_{args.base}.csv")
    patch = pd.read_csv(RESULTS / f"raw_{args.patch}.csv")

    for fig in patch.figure.unique():
        b = base[base.figure == fig]
        q = patch[patch.figure == fig]
        if b.empty:
            raise SystemExit(f"{fig} is in the patch but not in base '{args.base}'")
        if sorted(b.seed.unique()) != sorted(q.seed.unique()):
            raise SystemExit(f"{fig}: seed sets differ (base {sorted(b.seed.unique())} "
                             f"vs patch {sorted(q.seed.unique())}) -- refusing to merge")
        if b.epoch.max() != q.epoch.max():
            raise SystemExit(f"{fig}: epoch counts differ (base {b.epoch.max()+1} vs "
                             f"patch {q.epoch.max()+1}) -- rerun the patch with "
                             f"--epochs {b.epoch.max()+1}")

    replaced = set(zip(patch.figure, patch.scheme))
    keep = ~base.apply(lambda r: (r.figure, r.scheme) in replaced, axis=1)
    merged = pd.concat([base[keep], patch], ignore_index=True)

    merged.to_csv(RESULTS / f"raw_{args.out}.csv", index=False)
    summarise(merged).to_csv(RESULTS / f"summary_{args.out}.csv", index=False)
    print("Replaced (figure, scheme):", sorted(replaced))
    print(f"Wrote results/raw_{args.out}.csv and results/summary_{args.out}.csv")
    print(f"Now run:  python check_results.py --tag {args.out}")


if __name__ == "__main__":
    main()
