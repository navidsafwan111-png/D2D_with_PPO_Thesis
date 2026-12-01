"""
smoke_test_mc.py -- checks for the multi-cell engine (multicell.py). Run
before m0_check.py or any multi-cell training:

    python smoke_test_mc.py

Ends with "ALL MULTI-CELL CHECKS PASSED".
"""
import sys

import numpy as np

from baselines import BASELINES
from config import SimConfig, paper_config
from multicell import MultiCellEngine, mc_scheme, gain_rule
from network import D2DNetwork
from reward import effective_rmin

FAILS = []


def check(name, ok, detail=""):
    print(("  [ok]   " if ok else "  [FAIL] ") + name + ("" if ok else f"  <- {detail}"))
    if not ok:
        FAILS.append(name)


print("\n1. channel_rates reproduces rate_row (and so evaluate) exactly")
worst = 0.0
for cfg in [paper_config(n_steps=1, seed=s, n_pairs=60, n_cues=20, rmin_cue_mbps=5.0)
            for s in range(2)] + [SimConfig(n_cells=7, n_steps=1, seed=s, n_pairs=140,
                                            n_cues=42) for s in range(2)]:
    for name in ["greedy_jmsra", "wo_relaying"]:
        net = D2DNetwork(cfg, rng=np.random.default_rng(cfg.seed))
        A = BASELINES[name](net).allocations()
        eng = MultiCellEngine(net)
        for use in (True, False):
            for z in sorted({int(net.cue_channel[k]) for (_, _, _, k) in A}):
                r, _ = eng.channel_rates(A, z, use_actual=use)
                S = [x for x in A if int(net.cue_channel[x[3]]) == z]
                for i, x in enumerate(S):
                    row = net.rate_row(x[3], [y for y in A if y != x], x[0], use_actual=use)
                    ref = (row[x[0]] if x[1] == cfg.MODE_DM else
                           row[x[2]] if x[1] == cfg.MODE_RM else row[cfg.n_pairs])
                    worst = max(worst, abs(ref - r[i]) / max(ref, 1.0))
check("per-allocation rates match rate_row (rel. error < 1e-9)", worst < 1e-9, f"{worst:.2e}")

print("\n2. engine invariants at 7 cells")
cfg = SimConfig(n_cells=7, n_steps=1, seed=3, n_pairs=70, n_cues=21, rmin_cue_mbps=5.0)
rmin_eff = effective_rmin(cfg.rmin_cue_bps, cfg.qos_margin)
for scheme in ["local_rule", "coord_rule", "oracle_rule"]:
    net = D2DNetwork(cfg, rng=np.random.default_rng(3))
    a = mc_scheme(scheme)(net)
    A = a.allocations()
    same_cell = all(int(net.ho_cue.serving[k]) == int(net.ho_src.serving[m]) for (m, _, _, k) in A)
    relay_cell = all(r < 0 or int(net.ho_src.serving[r]) == int(net.ho_src.serving[m])
                     for (m, _, r, _) in A)
    relay_of = {}
    for (m, _, r, _) in A:
        if r >= 0:
            relay_of.setdefault(r, set()).add(m)
    check(f"{scheme}: every pair reuses only its own cell's CUEs", same_cell)
    check(f"{scheme}: every relay is in the source's cell", relay_cell)
    check(f"{scheme}: a relay forwards for one pair only (9e)",
          all(len(v) == 1 for v in relay_of.values()))
    check(f"{scheme}: no pair holds the same CUE twice", len(set((m, k) for (m, _, _, k) in A)) == len(A))

print("\n3. decision generator")
net = D2DNetwork(cfg, rng=np.random.default_rng(5))
eng = MultiCellEngine(net, mode="sync", objective="global", qos="global")
gen = eng.epoch()
point = next(gen)
n, asg, fields = 0, None, True
try:
    while True:
        b, m, cands, V, rnd = point
        fields &= all({"gain_local", "gain_global", "nbr_head", "cue_after"} <= set(c) for c in cands)
        point = gen.send(gain_rule(*point))
        n += 1
except StopIteration as stop:
    asg = stop.value
check("every candidate carries local gain, global gain and neighbour headroom", fields)
check("decision generator runs to an Assignment", asg is not None and n > 0, f"{n} decisions")

print("\n4. single cell: the engine is the v2 rule (within probe differences)")
j, l = [], []
for s in range(2):
    cfg1 = paper_config(n_steps=1, seed=s, n_pairs=40, n_cues=20, rmin_cue_mbps=5.0)
    n1 = D2DNetwork(cfg1, rng=np.random.default_rng(s))
    j.append(n1.evaluate(BASELINES["greedy_jmsra"](n1))["sum_rate"])
    n2 = D2DNetwork(cfg1, rng=np.random.default_rng(s))
    l.append(n2.evaluate(mc_scheme("local_rule")(n2))["sum_rate"])
print(f"         (info) JMSRA {np.mean(j) / 1e6:.1f}  engine rule {np.mean(l) / 1e6:.1f} Mbps")
check("engine rule beats JMSRA in a single cell, as the v2 rule does", np.mean(l) > np.mean(j))

print()
if FAILS:
    print(f"{len(FAILS)} CHECK(S) FAILED: " + ", ".join(FAILS))
    sys.exit(1)
print("ALL MULTI-CELL CHECKS PASSED")
