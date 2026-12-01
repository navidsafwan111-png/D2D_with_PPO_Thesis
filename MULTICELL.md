# Multi-cell extension: Phase M0

Three new files go into the project folder. They change no existing file, so the single-cell checkpoint results are untouched.

| File | What it is |
|---|---|
| `multicell.py` | 7-cell decision engine: per-channel rates, local and global gains, neighbour-cell QoS check, distributed ("sync") and central decision procedures, rule schemes |
| `smoke_test_mc.py` | Checks the engine. Its per-allocation rates reproduce `rate_row`, and therefore `evaluate()`, to about 1e-14 |
| `m0_check.py` | The M0 experiment: is there anything left for a learning agent to gain at 7 cells? |

## Information model (who knows what)
- **sync (distributed, realistic):** decisions happen in allocation rounds. At the start of a round every gNB gets the network allocation as of the end of the previous round, as if over X2. During the round it sees that snapshot plus its own new commits, but not what neighbouring cells commit at the same time.
- **central (upper-bound information):** one controller, every decision sees every earlier commit.

## Schemes
| Scheme | Procedure | Values | Protects |
|---|---|---|---|
| `local_rule` | sync | own cell's D2D sum rate | own CUE only |
| `coord_rule` | sync | whole network's D2D sum rate | own CUE + every co-channel CUE of other cells |
| `oracle_rule` | central | whole network | own CUE + other cells' CUEs |
| `coord_rule@E` | sync | whole network | same as coord_rule, but with QoS margin eta = E instead of 1.3 (moving points only) |
| `greedy_jmsra`, `jmsra_plus` | existing baselines | | |

All three rules serve the best candidate only if its gain is positive. In a single cell they are the v2 marginal-gain rule. Relays must be in the source's cell, and a pair reuses only its own cell's CUEs, the same restriction JMSRA has.

## Commands (PowerShell, venv active)
```
python smoke_test_mc.py
python m0_check.py --quick --workers 7
python m0_check.py --workers 7
```
- `smoke_test_mc.py` ends with "ALL MULTI-CELL CHECKS PASSED".
- `--quick` takes a few minutes and covers 4 points with 2 networks.
- The full grid covers 20 points with 5 networks and 3 epochs, plus `coord_rule` with margins 1.5, 1.7 and 2.0 at the 10 m/s points. Expect roughly 1–3 h on 7 workers. Points: M = 70, 140, 210, 280, 350 (K = M/3); R_min = 5 and 10; v = 1 and 10 m/s.

Send me the printed tables, or `results/m0_full.csv`. Two things decide what the agent should learn:
1. The gap table (coord vs local, oracle vs local): what coordinating cells is worth.
2. The `coord_rule@E` rows at 10 m/s: how much sum rate a uniform safety margin costs per violation avoided.
