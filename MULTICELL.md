# Multi-cell extension: 7 cells (Phases M0 and M1)

All files are new or multi-cell only. No single-cell file changes, so the conference-paper checkpoint results are untouched. `train_mc.py` reuses `behaviour_clone` and the validation callback from your existing `train_v2.py`.

| File | Phase | What it is |
|---|---|---|
| `multicell.py` | M0 | 7-cell decision engine: per-channel rates (they match `evaluate()` to about 1e-14), local and network gains, neighbour-cell QoS check, distributed and central procedures, the rules |
| `m0_check.py` | M0/M2/M4 | 7-cell sweep: JMSRA, the rules, margin variants, and (from M3) trained agents via `--models` |
| `joint_env_mc.py` | M1 | the 7-cell agent environment: one policy at every gNB, 136 inputs, 9 actions |
| `train_mc.py` | M3 | imitation of a rule, then PPO: shared policy or federated averaging (FedAvg) |
| `smoke_test_mc.py` | all | checks for the engine and the environment |

## Information model (who knows what)
- **sync (distributed, realistic):** decisions happen in allocation rounds. At the start of a round every gNB gets the network allocation as of the end of the previous round, as if over X2. During the round it sees that snapshot plus its own new commits, but not what neighbouring cells commit at the same time.
- **central (upper-bound information):** one controller, every decision sees every earlier commit.

## Rules
| Scheme | Procedure | Values | Protects |
|---|---|---|---|
| `local_rule` | sync | own cell's D2D sum rate | own CUE only |
| `coord_rule` | sync | whole network's D2D sum rate | own CUE + every co-channel CUE of other cells |
| `oracle_rule` | central | whole network | own CUE + other cells' CUEs |
| `coord_rule@E` | sync | whole network | as coord_rule, QoS margin eta = E instead of 1.3 |
| `coord_teacher` | sync | | coord_rule acting through the agent's own candidate list |
| `greedy_jmsra`, `jmsra_plus` | existing baselines | | |

## The agent (M1, `joint_env_mc.py`)
- **What it decides:** the same policy runs at every gNB and decides one D2D pair of its own cell at a time. It only uses that gNB's information under the sync model.
- **Candidates:** up to 8 options per pair, ranked by estimated network gain, plus DEFER.
  - The reused CUE's QoS (eta × R_min) is always enforced.
  - An option that would push a neighbouring cell's CUE below eta × R_min is NOT removed. The agent sees that risk as an input and the reward charges for it, so the agent learns how much neighbour risk is worth taking.
  - The best safe option is always on the list.
- **Inputs (136):**
  - 16 for the pair and cell: best rate per mode, free relay, distances, a cell-edge indicator, CSI reliability ρ, speed, previous mode, progress, load.
  - 15 per candidate: rate, mode, own-CUE headroom, worst neighbour-CUE headroom, network gain, two flags ("network gain > 0", "keeps every neighbour CUE safe"), damage to other cells, damage to own-cell pairs, load, the pair's held CUEs, other cells' use of the channel.
- **Reward:** realised network gain / 10 Mbps − `lam` (default 3) × QoS shortfall of every CUE the commit breaks on the realised channel − 0.05 × mode change.
  - At the end of each epoch a correction makes the paid gains add up to the delivered sum rate and charges violations no single step was charged for.
  - `lam` sets the rate/violation trade-off the agent is trained for.

## Training (M3, `train_mc.py`)
Both modes first imitate a rule (`--teacher coord`, the default) and then run PPO.

| Mode | What happens | Cost |
|---|---|---|
| `--mode shared` | One policy; every gNB's decisions are training samples | Cheap: every simulated decision is a sample |
| `--mode fedavg` | Each round, every cell trains its own copy on its own cell's decisions (the other six cells act with the frozen global model), then the 7 copies are averaged | About 6× more simulation per sample |

Rough times on 7 CPU workers, from sandbox throughput (25–80 decisions/s per worker at M = 70–280):
- shared, 2M steps: about 2–4 h;
- fedavg, 10 rounds × 7 cells × 30k steps: about 10 h.

## What M0 showed (your m0_full.csv, 20 points × 5 networks)
- The rules beat per-cell JMSRA at all 20 points, by 15–93%. `jmsra_plus` is no better than JMSRA.
- Coordinating the cells barely changes the sum rate:
  - coord vs local: 3 significantly better / 17 tied / 0 worse, within −1.7…+2.3%;
  - oracle vs local: within −4.7…+5.8%.
- The real problem is QoS violations at 10 m/s. A larger uniform margin buys fewer violations at a steep price. Averaged over the 10 points at 10 m/s:

| Margin η | Sum rate (% of η = 1.3) | Violations/epoch |
|---|---|---|
| 1.3 | 100 | 6.3 |
| 1.5 | 72 | 4.3 |
| 1.7 | 53 | 3.2 |
| 2.0 | 35 | 2.1 |

  That is 19–106 Mbps of sum rate per violation avoided. At one speed every pair has the same ρ, so any rule that sets its margin from ρ is one point on this curve.
- The agent's target is therefore risk-aware selection. It should find which options are likely to break a CUE and avoid those, reaching fewer violations at a smaller rate cost than the margin curve. It is trained with `--lam 3` (a violation costs as much as 30 Mbps) and checkpoints are selected by the same utility: sum rate − 30 Mbps × violations, compared with the coord_rule teacher.

## Commands (PowerShell, venv active)
```
python smoke_test_mc.py
python train_mc.py --smoke
python train_mc.py --mode fedavg --smoke
```
- `smoke_test_mc.py` ends with "ALL MULTI-CELL CHECKS PASSED".
- Each `--smoke` run takes a few minutes and tests every training stage. Send both outputs.

After both smoke runs pass, start the first real run (shared policy, about 3–5 h):
```
python train_mc.py --mode shared --seed 0 --lam 3 --out results/mc_s0 --n-envs 7
```
Watch the `[val]` lines. A score above 1.000 means the agent beats the coord_rule teacher on sum rate − 30 Mbps × violations.
