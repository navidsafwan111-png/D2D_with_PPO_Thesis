# v2 upgrade — single-cell joint PPO

This file lists what changed and the exact commands to run on your PC, phase by phase.
All commands are single lines for Windows PowerShell, run from the project folder with the venv active.
Replace `7` in `--workers 7` / `--n-envs 7` with (number of CPU cores − 1).

## What changed and why

| # | Problem found | Fix | File |
|---|---|---|---|
| 1 | Greedy JMSRA zeroed every already-served pair whenever a column was refreshed, so multi-CUE reuse barely happened (and the paper itself is inconsistent: Alg. 1 line 7 = one CUE per pair, Sec. V = "reuse the RBs of more CUEs") | Three explicit variants. `greedy_jmsra` is now **consistent multi-CUE JMSRA** (the strongest; the benchmark to report). `jmsra_literal` = Alg. 1 as printed. `jmsra_legacy` = old code, only to reproduce old numbers | `baselines.py` |
| 2 | A relay DUE forwarded at full 23 dBm on every CUE at once (the source already split its power) — inflated any multi-CUE relay scheme (364 vs 164 Mbps at M=160, K=100) | One-amplifier rule for relays too: `relay_power_split=True` (new config field; `False` reproduces old numbers) | `network.py`, `config.py` |
| 3 | v1 joint env used `as_dict()` (first allocation per pair only) for candidates, QoS test and reward | v2 env uses all allocations; QoS test is exact in every round | `joint_env_v2.py` (new) |
| 4 | v1 end-of-epoch reward correction never ran; reward = pair's own rate | v2 reward = marginal NETWORK gain on the realised channel; payments sum to the epoch sum rate (verified) | `joint_env_v2.py` |
| 5 | Candidates ranked by own rate; 64–96% of top candidates actually lowered the network sum rate | Candidates ranked by marginal network gain; gain, damage to others, CUE load and pair's CUE count are inputs | `joint_env_v2.py` |
| 6 | Fixed 3 allocation rounds capped a pair at 3 CUEs (58% of JMSRA at M=20, K=100) | Adaptive rounds: continue while the last round committed something (max 20) | `joint_env_v2.py` |
| 7 | Training vs evaluation mismatch (episode-progress input always 0 at evaluation; different pair order; training only at M=60, v=10; 400k steps ≈ 22 networks) | Evaluation runs through `env.step()` itself; training randomises M, K, speed, R_min; 3M steps on parallel envs; action masking; warm start from the marginal-gain rule; validation on held-out networks | `runner_v2.py`, `train_v2.py` (new) |
| 8 | No fairness metrics | Served pairs and Jain index recorded for every scheme | `runner.py`, `run_sweeps.py` |

Old models (`joint_s0` etc.) and all old results are obsolete: the benchmark and the relay physics changed.

Measured here (10 networks × 5 epochs, % of the corrected JMSRA; + = significantly higher):

| point | JMSRA legacy | marginal-gain rule (no learning) |
|---|---|---|
| M20 K10 R5, 1 m/s | 98% | **162% +** |
| M20 K40 R10, 1 m/s | 83% − | **156% +** |
| M60 K10 R10, 1 m/s | 79% − | **139% +** |
| M120 K10 R5, 1 m/s | 93% | **129% +** |
| M160 K10 R15, 1 m/s | 98% | **123% +** |
| M60 K20 R10, 10 m/s | 81% − | 109% (tie) |
| M60 K20 R5, 30 m/s | 97% | **133% +** |

The rule serves fewer pairs and causes more violations at medium/congested load. Report fairness and violations next to sum rate.

## Phase 0 — install and check (≈ 15 min)

```
pip install "sb3-contrib>=2.2"
python verify_files.py
python smoke_test.py
python smoke_test_v2.py
python quick_eval.py --workers 7
```
Expect: "All checks passed", "ALL V2 CHECKS PASSED" (including the MaskablePPO check), and a table where `jmsra_legacy` is below 100% and `marginal_rule` mostly above.

## Phase 1 — corrected benchmarks and the no-learning rule (≈ 3–6 h)

Partner figures (5/8, 6/9, 7/11) share operating points, so shared schemes run once.

```
python run_sweeps.py --paper-env --figures fig5 fig6 --seeds 10 --epochs 10 --schemes greedy_jmsra jmsra_literal proposed_ms proposed_ms_ra marginal_rule --workers 7 --tag v2_base_a
python run_sweeps.py --paper-env --figures fig8 fig9 --seeds 10 --epochs 10 --schemes wo_relaying distance_based conventional --workers 7 --tag v2_base_b
python run_sweeps.py --paper-env --figures fig10 --seeds 10 --epochs 10 --schemes greedy_jmsra jmsra_literal wo_relaying distance_based conventional marginal_rule --workers 7 --tag v2_base_c
python run_sweeps.py --paper-env --figures fig7 --seeds 10 --epochs 3 --schemes greedy_jmsra proposed_ms proposed_ms_ra marginal_rule --workers 7 --tag v2_speed_a
python run_sweeps.py --paper-env --figures fig11 --seeds 10 --epochs 3 --schemes wo_relaying distance_based conventional --workers 7 --tag v2_speed_b
python compare_table.py --tags v2_base_a v2_base_b v2_base_c
python compare_table.py --tags v2_speed_a v2_speed_b --figs fig7 fig11
```

## Phase 2 — train the agent (≈ 2–4 h per seed)

```
python train_v2.py --smoke
python train_v2.py --seed 0 --out results/v2_s0 --n-envs 7
python train_v2.py --seed 1 --out results/v2_s1 --n-envs 7
python train_v2.py --seed 2 --out results/v2_s2 --n-envs 7
python quick_eval.py --models s0=results/v2_s0_best s1=results/v2_s1_best s2=results/v2_s2_best --schemes greedy_jmsra marginal_rule --workers 7 --tag models
python quick_eval.py --set heavy --seeds 5 --epochs 2 --models s0=results/v2_s0_best --schemes greedy_jmsra marginal_rule --workers 7 --tag models_heavy
```
Seed 0 is the primary model, fixed in advance; seeds 1 and 2 measure training variability.
Watch the `[val]` lines: "sum rate X% of rule". The warm start begins near 100%; the aim is above 100% with violations ×1.0 or lower.
`results/v2_s0_val.csv` holds the validation history.

## Phase 3 — final sweeps, claim tables, figures (≈ 2–4 h)

```
python run_sweeps.py --paper-env --figures fig5 fig6 fig10 --seeds 10 --epochs 10 --schemes ppo_v2 --v2-model results/v2_s0_best --workers 7 --tag v2_ppo_s0
python run_sweeps.py --paper-env --figures fig7 --seeds 10 --epochs 3 --schemes ppo_v2 --v2-model results/v2_s0_best --workers 7 --tag v2_ppo_s0_speed
python run_sweeps.py --paper-env --figures fig5 fig6 fig10 --seeds 10 --epochs 10 --schemes ppo_v2 --v2-model results/v2_s1_best --workers 7 --tag v2_ppo_s1
python run_sweeps.py --paper-env --figures fig5 fig6 fig10 --seeds 10 --epochs 10 --schemes ppo_v2 --v2-model results/v2_s2_best --workers 7 --tag v2_ppo_s2
python compare_table.py --tags v2_base_a v2_base_b v2_base_c v2_ppo_s0 --extra ppo_v2_s1=v2_ppo_s1 ppo_v2_s2=v2_ppo_s2
python compare_table.py --tags v2_speed_a v2_speed_b v2_ppo_s0_speed --figs fig7 fig11
python make_figures_v2.py --tag v2_base_a v2_base_b v2_base_c v2_ppo_s0 --name v2_lowspeed --figures fig5 fig6 fig8 fig9 fig10 --also-violations --also-fairness --exclude jmsra_plus jmsra_literal
python make_figures_v2.py --tag v2_speed_a v2_speed_b v2_ppo_s0_speed --name v2_speed --figures fig7 fig11 --also-violations --also-fairness
```
Figures are written to `results/<fig>_v2_lowspeed*.png` and `results/<fig>_v2_speed*.png`; claim tables to `results/claims_*.csv`.

## Splitting work across two PCs

Any `run_sweeps.py` command takes `--seed-start`. For example, PC 1 runs `--seeds 5 --seed-start 0` and PC 2 runs `--seeds 5 --seed-start 5`, each with its own `--tag`. Pass both tags to `compare_table.py` / `make_figures_v2.py`, which merge them.
