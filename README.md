# D2D PPO Lab — a learning project for mobility-aware mode selection

A deliberately small, deliberately complete version of your thesis problem.
It implements the single-cell simulator of **Nugraha, Mach & Becvar (IEEE TNSE
2025)**, their greedy JMSRA algorithm as a baseline, and a hybrid **PPO + heuristic**
controller for the mode-selection part.

The point is not the result. The point is that by the time you have worked
through it you will be fluent in Gymnasium, Stable-Baselines3, NumPy/SciPy and
pandas/matplotlib *on your own problem*, and you will have a working codebase
to extend toward multi-cell federated PPO.

---

## Quick start

```bash
pip install numpy scipy pandas matplotlib gymnasium "stable-baselines3[extra]"

python smoke_test.py          # no RL libraries needed — run this first
python evaluate.py            # baselines only, produces figures
python train_ppo.py --timesteps 300000 --speed 30
python evaluate.py --model results/ppo_d2d
```

`smoke_test.py` depends only on NumPy/SciPy/pandas. You can build and verify
the entire physics engine before installing PyTorch.

---

## Files, and the order to read them

| File | Phase | What it teaches |
|---|---|---|
| `config.py` | 1 | Dataclass config; why parameter sweeps need one source of truth |
| `mobility.py` | 1 | NumPy broadcasting, vectorisation, uniform disc sampling |
| `channel.py` | 1 | SciPy (`j0`), path loss, Doppler, **CSI staleness** |
| `network.py` | 1 | The SINR/rate engine; power control; constraint (9h) |
| `baselines.py` | 2 | The paper's Algorithm 1 and three weaker benchmarks |
| `runner.py` | 2 | Episode loops with no RL dependency |
| `reward.py` | 3 | QoS margin/penalty math, dependency-free and unit-tested |
| `heuristic.py` | 3 | The deterministic half of the hybrid controller |
| `d2d_env.py` | 3 | Gymnasium `reset`/`step`, observation and reward design |
| `train_ppo.py` | 4 | Stable-Baselines3, vectorised envs, custom callbacks |
| `evaluate.py` | 4 | pandas tidy data, paired seeds, matplotlib figures |
| `smoke_test.py` | all | Invariant testing — run after every physics change |

---

## What the simulator currently shows

Averaged over 3 seeds, 20 D2D pairs, 10 CUEs, R_min = 5 Mbps:

| Scheme | 1 m/s | 10 m/s | 30 m/s |
|---|---|---|---|
| Greedy JMSRA | **71.5** Mbps | 45.1 | 39.0 |
| Conventional MS | 17.8 | 13.8 | 9.8 |
| Random | 9.9 | 12.7 | 11.9 |
| Distance-based MS | 6.4 | 6.5 | 6.1 |

Greedy dominates, and degrades ~45% from 1 to 30 m/s — the same qualitative
behaviour as Figs. 7 and 11 of the paper. Absolute numbers differ (Shannon
rates instead of MCS, single-CUE reuse, power control added), which is fine and
expected; say so in your report rather than pretending to reproduce exactly.

This table is baselines only and is unaffected by bug #6 below — that bug was
in PPO's low-level controller and reward function, not in `network.py` or
`baselines.py`, so greedy/conventional/distance-based/random numbers here are
unchanged by the fix. If you have a PPO row from before the fix, discard it
and retrain (exercise 11).

---

## The research angle this codebase is built around

Read the long comment at the top of `channel.py` before anything else.

The paper quotes `T_RB = 0.5 ms`. That is a resource-block duration, not the
mode-decision interval. Conflate the two and mobility silently does nothing.
This project separates them:

- **`epoch_duration` (1 s)** — one env step; users move `v * 1 s`.
- **`csi_age` (5 ms)** — the gap between CSI measurement and transmission,
  covering the *measrpt → modecmd → modecnf* exchange of the paper's Fig. 4.

CSI reliability is `rho = J0(2*pi*f_d*csi_age)`:

| Speed | `rho` | Meaning |
|---|---|---|
| 1 m/s | 0.99 | CSI is trustworthy |
| 30 m/s | 0.22 | CSI is mostly fiction by transmission time |

**Decisions are made on `g_est`. Rates are earned on `g_act`.**

This produces the result your thesis can be built on. Greedy verifies
constraint (9h) against the CSI it holds, so its QoS promises decay with speed:

```
greedy caused-QoS-violations per epoch:  0.04 @1 m/s  ->  1.00 @30 m/s
```

A 25× degradation from staleness alone. Greedy cannot fix this — it is
memoryless and re-solves from scratch every epoch. A learned policy can hold a
safety margin, prefer *stable* relays over *momentarily excellent* channels,
and avoid churning modes. **That is a defensible contribution**, and it is why
your Phase 5 GRU-PPO is substantive rather than decorative: shadowing is
temporally correlated (Gudmundson), so there is genuinely something for a
recurrent policy to track.

---

## Architecture

```
        observation (14-dim, fixed size)
                 |
            [ PPO policy ]  --> mode: DM / RM / CM
                 |
   [ DeterministicController ] --> relay + which CUE's RBs
                 |
            [ D2DNetwork ]  --> SINR, rates, constraints
```

PPO decides only the mode. Relay and RB selection, once the mode is fixed, is
a small argmax we can solve exactly — giving it to PPO would inflate the
action space from 3 to `3*(M+1)*K` (630 for M=20, K=10) and waste the entire
learning budget rediscovering an argmax. Spend learned capacity on the part
that is actually hard: the sequential, interference-coupled, stale-CSI mode
choice.

**Fixed-size observation.** 14 dimensions regardless of `M` and `K`, so a
policy trained on 20 pairs can be *evaluated* on 60 or 160 without retraining.
That is what lets you produce the paper's Fig. 9-style density curve for PPO.

---

## Bugs this project already found (and what they teach)

These are real bugs hit while building it. Each is a class of error that would
otherwise silently ruin weeks of training.

1. **Timescale conflation.** Using 0.5 s steps made Doppler correlation ~0.05
   at *every* speed, so mobility had no effect. Always ask what physical
   interval one env step represents.

2. **Near-far / no power control.** With fixed 23 dBm everywhere, a D2D source
   34 m from the gNB arrived 27 dB *stronger* than the CUE 223 m away that it
   reused. One interferer wiped the CUE out and constraint (9h) became
   unsatisfiable. Fixed with 3GPP-style open-loop power control.

3. **Blaming a scheme for outages it did not cause.** A CUE in a deep shadowing
   fade sits below R_min with zero D2D reuse. `evaluate()` now counts only
   violations *caused* by reuse (`n_violations`) and reports raw outage
   separately (`n_outage`).

4. **Mode-blind feasibility check.** A cellular-mode pair transmits to the gNB
   under cellular power control, ~30 dB above D2D power. The QoS check assumed
   D2D power for the candidate, so the scheduler admitted pairs it believed
   were safe and violated (9h) on half the CUEs. Fixed by `extra_mode`.

5. **An unfairly weak baseline.** With no safety margin, greedy packs each CUE
   right to the constraint boundary, so any CSI error flips half of them.
   `qos_margin` (default 1.3, field renamed from `greedy_qos_margin` — the old
   name still works as an alias) lets the baseline defend itself. **Tune the
   baseline as carefully as you tune your own method, and report the value.**
   A win against a hobbled baseline is not a result.

6. **PPO "won" on sum rate by being sloppier about QoS, not smarter.** This is
   the bug a real training run surfaced: PPO matched greedy's sum rate while
   causing 30-50% MORE caused QoS violations at every speed. Two independent
   causes, both structural rather than anything the policy network learned:

   - The `DeterministicController` underneath PPO (heuristic.py) — which
     picks the relay and CUE once PPO has chosen a mode — checked feasibility
     against the RAW R_min, with no margin at all, while greedy checked
     against `qos_margin * R_min`. Decisions everywhere are made on ESTIMATED
     CSI but graded on the REALISED channel, so scheduling with zero margin
     means any CSI error tips a CUE into violation. PPO's own low-level
     controller was simply more reckless than greedy's, before its policy
     network had learned anything at all. Fixed by routing both controllers
     through one shared function, `reward.effective_rmin()`, so they can never
     drift apart again.
   - The reward's QoS penalty only fired on the STEP THAT FIRST pushed a CUE
     below R_min (`cue_after < rmin <= cue_before`). Every subsequent pair
     reusing that already-broken CUE cost nothing, because `cue_before` was
     already below `rmin` and the condition could never fire twice. A policy
     could keep piling pairs onto a broken CUE for pure rate reward at zero
     marginal cost — a textbook reward-hacking loophole. Fixed with
     `reward.qos_deficit_penalty()`: a continuous, severity-scaled penalty
     charged on EVERY step that reuses a CUE below R_min, not only the first.

   **If you trained a policy before this fix, retrain it.** The environment's
   dynamics changed, not just a cosmetic detail — a model saved from the old
   code is measuring something different from what the code now computes.

---

## Exercises, in order

**Phase 1 — physics**
1. Set `ue_speed=30, csi_age=0` and confirm the greedy violation rate collapses.
   You have just isolated the entire stale-CSI effect.
2. Swap `shannon_rate` for `mcs_rate` in `network.py`. Rates become step-shaped.
   Predict what that does to PPO's gradient signal before you train.
3. Add a second gNB. This is the first real step toward your multi-cell thesis.

**Phase 2 — baselines**
4. Sweep `SimConfig.qos_margin` over {1.0, 1.2, 1.5, 2.0} at 1 and 30 m/s,
   passing an explicit `qos_margin=` to `greedy_jmsra()` so only the BASELINE
   moves (leave `cfg.qos_margin` — and therefore PPO's controller — fixed).
   Plot sum rate against violations. You are drawing the baseline's Pareto
   frontier — PPO must beat the *frontier*, not one point on it. Note that
   `cfg.qos_margin` alone moves BOTH schemes at once, since PPO's
   `DeterministicController` reads the same field; that is deliberate (see
   bug #6) and is what you want when comparing PPO to greedy under a fixed,
   fair scheduling standard, but not what you want here.
5. Profile `greedy_jmsra` at M=160. Then make `rate_options` return a single
   row instead of the full `(M, M+1)` matrix and re-measure.

**Phase 3 — environment**
6. Add three features to the observation (e.g. relay's own speed, distance to
   the nearest co-channel interferer). Retrain. Did it help? Ablate one at a time.
7. Set `overhead_penalty=0` and retrain. Compare mode-change counts. This
   isolates whether PPO's advantage is hysteresis or better instantaneous choice.

**Phase 4 — PPO**
8. Train at 1 m/s and evaluate at 30 m/s, and vice versa. Generalisation across
   mobility is a strong thesis result in itself.
9. Sweep `ent_coef` over {0, 0.005, 0.01, 0.05}. Watch for policy collapse to a
   single mode at `ent_coef=0`.
10. Train on M=20, evaluate on M={10,20,40,60} without retraining. This is the
    payoff for the fixed-size observation.
11. **Retrain after bug #6 and diff the violation columns against your old
    `results/summary.csv`** (keep a copy before you overwrite it). You should
    see PPO's `viol_mean` come down toward greedy's at every speed, at little
    or no cost to `sum_mean`. If it does not move at all, something in your
    local copy did not pick up the fix — check `heuristic.py` actually
    imports `effective_rmin` from `reward.py` and that `DeterministicController`
    is being constructed with no `qos_margin=` override before you assume the
    fix failed.

**Phase 5 — toward the thesis**
12. Swap `MlpPolicy` for a recurrent policy (`sb3-contrib`'s `RecurrentPPO`).
    Only worth doing *after* exercise 7 shows temporal structure matters.
13. Replicate the environment across `n_cells` gNBs, train one PPO per cell,
    and FedAvg the policy weights every N episodes. That is your thesis.

---

## Honest limitations to state in your report

- Single cell. Multi-cell interference and handover are absent — that is
  precisely the gap your thesis fills.
- One D2D pair reuses exactly one CUE's RBs. The paper allows multiple.
- Shannon rates, not MCS-mapped rates.
- Power control was added; the paper does not specify one. It is necessary for
  the model to be well-posed, and you should say so.
- No power allocation is optimised — it is open-loop. The paper lists joint
  power allocation as future work.

---

## Reporting standard

`evaluate.py` enforces the minimum bar:

- **Paired seeds.** Seed `s` gives every scheme the identical topology,
  mobility trajectory and channel realisation.
- **≥10 seeds**, reporting mean and standard deviation.
- **Two-stage aggregation.** Collapse epochs within a seed *first*, then take
  statistics across seeds. Treating 100 correlated epochs as 100 independent
  samples shrinks your error bars ~10× and is a very visible mistake.
- **Report sum rate, QoS violations and mode changes together.** Reward is a
  weighted mixture; it can rise while sum rate falls if the agent just learns
  to serve fewer pairs. Watching only `ep_rew_mean` is the classic way to fool
  yourself.

---

## v2: multi-cell + federated PPO

The codebase now supports two networks. **State which one every result came
from** — they are different networks, not different settings.

| | `n_cells=1` | `n_cells=7` |
|---|---|---|
| Layout | one gNB, disc of radius 500 m | hex cluster, centre + 6 neighbours, ~2.7 km across |
| Purpose | reproduces the paper; regression test | the thesis contribution |
| Inter-cell interference | none (terms vanish automatically) | full, reuse factor 1 |

Keeping `n_cells=1` alive is not sentimentality. It is the only way to tell a
real multi-cell effect from a bug: if the single-cell path stops reproducing
the paper, the multi-cell code broke the physics.

### New files

| File | What it does |
|---|---|
| `topology.py` | hex gNB placement, disc sampling, nearest-gNB association |
| `handover.py` | hysteresis + time-to-trigger, suppressing ping-pong |
| `fed_ppo.py` | one PPO per cell + FedAvg weight aggregation |
| `sweeps.py` | declarative spec of all seven figures |
| `run_sweeps.py` | executes sweeps, writes tidy CSV |
| `make_figures.py` | reproduces Figs. 5-11 layouts |
| `train_fed.py` | trains the ONE federated model |

### Workflow

```bash
python smoke_test.py                                   # always first

# baselines only, single cell — reproduces the paper
python run_sweeps.py --cells 1 --seeds 10 --tag 1cell
python make_figures.py --tag 1cell

# the thesis: train once, evaluate everywhere
python train_fed.py --cells 7 --timesteps 400000 --rounds 20
python run_sweeps.py --cells 7 --model results/fed_ppo --seeds 10 --tag 7cell_ppo
python make_figures.py --tag 7cell_ppo --also-violations
```

### Train once, evaluate zero-shot

One federated model is trained at `sweeps.TRAIN_REFERENCE` (M=60, K=20,
v=10 m/s, R_min=10 Mbps) — deliberately mid-range so no figure gets a
home-field advantage — then evaluated **without retraining** at all ~550 sweep
points. The 14-dim fixed-size observation is what makes this possible. "One
policy generalises across M, K, speed and R_min" is both cheaper and a
stronger claim than "we trained a specialist per configuration."

### Homogeneous speed only

Every user moves at exactly `ue_speed`. This is what makes the x-axis of
Figs. 7 and 11 meaningful — there has to be one number that *is* the speed of
the run. A heterogeneous population (each user drawing from U(1,30)) cannot be
plotted on that axis and is a separate experiment.

### Two more modelling bugs found building v2

7. **UE-to-UE path loss applied past its valid range.** eq. (14)'s slope of 16
   is a short-range exponent calibrated for D2D links of tens of metres. Used
   unchanged for *interference* paths across a 2.7 km cluster, it claimed a
   transmitter 1.4 km away was only ~89 dB down — still ~45 dB above noise —
   and collapsed cluster sum rate by ~55x for a purely artefactual reason.
   Fixed with a dual-slope model (`d2d_breakpoint_m`, default 50 m): eq. (14)
   below the breakpoint, cellular slope above. Report as a stated deviation —
   the paper never evaluates multi-cell, so the question never arises there.

8. **Channel pool sized by the network average.** Sizing the channel count by
   `ceil(K / n_cells)` let a heavily-loaded cell wrap around and collide with
   itself, adding intra-cell interference the model explicitly excludes ("each
   channel assigned to at most one CU"). Now sized by the busiest cell.

9. **External benchmarks ignored the QoS constraint.** `distance_based` and
   `conventional` assigned every pair to a CUE without ever checking
   R_min. Symptoms in the Step 2 run: identical curves in every R_min panel
   of Fig. 11, 15-50 CUE violations per epoch (vs 0-13 for greedy), and
   `distance_based` flat at ~38 Mbps regardless of speed because it always
   reused the CUE *nearest* the pair. Both now keep their own mode rule but
   pass through the same QoS admission test as every other scheme
   (`_admit_first_feasible`). `check_results.py` now fails any scheme whose
   sum rate does not change across R_min panels. Re-run only the two fixed
   schemes with `run_sweeps.py --schemes ...` and splice them in with
   `merge_results.py` -- greedy's results are unaffected.

   Known behaviour after the fix: distance_based can score slightly higher at
   R_min=10 than at R_min=5. It is CSI-blind, so a looser QoS floor lets it
   pack more pairs onto the same CUE, and those pairs interfere with each
   other. This is expected, not a regression.

10. **PPO punished for unavoidable infeasibility.** The invalid-action penalty
    (-0.5) was charged whenever the chosen mode was impossible, including when
    NO mode was feasible (the cell's CUEs had no QoS headroom left). At the
    training reference config that happened on ~51% of steps, versus ~12%
    where the penalty was deserved. The noise swamped the rate term: always-DM
    averaged -0.02 reward, barely above the rest, and federated PPO plateaued
    at ~8 Mbps/cell -- below a random policy (13 Mbps) and far below
    always-DM (24 Mbps). Now the penalty applies only when a feasible
    alternative existed; always-DM earns +0.23 vs +0.01 for random.
    Also: PPO `n_steps` 2048 -> 512 (batch 256 -> 128) so each cell gets ~5
    gradient updates per federated round instead of ~1.
    Any model trained before this fix is stale -- retrain.

    Reference numbers for judging `train_fed.py` output: the logged
    mean_sum_rate is per cell, averaged over the LAST 20 epochs of a
    100-epoch episode at TRAIN_REFERENCE. Sum rate falls through an episode
    as pairs walk apart (~12 Mbps early -> ~8.5 late for always-DM), so the
    logged figure is the pessimistic end. Measured on the same setup:
    random ~5.6, always-CM ~6.0, always-DM ~8.6. The first post-fix run
    ended at 8.4-11.9 -- above random, at or above always-DM. (An earlier
    version of this note quoted 13/15/24; those came from differently-seeded
    networks and were the wrong yardstick.) The logged number is only a
    learning-progress signal; the real comparison is run_sweeps.py.

11. **Every training episode replayed the same network.** `reset()` without a
    seed rebuilt `default_rng(cfg.seed)`, and SB3 auto-resets without a seed,
    so federated PPO trained on ONE user layout and trajectory, repeated.
    Unseeded resets now draw a fresh network from (last explicit seed,
    episode counter): diverse, and still reproducible. Explicitly seeded
    resets -- what runner.py uses for evaluation -- are byte-identical to
    before, so PPO is still scored on exactly the networks the baselines see.
    Retrain after this fix. Expect a noisier training log: each episode is a
    different network, some easier than others.

12. **PPO scored on one cell, baselines on seven.** With n_cells=7,
    `run_sweeps.py` evaluated the federated policy on the centre cell only,
    while every baseline's sum rate was summed over all 7 cells. PPO therefore
    appeared to reach ~12-14% (about 1/7) of JMSRA at every point. The new
    `runner.run_policy_episode_multicell` lets the policy decide in every
    cell of ONE shared network (same seed as the baselines) and scores it
    with the same `net.evaluate()`. Check with a stand-in always-DM policy:
    old 0-29% of greedy, new 92-100%. Single-cell (n_cells=1) results are
    identical to before. No retraining needed -- only re-evaluate.

### Known behaviour worth checking before you write results

`wo_relaying` occasionally *beats* full JMSRA by a few percent in single-cell
runs. This is not necessarily a bug: greedy is a heuristic, and committing a
pair as a relay consumes it under constraint (9e), so removing relay mode can
lead greedy down a better overall trajectory. But it disagrees with the
paper's Fig. 9, so verify it before relying on that curve. In 7-cell runs
relay mode is selected rarely enough that the two curves can coincide exactly
— worth confirming that relaying is genuinely unhelpful at cluster scale
rather than silently masked.

## Phase III: the joint agent (mode + relay + resource block)

Phase II learned the MODE only; relay and RB were resolved by the deterministic
controller. Measured headroom said that could never beat greedy JMSRA, because
the mode sub-problem holds almost none of the optimisation room. The joint
agent (`joint_env.py`) decides all three.

    # train the joint agent
    python train_fed.py --cells 7 --joint --timesteps 400000 --rounds 20 \
        --out results/fed_joint

    # evaluate mode-only and joint agents side by side against every benchmark
    python run_sweeps.py --cells 7 --model results/fed_ppo \
        --joint-model results/fed_joint --seeds 10 --epochs 30 \
        --figures fig5 fig6 fig8 fig9 fig10 --tag joint_cheap
    python check_results.py --tag joint_cheap
    python make_figures.py --tag joint_cheap --also-violations

Schemes in the output: `ppo` (mode only), `ppo_joint` (mode + relay + RB),
`greedy_jmsra`, `jmsra_plus`, plus the existing ablations and benchmarks.

### How the joint action space works

The natural action, the triple (mode, relay, CUE), is 3 x M x K -- 48,000
options at M=160, K=100, and a different size at every sweep point, so one
model could not be evaluated zero-shot. Instead the environment builds a
shortlist of at most `cfg.n_candidates` (default 8) fully specified, already
FEASIBLE triples, ordered by estimated rate, and the agent picks one or DEFERS.
Action space is Discrete(9) everywhere; observation is 70-dim everywhere.

Two levers the Phase II agent did not have: it can reject the highest-rate
option in favour of one that protects the CUE, and it can decline to serve a
pair at all. Greedy commits whenever a feasible option exists, which under
aged CSI is often wrong.

Verified: top-candidate-always scores close to greedy (25.2 vs 27.1 Mbps at
M=20, v=1), random scoring 12.5 and defer-always 0 -- so the action space is
meaningful and the policy has room to move in both directions.

### JMSRA+ : a fair multi-cell baseline

`jmsra_plus` is greedy JMSRA plus a second admission pass over the pairs it
skipped, under the same QoS test. JMSRA's loop stops when its rate matrix has
no positive entry, which is complete in ONE cell (JMSRA+ = JMSRA there,
verified) but premature across seven, where it leaves pairs unserved
(+1.9% at M=60/K=20, 7 cells).

Report learned schemes against BOTH. Beating a single-cell algorithm outside
the setting it was designed for proves little, and a reviewer will say so.

### Where a win is achievable (measured headroom, paper environment)

Ceiling = what better joint assignment can win over greedy; stale-CSI = what
robustness to ageing measurements could win. K=10, R_min=5:

| M | v=1 | v=5 | v=10 | v=20 | v=30 |
|-----|------|------|-------|-------|-------|
| 20  | +5%  | +2%  | +5%   | +14%  | +8%   |
| 60  | +2%  | +1%  | +16%  | +20%  | +25%  |
| 120 | +2%  | -5%  | -1%   | -3%   | +2%   |

Stale-CSI gap runs +100% to +290% at v >= 10 everywhere, including where the
assignment ceiling is zero. Two consequences for Phase III:

- Headline points: M = 60-100 at v = 10-30. Largest ceiling, and the regime
  the paper's title claims.
- At M >= 120 with K=10 the network saturates: greedy is near-optimal on
  assignment, so a win there must come from CSI robustness, not better search.
  Report those points as parity rather than promising a gain.
- At v = 1-5 measurements are still accurate and greedy is near-optimal.
  Expect parity.

The opportunity is governed by pairs-per-CUE, not by M: at 2-5 pairs/CUE the
ceiling is 5-25%; above ~10 it collapses to zero. M=200 with K=10 gives ~4%,
M=200 with K=40 gives ~11%.

### Environment fidelity to the reference paper

`paper_env.py` builds the configuration of Nugraha et al. Table III as closely
as this model allows: 600x600 m equivalent area, CUEs and DUEs uniformly
distributed with NO maximum pair separation, gNB 43 dBm, shadowing sigma 3 dB,
noise -173 dBm/Hz, fixed max transmit power, single-slope D2D path loss.

This matters: the default `max_pair_distance` was OUR assumption, not the
paper's. Under uniform placement mean pair separation is ~250 m, and with that
the paper's Fig. 9 behaviour reproduces -- relaying is worth 26-39% to JMSRA,
where at 50 m it was worth ~1%.

Still not modelled: a pair reusing RBs of MULTIPLE CUEs (the paper allows it),
and signalling overhead charged in RBs (measrpt 1, modecmd 2, modecnf 1). Both
favour JMSRA, so state them as limitations.

Also measured in the paper environment at M=60, v=30: `wo_relaying` BEATS
JMSRA by 20%. Stale CSI makes relay decisions actively harmful, since a
two-hop link is only as good as its weaker hop. This is a result worth
reporting, and it tells the joint agent what to learn: relay when CSI is
fresh, avoid relaying when users move fast.


## Single-cell joint PPO (the configuration actually being pursued)

With one cell there is one agent, so FedAvg is inert: the contribution is
"joint DRL vs greedy joint optimisation", NOT a federated/privacy claim. Do not
describe a single-cell result as federated. `jmsra_plus` is also redundant here
-- verified identical to `greedy_jmsra` in one cell, because greedy's loop is
complete when there is only one cell's worth of CUEs.

Run everything in the reference paper's environment, which is the setting in
which greedy JMSRA was established:

    python train_fed.py --cells 1 --paper-env --joint \
        --timesteps 400000 --rounds 20 --out results/joint_1cell

    python run_sweeps.py --cells 1 --paper-env --joint-model results/joint_1cell \
        --seeds 10 --epochs 30 --figures fig5 fig6 fig8 fig9 fig10 \
        --tag joint1_cheap
    python run_sweeps.py --cells 1 --paper-env --joint-model results/joint_1cell \
        --seeds 10 --epochs 10 --figures fig7 fig11 --tag joint1_heavy
    python check_results.py --tag joint1_cheap --tag joint1_heavy
    python make_figures.py --tag joint1_cheap --also-violations

`--paper-env` must be passed to BOTH training and evaluation, or the model is
scored in an environment it never saw.

Sanity numbers in this environment (single cell, K=10, R_min=5): greedy 27.1
Mbps at M=20/v=1, always-top-candidate 25.2, random 12.5. Relaying is worth
~70% to JMSRA over `wo_relaying`, so the paper's Fig. 9 behaviour is present.

Where a single-cell win is available (measured ceiling of a joint optimiser
over greedy, same CSI, same QoS test):

| M   | v=1  | v=5  | v=10  | v=20  | v=30  |
|-----|------|------|-------|-------|-------|
| 20  | +5%  | +2%  | +5%   | +14%  | +8%   |
| 60  | +2%  | +1%  | +16%  | +20%  | +25%  |
| 120 | +2%  | -5%  | -1%   | -3%   | +2%   |

Put the headline at M = 60 with v >= 10. Expect parity at v <= 5 (measurements
are still accurate, so greedy is near-optimal) and at M >= 120 with K = 10 (the
network saturates and every assignment performs alike). Reporting those as
parity is honest and costs nothing; promising a gain there does not survive
a 10-seed run.


## Fidelity to the reference paper: what is matched and what is not

Matched and verified in `paper_config()` / `--paper-env`:
600x600 m equivalent area; 2 GHz; 180 kHz RBs; CUE/DUE 23 dBm and gNB 43 dBm;
noise -173 dBm/Hz; shadowing sigma 3 dB; uniform CUE/DUE placement with NO
pair-separation cap (mean separation ~251 m); single-slope D2D path loss
89.5 + 16log10(l) and cellular 128.1 + 37.6log10(l); exponential fading with
Doppler correlation J0(2 pi v fc/c T); random-walk mobility 1-30 m/s; 100 time
steps; full-duplex relaying with end-to-end rate = min of the two hops; the
sweep ranges and the per-figure frozen parameters (Fig. 5: K=10, v=1 m/s,
panels M = 20/60/120 -- checked against the caption); and the five benchmark
definitions. With these, the paper's Fig. 9 behaviour reproduces: relaying is
worth 26-70% to JMSRA over `wo_relaying`, where under our earlier 50 m pair cap
it was worth ~1%.

Signalling overhead is now charged in RESOURCE BLOCKS as the paper defines it
(measrpt 1 + modecmd 2 + modecnf 1 per mode change), applied to every scheme.
Measured at M=60, K=10, v=30: JMSRA pays 4.0% of its sum rate, Proposed MS
1.6%, w/o Relaying 0.5%, and the two fixed-threshold schemes 0% because they
rarely change mode.

NOT yet implemented, and the two are coupled:

1. A pair reusing the RBs of MULTIPLE CUEs (constraints 9f, 9g). This model
   assigns each pair one CUE.
2. Dividing the 20 MHz pool among the K CUEs. `n_rb_per_cue = 0` enables it,
   but it is NOT on by default, because without (1) it is degenerate: at K=40
   each CUE holds 2 RBs, cannot reach R_min alone, and no reuse is ever
   feasible -- measured, every scheme falls to ~0 Mbps by K=40. The paper's
   Fig. 10 is flat across K precisely BECAUSE a pair accumulates rate over the
   RBs of many CUEs. Implement (1) and (2) together or neither.

Consequence for reporting: Fig. 10's shape (JMSRA flat, Distance-based and
Conventional declining) cannot be reproduced until (1) lands. Every other
figure's trends can. State this as a limitation, and do not claim Fig. 10
agreement.


## Multi-CUE reuse and the total-power constraint (RESOLVED)

Constraints (9f)/(9g) let a pair reuse the RBs of several CUEs. Implemented
end to end and ON by default in `paper_config()`:

* `Assignment` stores one entry per ALLOCATION (`allocations()`, `cues_of()`,
  `on_cue()`); `cue_rate()` and `rate_options()` accept allocation lists, so a
  pair with three CUEs interferes on all three channels; `evaluate()` sums a
  pair's rate over every CUE it holds.
* Greedy JMSRA retires only the (pair, CUE) entry it just took, so a pair stays
  eligible on other CUEs. Distance-based and Conventional MS stay single-CUE,
  as the paper states.
* The joint agent visits each pair `n_alloc_rounds` times per epoch and skips
  CUEs it already holds, so it has the SAME freedom as the benchmark.

**Total power budget** (`D2DNetwork._tx_power`): a DUE has one amplifier, so a
pair holding N CUEs transmits at p_due / N on each, not 23 dBm on every one.
This was essential: without it, at K=100 `wo_relaying` reported 380 Mbps with
35 QoS violations per epoch; with it, 110 Mbps and 3.5. Greedy went from an
inflated 170 to 125 Mbps, and violations across all schemes fell to 0-3.5.

### The decision this creates, and why it favours a learned policy

Taking another CUE is no longer free -- it splits the pair's power and lowers
its rate on the CUEs it already holds. Measured at K=100, M=20, always
taking the best candidate scores:

| allocation rounds | 1 | 2 | 3 | 4 | 6 |
|---|---|---|---|---|---|
| sum rate (Mbps) | 116.3 | **128.9** | 121.8 | 113.6 | 99.6 |

against greedy JMSRA's 125.4. The optimum is INTERIOR: two CUEs per pair beats
both one and six, and beats greedy. Greedy uses 1.6 CUEs per pair on average
and has no mechanism to reason about where to stop; a fixed schedule cannot
either, because the best stopping point varies per pair and per epoch. That is
precisely what the agent's DEFER action expresses, and it is the clearest
opening for a learned policy in this whole model.

### Remaining deviation from the paper

The 20 MHz pool is NOT divided among the K CUEs (`n_rb_per_cue` stays 10).
Measured reason: under strict division each CUE holds 1 RB at K=100, so even at
~53 dB SNR its own rate is ~3.2 Mbps -- BELOW R_min = 5 Mbps before any D2D
reuse, making the paper's own K=100 / R_min=5 point infeasible. The paper's
CUE bandwidth or rate model must therefore differ from the literal reading of
Table III. State this as the one remaining deviation.

### Verified final state

`smoke_test.py` passes, `check_results.py` reports no failures, and sweeps run
in the paper environment with sane trends: JMSRA > MS-RA > MS in Fig. 5;
JMSRA rising with K while Distance-based and Conventional trail far behind in
Figs. 9/10; relaying worth 26-70% to JMSRA; violations 0-3.5 per epoch.


## Bugs 16 and 17 (found before paper submission) -- all earlier results obsolete

16. **No minimum D2D pair distance.** A pair placed 0.79 m apart (seed 5,
    K=80) sat far inside the range where 89.5 + 16 log10(d) is invalid, and
    that one network scored 494 Mbps against 104-126 for the other seeds.
    Pairs are now placed uniformly over the annulus [min_pair_distance,
    max_pair_distance] (default 10 m), and a Destination reflected back into
    the cell is kept at least min_pair_distance from its Source.
    A cap on spectral efficiency at the top MCS level was tried first and
    REJECTED: with 10 RBs it limits a CUE to 10 Mbps, so R_min = 10 and 15
    (13 and 19.5 with the margin) became infeasible and two-thirds of training
    episodes served nobody. smoke_test now checks that every swept R_min
    leaves CUEs able to host a pair.

17. **One random stream for everything.** CUEs were drawn first, then pairs,
    from one stream, so adding CUEs shifted every later draw: at a fixed seed,
    K=60 -> 80 moved each pair's source by 354 m on average. Every x-point of a
    sweep was a different set of networks, and 51 of 117 curves zig-zagged.
    CUE placement, pair placement, fading, and each population's motion now
    have independent streams derived from the seed, and positions are drawn
    prefix-consistently. Changing K no longer moves any pair; changing M no
    longer moves any CUE or the first pairs.

Measured effect on Fig. 10 (greedy JMSRA, M=20, R_min=5, 10 seeds):
before 28 / 64 / 79 / 100 / 156 / 153 Mbps for K = 10..100 (not monotone,
K=80 driven by one seed at 492); after 29 / 48 / 77 / 109 / 129 / 148
(monotone; worst seed 217). Most of the jump was the shared random stream:
once pairs stay put as K changes, a close pair would lift that seed's whole
curve rather than create a jump at one point.

Both change the rates every scheme is scored on and the reward PPO is
trained on, so EVERY earlier result and trained model is obsolete. Retrain
and rerun everything.

Not a bug, but worth one sentence in the paper: Fig. 11 plateaus beyond
~10 m/s because the CSI correlation rho = J0(2 pi f_d tau) is already small
there (0.99 at 1 m/s, 0.17 at 10, between -0.38 and +0.22 beyond). Once CSI
carries almost no information, more speed cannot make it worse.
