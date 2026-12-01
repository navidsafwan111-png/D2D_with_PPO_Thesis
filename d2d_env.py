"""
d2d_env.py — Phase 3: wrap the simulator as a Gymnasium environment.

=========================================================================
THE MDP
=========================================================================
One env STEP = one mode decision for ONE D2D pair. One EPOCH = M steps, after
which users move, the channel is redrawn, and the assignment resets. One
EPISODE = `n_steps` epochs.

  Action       Discrete(3)   0 = DM, 1 = RM, 2 = CM
  Observation  Box(14,)      fixed size, INDEPENDENT of M and K

WHY SEQUENTIAL, AND WHY A FIXED-SIZE OBSERVATION
Deciding all M modes at once means an action space of 3^M — hopeless. Deciding
one pair at a time turns the joint problem into M small decisions, and the
agent sees the consequences of its earlier picks (interference it created,
relays it consumed) in the observation for later pairs. That is the standard
"autoregressive / sequential construction" trick for combinatorial RL.

Keeping the observation at a fixed 14 dimensions regardless of M and K means a
policy trained on 20 pairs can be *evaluated* on 60 or 160 pairs without
retraining. That single design choice is what will let you produce the
paper's Fig. 9-style "sum rate vs number of D2D pairs" curve for PPO.

=========================================================================
REWARD (tune this, it is the main experimental knob)
=========================================================================
    r = rate_actual / rate_scale
        - qos_deficit_penalty(cue_rate_after, R_min, qos_penalty)
        - overhead_penalty * (1 if the mode changed since last epoch)
        - invalid_penalty  * (1 if the chosen mode was impossible)

`qos_deficit_penalty` (defined in reward.py, kept there so it is testable
without Gymnasium installed) scales continuously with how far the affected
CUE falls below R_min, and is charged EVERY step that reuses that CUE — not
only on the step that first pushes it into violation. An earlier version only
charged a flat penalty on the transition:

    if cue_after < rmin <= cue_before: reward -= qos_penalty

which meant every pair AFTER the first one to violate a given CUE incurred
zero marginal penalty, because `cue_before` was already below `rmin` and the
condition could never fire again. A policy could keep piling pairs onto an
already-broken CUE for pure rate reward at zero cost — which is exactly how a
trained policy ended up matching greedy's sum rate while causing 30-50% MORE
QoS violations at every speed. If you are comparing against results produced
before this fix, retrain: the environment's dynamics have changed, not just a
cosmetic detail.

Four deliberate choices worth defending in the thesis:

1. `rate_actual` uses the REALISED channel, not the estimated one. So the
   agent is rewarded for what it actually delivers. Under stale CSI, a mode
   that merely *looks* good gets punished. This is the whole point.

1a. The deterministic controller's FEASIBILITY check (heuristic.py) and
    greedy's (baselines.py) both require `cfg.qos_margin` of headroom above
    R_min before admitting a (pair, CUE) combination, via the shared
    `reward.effective_rmin()`. This margin is a scheduling safety buffer;
    `qos_deficit_penalty` below is graded against the RAW, unmargined R_min.
    Those are deliberately two different thresholds for two different jobs:
    the margin decides what a scheduler is ALLOWED to attempt, the penalty
    grades what actually HAPPENED.

2. The overhead penalty implements eq. (7)-(8). It gives the agent a reason to
   be hysteretic — to keep a decent mode rather than chase a marginally better
   one every epoch. Greedy cannot do this; it is memoryless by construction.

3. QoS enters as a penalty, not a hard mask. A hard mask would make the
   constraint invisible to the agent, which then never learns *why* certain
   regions are forbidden. The deterministic controller already enforces
   feasibility; the penalty teaches the shape of the boundary.
"""

import numpy as np
from dataclasses import replace
import gymnasium as gym
from gymnasium import spaces

from config import SimConfig
from network import D2DNetwork, Assignment, UNASSIGNED
from heuristic import DeterministicController
from reward import qos_deficit_penalty, effective_rmin

OBS_DIM = 14


class D2DModeSelectionEnv(gym.Env):
    """Sequential mode selection over a mobile, shared-spectrum D2D network."""

    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        cfg: SimConfig = None,
        cell_id: int = 0,
        rate_scale: float = 1e7,
        # Cost of the QoS shortfall a decision causes, relative to the rate
        # term (rate / rate_scale).
        #
        # WAS 2.0, which made serving irrational for the JOINT agent, whose
        # DEFER action pays exactly 0. Measured at the training point
        # (M=60, K=20, v=10): mean rate term of taking the best candidate
        # +0.13, mean QoS penalty -0.29, firing on 47% of takes -> net -0.16.
        # The first trained joint agent duly deferred 60% of the time and
        # reached only 82-85% of greedy at low speed. The 47% is physics, not
        # a defect: at v=10 the CSI correlation is ~0.2, so an
        # estimated-feasible choice is often infeasible by transmission time.
        #
        # Measured mean reward of taking the best candidate, by penalty value
        # (DEFER always pays 0):
        #     2.00 -> v=1 +0.040, v=10 -0.024, v=30 -0.023   (defer wins)
        #     0.75 -> v=1 +0.040, v=10 -0.001, v=30 -0.001   (break-even)
        #     0.50 -> v=1 +0.040, v=10 +0.005, v=30 +0.004   (serving wins)
        #     0.15 -> v=1 +0.040, v=10 +0.012, v=30 +0.011   (weak QoS pricing)
        # 0.50 is the smallest value that makes serving clearly rational at
        # every speed while still pricing one violation at ~4 served pairs. For context, greedy JMSRA pays NOTHING
        # for its violations (4.89/epoch at v=30), so an outsized penalty
        # handicaps the learned policy against the benchmark it is measured
        # against.
        qos_penalty: float = 0.5,
        overhead_penalty: float = 0.05,
        invalid_penalty: float = 0.5,
        render_mode=None,
    ):
        super().__init__()
        self.cfg = cfg if cfg is not None else SimConfig()
        self.rate_scale = rate_scale
        self.qos_penalty = qos_penalty
        self.overhead_penalty = overhead_penalty
        self.invalid_penalty = invalid_penalty
        self.render_mode = render_mode

        self.action_space = spaces.Discrete(self.cfg.n_modes)
        self.observation_space = spaces.Box(
            low=-5.0, high=5.0, shape=(OBS_DIM,), dtype=np.float32
        )
        self.controller = DeterministicController(self.cfg)
        # MULTI-CELL: this env instance speaks for ONE cell only. It decides
        # modes solely for the D2D pairs currently served by `cell_id`, and its
        # observation is built from that cell's local view. That restriction is
        # the whole federated premise — a per-cell agent that could see or act
        # on other cells' pairs would not be federated, it would be a
        # centralised controller wearing a costume.
        self.cell_id = int(cell_id)
        self.net = None

    # ================================================================== reset
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        # Explicit seed (evaluation, runner.py): exactly default_rng(seed), so
        # PPO is scored on the SAME networks the greedy baselines see.
        # No seed (SB3 auto-reset during training): a FRESH network each
        # episode, derived from the last explicit seed + an episode counter.
        # Previously every unseeded reset rebuilt default_rng(cfg.seed), so
        # training replayed ONE identical user layout/trajectory forever --
        # useless for a policy that is later evaluated zero-shot across ~550
        # different sweep points (bug #11 in README).
        if seed is not None:
            self._seed_base = int(seed)
            self._episode_idx = 0
            rng = np.random.default_rng(seed)
        else:
            base = getattr(self, "_seed_base", int(self.cfg.seed))
            self._episode_idx = getattr(self, "_episode_idx", 0) + 1
            rng = np.random.default_rng([base, self._episode_idx])
        # Domain randomisation: TRAINING episodes only (unseeded resets), and
        # only when explicitly enabled. A seeded reset -- every evaluation --
        # keeps the caller's exact config, so run_sweeps still measures the
        # operating point it asked for. See `randomize_train` in config.py.
        if seed is None and getattr(self.cfg, "randomize_train", False):
            pick = lambda opts: opts[int(rng.integers(len(opts)))]
            self.cfg = replace(
                self.cfg,
                n_pairs=int(pick(self.cfg.train_pairs)),
                n_cues=int(pick(self.cfg.train_cues)),
                ue_speed=float(pick(self.cfg.train_speeds)),
                rmin_cue_mbps=float(pick(self.cfg.train_rmin)),
            )
            # cfg-derived helpers must follow the new config
            self.controller = DeterministicController(self.cfg)
            self.action_space = spaces.Discrete(self.cfg.n_modes)

        self.net = D2DNetwork(self.cfg, rng=rng)
        self._provisional = {}
        self.epoch = 0
        self.cursor = 0
        self.assignment = Assignment(self.cfg.n_pairs)
        self.epoch_log = []
        self._refresh_pair_list()
        self._populate_other_cells()
        return self._observe(), {}

    def _populate_other_cells(self):
        """
        Schedule every pair that this cell does NOT serve, using the
        deterministic controller, so the agent decides against a realistically
        loaded network.

        WHY (bug #14): each cell's training env contained only its own pairs --
        at M=160 that is ~23 of 160, so six sevenths of the interference was
        missing. Direct mode looks excellent on a quiet channel, so the agent
        learned "always DM" and carried that rule into evaluation, where all
        160 pairs transmit on one shared network and relaying starts to pay.
        Measured: "pick the best mode in the observation" beat always-DM by
        +13% under multi-cell evaluation but only +1.2% in the old per-cell
        training env -- the signal the agent needed to see was simply absent.
        """
        if self.cfg.n_cells <= 1:
            return
        mine = set(self.pair_list)
        for p in range(self.cfg.n_pairs):
            if p in mine:
                continue
            mode = self.cfg.MODE_DM
            out = self.controller.resolve(self.net, self.assignment, p, mode)
            if not out["feasible"]:
                out = self.controller.fallback(self.net, self.assignment, p)
                mode = out["mode"]          # resolve() does not set "mode"
            if out["feasible"]:
                self.assignment.set(p, mode, out["relay"], out["cue"])

    def _refresh_pair_list(self):
        """
        Which D2D pairs this cell is responsible for THIS epoch.

        Recomputed every epoch because handover moves pairs between cells as
        they walk. A pair that hands over mid-episode simply stops appearing in
        this agent's decisions and starts appearing in the neighbour's — no
        special case needed, which is a nice property of scoping by serving
        cell rather than by a fixed index range.
        """
        serving = self.net.ho_src.serving
        self.pair_list = np.where(serving == self.cell_id)[0].tolist()
        self.cursor = 0

    # =================================================================== step
    def step(self, action):
        cfg = self.cfg
        if not self.pair_list:
            # This cell currently serves no D2D pairs. Advance the world and
            # return a null step rather than crashing — with 7 cells and few
            # pairs this is a normal occurrence, not an error.
            return self._end_epoch(0.0)
        m = int(self.pair_list[min(self.cursor, len(self.pair_list) - 1)])
        mode = int(action)

        out = self.controller.resolve(self.net, self.assignment, m, mode)
        invalid = not out["feasible"]
        if invalid:
            out = self.controller.fallback(self.net, self.assignment, m)
            mode = out["mode"]

        # Invalid-action penalty ONLY when the agent had a real choice: its
        # mode was impossible but the fallback found a feasible one. If NO mode
        # is feasible (the cell's CUEs have no QoS headroom left for this
        # pair), the pair simply goes unserved with reward 0 -- no action could
        # have avoided that, so penalising it is pure noise. Measured at the
        # training reference config, the old rule charged an unavoidable
        # penalty on ~51% of all steps, swamping the ~0.3 rate term and
        # stalling learning below a random policy (bug #10 in README).
        reward = -self.invalid_penalty if (invalid and out["feasible"]) else 0.0

        if out["feasible"]:
            k = out["cue"]
            self.assignment.set(m, mode, out["relay"], k)

            # Realised rate for this pair given everything committed so far.
            others = {p: v for p, v in self.assignment.as_dict().items()
                      if p != m and v[2] == k}
            row = self.net.rate_options(k, others, use_actual=True)[m]
            if mode == cfg.MODE_DM:
                rate = float(row[m])
            elif mode == cfg.MODE_RM:
                rate = float(row[out["relay"]]) if out["relay"] != UNASSIGNED else 0.0
            else:
                rate = float(row[cfg.n_pairs])

            reward += rate / self.rate_scale
            # Remember what we PAID for this pair. At epoch end we compare it
            # against the rate the pair actually achieved once every pair was
            # committed, and settle the difference (see the correction below).
            self._provisional[m] = rate

            # Charged EVERY step that reuses CUE k, scaled by how far below
            # R_min it ends up — not only on the step that first tips it over.
            # See the module docstring for why the old flip-only test let a
            # policy freely pile more pairs onto an already-broken CUE.
            cue_after = self.net.cue_rate(k, self.assignment.as_dict(), use_actual=True)
            reward -= qos_deficit_penalty(cue_after, cfg.rmin_cue_bps, self.qos_penalty)

            prev = self.net.prev_modes[m]
            if prev != UNASSIGNED and prev != mode:
                reward -= self.overhead_penalty

        self.cursor += 1
        info = {}

        # ---------------- end of an epoch: move the world forward ----------
        if self.cursor >= len(self.pair_list):
            result = self.net.evaluate(self.assignment)
            # ---- settle provisional rates against the realised ones -------
            # The per-step reward above prices a pair using ONLY the pairs
            # committed before it, but evaluate() scores it against ALL of
            # them. Early decisions were therefore systematically overpaid and
            # the bias was mode-dependent: a short direct link looks excellent
            # against an empty channel, so DM was over-rewarded and RM (whose
            # advantage only appears once the channel fills up) was never
            # credited. Measured at M=60/K=20/v=10: mean reward DM -0.10 vs RM
            # -0.41, and even in the states where relaying was genuinely the
            # better choice RM won on reward only 60% of the time, by ~0.05.
            # Both PPO and an independent policy-gradient learner collapsed to
            # always-DM as a result, while a trivial "pick the best mode in the
            # observation" rule scored 13% higher.
            #
            # Paying the difference at epoch end makes the episode return equal
            # to the sum rate actually evaluated, so the agent optimises the
            # metric it is scored on (bug #13 in README).
            if self._provisional:
                corr = sum(float(result["d2d_rates"][p]) - prov
                           for p, prov in self._provisional.items())
                reward += corr / self.rate_scale
                self._provisional = {}
            self.epoch_log.append(result)
            info = {
                "epoch": self.epoch,
                "sum_rate_mbps": result["sum_rate"] / 1e6,
                "n_violations": result["n_violations"],
                "n_mode_changes": result["n_mode_changes"],
                "csi_rho": self.net.csi_reliability,
            }
            info["n_handovers"] = result["n_handovers"]
            self.net.commit_modes(self.assignment.modes)
            self.net.advance_slot()
            self.assignment = Assignment(cfg.n_pairs)
            self.epoch += 1
            self._refresh_pair_list()

        terminated = False
        truncated = self.epoch >= cfg.n_steps
        return self._observe(), float(reward), terminated, truncated, info

    def _end_epoch(self, reward):
        """Close out an epoch with no decisions to make (cell serves no pairs)."""
        cfg = self.cfg
        result = self.net.evaluate(self.assignment)
        self.epoch_log.append(result)
        info = {
            "epoch": self.epoch,
            "sum_rate_mbps": result["sum_rate"] / 1e6,
            "n_violations": result["n_violations"],
            "n_mode_changes": result["n_mode_changes"],
            "n_handovers": result["n_handovers"],
            "csi_rho": self.net.csi_reliability,
        }
        self.net.commit_modes(self.assignment.modes)
        self.net.advance_slot()
        self.assignment = Assignment(cfg.n_pairs)
        self.epoch += 1
        self._refresh_pair_list()
        self._populate_other_cells()
        truncated = self.epoch >= cfg.n_steps
        return self._observe(), float(reward), False, truncated, info

    # ============================================================ observation
    def _observe(self):
        """
        Build the fixed-size feature vector for the pair currently under
        decision. Every entry is roughly O(1) in magnitude — PPO's MLP trains
        far better on normalised inputs, and unnormalised rates in the 1e7
        range will wreck it.
        """
        cfg = self.cfg
        net = self.net
        M = cfg.n_pairs
        if not self.pair_list:
            return np.zeros(OBS_DIM, dtype=np.float32)
        m = int(self.pair_list[min(self.cursor, len(self.pair_list) - 1)])
        committed = self.assignment.as_dict()

        # Best achievable (estimated) rate per mode across all legal CUEs.
        best = {}
        for mode in (cfg.MODE_DM, cfg.MODE_RM, cfg.MODE_CM):
            out = self.controller.resolve(net, self.assignment, m, mode)
            best[mode] = out["est_rate"] if out["feasible"] else 0.0

        def norm_rate(r):
            return np.log10(1.0 + r / 1e6) / 3.0      # ~0..1.5 for 0..30 Mbps

        d_pair = float(np.linalg.norm(net.src_pos[m] - net.dst_pos[m]))
        my_gnb = net.gnbs[int(net.ho_src.serving[m])]
        d_gnb = float(np.linalg.norm(net.src_pos[m] - my_gnb))
        cue_rates = net.all_cue_rates(self.assignment, use_actual=False)
        # Measured against the MARGINED threshold, not the raw R_min: that is
        # the actual boundary the deterministic controller enforces (see
        # heuristic.py), so this is the headroom figure the agent should be
        # calibrated against, not a looser number that understates how close
        # to infeasible things really are.
        rmin_eff = effective_rmin(cfg.rmin_cue_bps, cfg.qos_margin)
        headroom = (cue_rates.min() - rmin_eff) / cfg.rmin_cue_bps

        relay_free = any(
            (not self.assignment.relay_taken(j)) and (not self.assignment.is_assigned(j))
            for j in range(M) if j != m
        )
        prev = net.prev_modes[m]
        prev_onehot = np.zeros(3, dtype=np.float32)
        if prev != UNASSIGNED:
            prev_onehot[prev] = 1.0

        obs = np.array([
            norm_rate(best[cfg.MODE_DM]),                     # 0 direct quality
            norm_rate(best[cfg.MODE_RM]),                     # 1 relay quality
            norm_rate(best[cfg.MODE_CM]),                     # 2 cellular quality
            1.0 if relay_free else 0.0,                       # 3 relay available
            d_pair / cfg.max_pair_distance,                   # 4 pair separation
            d_gnb / cfg.cluster_radius,                       # 5 distance to gNB
            net.csi_reliability,                              # 6 how stale is CSI
            cfg.ue_speed / 30.0,                              # 7 mobility level
            prev_onehot[0], prev_onehot[1], prev_onehot[2],   # 8-10 previous mode
            self.cursor / max(1, len(self.pair_list)),        # 11 epoch fill level
            float(np.clip(headroom, -2.0, 2.0)),              # 12 tightest CUE
            self.epoch / max(1, cfg.n_steps),                 # 13 episode progress
        ], dtype=np.float32)
        return np.clip(obs, -5.0, 5.0)

    # =============================================================== render
    def render(self):
        if self.epoch_log:
            last = self.epoch_log[-1]
            print(
                f"epoch {self.epoch:3d} | sum {last['sum_rate']/1e6:7.2f} Mbps "
                f"| viol {last['n_violations']} | changes {last['n_mode_changes']}"
            )


# `run_baseline_episode` lives in runner.py so that the baselines can be run
# and tested WITHOUT importing gymnasium. Re-exported here for convenience.
from runner import run_baseline_episode  # noqa: E402,F401
