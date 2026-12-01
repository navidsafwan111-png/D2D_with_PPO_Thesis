"""
joint_env_v2.py -- the upgraded single-cell joint agent environment (v2).

Same physics, same candidate idea as joint_env.py, with the four defects found
in the October 2026 code review fixed and the decision made network-aware.

WHAT CHANGED VERSUS joint_env.D2DJointEnv (v1)
----------------------------------------------
1. FULL ALLOCATION VIEW.  v1 built candidates, ran the QoS test and priced the
   reward from `Assignment.as_dict()`, which keeps only each pair's FIRST
   allocation. In allocation rounds 2-3 it therefore ignored every extra CUE a
   pair held, the power split that comes with it, and other pairs' extra
   allocations on the same CUE. v2 uses `Assignment.allocations()` everywhere,
   exactly like greedy JMSRA and `net.evaluate()`. The QoS test is now really
   "constraint-satisfying by construction" (on estimated CSI) in every round.

2. NETWORK-LEVEL CANDIDATE VALUE.  Every candidate carries its MARGINAL GAIN:
   the change in the estimated network sum rate if it is committed, counting
   the interference it adds to pairs already on that CUE and the power the
   pair loses on the CUEs it already holds. Candidates are ranked by this gain
   (rank_by="gain"); v1 ranked by the pair's own rate. Measured: a rule that
   serves the top candidate only when its gain is positive beats the corrected
   (consistent multi-CUE) JMSRA by +10-35% at 1 m/s.

3. TELESCOPING REWARD.  reward_mode="gain" pays each decision its marginal
   gain on the REALISED channel. These payments sum to the epoch's sum rate,
   and the small residual (mode-change overhead, relay side effects) is
   settled at the end of the epoch, so the episode return equals the sum rate
   the scheme is scored on, minus the QoS and mode-change penalties.
   v1 had an end-of-epoch correction in its docstring but never applied it.

4. ONE CODE PATH FOR TRAINING AND EVALUATION.  Pairs with no feasible
   candidate are skipped inside the environment, the episode-progress input
   (always 0 during v1 evaluation) is replaced by inputs that mean the same
   thing in both, and runner_v2.py evaluates by calling env.step() -- the very
   loop used in training. `action_masks()` exposes which of the 9 actions are
   valid, for MaskablePPO (sb3-contrib).

5. ADAPTIVE ALLOCATION ROUNDS.  A pair gains one CUE per visit. Consistent
   JMSRA gives strong pairs many CUEs (constraint 9g allows all of them:
   measured up to 44 at M=160, K=100), so v1's fixed 3 rounds capped the
   agent (58% of JMSRA at M=20, K=100). rounds="adaptive" (default) starts
   another round as long as the previous round committed at least one
   allocation, up to max_rounds (20); the policy itself decides when further
   aggregation stops paying (all-DEFER round). An integer fixes the count.

Single cell only (asserted). Observation: 15 + 8 x 10 = 95 numbers.
Action: Discrete(9) -- candidate 0..7, or 8 = DEFER.
"""

import numpy as np

try:
    from gymnasium import spaces
except ImportError:                                     # pragma: no cover
    from gym import spaces

from joint_env import D2DJointEnv
from heuristic import UNASSIGNED
from network import Assignment
from reward import effective_rmin, qos_deficit_penalty

BASE_DIM = 15
N_CAND_FEATURES_V2 = 10


def _nr(rate_bps):
    """Rate compression used for every rate input (as in v1)."""
    return float(np.log10(1.0 + max(0.0, rate_bps) / 1e6) / 3.0)


def _nr_signed(x_bps):
    return float(np.sign(x_bps) * np.log10(1.0 + abs(x_bps) / 1e6) / 3.0)


class D2DJointEnvV2(D2DJointEnv):

    def __init__(self, cfg, cell_id=0, rank_by="gain", reward_mode="gain",
                 compute_reward=True, gain_pool=24, rounds="adaptive",
                 max_rounds=20, **kw):
        if int(cfg.n_cells) != 1:
            raise ValueError("joint_env_v2 is single-cell only (use --paper-env, --cells 1)")
        if rank_by not in ("gain", "rate"):
            raise ValueError("rank_by must be 'gain' or 'rate'")
        if reward_mode not in ("gain", "own"):
            raise ValueError("reward_mode must be 'gain' or 'own'")
        self.rank_by = rank_by
        self.reward_mode = reward_mode
        self.compute_reward = bool(compute_reward)
        self.gain_pool = int(gain_pool)
        self.rounds = rounds
        self.max_rounds = int(max_rounds)
        self._round_commits = 0
        self._cands = []
        self._m = -1
        self._paid = 0.0
        super().__init__(cfg=cfg, cell_id=cell_id, **kw)
        self.observation_space = spaces.Box(
            low=-10.0, high=10.0,
            shape=(BASE_DIM + self.n_candidates * N_CAND_FEATURES_V2,),
            dtype=np.float32)
        self.action_space = spaces.Discrete(self.n_candidates + 1)

    def _refresh_pair_list(self):
        """Round 1 of a new epoch; further rounds are appended by _advance()."""
        serving = self.net.ho_src.serving
        base = np.where(serving == self.cell_id)[0].tolist()
        self._n_base = len(base)
        self._base = list(base)
        n0 = 1 if self.rounds == "adaptive" else int(self.rounds)
        self.pair_list = list(base) * n0
        self._round_commits = 0
        self.cursor = 0

    def _maybe_extend(self):
        """Adaptive rounds: append another round if the last one committed
        anything and the cap is not reached. Returns True if extended."""
        if self.rounds != "adaptive" or self._n_base == 0:
            return False
        done_rounds = len(self.pair_list) // self._n_base
        if self._round_commits > 0 and done_rounds < self.max_rounds:
            self.pair_list = list(self.pair_list) + list(self._base)
            self._round_commits = 0
            return True
        return False

    # ------------------------------------------------------------------ #
    # rates on the full allocation list
    # ------------------------------------------------------------------ #
    def _member_rate(self, allocs, i, use_actual):
        m, mode, relay, k = allocs[i]
        others = allocs[:i] + allocs[i + 1:]
        row = self.net.rate_row(int(k), others, int(m), use_actual=use_actual)
        cfg = self.cfg
        if mode == cfg.MODE_DM:
            return float(row[m])
        if mode == cfg.MODE_RM:
            return float(row[relay]) if relay >= 0 else 0.0
        return float(row[cfg.n_pairs])

    def _cue_sum(self, allocs, k, use_actual):
        """Sum rate of every allocation on CUE k (single cell: one CUE per channel)."""
        return sum(self._member_rate(allocs, i, use_actual)
                   for i, a in enumerate(allocs) if a[3] == k)

    def _gain(self, m, c, use_actual, before_cache=None):
        """Change in network sum rate if candidate c of pair m is committed.

        Only CUE c['cue'] (new interferer) and the CUEs pair m already holds
        (its power is split one more way) change; every other CUE is
        untouched, so the difference over these CUEs is the exact marginal
        gain of the whole network."""
        allocs = self.assignment.allocations()
        ks = {a[3] for a in allocs if a[0] == m} | {int(c["cue"])}
        if before_cache is None:
            before_cache = {}
        before = 0.0
        for k in ks:
            if k not in before_cache:
                before_cache[k] = self._cue_sum(allocs, k, use_actual)
            before += before_cache[k]
        new = allocs + [(int(m), int(c["mode"]), int(c["relay"]), int(c["cue"]))]
        after = sum(self._cue_sum(new, k, use_actual) for k in ks)
        return after - before

    # ------------------------------------------------------------------ #
    # candidates
    # ------------------------------------------------------------------ #
    def _build_candidates(self, m, with_gain=True):
        cfg = self.cfg
        rmin_eff = effective_rmin(cfg.rmin_cue_bps, cfg.qos_margin)
        allocs = self.assignment.allocations()
        taken_relay = {r for (_, _, r, _) in allocs if r >= 0}
        assigned = {p for (p, _, _, _) in allocs}
        held = {k for (p, _, _, k) in allocs if p == m}
        load = {}
        for (_, _, _, k) in allocs:
            load[k] = load.get(k, 0) + 1
        # allocations cannot change while this pair's list is built: parse once
        qc = self.net.cue_check_cache(use_actual=False)
        qc.channel(0, allocs)
        parsed = (qc.items, qc.lookup, qc.pc)
        cands = []
        for k in self._probe_cues():
            k = int(k)
            if k in held:
                continue
            row = self.net.rate_row(k, allocs, m, use_actual=False, parsed=parsed)
            for mode in (cfg.MODE_DM, cfg.MODE_RM, cfg.MODE_CM):
                if mode == cfg.MODE_DM:
                    relay, rate = UNASSIGNED, float(row[m])
                elif mode == cfg.MODE_CM:
                    relay, rate = UNASSIGNED, float(row[cfg.n_pairs])
                else:
                    hop = row[:cfg.n_pairs].copy()
                    hop[m] = -1.0
                    for p in assigned:           # a served pair is not a relay
                        hop[p] = -1.0
                    for p in taken_relay:        # constraint (9e)
                        hop[p] = -1.0
                    relay = int(np.argmax(hop))
                    rate = float(hop[relay])
                if rate <= 0.0:
                    continue
                cue_after = float(self.net.cue_rates_if_added(
                    k, allocs, [(int(m), int(mode), int(relay))], cache=qc)[0])
                if cue_after < rmin_eff:
                    continue
                cands.append(dict(mode=int(mode), relay=int(relay), cue=k,
                                  rate=rate, cue_after=cue_after,
                                  load=load.get(k, 0), held=len(held)))
        cands.sort(key=lambda c: -c["rate"])
        if not with_gain:
            return cands[:self.n_candidates]
        pool = cands[:max(self.n_candidates, self.gain_pool)]
        cache = {}
        for c in pool:
            c["gain"] = self._gain(m, c, use_actual=False, before_cache=cache)
        if self.rank_by == "gain":
            pool.sort(key=lambda c: -c["gain"])
        return pool[:self.n_candidates]

    def _maybe_reorder(self, i):
        """Best-option-first at each round start, scored by the pair's best
        ESTIMATED RATE (cheap, as in v1); selection itself uses the gain."""
        if not getattr(self.cfg, "greedy_pair_order", False):
            return
        n = getattr(self, "_n_base", 0)
        if n <= 1 or i % n != 0 or i >= len(self.pair_list):
            return
        seg = list(self.pair_list[i:i + n])
        keep_m = self._m
        score = {}
        for m in seg:
            self._m = int(m)
            c = self._build_candidates(int(m), with_gain=False)
            score[m] = c[0]["rate"] if c else -1.0
        self._m = keep_m
        seg.sort(key=lambda m: -score[m])
        self.pair_list[i:i + n] = seg

    def action_masks(self):
        mask = np.zeros(self.n_candidates + 1, dtype=bool)
        mask[:len(self._cands)] = True
        mask[-1] = True                                   # DEFER is always legal
        return mask

    # ------------------------------------------------------------------ #
    # observation
    # ------------------------------------------------------------------ #
    def _candidate_features_v2(self, c):
        cfg = self.cfg
        if c is None:
            return [0.0] * N_CAND_FEATURES_V2
        head = (c["cue_after"] - cfg.rmin_cue_bps) / max(cfg.rmin_cue_bps, 1.0)
        gain = c.get("gain", c["rate"])
        return [_nr(c["rate"]),
                float(c["mode"] == cfg.MODE_DM),
                float(c["mode"] == cfg.MODE_RM),
                float(c["mode"] == cfg.MODE_CM),
                float(np.clip(head, -2.0, 2.0)),
                1.0,
                _nr_signed(gain),
                _nr(max(0.0, c["rate"] - gain)),        # damage done to others
                float(np.clip(c["load"] / 4.0, 0.0, 2.0)),
                float(np.clip(c["held"] / 3.0, 0.0, 2.0))]

    def _observe(self):
        cfg = self.cfg
        dim = BASE_DIM + self.n_candidates * N_CAND_FEATURES_V2
        net = getattr(self, "net", None)
        m = getattr(self, "_m", -1)
        if net is None or m is None or m < 0:
            return np.zeros(dim, dtype=np.float32)
        cands = self._cands
        best = {cfg.MODE_DM: 0.0, cfg.MODE_RM: 0.0, cfg.MODE_CM: 0.0}
        for c in cands:
            best[c["mode"]] = max(best[c["mode"]], c["rate"])
        allocs = self.assignment.allocations()
        assigned = {p for (p, _, _, _) in allocs}
        relays = {r for (_, _, r, _) in allocs if r >= 0}
        relay_free = any(j != m and j not in assigned and j not in relays
                         for j in range(cfg.n_pairs))
        d_pair = float(np.linalg.norm(net.src_pos[m] - net.dst_pos[m]))
        d_gnb = float(np.linalg.norm(net.src_pos[m] - net.gnbs[0]))
        prev = net.prev_modes[m] if net.prev_modes is not None else UNASSIGNED
        prev_1h = [0.0, 0.0, 0.0]
        if prev != UNASSIGNED:
            prev_1h[int(prev)] = 1.0
        n_base = max(1, getattr(self, "_n_base", len(self.pair_list) or 1))
        rounds = (self.max_rounds if self.rounds == "adaptive"
                  else max(1, len(self.pair_list) // n_base))
        base = [
            _nr(best[cfg.MODE_DM]), _nr(best[cfg.MODE_RM]), _nr(best[cfg.MODE_CM]),
            float(relay_free),
            d_pair / cfg.max_pair_distance,
            d_gnb / cfg.cluster_radius,
            float(net.csi_reliability),
            cfg.ue_speed / 30.0,
            *prev_1h,
            self.cursor / max(1, len(self.pair_list)),             # decision progress
            1.0 - len(assigned) / max(1, cfg.n_pairs),             # unserved fraction
            (self.cursor // n_base) / max(1, rounds - 1),          # allocation round
            float(np.clip(np.log2(cfg.n_pairs / max(1, cfg.n_cues)) / 4.0, -2, 2)),  # load
        ]
        feats = []
        for i in range(self.n_candidates):
            feats.extend(self._candidate_features_v2(cands[i] if i < len(cands) else None))
        obs = np.asarray(base + feats, dtype=np.float32)
        return np.clip(obs, -10.0, 10.0)

    # ------------------------------------------------------------------ #
    # gym API
    # ------------------------------------------------------------------ #
    def reset(self, seed=None, options=None):
        self._paid = 0.0
        self._cands, self._m = [], -1
        super().reset(seed=seed, options=options)
        self.action_space = spaces.Discrete(self.n_candidates + 1)
        if not self._cands:
            self._advance({})
        return self._observe(), {}

    def _close_epoch(self, info):
        cfg = self.cfg
        result = self.net.evaluate(self.assignment)
        corr = 0.0
        if self.compute_reward:
            corr = (result["sum_rate"] - self._paid) / self.rate_scale
        self._paid = 0.0
        self.epoch_log.append(result)
        info.update({"epoch": self.epoch,
                     "sum_rate_mbps": result["sum_rate"] / 1e6,
                     "n_violations": result["n_violations"]})
        self.net.commit_modes(self.assignment.modes)
        self.net.advance_slot()
        self.assignment = Assignment(cfg.n_pairs)
        self.epoch += 1
        self._refresh_pair_list()
        return corr

    def _advance(self, info):
        """Move to the next pair that has at least one feasible candidate,
        closing epochs on the way. Returns (extra reward, truncated)."""
        extra = 0.0
        while True:
            if self.cursor >= len(self.pair_list) and self._maybe_extend():
                continue
            if self.cursor >= len(self.pair_list):
                extra += self._close_epoch(info)
                if self.epoch >= self.cfg.n_steps:
                    self._m, self._cands = -1, []
                    return extra, True
            self._maybe_reorder(self.cursor)
            self._m = int(self.pair_list[self.cursor])
            self._cands = self._build_candidates(self._m)
            if self._cands:
                return extra, False
            self.cursor += 1

    def step(self, action):
        cfg = self.cfg
        info = {}
        if self._m < 0:                                   # episode already over
            return self._observe(), 0.0, False, True, info
        a = int(action)
        reward = 0.0
        if a < len(self._cands):
            c, m = self._cands[a], self._m
            pay = 0.0
            if self.compute_reward:
                if self.reward_mode == "gain":
                    pay = self._gain(m, c, use_actual=True)
                else:                                     # "own": the pair's own rate
                    allocs = self.assignment.allocations()
                    row = self.net.rate_row(c["cue"], allocs, m, use_actual=True)
                    pay = float(row[m] if c["mode"] == cfg.MODE_DM else
                                row[c["relay"]] if c["mode"] == cfg.MODE_RM else
                                row[cfg.n_pairs])
            self.assignment.set(m, c["mode"], c["relay"], c["cue"])
            self._round_commits += 1
            if self.compute_reward:
                self._paid += pay
                reward += pay / self.rate_scale
                cue_after = self.net.cue_rate(c["cue"], self.assignment.allocations(),
                                              use_actual=True)
                reward -= qos_deficit_penalty(cue_after, cfg.rmin_cue_bps, self.qos_penalty)
                prev = self.net.prev_modes[m] if self.net.prev_modes is not None else UNASSIGNED
                if prev != UNASSIGNED and prev != c["mode"]:
                    reward -= self.overhead_penalty
        # a >= len(cands): DEFER (or a masked slot) -- the pair waits, reward 0
        self.cursor += 1
        extra, truncated = self._advance(info)
        reward += extra
        return self._observe(), float(reward), False, truncated, info
