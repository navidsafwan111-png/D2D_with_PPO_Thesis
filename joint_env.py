"""
joint_env.py -- environment for the JOINT agent (mode + relay + resource block).

Phase II gave the agent one decision: the communication mode. The relay and the
resource block were resolved by `heuristic.DeterministicController`. The
measured consequence was that the learned policy could not beat greedy JMSRA,
because the mode sub-problem holds very little of the optimisation headroom.

Here the agent takes all three decisions.

WHY A CANDIDATE SHORTLIST, NOT A PRODUCT ACTION SPACE
-----------------------------------------------------
The natural action is the triple (mode, relay, CUE), whose size is
3 x M x K -- 48,000 actions at M=160, K=100, and a DIFFERENT size at every
sweep point. A policy over that space cannot be evaluated zero-shot across
operating points, which is the property the whole evaluation protocol rests on.

Instead the environment builds, for the pair being served, a shortlist of at
most `cfg.n_candidates` concrete options, each a fully specified triple, and
the agent picks one of them (or defers). The shortlist is ordered by estimated
rate, so action i means "the i-th most promising option by estimated CSI", and
the observation carries the features of each option. The action space is then
Discrete(n_candidates + 1) regardless of M and K.

This keeps the zero-shot property, and it still gives the agent real authority:
it can reject the highest-rate option in favour of one that protects the
cellular user, or defer the pair entirely -- decisions the deterministic
controller cannot make and greedy JMSRA never makes.

The last action is DEFER: leave this pair unserved this epoch. Greedy has no
such option; it commits whenever a feasible option exists. Under aged CSI that
is often the wrong move, and the ability to decline is one of the few genuine
advantages a learned policy has over the benchmark.
"""

import numpy as np

try:
    import gymnasium as gym
    from gymnasium import spaces
except ImportError:                                    # pragma: no cover
    import gym
    from gym import spaces

from d2d_env import D2DModeSelectionEnv
from heuristic import UNASSIGNED
from reward import effective_rmin, qos_deficit_penalty

N_CAND_FEATURES = 7          # per candidate; see _candidate_features()


class D2DJointEnv(D2DModeSelectionEnv):
    """Same network, same reward, same evaluation -- richer action."""

    def __init__(self, cfg, cell_id=0, **kw):
        super().__init__(cfg=cfg, cell_id=cell_id, **kw)
        self.n_candidates = int(getattr(cfg, "n_candidates", 8))
        self.n_cue_probe = int(getattr(cfg, "n_cue_probe", 4))
        self.cue_probe_frac = float(getattr(cfg, "cue_probe_frac", 0.0))
        self.action_space = spaces.Discrete(self.n_candidates + 1)
        base_dim = self.observation_space.shape[0]
        self._base_dim = base_dim
        self.observation_space = spaces.Box(
            low=-10.0, high=10.0,
            shape=(base_dim + self.n_candidates * N_CAND_FEATURES,),
            dtype=np.float32,
        )
        self._cands = []
        self._clean_cache = None
        self._clean_cache_epoch = None

    # ------------------------------------------------------------------ #
    # candidate generation
    # ------------------------------------------------------------------ #
    def _probe_cues(self):
        """
        Which CUEs to evaluate for the current pair.

        Evaluating every CUE costs O(K) rate matrices per decision, which at
        K=100 dominates run time. We probe the `n_cue_probe` CUEs of this cell
        with the most rate headroom (estimated), which are the ones most likely
        to admit another reusing pair.
        """
        cfg = self.cfg
        local = np.where(self.net.ho_cue.serving == int(self.net.ho_src.serving[self._m])
                         )[0] if cfg.n_cells > 1 else np.arange(cfg.n_cues)
        if local.size == 0:
            return local
        committed = self.assignment.as_dict()
        # Rank by the headroom that would REMAIN if this pair reused the CUE,
        # not by the CUE's current headroom. A CUE can look healthy now and
        # still be ruined by this particular transmitter; ranking on current
        # headroom probed CUEs that were geometrically close to the pair and
        # returned an empty shortlist even where greedy found options.
        # Rank cheaply: a CUE is a good host if its interference-free rate is
        # high and few pairs already reuse it. Both terms are O(1) here -- the
        # clean rates are computed once per epoch and the load is a counter.
        #
        # Calling cue_rate for every CUE on every decision was exact but cost
        # ~48,000 calls per epoch at M=160, K=100 (20 s/epoch, which put fig6,
        # fig9 and fig10 into the range of hours per sweep point). Ranking is
        # only a shortlist heuristic; the exact QoS test still runs on every
        # shortlisted candidate in _build_candidates, so no infeasible option
        # can slip through.
        clean = self._clean_rates()
        load = self._cue_load()
        order = sorted((int(k) for k in local),
                       key=lambda k: -clean[k] / (1.0 + load.get(k, 0)))
        return np.array(order[:self._probe_count()], dtype=int)

    def _probe_count(self):
        """
        How many CUEs to shortlist from: at least `n_cue_probe`, and a fixed
        FRACTION of K beyond that.

        A constant 8 was fine at K = 10 but at K = 100 the agent saw only 8 of
        100 CUEs while greedy JMSRA searched all of them. Measured with the
        same trained model at R_min = 5, scaling the probe as max(8, 0.3 K)
        lifted K = 40/60/80/100 from 94/99/95/79% of JMSRA to
        109/112/114/99%, while every K = 10 point is unchanged (the probe
        stays at 8 there). Raising the number of allocation ROUNDS instead was
        tried and rejected: it also fixed large K but cost up to 22 points at
        K = 10, because pairs over-allocated and split their power.
        """
        k = int(self.cfg.n_cues)
        return max(self.n_cue_probe, int(round(self.cue_probe_frac * k)))

    def _clean_rates(self):
        """Interference-free rate of each CUE, cached per epoch."""
        # Key on the NETWORK's clock (net.t), not self.epoch. The evaluation
        # runner advances epochs itself and never touches self.epoch, so a
        # cache keyed on self.epoch served epoch-0 channel data for the whole
        # run once users had moved -- measured at M=160, K=100: PPO scored
        # 117% of JMSRA in epoch 0 and ~90% in every later epoch. Keying on the
        # network's own counter is correct in training and evaluation alike.
        key = (id(self.net), self.net.t)
        if getattr(self, "_clean_cache_epoch", None) != key or self._clean_cache is None:
            self._clean_cache = np.array(
                [self.net.cue_rate(k, [], use_actual=False)
                 for k in range(self.cfg.n_cues)])
            self._clean_cache_epoch = key
        return self._clean_cache

    def _cue_load(self):
        load = {}
        for (_, _, _, c) in self.assignment.allocations():
            load[c] = load.get(c, 0) + 1
        return load

    def _build_candidates(self, m):
        """
        Shortlist of feasible (mode, relay, cue, est_rate, cue_after) options.

        Feasibility uses the SAME admission test as every baseline: the reusing
        CUE must stay above `effective_rmin`. So the agent never chooses an
        option that breaks the constraint -- it chooses among legal options,
        which is what makes the sum-rate comparison meaningful.
        """
        cfg = self.cfg
        rmin_eff = effective_rmin(cfg.rmin_cue_bps, cfg.qos_margin)
        committed = self.assignment.as_dict()
        taken_relay = {v[1] for v in committed.values() if v[1] >= 0}
        held = set(self.assignment.cues_of(m))
        cands = []
        for k in self._probe_cues():
            if int(k) in held:        # already reusing this CUE's RBs
                continue
            k = int(k)
            # Only row m is needed; building the full (M, M+1) matrix here made
            # evaluation ~10x slower than greedy. rate_row is verified equal.
            row = self.net.rate_row(k, committed, m, use_actual=False)
            for mode in (cfg.MODE_DM, cfg.MODE_RM, cfg.MODE_CM):
                if mode == cfg.MODE_DM:
                    relay, rate = UNASSIGNED, float(row[m])
                elif mode == cfg.MODE_CM:
                    relay, rate = UNASSIGNED, float(row[cfg.n_pairs])
                else:
                    hop = row[:cfg.n_pairs].copy()
                    hop[m] = -1.0
                    for p in committed:            # constraint (9e)
                        hop[p] = -1.0
                    for p in taken_relay:
                        hop[p] = -1.0
                    relay = int(np.argmax(hop))
                    rate = float(hop[relay])
                    if rate <= 0.0:
                        continue
                if rate <= 0.0:
                    continue
                trial = dict(committed)
                trial[m] = (mode, relay, k)
                cue_after = self.net.cue_rate(k, trial, use_actual=False)
                if cue_after < rmin_eff:
                    continue
                cands.append(dict(mode=mode, relay=relay, cue=k, rate=rate,
                                  cue_after=cue_after))
        cands.sort(key=lambda c: -c["rate"])
        return cands[:self.n_candidates]

    def _candidate_features(self, c):
        cfg = self.cfg
        if c is None:
            return [0.0] * N_CAND_FEATURES
        rate = np.log10(1.0 + c["rate"] / 1e6) / 3.0
        onehot = [float(c["mode"] == cfg.MODE_DM),
                  float(c["mode"] == cfg.MODE_RM),
                  float(c["mode"] == cfg.MODE_CM)]
        head = (c["cue_after"] - cfg.rmin_cue_bps) / max(cfg.rmin_cue_bps, 1.0)
        return [rate] + onehot + [float(np.clip(head, -2.0, 2.0)), 1.0, 0.0]

    def _observe(self):
        base = super()._observe()
        feats = []
        for i in range(self.n_candidates):
            c = self._cands[i] if i < len(self._cands) else None
            feats.extend(self._candidate_features(c))
        return np.concatenate([base, np.asarray(feats, dtype=np.float32)]).astype(np.float32)

    # ------------------------------------------------------------------ #
    # gym API
    # ------------------------------------------------------------------ #
    def _refresh_pair_list(self):
        """Each pair is visited `cfg.n_alloc_rounds` times per epoch.

        Constraints (9f)/(9g) let a pair reuse the RBs of several CUEs, and
        greedy JMSRA exploits exactly that. If the agent saw each pair once it
        would be capped at one CUE per pair while the benchmark was not, and
        the comparison would be rigged against it -- the mirror image of the
        one-cell-versus-seven bug. Repeat visits let it accumulate CUEs, and
        DEFER remains available on every visit.
        """
        super()._refresh_pair_list()
        self._n_base = len(self.pair_list)
        rounds = int(getattr(self.cfg, "n_alloc_rounds", 1))
        if rounds > 1 and getattr(self.cfg, "multi_cue_reuse", False):
            self.pair_list = list(self.pair_list) * rounds

    def _maybe_reorder(self, i):
        """
        At the start of each allocation round, serve pairs BEST-OPTION-FIRST.

        Greedy JMSRA always commits the globally best (pair, option) next. A
        fixed scan order instead serves whichever pair comes first, which is
        decisive when resources are scarce: at M=60, K=10, R_min=15 only one
        or two pairs can be served at all, and measured with the simple
        always-take-the-best-candidate policy, fixed order reached 72% of
        JMSRA while best-option-first reached 99%. No amount of training can
        repair a bad order, because the agent cannot see pairs it has not
        been shown yet.

        Ordering changes only WHICH pair is presented next; the agent still
        makes every mode, relay, resource-block and DEFER decision. It is
        re-scored at each round boundary, so pairs that took a CUE in round 1
        are re-ranked against the reduced headroom in round 2.
        """
        if not getattr(self.cfg, "greedy_pair_order", False):
            return
        n = getattr(self, "_n_base", 0)
        if n <= 1 or i % n != 0 or i >= len(self.pair_list):
            return
        seg = list(self.pair_list[i:i + n])
        keep_m = getattr(self, "_m", -1)
        score = {}
        for m in seg:
            self._m = int(m)
            c = self._build_candidates(int(m))
            score[m] = c[0]["rate"] if c else -1.0
        self._m = keep_m
        seg.sort(key=lambda m: -score[m])
        self.pair_list[i:i + n] = seg

    def _refresh_candidates(self):
        if self.pair_list and self.cursor < len(self.pair_list):
            self._maybe_reorder(self.cursor)
            self._m = int(self.pair_list[self.cursor])
            self._cands = self._build_candidates(self._m)
        else:
            self._m = -1
            self._cands = []

    def reset(self, seed=None, options=None):
        obs, info = super().reset(seed=seed, options=options)
        # The base reset may redraw the operating point (domain
        # randomisation) and then resets action_space to the MODE-ONLY size,
        # Discrete(3). Restore the joint size, or SB3 would be handed a
        # different action space than the policy was built for.
        self.action_space = spaces.Discrete(self.n_candidates + 1)
        # K may have changed, so the cached clean CUE rates are invalid.
        self._clean_cache = None
        self._clean_cache_epoch = None
        self._refresh_candidates()
        return self._observe(), info

    def step(self, action):
        cfg = self.cfg
        if not self.pair_list or self.cursor >= len(self.pair_list):
            return self._end_epoch(0.0)

        m = self._m
        a = int(action)
        reward = 0.0

        if a < len(self._cands):
            c = self._cands[a]
            self.assignment.set(m, c["mode"], c["relay"], c["cue"])
            committed = self.assignment.as_dict()
            others = {p: v for p, v in committed.items() if p != m and v[2] == c["cue"]}
            row = self.net.rate_row(c["cue"], others, m, use_actual=True)
            if c["mode"] == cfg.MODE_DM:
                rate = float(row[m])
            elif c["mode"] == cfg.MODE_RM:
                rate = float(row[c["relay"]])
            else:
                rate = float(row[cfg.n_pairs])
            reward += rate / self.rate_scale
            self._provisional[m] = rate
            cue_after = self.net.cue_rate(c["cue"], committed, use_actual=True)
            reward -= qos_deficit_penalty(cue_after, cfg.rmin_cue_bps, self.qos_penalty)
            if self.net.prev_modes is not None and self.net.prev_modes[m] != c["mode"]:
                reward -= self.overhead_penalty
        # else: DEFER (or no feasible candidate) -- pair unserved, reward 0.

        self.cursor += 1
        if self.cursor >= len(self.pair_list):
            return self._end_epoch(reward)
        self._refresh_candidates()
        return self._observe(), reward, False, False, {}

    def _end_epoch(self, reward):
        obs, r, term, trunc, info = super()._end_epoch(reward)
        self._refresh_candidates()
        return self._observe(), r, term, trunc, info
