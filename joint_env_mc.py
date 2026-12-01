"""
joint_env_mc.py -- Phase M1: the 7-cell joint (mode + relay + CUE) agent
environment, built on the decision generator of multicell.py.

WHAT AN AGENT IS
  One policy runs at every gNB (decentralised execution). Each decision is for
  one D2D pair of one cell and uses only what that gNB knows: its own cell,
  plus the network allocation as it stood at the last X2 snapshot (the
  "sync" information model of multicell.py). Decisions of all cells in one
  allocation round are simultaneous.

TWO TRAINING SET-UPS (train_mc.py)
  learner_cells=None   every cell's decisions are agent steps; one shared
                       policy learns from all cells (parameter sharing).
  learner_cells={b}    only cell b's decisions are agent steps; the other
                       cells act with a BACKGROUND policy (the rule, or a
                       frozen copy of the current global model). This is the
                       local environment of federated client b (FedAvg).

INTERFACE (same idea as the single-cell v2 env)
  Action    Discrete(9): candidate 0..7, or 8 = DEFER. Empty slots masked.
  Candidates come from MultiCellEngine.candidates(): own-cell CUEs only,
  own-CUE QoS enforced (eta * R_min, estimated CSI), ranked by the estimated
  NETWORK marginal gain. Candidates that would push a co-channel CUE of a
  neighbouring cell below eta * R_min are NOT removed (qos="local"): the
  agent sees that risk as a feature and the reward charges it, so the policy
  decides how much neighbour risk is worth taking. (cand_qos="global" removes
  them instead, which is what coord_rule does.)

  Observation (16 + 8 x 15 = 136):
    pair/cell (16): best est. rate DM / RM / CM; free relay in cell; pair
      separation; source-gNB distance; distance margin to the nearest other
      gNB (cell-edge indicator); CSI reliability rho; speed; previous mode
      one-hot (3); decision progress in the cell; unserved fraction of the
      cell; allocation round; log2 load of the cell.
    per candidate (15): est. own rate; mode one-hot (3); own-CUE headroom
      after commit; worst headroom of the co-channel CUEs of OTHER cells
      after commit; valid; NETWORK gain; network gain > 0 (flag); keeps
      every neighbour CUE above eta * R_min (flag); damage to other cells
      (local - network gain); damage to own-cell pairs (rate - local gain);
      pairs on the CUE; CUEs the pair holds; allocations of other cells on
      the same channel.
    The network gain and the two flags are what the rules decide on, given
    directly: a small gain on a log scale sits so close to 0 that a network
    has to learn a very sharp threshold to tell "+" from "-" (imitation then
    stalls at "always DEFER", the most common action).

  Reward of a decision (learner steps only; DEFER = 0):
      r = G_act / 10 Mbps - lam * sum_k' clip((R_min - R_k'^act) / R_min, 0, 1)
          - 0.05 * [mode change]
    G_act   network-wide marginal gain of the commit on the REALISED channel,
            given the deciding gNB's view
    k'      the reused CUE and every co-channel CUE of other cells that the
            commit pushes below R_min on the realised channel (newly broken)
  At the end of each epoch the learner also receives
      (S_epoch - sum of gains paid for all decisions) / 10 Mbps
      - lam * max(0, V_epoch - V_charged)
  shared equally between the cells that learn: what simultaneous decisions,
  overhead and stale snapshots did that no single decision was charged for.
  lam (--lam) is THE knob of the rate-vs-violation trade-off.
"""
from dataclasses import replace

import numpy as np

try:                                   # gymnasium only needed for training
    import gymnasium as gym
    from gymnasium import spaces
    _Base = gym.Env
except ImportError:                    # pragma: no cover
    gym = spaces = None
    _Base = object

from config import SimConfig
from multicell import DEFER, MultiCellEngine
from network import D2DNetwork

N_SLOT = 8
F_BASE = 16
F_SLOT = 15
OBS_DIM = F_BASE + N_SLOT * F_SLOT
R0 = 10e6                              # reward scale: 10 Mbps

# training distribution (network-wide M; K = M / 3)
TRAIN_GRID = dict(n_pairs=(70, 140, 210, 280), rmin=(5.0, 10.0),
                  speed=(1.0, 5.0, 10.0, 20.0))


def mc_cfg(n_pairs, rmin, speed, seed, epochs, **extra):
    """The 7-cell configuration used everywhere in the multi-cell work."""
    return SimConfig(n_cells=7, n_steps=epochs, seed=seed, n_pairs=int(n_pairs),
                     n_cues=max(14, int(round(n_pairs / 3))), rmin_cue_mbps=float(rmin),
                     ue_speed=float(speed), **extra)


def _lg(x):
    return float(np.log10(1.0 + max(0.0, x) / 1e6) / 3.0)


def _slg(x):
    """Signed log scale for gains: resolves gains from about 10 kbit/s up."""
    return float(np.sign(x) * np.log10(1.0 + abs(x) / 1e5) / 3.0)


# --------------------------------------------------------------------------- #
# rules on this interface
# --------------------------------------------------------------------------- #
def coord_teacher(cands):
    """coord_rule on the agent's candidate list: the best-ranked candidate
    that does not break a neighbour cell's CUE, if its network gain > 0."""
    for i, c in enumerate(cands):
        if c["nbr_ok"]:
            return i if c["gain_global"] > 0.0 else DEFER
    return DEFER


def local_teacher(cands):
    """local_rule on this interface: best own-cell gain, neighbours ignored."""
    if not cands:
        return DEFER
    i = int(np.argmax([c["gain_local"] for c in cands]))
    return i if cands[i]["gain_local"] > 0.0 else DEFER


TEACHERS = {"coord": coord_teacher, "local": local_teacher}


# --------------------------------------------------------------------------- #
class D2DMultiCellEnv(_Base):
    metadata = {}

    def __init__(self, cfg=None, grid=None, learner_cells=None, background="coord",
                 lam=3.0, beta=0.05, cand_qos="local", episode_epochs=3,
                 compute_reward=True, seed=0):
        self.fixed_cfg = cfg
        self.grid = grid or TRAIN_GRID
        self.learner_cells = None if learner_cells is None else set(int(b) for b in learner_cells)
        self.background = background
        self.lam, self.beta = float(lam), float(beta)
        self.cand_qos = cand_qos
        self.episode_epochs = int(episode_epochs)
        self.compute_reward = bool(compute_reward)
        self._rng = np.random.default_rng(seed)
        self._bg_model = None
        if spaces is not None:
            self.action_space = spaces.Discrete(N_SLOT + 1)
            self.observation_space = spaces.Box(-3.0, 3.0, shape=(OBS_DIM,), dtype=np.float32)
        self.epoch_log = []
        self.net = None

    # ------------------------------------------------------------------ #
    def _sample_cfg(self, seed):
        if self.fixed_cfg is not None:
            return replace(self.fixed_cfg, seed=seed)
        g = self.grid
        pick = lambda xs: xs[int(self._rng.integers(len(xs)))]
        return mc_cfg(pick(g["n_pairs"]), pick(g["rmin"]), pick(g["speed"]),
                      seed, self.episode_epochs)

    def _is_learner(self, b):
        return self.learner_cells is None or b in self.learner_cells

    def _background_action(self, point):
        b, m, cands, V, rnd = point
        if callable(self.background):
            return self.background(self._encode(point), self._mask(cands), point)
        if self.background in TEACHERS:
            return TEACHERS[self.background](cands)
        if isinstance(self.background, str) and self.background.startswith("model:"):
            if self._bg_model is None:
                from sb3_contrib import MaskablePPO
                self._bg_model = MaskablePPO.load(self.background[6:], device="cpu")
            a, _ = self._bg_model.predict(self._encode(point), action_masks=self._mask(cands),
                                          deterministic=True)
            a = int(a)
            return DEFER if a >= len(cands) else a
        raise ValueError(f"unknown background policy {self.background!r}")

    # ------------------------------------------------------------------ #
    def reset(self, seed=None, options=None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        net_seed = int(seed) if seed is not None else int(self._rng.integers(1, 2**31 - 1))
        for _attempt in range(20):
            self.cfg = self._sample_cfg(net_seed)
            self.net = D2DNetwork(self.cfg, rng=np.random.default_rng(net_seed))
            self.epoch_log = []
            self.epoch = 0
            self._pending = 0.0
            self._start_epoch()
            self._point = self._advance(None)
            if self._point is not None:
                return self._encode(self._point), {}
            if self.fixed_cfg is not None:
                # evaluation on a fixed network: nobody had a feasible option
                # in any epoch; the episode is already over (step() ends it)
                return np.zeros(OBS_DIM, dtype=np.float32), {}
            net_seed = int(self._rng.integers(1, 2**31 - 1))   # resample
        raise RuntimeError("no learner decision in 20 sampled networks")

    def _start_epoch(self):
        self.eng = MultiCellEngine(self.net, mode="sync", objective="global",
                                   qos=self.cand_qos, n_candidates=N_SLOT, safe_pool=True)
        self.gen = self.eng.epoch()
        self._paid_gain = 0.0          # realised gains charged to ALL decisions
        self._charged_viol = 0         # CUEs newly broken, as charged
        self._count = {}               # decisions so far per (cell, round)

    def _piece(self, point, a):
        """Reward pieces of committing candidate a at a decision point:
        (realised network gain, QoS deficit penalty, CUEs newly broken,
        mode change)."""
        b, m, cands, V, rnd = point
        if not self.compute_reward or a == DEFER or a >= len(cands):
            return 0.0, 0.0, 0, 0.0
        c = cands[a]
        net, cfg = self.net, self.cfg
        _loc, g = self.eng.gain(V, m, c, b, use_actual=True)
        new = V + [(int(m), int(c["mode"]), int(c["relay"]), int(c["cue"]))]
        pen, broken = 0.0, 0
        z = int(net.cue_channel[c["cue"]])
        for k in net.cue_of_channel(z):
            k = int(k)
            before = net.cue_rate(k, V, use_actual=True)
            if before < cfg.rmin_cue_bps:
                continue
            after = net.cue_rate(k, new, use_actual=True)
            if after < cfg.rmin_cue_bps:
                broken += 1
                pen += min(1.0, (cfg.rmin_cue_bps - after) / cfg.rmin_cue_bps)
        prev = int(net.prev_modes[m]) if net.prev_modes is not None else -1
        change = 1.0 if (prev >= 0 and prev != int(c["mode"])) else 0.0
        return g, pen, broken, change

    # ------------------------------------------------------------------ #
    def _send(self, a):
        """Send action a (None at the start of an epoch) to the generator;
        returns the next decision point, or None when the epoch is over (the
        epoch is then scored and the network moves on)."""
        try:
            point = self.gen.send(a)
        except StopIteration as stop:
            self._close_epoch(stop.value)
            return None
        key = (point[0], point[4])
        self._count[key] = self._count.get(key, 0) + 1
        return point

    def _close_epoch(self, assignment):
        net, cfg = self.net, self.cfg
        res = net.evaluate(assignment)
        res["n_handovers"] = int(net.n_handovers_last_epoch)
        self.epoch_log.append(res)
        if self.compute_reward:
            corr = (res["sum_rate"] - self._paid_gain) / R0 \
                - self.lam * max(0, res["n_violations"] - self._charged_viol)
            # the learning cells' share, paid at the learner's next step
            share = 1.0 if self.learner_cells is None else len(self.learner_cells) / cfg.n_cells
            self._pending += corr * share
        net.commit_modes(assignment.modes)
        net.advance_slot()
        self.epoch += 1

    def _advance(self, action):
        """Feed `action` (None on the first call of an epoch) and run the
        background cells until the next learner decision. Returns the point
        or None when the episode is over. Rewards of background decisions are
        tracked for the epoch-end correction but not paid to the learner."""
        a = action
        while True:
            point = self._send(a)
            if point is None:                                  # epoch closed
                if self.epoch >= self.cfg.n_steps:
                    return None
                self._start_epoch()
                a = None
                continue
            b = point[0]
            if self._is_learner(b):
                return point
            a = self._background_action(point)
            if self.compute_reward:
                g, pen, broken, _ = self._piece(point, a)
                self._paid_gain += g
                self._charged_viol += broken

    def step(self, action):
        point = self._point
        if point is None:                                  # empty evaluation episode
            return np.zeros(OBS_DIM, dtype=np.float32), 0.0, True, False, {}
        cands = point[2]
        a = int(action)
        a = DEFER if a >= len(cands) else a
        r = 0.0
        if self.compute_reward:
            g, pen, broken, change = self._piece(point, a)
            self._paid_gain += g
            self._charged_viol += broken
            r = g / R0 - self.lam * pen - self.beta * change
        nxt = self._advance(a)
        r += self._pending
        self._pending = 0.0
        if nxt is None:
            return np.zeros(OBS_DIM, dtype=np.float32), float(r), True, False, {}
        self._point = nxt
        return self._encode(nxt), float(r), False, False, {}

    # ------------------------------------------------------------------ #
    def _mask(self, cands):
        m = np.zeros(N_SLOT + 1, dtype=bool)
        m[:len(cands)] = True
        m[N_SLOT] = True
        return m

    def action_masks(self):
        return self._mask(self._point[2] if self._point is not None else [])

    def _encode(self, point):
        b, m, cands, V, rnd = point
        net, cfg, eng = self.net, self.cfg, self.eng
        o = np.zeros(OBS_DIM, dtype=np.float32)
        best = getattr(eng, "last_best", {}) or {}
        o[0] = _lg(best.get(cfg.MODE_DM, 0.0))
        o[1] = _lg(best.get(cfg.MODE_RM, 0.0))
        o[2] = _lg(best.get(cfg.MODE_CM, 0.0))
        o[3] = float(getattr(eng, "last_relay_free", False))
        o[4] = min(2.0, float(np.linalg.norm(net.src_pos[m] - net.dst_pos[m])) / 200.0)
        d = np.linalg.norm(net.gnbs - net.src_pos[m], axis=1)
        o[5] = min(2.0, float(d[b]) / cfg.cell_radius)
        others = np.delete(d, b)
        o[6] = float(np.clip((others.min() - d[b]) / cfg.cell_radius, -1.0, 2.0)) if others.size else 2.0
        o[7] = float(net.csi_reliability)
        o[8] = float(cfg.ue_speed) / 30.0
        prev = int(net.prev_modes[m]) if net.prev_modes is not None else -1
        if prev >= 0:
            o[9 + prev] = 1.0
        mine = eng.pairs_of(b)
        served = {p for (p, _, _, _) in V}
        o[12] = min(1.0, self._count.get((b, rnd), 0) / max(1, len(mine)))
        o[13] = float(np.mean([p not in served for p in mine])) if len(mine) else 0.0
        o[14] = min(rnd, 10) / 10.0
        k_cell = max(1, len(eng.cues_of(b)))
        o[15] = float(np.log2(max(1, len(mine)) / k_cell)) / 4.0
        rmin = max(cfg.rmin_cue_bps, 1.0)
        for i, c in enumerate(cands[:N_SLOT]):
            s = F_BASE + i * F_SLOT
            o[s] = _lg(c["rate"])
            o[s + 1 + c["mode"]] = 1.0
            o[s + 4] = float(np.clip((c["cue_after"] - rmin) / rmin, -2, 2))
            o[s + 5] = float(np.clip(c["nbr_head"], -2, 2))
            o[s + 6] = 1.0
            o[s + 7] = _slg(c["gain_global"])
            o[s + 8] = 1.0 if c["gain_global"] > 0.0 else 0.0
            o[s + 9] = 1.0 if c["nbr_ok"] else 0.0
            o[s + 10] = _slg(c["gain_local"] - c["gain_global"])
            o[s + 11] = _slg(c["rate"] - c["gain_local"])
            o[s + 12] = min(1.0, c["load"] / 10.0)
            o[s + 13] = min(1.0, c["held"] / 10.0)
            o[s + 14] = min(1.0, c["z_other"] / 10.0)
        return o


# --------------------------------------------------------------------------- #
# evaluation: one policy at every gNB
# --------------------------------------------------------------------------- #
def run_mc_episode(cfg, policy, seed=None, cand_qos="local"):
    """Decentralised execution: `policy(obs, mask, point) -> action` decides at
    every gNB. Same network, trajectories and channels as
    run_baseline_episode(cfg, ...) for the same seed."""
    from runner import _record
    env = D2DMultiCellEnv(cfg=cfg, learner_cells=None, compute_reward=False,
                          cand_qos=cand_qos, episode_epochs=cfg.n_steps)
    s = cfg.seed if seed is None else seed
    obs, _ = env.reset(seed=s)
    done = env._point is None
    while not done:
        a = policy(obs, env.action_masks(), env._point)
        obs, _, done, _, _ = env.step(a)
    recs = []
    for i, res in enumerate(env.epoch_log):
        r = _record(i, res, env.net)
        r["n_handovers"] = res.get("n_handovers", 0)
        recs.append(r)
    return recs


def teacher_policy(name):
    t = TEACHERS[name]
    return lambda obs, mask, point: t(point[2])


def model_policy(model, deterministic=True):
    def _act(obs, mask, point):
        a, _ = model.predict(obs, action_masks=mask, deterministic=deterministic)
        a = int(a)
        return DEFER if a >= len(point[2]) else a
    return _act
