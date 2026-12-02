"""
multicell.py -- the 7-cell decision engine for the joint (mode + relay + CUE)
decision, shared by the rules, the evaluation runner and the multi-cell agent
environment (Phase M1 of the multi-cell plan).

WHY A NEW ENGINE AND NOT joint_env_v2 WITH n_cells = 7
------------------------------------------------------
joint_env_v2 scores a candidate by the change in the sum rate of the CUE it
reuses ("single cell: one CUE per channel"). With 7 cells every channel is
reused in every cell, so a transmission on channel z also interferes with the
D2D pairs and CUEs of the OTHER cells on z. This engine works per CHANNEL.

WHO KNOWS WHAT (the information model)
--------------------------------------
Each base station decides for the pairs it serves. Two ways to run an epoch:

  "sync"     Distributed. Decisions are made in allocation ROUNDS. At the
             start of a round every gNB receives the network allocation as it
             stood at the end of the previous round (an X2 exchange); during
             the round each gNB sees that snapshot plus ITS OWN new commits,
             but not what its neighbours are committing at the same time.
             This is the realistic setting, and the one the agent works in.
  "central"  One controller, one ordered list of all pairs, every decision
             sees every earlier commit. Only an upper bound: no real
             distributed network has this.

What a decision values (`objective`) and which QoS it protects (`qos`):

  objective "local"   change in the D2D sum rate of the deciding cell only
            "global"  change in the D2D sum rate of the whole network
  qos       "local"   the reused CUE must keep eta * R_min
            "global"  ...and no co-channel CUE of another cell that currently
                      meets eta * R_min may be pushed below it

All of these are evaluated on the deciding gNB's VIEW (estimated CSI), so in
"sync" mode a "global" check is only as good as the last snapshot.

SCHEMES (rule = serve candidate 0 if its gain is positive, else defer)
  local_rule   sync,    local objective,  local QoS     the per-cell v2 rule
  coord_rule   sync,    global objective, global QoS    same, plus neighbour info
  oracle_rule  central, global objective, global QoS    upper bound

M0 question: how large are the gaps local -> coord -> oracle? The coord ->
oracle gap is what simultaneous decisions cost; that is what a learning agent
with the coord information could still recover.

PHYSICS: `channel_rates` reproduces `D2DNetwork.rate_row` (and therefore
`evaluate`) for every allocation on one channel at once; smoke-tested
against the per-allocation code.
"""

import numpy as np

from heuristic import UNASSIGNED
from network import Assignment, _allocs, shannon_rate
from reward import effective_rmin

DEFER = -1


class MultiCellEngine:

    def __init__(self, net, mode="sync", objective="local", qos="local",
                 n_candidates=8, gain_pool=16, max_rounds=20, order=True,
                 safe_pool=False):
        if mode not in ("sync", "central"):
            raise ValueError("mode must be 'sync' or 'central'")
        if objective not in ("local", "global") or qos not in ("local", "global"):
            raise ValueError("objective / qos must be 'local' or 'global'")
        self.net = net
        self.cfg = net.cfg
        self.mode, self.objective, self.qos = mode, objective, qos
        self.n_candidates = int(n_candidates)
        self.gain_pool = int(gain_pool)
        self.max_rounds = int(max_rounds)
        self.order = bool(order)
        # safe_pool (agent environment only): keep neighbour-breaking options
        # from crowding safe ones out of the candidate list. The rules leave
        # it off, so local_rule ranks purely by its own objective.
        self.safe_pool = bool(safe_pool)
        self.rmin_eff = effective_rmin(self.cfg.rmin_cue_bps, self.cfg.qos_margin)
        self.split = bool(getattr(self.cfg, "relay_power_split", False))

    # ------------------------------------------------------------------ #
    # topology helpers (re-read every epoch: handover moves users)
    # ------------------------------------------------------------------ #
    def pairs_of(self, b):
        return np.where(self.net.ho_src.serving == b)[0]

    def cues_of(self, b):
        return np.where(self.net.ho_cue.serving == b)[0]

    def chan(self, k):
        return int(self.net.cue_channel[k])

    # ------------------------------------------------------------------ #
    # physics: rates of every allocation on one channel
    # ------------------------------------------------------------------ #
    def _counts(self, A):
        items, _lookup, counts = _allocs(A)
        return self.net._power_counts(items, counts)

    def channel_rates(self, A, z, use_actual=False, counts=None):
        """Rate (bit/s) of every allocation in A that sits on channel z, and
        the cell of each. Same numbers as rate_row(k, A minus that allocation,
        m, ...) picked at the allocation's mode -- see the module docstring."""
        net, cfg = self.net, self.cfg
        g = net.g_act if use_actual else net.g_est
        S = [a for a in A if int(net.cue_channel[a[3]]) == z]
        if not S:
            return np.zeros(0), np.zeros(0, dtype=int)
        if counts is None:
            counts = self._counts(A)
        n = len(S)
        src = np.array([a[0] for a in S], dtype=int)
        modes = np.array([a[1] for a in S], dtype=int)
        rel = np.array([a[2] for a in S], dtype=int)
        cue = np.array([a[3] for a in S], dtype=int)
        C = np.array([counts.get(int(m), 0) for m in src], dtype=float)
        p_src = net.p_due[src] / np.maximum(1.0, C)                  # D2D power
        # Heard at a gNB with cellular power if the pair is in CM. Like
        # rate_row / cue_rate (via _gnb_tx_power), the mode is the pair's
        # LAST allocation in A, so a pair holding CUEs in two modes is
        # treated exactly as evaluate() treats it.
        last_mode = {}
        for a in A:
            last_mode[int(a[0])] = int(a[1])
        is_cm = np.array([last_mode[int(m)] == cfg.MODE_CM for m in src])
        p_gnb_heard = np.where(is_cm, net.p_due_cell[src], p_src)
        serving = net.ho_cue.serving[cue]                           # gNB of each CUE

        # co-channel CUEs (any cell)
        zc = net.cue_of_channel(z)
        pc = net.p_cue[zc]
        cue_at_dst = (pc[:, None] * g["cue_dst"][np.ix_(zc, src)]).sum(axis=0)

        # D2D interference among the n allocations (excluding self)
        I_dst = p_src[:, None] * g["src_dst"][np.ix_(src, src)]       # [j, i]
        int_at_dst = I_dst.sum(axis=0) - np.diag(I_dst)
        den_dst = cue_at_dst + int_at_dst + net.noise

        rates = np.zeros(n)
        dm = modes == cfg.MODE_DM
        if dm.any():
            sig = p_src * g["src_dst"][src, src]
            rates[dm] = shannon_rate(sig[dm] / den_dst[dm], net.rb_bandwidth)

        rm = np.where((modes == cfg.MODE_RM) & (rel >= 0))[0]
        if rm.size:
            r = rel[rm]
            cue_at_relay = (pc[:, None] * g["cue_src"][np.ix_(zc, r)]).sum(axis=0)
            I_rel = p_src[:, None] * g["src_src"][np.ix_(src, r)]     # [j, idx]
            int_at_relay = I_rel.sum(axis=0) - I_rel[rm, np.arange(rm.size)]
            den_rm = den_dst[rm].copy()
            c_r = np.array([counts.get(int(x), 0) for x in r], dtype=float)
            if self.split:
                # rate_row scores allocation i against A WITHOUT i, so the
                # relay's own source transmissions on this channel (if it is
                # also a served pair) are heard at one-fewer-way power split.
                c_r = c_r - 1.0
                for idx, i in enumerate(rm):
                    pos = np.where((src == r[idx]) & (np.arange(n) != i))[0]
                    if pos.size:
                        delta = (net.p_due[r[idx]] / max(1.0, c_r[idx])
                                 - p_src[pos])
                        den_rm[idx] += float((delta * g["src_dst"][r[idx], src[i]]).sum())
                        int_at_relay[idx] += float((delta * g["src_src"][r[idx], r[idx]]).sum())
            hop1 = shannon_rate(p_src[rm] * g["src_src"][src[rm], r]
                                / (cue_at_relay + int_at_relay + net.noise),
                                net.rb_bandwidth)
            p_relay = net.p_due[r] / np.maximum(1.0, c_r + 1.0)
            hop2 = shannon_rate(p_relay * g["src_dst"][r, src[rm]] / den_rm,
                                net.rb_bandwidth)
            rates[rm] = np.minimum(hop1, hop2)

        cm = np.where(modes == cfg.MODE_CM)[0]
        if cm.size:
            for i in cm:
                s = int(serving[i])
                others = np.arange(n) != i
                int_gnb = float((p_gnb_heard[others] * g["src_gnb"][src[others], s]).sum())
                cue_gnb = float((net.p_cue[zc] * g["cue_gnb"][zc, s]).sum())  # k + others
                s_src = int(net.ho_src.serving[src[i]])
                r_ul = shannon_rate(net.p_due_cell[src[i]] * g["src_gnb"][src[i], s_src]
                                    / (cue_gnb + int_gnb + net.noise), net.rb_bandwidth)
                r_dl = shannon_rate(net.p_gnb * g["gnb_dst"][s_src, src[i]] / den_dst[i],
                                    net.rb_bandwidth)
                rates[i] = float(min(np.asarray(r_ul).reshape(-1)[0],
                                     np.asarray(r_dl).reshape(-1)[0]))
        return rates, np.asarray(serving, dtype=int)

    def channel_value(self, A, z, use_actual=False, counts=None):
        """{cell: D2D sum rate on channel z} for allocation list A."""
        r, cells = self.channel_rates(A, z, use_actual, counts)
        out = {}
        for v, b in zip(r, cells):
            out[int(b)] = out.get(int(b), 0.0) + float(v)
        return out

    def gain(self, A, m, cand, b, use_actual=False, before=None):
        """(local gain of cell b, global gain) of committing `cand` for pair m
        on top of A. Only the candidate's channel and the channels pair m
        already uses change (power split), so the sum over them is exact."""
        held_z = {self.chan(k) for (p, _, _, k) in A if p == m}
        Z = held_z | {self.chan(cand["cue"])}
        new = A + [(int(m), int(cand["mode"]), int(cand["relay"]), int(cand["cue"]))]
        c0 = self._counts(A)
        c1 = self._counts(new)
        if before is None:
            before = {}
        loc = glob = 0.0
        for z in Z:
            if z not in before:
                before[z] = self.channel_value(A, z, use_actual, c0)
            after = self.channel_value(new, z, use_actual, c1)
            glob += sum(after.values()) - sum(before[z].values())
            loc += after.get(b, 0.0) - before[z].get(b, 0.0)
        return loc, glob

    # ------------------------------------------------------------------ #
    # candidates for pair m of cell b on view V
    # ------------------------------------------------------------------ #
    def candidates(self, m, b, V, with_gain=True):
        net, cfg = self.net, self.cfg
        held = {k for (p, _, _, k) in V if p == m}
        assigned = {p for (p, _, _, _) in V}
        taken_relay = {r for (_, _, r, _) in V if r >= 0}
        mine = self.pairs_of(b)
        relay_ok = np.zeros(cfg.n_pairs, dtype=bool)
        relay_ok[mine] = True                       # relay must be in the same cell
        relay_ok[m] = False
        for p in assigned | taken_relay:
            relay_ok[p] = False
        load = {}
        for (_, _, _, k) in V:
            load[k] = load.get(k, 0) + 1
        z_other = {}
        for (p, _, _, k) in V:
            if int(net.ho_cue.serving[k]) != b:
                z = self.chan(k)
                z_other[z] = z_other.get(z, 0) + 1

        qc = net.cue_check_cache(use_actual=False)
        qc.channel(0, V)
        parsed = (qc.items, qc.lookup, qc.pc)
        raw = []
        for k in self.cues_of(b):
            k = int(k)
            if k in held:
                continue
            row = net.rate_row(k, V, m, use_actual=False, parsed=parsed)
            for mode in (cfg.MODE_DM, cfg.MODE_RM, cfg.MODE_CM):
                if mode == cfg.MODE_DM:
                    relay, rate = UNASSIGNED, float(row[m])
                elif mode == cfg.MODE_CM:
                    relay, rate = UNASSIGNED, float(row[cfg.n_pairs])
                else:
                    hop = np.where(relay_ok, row[:cfg.n_pairs], -1.0)
                    relay = int(np.argmax(hop))
                    rate = float(hop[relay])
                if rate <= 0.0:
                    continue
                raw.append(dict(mode=int(mode), relay=int(relay), cue=k, rate=rate))
        if not raw:
            self.last_best = {cfg.MODE_DM: 0.0, cfg.MODE_RM: 0.0, cfg.MODE_CM: 0.0}
            self.last_relay_free = bool(relay_ok.any())
            return []

        # own-CUE QoS, batched per CUE
        by_k = {}
        for c in raw:
            by_k.setdefault(c["cue"], []).append(c)
        cands = []
        before_nbr = {}
        for k, cs in by_k.items():
            trip = [(m, c["mode"], c["relay"]) for c in cs]
            own = net.cue_rates_if_added(k, V, trip, cache=qc)
            z = self.chan(k)
            nbr_head = np.full(len(cs), 2.0)
            nbr_ok = np.ones(len(cs), dtype=bool)
            for k2 in net.cue_of_channel(z, exclude=k):
                k2 = int(k2)
                if k2 not in before_nbr:
                    before_nbr[k2] = float(net.cue_rate(k2, V, use_actual=False))
                if before_nbr[k2] < self.rmin_eff:
                    continue                                 # already failing
                aft = net.cue_rates_if_added(k2, V, trip, cache=qc)
                nbr_ok &= aft >= self.rmin_eff
                nbr_head = np.minimum(nbr_head, (aft - cfg.rmin_cue_bps)
                                      / max(cfg.rmin_cue_bps, 1.0))
            for c, o, ok, h in zip(cs, own, nbr_ok, nbr_head):
                if o < self.rmin_eff:
                    continue
                if self.qos == "global" and not ok:
                    continue
                c.update(cue_after=float(o), nbr_ok=bool(ok), nbr_head=float(h),
                         load=load.get(k, 0), held=len(held),
                         z_other=z_other.get(z, 0))
                cands.append(c)
        cands.sort(key=lambda c: -c["rate"])
        # for observation features: best feasible rate per mode, free relay
        self.last_best = {mo: max([c["rate"] for c in cands if c["mode"] == mo], default=0.0)
                          for mo in (cfg.MODE_DM, cfg.MODE_RM, cfg.MODE_CM)}
        self.last_relay_free = bool(relay_ok.any())
        if not with_gain:
            return cands[:self.n_candidates]
        size = max(self.n_candidates, self.gain_pool)
        ok = []
        if self.qos == "global" or not self.safe_pool:
            pool = cands[:size]
        else:
            # Neighbour-breaking options stay available (the agent sees the
            # risk), but they may not crowd the safe ones out of the pool:
            # the safe ones get the full pool, the risky ones half of the
            # final list on top.
            ok = [c for c in cands if c["nbr_ok"]]
            risky = [c for c in cands if not c["nbr_ok"]]
            pool = ok[:size] + risky[:self.n_candidates // 2]
        before = {}
        for c in pool:
            c["gain_local"], c["gain_global"] = self.gain(V, m, c, b, before=before)
            c["gain"] = c["gain_local"] if self.objective == "local" else c["gain_global"]
        pool.sort(key=lambda c: -c["gain"])
        out = pool[:self.n_candidates]
        if self.safe_pool and self.qos != "global" and ok \
                and not any(c["nbr_ok"] for c in out):
            best_ok = max((c for c in pool if c["nbr_ok"]), key=lambda c: c["gain"])
            out[-1] = best_ok                  # always offer the best safe option
        return out

    def _best_rate(self, m, b, V):
        """Ordering score: the pair's best estimated own rate over its
        QoS-feasible candidates (best-option-first, exactly as v2's
        _maybe_reorder). Ignoring QoS and relays here cost 7-14% at 1 cell."""
        c = self.candidates(m, b, V, with_gain=False)
        return c[0]["rate"] if c else -1.0

    def _ordered(self, pairs, b_of, V):
        pairs = [int(p) for p in pairs]
        if not self.order or len(pairs) <= 1:
            return pairs
        score = {p: self._best_rate(p, b_of(p), V) for p in pairs}
        return sorted(pairs, key=lambda p: -score[p])

    # ------------------------------------------------------------------ #
    # one epoch as a generator of decisions
    # ------------------------------------------------------------------ #
    def epoch(self):
        """Generator. Yields decision points (cell, pair, candidates, view,
        round) and receives the chosen candidate index, or DEFER (-1). Its
        return value (StopIteration.value) is the epoch's Assignment."""
        net, cfg = self.net, self.cfg
        A = []
        cells = range(cfg.n_cells)
        for rnd in range(self.max_rounds):
            commits = 0
            if self.mode == "central":
                b_of = lambda p: int(net.ho_src.serving[p])
                for m in self._ordered(range(cfg.n_pairs), b_of, A):
                    b = b_of(m)
                    cands = self.candidates(m, b, A)
                    if not cands:
                        continue
                    a = yield (b, m, cands, A, rnd)
                    if a is not None and 0 <= a < len(cands):
                        c = cands[a]
                        A = A + [(m, c["mode"], c["relay"], c["cue"])]
                        commits += 1
            else:
                snapshot = list(A)
                new = []
                for b in cells:
                    V = list(snapshot)
                    for m in self._ordered(self.pairs_of(b), lambda p: b, V):
                        cands = self.candidates(m, b, V)
                        if not cands:
                            continue
                        a = yield (b, m, cands, V, rnd)
                        if a is not None and 0 <= a < len(cands):
                            c = cands[a]
                            alloc = (m, c["mode"], c["relay"], c["cue"])
                            V = V + [alloc]
                            new.append(alloc)
                            commits += 1
                A = snapshot + new
            if commits == 0:
                break
        assignment = Assignment(cfg.n_pairs)
        for (m, mode, relay, k) in A:
            assignment.set(m, mode, relay, k)
        return assignment


# ---------------------------------------------------------------------- #
# rules and schemes
# ---------------------------------------------------------------------- #
def gain_rule(b, m, cands, V, rnd):
    """Serve the best candidate if its gain is positive, else defer."""
    return 0 if cands and cands[0]["gain"] > 0.0 else DEFER


def threshold_rule(min_gain_bps):
    """Serve the best candidate only if its estimated gain exceeds
    min_gain_bps. Under stale CSI every commit carries a similar chance of
    breaking a CUE, whatever its QoS headroom, so dropping the commits that
    add little rate removes violations far more cheaply than a larger margin."""
    def _rule(b, m, cands, V, rnd):
        return 0 if cands and cands[0]["gain"] > min_gain_bps else DEFER
    return _rule


SCHEMES = {
    "local_rule":  dict(mode="sync", objective="local", qos="local"),
    "coord_rule":  dict(mode="sync", objective="global", qos="global"),
    "oracle_rule": dict(mode="central", objective="global", qos="global"),
}


def run_epoch(net, policy, **engine_kw):
    eng = MultiCellEngine(net, **engine_kw)
    gen = eng.epoch()
    try:
        point = next(gen)
        while True:
            point = gen.send(policy(*point))
    except StopIteration as stop:
        return stop.value


def mc_scheme(name, policy=gain_rule, **extra):
    """A baseline-style callable net -> Assignment, usable with
    runner.run_baseline_episode."""
    kw = dict(SCHEMES[name])
    kw.update(extra)

    def _scheme(net):
        return run_epoch(net, policy, **kw)
    _scheme.__name__ = name
    return _scheme
