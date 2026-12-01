"""
network.py — the multi-cell simulator that everything else talks to.

Single source of truth for the physics. The greedy baseline, the three extra
paper baselines, and the PPO agents ALL call into this class. That is what
guarantees the apples-to-apples comparison every figure depends on: if a
baseline had its own private SINR code, any advantage PPO showed could just be
a bug.

=========================================================================
SYSTEM MODEL
=========================================================================
  * `n_cells` gNBs in a hexagonal cluster (1 or 7 — see topology.py).
  * K CUEs and M D2D pairs, NETWORK-WIDE, scattered over the whole cluster.
  * Every user associates to a serving cell (nearest gNB, with handover
    hysteresis — see handover.py).
  * Each D2D pair picks ONE mode:
        DM  Source -> Destination directly
        RM  Source -> Relay -> Destination   (relay = Source DUE of another pair)
        CM  Source -> gNB -> Destination
    ...and reuses the RBs of ONE CUE in its own serving cell.

=========================================================================
THE CHANNEL REUSE MODEL — read this before touching any SINR
=========================================================================
Frequency reuse factor 1 (the aggressive, interference-limited case):

  * Within a cell, CUEs are given DISTINCT channel indices, so they never
    interfere with each other.
  * ACROSS cells, channel indices are REUSED. CUE #3 of cell 0 and CUE #3 of
    cell 4 sit on the same channel and interfere with each other.

So the co-channel set of a transmission is "everyone on the same channel
index, in ANY cell" — not "everyone in my cell". Every interference sum below
is built from that rule, which is why they all start by masking on
`self.cue_channel == z`.

With n_cells = 1 there are no other cells, so every inter-cell term is empty
and the model collapses EXACTLY to the single-cell case. That is not a
coincidence to be grateful for — it is the regression test. If n_cells=1
stops reproducing the paper, the multi-cell code broke the physics.

INDEXING CONVENTIONS (memorise these; every array follows them)
  k in [0, K)       a CUE
  m in [0, M)       a D2D pair
  b in [0, n_cells) a gNB / cell
  z in [0, Z)       a channel (an RB group)
  Matrices are named g_<transmitter>_<receiver> and indexed [tx, rx].
"""

import numpy as np

from config import SimConfig, dbm_to_watt
from mobility import RandomWalkMobility, pairwise_distance
from topology import gnb_positions, distances_to_all_gnbs
from handover import HandoverManager
from channel import (
    FadingProcess,
    cellular_path_loss_db,
    d2d_path_loss_db,
    channel_gain,
    shannon_rate,
)

UNASSIGNED = -1



def _allocs(committed):
    """
    Normalise a commitment structure to (allocation list, mode lookup).

    Two shapes are accepted, because a D2D pair may reuse the RBs of SEVERAL
    CUEs (constraints 9f, 9g) and a dict keyed by pair cannot express that:

      * {pair: (mode, relay, cue)}               -- legacy, one CUE per pair
      * [(pair, mode, relay, cue), ...]          -- one entry per ALLOCATION

    A pair with three CUEs contributes three allocations, and therefore
    interferes on all three channels, which is what the physics requires.
    """
    if isinstance(committed, dict):
        items = [(m, v[0], v[1], v[2]) for m, v in committed.items()]
    else:
        items = [tuple(x) for x in committed]
    lookup = {m: (mode, relay, cue) for (m, mode, relay, cue) in items}
    counts = {}
    for (m, _, _, _) in items:
        counts[m] = counts.get(m, 0) + 1
    return items, lookup, counts


class D2DNetwork:
    """Mobile multi-cell D2D network with mode / relay / RB assignment."""

    def __init__(self, cfg: SimConfig, rng=None):
        self.cfg = cfg
        self.rng = rng if rng is not None else np.random.default_rng(cfg.seed)
        self.gnbs = gnb_positions(cfg.n_cells, cfg.cell_radius)
        self.p_gnb = dbm_to_watt(cfg.tx_power_gnb_dbm)
        self.noise = cfg.noise_power_watt
        # RBs per CUE: fixed, or divided from the system pool when
        # cfg.n_rb_per_cue == 0 (the reference paper's model).
        n_rb = cfg.rbs_per_cue
        self.n_rb_per_cue = n_rb
        self.rb_bandwidth = n_rb * cfg.bandwidth_rb
        self.reset()

    # ================================================================== reset
    def reset(self):
        cfg = self.cfg
        self.t = 0
        radius = cfg.cluster_radius

        # ---- independent random streams (common random numbers) ----------
        # Everything used to draw from ONE stream, CUEs first. Adding CUEs
        # therefore shifted every later draw: with the same seed, going from
        # K=60 to K=80 moved each pair's source by 354 m on average, so every
        # x-point of a sweep was effectively a different set of networks and
        # 51 of 117 curves zig-zagged (bug #17). Each population now has its
        # own stream derived from the seed, and positions are drawn
        # prefix-consistently, so changing K leaves every pair where it was,
        # and changing M leaves every CUE -- and the first pairs -- in place.
        root = int(self.rng.integers(0, 2**62))
        self._rng_cue = np.random.default_rng([root, 1])
        self._rng_pair = np.random.default_rng([root, 2])
        self._rng_fade = np.random.default_rng([root, 3])
        self._rng_src_move = np.random.default_rng([root, 4])
        self._rng_dst_move = np.random.default_rng([root, 5])

        self.mobility = RandomWalkMobility(
            n_users=cfg.n_cues,
            cluster_radius=radius,
            speed=cfg.ue_speed,
            epoch_duration=cfg.epoch_duration,
            rng=self._rng_cue,
        )
        self.mobility.min_pair_distance = float(getattr(cfg, "min_pair_distance", 0.0))
        self.cue_pos = self.mobility.positions
        self.src_pos, self.dst_pos = self.mobility.place_pairs(
            cfg.n_pairs, cfg.max_pair_distance, rng=self._rng_pair
        )

        M, K, B = cfg.n_pairs, cfg.n_cues, cfg.n_cells
        self._fading = {
            "cue_gnb": FadingProcess((K, B), cfg, self._rng_fade),
            "src_gnb": FadingProcess((M, B), cfg, self._rng_fade),
            "gnb_dst": FadingProcess((B, M), cfg, self._rng_fade),
            "cue_dst": FadingProcess((K, M), cfg, self._rng_fade),
            "cue_src": FadingProcess((K, M), cfg, self._rng_fade),
            "src_dst": FadingProcess((M, M), cfg, self._rng_fade),
            "src_src": FadingProcess((M, M), cfg, self._rng_fade),
        }

        # Handover managers track serving cells for CUEs and for D2D sources.
        pl_cue = cellular_path_loss_db(distances_to_all_gnbs(self.cue_pos, self.gnbs), cfg)
        pl_src = cellular_path_loss_db(distances_to_all_gnbs(self.src_pos, self.gnbs), cfg)
        self.ho_cue = HandoverManager(K, self.gnbs, cfg, self.cue_pos)
        self.ho_src = HandoverManager(M, self.gnbs, cfg, self.src_pos)
        self.ho_cue.update(self.cue_pos, pl_cue)
        self.ho_src.update(self.src_pos, pl_src)

        self._assign_channels()
        self.prev_modes = np.full(M, UNASSIGNED, dtype=int)
        self.n_handovers_last_epoch = 0
        self._refresh_gains()
        return self

    def _assign_channels(self):
        """
        Give every CUE a channel index, distinct WITHIN its serving cell and
        reused ACROSS cells. See the module docstring for why.
        """
        cfg = self.cfg
        self.cue_channel = np.zeros(cfg.n_cues, dtype=int)
        # The number of channels is set by the BUSIEST cell, so that every CUE
        # inside a cell gets a distinct one. The paper is explicit that "each
        # channel can only be assigned to a maximum of one CU to prevent
        # cochannel interference" — that is an INTRA-cell guarantee. Sizing the
        # channel pool by the network average instead lets a heavily-loaded
        # cell wrap around and collide with itself, which silently adds
        # intra-cell interference the model is supposed to exclude and tanks
        # those CUEs' rates for a reason that has nothing to do with the
        # scheduler being tested.
        occupancy = np.bincount(self.ho_cue.serving, minlength=cfg.n_cells)
        self.n_channels = int(max(1, occupancy.max()))
        for b in range(cfg.n_cells):
            members = np.where(self.ho_cue.serving == b)[0]
            self.cue_channel[members] = np.arange(len(members))

    # ============================================================ propagation
    def advance_slot(self):
        """Move all users one epoch, redraw fading, re-associate. Once per epoch."""
        cfg = self.cfg
        self.t += 1
        self.cue_pos = self.mobility.step(self.cue_pos)
        self.src_pos = self.mobility.step(self.src_pos, self._rng_src_move)
        self.dst_pos = self.mobility.step(self.dst_pos, self._rng_dst_move)
        for f in self._fading.values():
            f.step()

        pl_cue = cellular_path_loss_db(distances_to_all_gnbs(self.cue_pos, self.gnbs), cfg)
        pl_src = cellular_path_loss_db(distances_to_all_gnbs(self.src_pos, self.gnbs), cfg)
        n_ho = self.ho_cue.update(self.cue_pos, pl_cue)
        n_ho += self.ho_src.update(self.src_pos, pl_src)
        self.n_handovers_last_epoch = n_ho
        self._assign_channels()
        self._refresh_gains()

    def _refresh_gains(self):
        """
        Recompute every linear channel gain from current geometry + fading.

        Builds TWO dictionaries:
          self.g_est  what the scheduler sees   -> used by rate_options()
          self.g_act  what actually happens     -> used by evaluate()

        At 1 m/s they are nearly identical; at 30 m/s they diverge badly, and
        that gap is the stale-CSI phenomenon the whole project studies.
        """
        cfg = self.cfg
        d_cue_gnb = distances_to_all_gnbs(self.cue_pos, self.gnbs)    # (K, B)
        d_src_gnb = distances_to_all_gnbs(self.src_pos, self.gnbs)    # (M, B)
        d_gnb_dst = distances_to_all_gnbs(self.dst_pos, self.gnbs).T  # (B, M)
        d_cue_dst = pairwise_distance(self.cue_pos, self.dst_pos)     # (K, M)
        d_cue_src = pairwise_distance(self.cue_pos, self.src_pos)     # (K, M)
        d_src_dst = pairwise_distance(self.src_pos, self.dst_pos)     # (M, M)
        d_src_src = pairwise_distance(self.src_pos, self.src_pos)     # (M, M)

        # A CUE interfering with a nearby DUE is a short-range UE-to-UE link,
        # so it uses the D2D path-loss model, not the cellular one.
        pl = {
            "cue_gnb": cellular_path_loss_db(d_cue_gnb, cfg),
            "src_gnb": cellular_path_loss_db(d_src_gnb, cfg),
            "gnb_dst": cellular_path_loss_db(d_gnb_dst, cfg),
            "cue_dst": d2d_path_loss_db(d_cue_dst, cfg),
            "cue_src": d2d_path_loss_db(d_cue_src, cfg),
            "src_dst": d2d_path_loss_db(d_src_dst, cfg),
            "src_src": d2d_path_loss_db(d_src_src, cfg),
        }
        self._pl = pl

        # ---- open-loop power control, from LONG-TERM path loss to the
        # SERVING cell. Real power control tracks slow path loss, not
        # instantaneous fading, so we use `pl` and not the faded gains.
        K, M = cfg.n_cues, cfg.n_pairs
        pl_cue_serving = pl["cue_gnb"][np.arange(K), self.ho_cue.serving]
        pl_src_serving = pl["src_gnb"][np.arange(M), self.ho_src.serving]
        self.p_cue = dbm_to_watt(np.clip(
            cfg.p0_cue_dbm + cfg.alpha_cue * pl_cue_serving,
            cfg.tx_power_min_dbm, cfg.tx_power_cue_max_dbm))           # (K,)
        self.p_due = dbm_to_watt(np.clip(
            cfg.p0_due_dbm + cfg.alpha_due * np.diag(pl["src_dst"]),
            cfg.tx_power_min_dbm, cfg.tx_power_due_max_dbm))           # (M,)
        # In CELLULAR mode a source talks to its gNB, so it obeys cellular
        # power control instead — ~30 dB louder at the base station.
        self.p_due_cell = dbm_to_watt(np.clip(
            cfg.p0_cue_dbm + cfg.alpha_cue * pl_src_serving,
            cfg.tx_power_min_dbm, cfg.tx_power_cue_max_dbm))           # (M,)

        self.g_est, self.g_act = {}, {}
        for key, matrix in pl.items():
            self.g_est[key] = channel_gain(matrix, self._fading[key], actual=False)
            self.g_act[key] = channel_gain(matrix, self._fading[key], actual=True)
        np.fill_diagonal(self.g_est["src_src"], 0.0)   # cannot relay for self
        np.fill_diagonal(self.g_act["src_src"], 0.0)

    @property
    def csi_reliability(self):
        """rho in [0,1]: how much the scheduler's CSI can be trusted."""
        return float(self._fading["src_dst"].rho)

    # ============================================================ helpers
    def cue_of_channel(self, z, exclude=None):
        """All CUEs (any cell) sitting on channel z — the co-channel CUE set."""
        idx = np.where(self.cue_channel == z)[0]
        if exclude is not None:
            idx = idx[idx != exclude]
        return idx

    def _gnb_tx_power(self, pair_indices, committed_pairs, counts=None):
        """
        Power with which each listed pair's transmitter is heard at a gNB.

        A pair in CELLULAR mode is deliberately transmitting to the gNB and
        uses cellular power control; in DM/RM it is transmitting to another UE
        and uses much lower D2D power. Getting this wrong is the difference
        between "underlay D2D is viable" and "underlay D2D destroys the cell",
        and it is why `extra_mode` is not optional in `cue_rate`.
        """
        powers = (self._tx_power(counts) if counts else self.p_due)[pair_indices].copy()
        for i, m in enumerate(pair_indices):
            entry = committed_pairs.get(int(m))
            if entry is not None and entry[0] == self.cfg.MODE_CM:
                powers[i] = self.p_due_cell[m]
        return powers

    def _power_counts(self, items, counts):
        """Number of transmissions each DUE's single amplifier must feed.

        With `cfg.relay_power_split` (default, v2) a DUE that FORWARDS for a
        relay-mode pair on CUE k also spends power there, exactly like a
        source holding CUE k. Without it (pre-v2 behaviour) a relay forwarded
        at full 23 dBm on every CUE at once -- harmless while pairs held 1-3
        CUEs, but with consistent multi-CUE reuse greedy JMSRA put a few pairs
        in relay mode on up to 50 CUEs, each relay radiating 23 dBm on all of
        them (measured 364 vs 95 Mbps at M=160, K=100). Same one-amplifier
        rule the source already obeys (see _tx_power)."""
        if not getattr(self.cfg, "relay_power_split", False):
            return counts
        out = dict(counts)
        rm = self.cfg.MODE_RM
        for (_, mode, relay, _) in items:
            if mode == rm and relay is not None and relay >= 0:
                out[int(relay)] = out.get(int(relay), 0) + 1
        return out

    def _counts_vec(self, counts):
        c = np.zeros(self.cfg.n_pairs)
        for m, v in counts.items():
            c[m] = v
        return c

    def _tx_power_all_extra(self, counts):
        """Per-pair power if EACH pair took one more CUE. Vectorised: calling
        `_tx_power` once per pair made this O(M^2) per rate row."""
        c = self._counts_vec(counts)
        return self.p_due / np.maximum(1.0, c + 1.0)

    def _tx_power_vec(self, counts):
        c = self._counts_vec(counts)
        return self.p_due / np.maximum(1.0, c)

    def _tx_power(self, counts, extra=None):
        """
        Per-allocation D2D transmit power under a TOTAL power budget.

        A DUE has one power amplifier. If it reuses the RBs of N CUEs it must
        SPLIT its budget across them, so each allocation transmits at
        p_due / N -- it cannot radiate 23 dBm on every CUE simultaneously.

        Without this, multi-CUE reuse let a pair holding N CUEs emit N x 23 dBm:
        measured at K=100, `wo_relaying` reported 380 Mbps with 35 QoS
        violations per epoch, which is an artefact of unconstrained power and
        not a result. `extra` is a pair about to take ONE more CUE, whose
        power is therefore divided by N+1.
        """
        p = self.p_due.copy()
        for m, c in counts.items():
            if c > 1:
                p[m] = self.p_due[m] / float(c)
        if extra is not None:
            c = counts.get(int(extra), 0) + 1
            if c > 1:
                p[int(extra)] = self.p_due[int(extra)] / float(c)
        return p

    # ============================================================ rate options
    def rate_row(self, k, committed_pairs, m, use_actual=False, parsed=None):
        """
        Row m of `rate_options` -- the rates pair m alone could get on CUE k.

        Identical numbers, far cheaper: the joint agent asks about ONE pair at
        a time, and building the full (M, M+1) matrix for each probed CUE made
        its evaluation about ten times slower than greedy (2.78 vs 0.31 s per
        epoch at M=120), which put a full sweep into the range of days.
        Verified equal to `rate_options(k, ...)[m]` to floating-point
        tolerance by smoke_test.
        """
        cfg = self.cfg
        M = cfg.n_pairs
        g = self.g_act if use_actual else self.g_est
        z = int(self.cue_channel[k])
        serving = int(self.ho_cue.serving[k])

        if parsed is None:
            _items, _lookup, _counts = _allocs(committed_pairs)
            _counts = self._power_counts(_items, _counts)
        else:                       # (items, lookup, power counts) of committed_pairs
            _items, _lookup, _counts = parsed
        co = np.array([p for (p, _, _, kk) in _items
                       if int(self.cue_channel[kk]) == z], dtype=int)
        p_alloc = self._tx_power_vec(_counts)
        p_m = float(self._tx_power_all_extra(_counts)[m])
        if co.size:
            p_tx = p_alloc[co]
            int_at_dst_m = float((p_tx * g["src_dst"][co, m]).sum())
            int_at_src = (p_tx[:, None] * g["src_src"][co, :]).sum(axis=0)
            int_at_gnb = float((self._gnb_tx_power(co, _lookup, _counts)
                                * g["src_gnb"][co, serving]).sum())
        else:
            int_at_dst_m = 0.0
            int_at_src = np.zeros(M)
            int_at_gnb = 0.0

        others = self.cue_of_channel(z, exclude=k)
        cue_at_dst_m = self.p_cue[k] * g["cue_dst"][k, m]
        cue_at_src = self.p_cue[k] * g["cue_src"][k, :]
        cue_at_gnb = self.p_cue[k] * g["cue_gnb"][k, serving]
        if others.size:
            cue_at_dst_m = cue_at_dst_m + float((self.p_cue[others]
                                                 * g["cue_dst"][others, m]).sum())
            cue_at_src = cue_at_src + (self.p_cue[others][:, None]
                                       * g["cue_src"][others, :]).sum(axis=0)
            inter_cue_at_gnb = float((self.p_cue[others]
                                      * g["cue_gnb"][others, serving]).sum())
        else:
            inter_cue_at_gnb = 0.0

        row = np.zeros(M + 1)
        den_dst_m = cue_at_dst_m + int_at_dst_m + self.noise

        # direct
        row[m] = shannon_rate(p_m * g["src_dst"][m, m] / den_dst_m,
                              self.rb_bandwidth)
        # relay via each candidate m'
        r_hop1 = shannon_rate(p_m * g["src_src"][m, :]
                              / (cue_at_src + int_at_src + self.noise),
                              self.rb_bandwidth)
        p_relay = self._tx_power_all_extra(_counts)
        r_hop2 = shannon_rate(p_relay * g["src_dst"][:, m] / den_dst_m,
                              self.rb_bandwidth)
        r_relay = np.minimum(r_hop1, r_hop2)
        r_relay[m] = 0.0
        keep = row[m]
        row[:M] = r_relay
        row[m] = keep
        # cellular
        s = int(self.ho_src.serving[m])
        p_ul = self.p_due_cell[m] if np.ndim(self.p_due_cell) else self.p_due_cell
        r_ul = float(np.asarray(shannon_rate(p_ul * g["src_gnb"][m, s]
                            / (cue_at_gnb + inter_cue_at_gnb + int_at_gnb + self.noise),
                            self.rb_bandwidth)).reshape(-1)[0])
        r_dl = float(np.asarray(shannon_rate(self.p_gnb * g["gnb_dst"][s, m] / den_dst_m,
                            self.rb_bandwidth)).reshape(-1)[0])
        row[M] = min(r_ul, r_dl)
        return row

    def rate_options(self, k, committed_pairs, use_actual=False):
        """
        Matrix R^k of eq. (10): the rate EACH pair would get reusing CUE k's
        RBs, for every mode/relay choice.

        Returns (M, M+1):
            R[m, m]   direct mode for pair m
            R[m, m']  relay mode for pair m via pair m'
            R[m, M]   cellular mode for pair m
        in bit/s.

        `committed_pairs` is {pair: (mode, relay, cue)} for pairs already
        assigned. Their transmitters appear in the interference sums — this is
        the "update the k-th column of R" step of the paper's Algorithm 1.

        MULTI-CELL: interference is gathered from every pair on the SAME
        CHANNEL as CUE k, in any cell, plus every co-channel CUE in any other
        cell. That inter-cell term is what is new versus single-cell.
        """
        cfg = self.cfg
        M = cfg.n_pairs
        g = self.g_act if use_actual else self.g_est
        z = int(self.cue_channel[k])
        serving = int(self.ho_cue.serving[k])

        # --- co-channel D2D transmitters (any cell) ---
        _items, _lookup, _counts = _allocs(committed_pairs)
        _counts = self._power_counts(_items, _counts)
        co = np.array([m for (m, _, _, kk) in _items
                       if int(self.cue_channel[kk]) == z], dtype=int)
        # Power split across the CUEs each pair already holds, and across the
        # one more that the candidate row is considering.
        p_alloc = self._tx_power_vec(_counts)
        p_cand = self._tx_power_all_extra(_counts)
        if co.size:
            p_tx = p_alloc[co][:, None]
            int_at_dst = (p_tx * g["src_dst"][co, :]).sum(axis=0)
            int_at_src = (p_tx * g["src_src"][co, :]).sum(axis=0)
            int_at_gnb = float((self._gnb_tx_power(co, _lookup, _counts)
                                * g["src_gnb"][co, serving]).sum())
        else:
            int_at_dst = np.zeros(M)
            int_at_src = np.zeros(M)
            int_at_gnb = 0.0

        # --- co-channel CUEs: CUE k itself, plus every other cell's CUE on z ---
        others = self.cue_of_channel(z, exclude=k)
        cue_at_dst = self.p_cue[k] * g["cue_dst"][k, :]
        cue_at_src = self.p_cue[k] * g["cue_src"][k, :]
        cue_at_gnb = self.p_cue[k] * g["cue_gnb"][k, serving]
        if others.size:
            cue_at_dst = cue_at_dst + (self.p_cue[others][:, None]
                                       * g["cue_dst"][others, :]).sum(axis=0)
            cue_at_src = cue_at_src + (self.p_cue[others][:, None]
                                       * g["cue_src"][others, :]).sum(axis=0)
            # Note: other-cell CUEs interfere AT THIS CELL'S gNB, but CUE k's
            # own signal is the wanted signal there, so it is excluded.
            inter_cue_at_gnb = float((self.p_cue[others]
                                      * g["cue_gnb"][others, serving]).sum())
        else:
            inter_cue_at_gnb = 0.0

        R = np.zeros((M, M + 1))

        # ---- Direct mode, eq. (4) ----
        sig_dm = p_cand * np.diag(g["src_dst"])
        den_dm = cue_at_dst + int_at_dst + self.noise
        R[np.arange(M), np.arange(M)] = shannon_rate(sig_dm / den_dm, self.rb_bandwidth)

        # ---- Relay mode: Source_m -> Source_m' -> Dest_m (full duplex,
        # so the end-to-end rate is the min of the two hops) ----
        sig_hop1 = p_cand[:, None] * g["src_src"]                  # tx = m
        den_hop1 = (cue_at_src + int_at_src + self.noise)[None, :]     # rx = m'
        r_hop1 = shannon_rate(sig_hop1 / den_hop1, self.rb_bandwidth)

        sig_hop2 = p_cand[None, :] * g["src_dst"].T                # tx = m'
        den_hop2 = (cue_at_dst + int_at_dst + self.noise)[:, None]     # rx = m
        r_hop2 = shannon_rate(sig_hop2 / den_hop2, self.rb_bandwidth)

        r_relay = np.minimum(r_hop1, r_hop2)
        np.fill_diagonal(r_relay, 0.0)
        mask = np.ones((M, M), dtype=bool)
        np.fill_diagonal(mask, False)
        R[:, :M] = np.where(mask, r_relay, R[:, :M])

        # ---- Cellular mode, eq. (2)+(3) ----
        # Uplink: pair m's source to ITS OWN serving gNB.
        src_serving = self.ho_src.serving
        g_up = g["src_gnb"][np.arange(M), src_serving]
        r_ul = shannon_rate(
            self.p_due_cell * g_up
            / (cue_at_gnb + inter_cue_at_gnb + int_at_gnb + self.noise),
            self.rb_bandwidth)
        g_dn = g["gnb_dst"][src_serving, np.arange(M)]
        r_dl = shannon_rate(
            self.p_gnb * g_dn / (cue_at_dst + int_at_dst + self.noise),
            self.rb_bandwidth)
        R[:, M] = np.minimum(r_ul, r_dl)

        return R

    # ============================================================ CUE feasibility
    def cue_rate(self, k, committed_pairs, extra_pair=None, extra_mode=None,
                 use_actual=False):
        """
        Uplink rate of CUE k at its serving gNB, eq. (1)+(5).

        Constraint (9h) is  cue_rate(k) >= R_min^k.

        `extra_mode` is NOT optional in practice. A pair in CELLULAR mode
        transmits to the gNB ~30 dB above D2D power. Omitting the mode makes
        the feasibility test assume cheap D2D power for every candidate, so the
        scheduler admits cellular-mode pairs that then obliterate the CUE —
        a bug that produced a scheme which believed it satisfied (9h) while
        violating it on half the CUEs. Always pass the mode you are considering.
        """
        g = self.g_act if use_actual else self.g_est
        z = int(self.cue_channel[k])
        serving = int(self.ho_cue.serving[k])

        items, lookup, counts = _allocs(committed_pairs)
        counts = self._power_counts(items, counts)
        interferers = [m for (m, _, _, kk) in items
                       if int(self.cue_channel[kk]) == z]
        if extra_pair is not None:
            interferers.append(int(extra_pair))
            if extra_mode is not None:
                lookup[int(extra_pair)] = (int(extra_mode), UNASSIGNED, k)
        interferers = np.array(interferers, dtype=int)

        interference = 0.0
        if interferers.size:
            interference += float((self._gnb_tx_power(interferers, lookup, counts)
                                   * g["src_gnb"][interferers, serving]).sum())
        # Inter-cell: co-channel CUEs served by OTHER gNBs.
        others = self.cue_of_channel(z, exclude=k)
        if others.size:
            interference += float((self.p_cue[others]
                                   * g["cue_gnb"][others, serving]).sum())

        sinr = self.p_cue[k] * g["cue_gnb"][k, serving] / (interference + self.noise)
        return shannon_rate(sinr, self.rb_bandwidth)

    def cue_rates_if_added(self, k, committed_pairs, cands, use_actual=False, cache=None):
        """Exactly [cue_rate(k, committed_pairs + [c]) for c in cands], where
        each c = (pair, mode, relay), parsing `committed_pairs` once.

        Greedy JMSRA re-checks pairs after each commit; with consistent
        multi-CUE reuse it commits ~2,000 allocations per epoch at M=160,
        K=100, and re-parsing the whole allocation list for each of the ~2
        million checks took 9-19 min per epoch. Pass a CueCheckCache to reuse
        the parsed list across calls while it has not grown. Same arrays, same
        summation order -> bit-identical results (verified in smoke_test_v2)."""
        if cache is None:
            cache = CueCheckCache(self, use_actual)
        inter, base, g_int, inter_cue, wanted, serving, pw, pc, lookup = \
            cache.channel(k, committed_pairs)
        g = cache.g
        split = cache.split
        rm = self.cfg.MODE_RM
        out = np.empty(len(cands))
        for j, (m, mode, relay) in enumerate(cands):
            m, mode, relay = int(m), int(mode), int(relay)
            c_m = pc.get(m, 0) + 1
            powers = base.copy()
            hit_m = inter == m
            if hit_m.any():
                powers[hit_m] = pw(m, c_m, mode)
            if split and mode == rm and relay >= 0:
                hit_r = inter == relay
                if hit_r.any():
                    powers[hit_r] = pw(relay, pc.get(relay, 0) + 1, lookup[relay][0])
            vec = (np.append(powers, pw(m, c_m, mode))
                   * np.append(g_int, g["src_gnb"][m, serving]))
            interference = 0.0
            interference += float(vec.sum())
            if inter_cue is not None:
                interference += inter_cue
            out[j] = shannon_rate(wanted / (interference + self.noise), self.rb_bandwidth)
        return out

    def cue_check_cache(self, use_actual=False):
        return CueCheckCache(self, use_actual)

    def all_cue_rates(self, assignment, use_actual=True):
        """Every CUE's rate under a full assignment. Shape (K,)."""
        committed = assignment.allocations()
        return np.array([
            self.cue_rate(k, committed, use_actual=use_actual)
            for k in range(self.cfg.n_cues)
        ])

    # ============================================================ evaluation
    def evaluate(self, assignment):
        """
        Score a complete assignment.

        Returns d2d_rates, cue_rates, sum_rate, n_violations (CAUSED by reuse),
        n_outage (below R_min for any reason), n_mode_changes, n_handovers,
        overhead_rb.
        """
        cfg = self.cfg
        allocs = assignment.allocations()
        committed = assignment.as_dict()
        d2d_rates = np.zeros(cfg.n_pairs)

        # A pair's rate is the SUM over every CUE whose RBs it reuses; each
        # allocation is scored against all the other allocations on that CUE.
        for k in range(cfg.n_cues):
            members = [(m, mode, relay) for (m, mode, relay, kk) in allocs if kk == k]
            if not members:
                continue
            for m, mode, relay in members:
                others = [a for a in allocs if not (a[0] == m and a[3] == k)]
                R = self.rate_options(k, others, use_actual=True)
                if mode == cfg.MODE_DM:
                    d2d_rates[m] += R[m, m]
                elif mode == cfg.MODE_RM:
                    d2d_rates[m] += R[m, relay] if relay is not None and relay >= 0 else 0.0
                else:
                    d2d_rates[m] += R[m, cfg.n_pairs]

        # ---- signalling overhead of a mode change, charged in RBs ---------
        # The reference paper models measrpt / modecmd / modecnf and defines
        # the overhead as the NUMBER OF RBs used to exchange them, so a pair
        # that switches mode has fewer RBs left for data in that epoch. We
        # apply it to every scheme, learned or heuristic, by scaling the
        # pair's rate by the fraction of its RBs that remain. Without this,
        # nothing in the model discourages mode thrashing under mobility,
        # which is one of the effects the paper's proposal is built to avoid.
        overhead_rb = 0
        if self.prev_modes is not None:
            per_change = cfg.rb_measrpt + cfg.rb_modecmd + cfg.rb_modecnf
            for m, (mode, _, _) in committed.items():
                prev = int(self.prev_modes[m])
                if prev != UNASSIGNED and prev != mode:
                    overhead_rb += per_change
                    usable = max(0, self.n_rb_per_cue - per_change)
                    d2d_rates[m] *= usable / float(self.n_rb_per_cue)

        cue_rates = self.all_cue_rates(assignment)

        # A CUE deep in a shadowing fade, or hit by inter-cell interference
        # from a neighbouring cell's CUE, can be below R_min with ZERO D2D
        # reuse. Blaming the scheme for that inflates every method's violation
        # count and hides the real differences. Constraint (9h) is about what
        # the reuse decision CAUSES, so measure exactly that.
        clean_rates = np.array([
            self.cue_rate(k, {}, use_actual=True) for k in range(cfg.n_cues)
        ])
        caused = (cue_rates < cfg.rmin_cue_bps) & (clean_rates >= cfg.rmin_cue_bps)

        modes = assignment.modes
        changed = (self.prev_modes != UNASSIGNED) & (modes != self.prev_modes)
        n_changes = int(changed.sum())

        return {
            "d2d_rates": d2d_rates,
            "cue_rates": cue_rates,
            "sum_rate": float(d2d_rates.sum()),
            "n_violations": int(caused.sum()),
            "n_outage": int(np.sum(cue_rates < cfg.rmin_cue_bps)),
            "n_mode_changes": n_changes,
            "n_handovers": int(self.n_handovers_last_epoch),
            "overhead_rb": overhead_rb,
        }

    def commit_modes(self, modes):
        """Remember this epoch's modes so the next epoch can count changes."""
        self.prev_modes = np.array(modes, dtype=int).copy()


# ==========================================================================
class Assignment:
    """
    A complete decision for one epoch: mode, relay and CUE for every D2D pair.

    A tiny class rather than three loose arrays, because passing three parallel
    arrays around is how index-misalignment bugs happen.
    """

    def __init__(self, n_pairs):
        self.n_pairs = n_pairs
        self.modes = np.full(n_pairs, UNASSIGNED, dtype=int)
        self.relays = np.full(n_pairs, UNASSIGNED, dtype=int)
        self.cues = np.full(n_pairs, UNASSIGNED, dtype=int)
        self._alloc = []              # (pair, mode, relay, cue) per allocation

    def set(self, m, mode, relay, cue):
        """Assign pair m to CUE `cue`. A pair may hold SEVERAL CUEs
        (constraints 9f, 9g); each call adds one allocation. The arrays keep
        the FIRST allocation so that code expecting one CUE per pair still
        works; `allocations()` is the complete picture."""
        if self.cues[m] == UNASSIGNED:
            self.modes[m] = mode
            self.relays[m] = relay if relay is not None else UNASSIGNED
            self.cues[m] = cue
        self._alloc.append((int(m), int(mode),
                            int(relay if relay is not None else UNASSIGNED),
                            int(cue)))

    def allocations(self):
        """[(pair, mode, relay, cue), ...] -- one entry per reused CUE."""
        return list(self._alloc)

    def cues_of(self, m):
        return [c for (p, _, _, c) in self._alloc if p == m]

    def on_cue(self, k):
        """{pair: (mode, relay, k)} for every pair reusing CUE k."""
        return {p: (mode, relay, c) for (p, mode, relay, c) in self._alloc if c == k}

    def is_assigned(self, m):
        return self.cues[m] != UNASSIGNED

    def as_dict(self):
        return {
            m: (int(self.modes[m]), int(self.relays[m]), int(self.cues[m]))
            for m in range(self.n_pairs)
            if self.cues[m] != UNASSIGNED
        }

    def relay_taken(self, m_prime):
        """Constraint (9e): a DUE may relay for at most one other pair."""
        return bool(np.any(self.relays == m_prime))


class CueCheckCache:
    """Parsed allocation list + per-CUE interferer arrays for cue_rates_if_added.

    Valid while the allocation list only GROWS (as inside one greedy run): it
    re-parses whenever the list length changes."""

    def __init__(self, net, use_actual=False):
        self.net = net
        self.g = net.g_act if use_actual else net.g_est
        self.split = bool(getattr(net.cfg, "relay_power_split", False))
        self._n = None
        self._per_k = {}

    def _pw(self, i, c, mode):
        net = self.net
        if mode == net.cfg.MODE_CM:
            return net.p_due_cell[i]
        return net.p_due[i] / float(c) if c > 1 else net.p_due[i]

    def channel(self, k, committed):
        net = self.net
        if self._n != len(committed):
            items, lookup, counts = _allocs(committed)
            self.items, self.lookup = items, lookup
            self.pc = net._power_counts(items, counts)
            self._per_k = {}
            self._n = len(committed)
        k = int(k)
        if k not in self._per_k:
            z = int(net.cue_channel[k])
            serving = int(net.ho_cue.serving[k])
            inter = np.array([m for (m, _, _, kk) in self.items
                              if int(net.cue_channel[kk]) == z], dtype=int)
            base = np.array([self._pw(i, self.pc.get(int(i), 0), self.lookup[int(i)][0])
                             for i in inter], dtype=float)
            g_int = self.g["src_gnb"][inter, serving] if inter.size else np.zeros(0)
            others = net.cue_of_channel(z, exclude=k)
            inter_cue = (float((net.p_cue[others] * self.g["cue_gnb"][others, serving]).sum())
                         if others.size else None)
            wanted = net.p_cue[k] * self.g["cue_gnb"][k, serving]
            self._per_k[k] = (inter, base, g_int, inter_cue, wanted, serving)
        return (*self._per_k[k], self._pw, self.pc, self.lookup)
