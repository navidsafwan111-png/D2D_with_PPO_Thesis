"""
heuristic.py — the deterministic layer of your hybrid architecture.

DIVISION OF LABOUR
    PPO      decides WHICH MODE  (3 discrete choices)   <- learned
    heuristic decides WHICH RELAY and WHICH CUE's RBs   <- solved exactly

WHY SPLIT IT THIS WAY
Relay and RB selection, once the mode is fixed, is a small argmax that we can
solve optimally in microseconds. Handing it to PPO would inflate the action
space from 3 to 3 * (M+1) * K — for M=20, K=10 that is 630 actions — and PPO
would spend its whole budget rediscovering an argmax we already know how to
compute. Learning capacity is scarce; spend it on the part that is genuinely
hard, which is the *sequential, interference-coupled, stale-CSI* mode choice.

This is a standard and defensible design (hierarchical / hybrid RL) and you
should say so explicitly in your thesis: the learned component handles the
combinatorial-temporal part, the deterministic component handles the part with
a known closed-form optimum.
"""

import numpy as np

from network import UNASSIGNED
from reward import effective_rmin


class DeterministicController:
    """Given a mode for pair m, pick the best legal (relay, CUE) for it.

    FEASIBILITY MARGIN — READ THIS BEFORE TOUCHING `resolve()`
    This controller used to test feasibility against the raw R_min, with no
    safety margin, while `greedy_jmsra` tested against `qos_margin * R_min`
    (1.3 by default). Since feasibility is decided on ESTIMATED CSI but graded
    on the REALISED channel, "no margin" meant this controller scheduled right
    up to the edge and any CSI error at all pushed a CUE into violation. That
    mismatch — not anything the PPO policy on top of it had learned — is what
    made PPO's caused-QoS-violation rate consistently 30-50% higher than
    greedy's at every speed while matching its sum rate. This controller now
    uses the SAME `cfg.qos_margin`, via the same `effective_rmin()` helper
    greedy uses, so the two can no longer drift apart silently.
    """

    def __init__(self, cfg, qos_margin=None):
        self.cfg = cfg
        self.qos_margin = qos_margin if qos_margin is not None else cfg.qos_margin

    def resolve(self, net, assignment, m, mode):
        """
        Returns a dict:
            feasible   bool   False if the mode is impossible right now
            relay      int    UNASSIGNED unless mode == RM
            cue        int    which CUE's RBs to reuse
            est_rate   float  rate the SCHEDULER expects (estimated CSI)

        NOTE `est_rate` deliberately uses estimated CSI. The reward the agent
        actually receives is computed later from the ACTUAL channel. The gap
        between the two is the stale-CSI penalty, and it is what the agent has
        to learn to anticipate.
        """
        cfg = self.cfg
        M = cfg.n_pairs
        committed = assignment.as_dict()
        rmin_eff = effective_rmin(cfg.rmin_cue_bps, self.qos_margin)

        best = {"feasible": False, "relay": UNASSIGNED, "cue": UNASSIGNED,
                "est_rate": 0.0}

        # MULTI-CELL: a pair may only reuse the RBs of a CUE served by its OWN
        # serving cell. Letting it borrow a neighbouring cell's CUE would be
        # cross-cell scheduling, which no gNB can do unilaterally and which
        # your federated architecture explicitly rules out (each cell decides
        # from local observations only). With n_cells=1 every CUE passes this
        # filter, so single-cell behaviour is unchanged.
        my_cell = int(net.ho_src.serving[m])
        local_cues = np.where(net.ho_cue.serving == my_cell)[0]

        for k in local_cues:
            k = int(k)
            # Constraint (9h), with the same safety margin greedy uses: adding
            # pair m to CUE k must not push it below the MARGINED threshold,
            # not just the raw one — see the class docstring for why.
            if net.cue_rate(k, committed, extra_pair=m, extra_mode=mode) < rmin_eff:
                continue

            row = net.rate_options(k, committed)[m]     # length M + 1

            if mode == cfg.MODE_DM:
                rate, relay = float(row[m]), UNASSIGNED

            elif mode == cfg.MODE_CM:
                rate, relay = float(row[M]), UNASSIGNED

            else:  # MODE_RM
                candidates = row[:M].copy()
                candidates[m] = 0.0                      # cannot relay for self
                for j in range(M):
                    # Constraint (9e): one DUE relays for at most one pair.
                    # A pair that is itself already scheduled also cannot relay.
                    if assignment.relay_taken(j) or assignment.is_assigned(j):
                        candidates[j] = 0.0
                if not np.any(candidates > 0.0):
                    continue                             # no legal relay here
                relay = int(np.argmax(candidates))
                rate = float(candidates[relay])

            if rate > best["est_rate"]:
                best = {"feasible": True, "relay": relay, "cue": k,
                        "est_rate": rate}

        return best

    def fallback(self, net, assignment, m):
        """
        Best legal option when the agent's chosen mode is impossible.

        Rather than dropping the pair, try the remaining modes in a fixed
        order. The agent still gets an invalid-action penalty, so it learns to
        avoid this — but the episode's sum rate is not corrupted by a decision
        the agent was never really allowed to make.
        """
        cfg = self.cfg
        for mode in (cfg.MODE_DM, cfg.MODE_CM, cfg.MODE_RM):
            out = self.resolve(net, assignment, m, mode)
            if out["feasible"]:
                out["mode"] = mode
                return out
        return {"feasible": False, "relay": UNASSIGNED, "cue": UNASSIGNED,
                "est_rate": 0.0, "mode": cfg.MODE_DM}
