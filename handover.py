"""
handover.py — cell (re)association with hysteresis and time-to-trigger.

THE PROBLEM THIS SOLVES
`topology.associate` picks the nearest gNB. A user standing near a cell
boundary, with shadowing jittering its measured path loss epoch to epoch, will
have its "nearest" gNB flip back and forth constantly. Each flip is a real
handover with real signalling cost. That is the ping-pong effect, and several
works in your literature review (Sumathi et al., Ouali et al.) exist purely to
suppress it.

THE 3GPP MECHANISM, SIMPLIFIED
A handover to a new cell is committed only when BOTH hold:

  1. HYSTERESIS  — the candidate cell must be better than the serving cell by
     at least `hysteresis_db`, not merely better. A margin, not a tie-break.
  2. TIME-TO-TRIGGER — the candidate must stay better by that margin for
     `ttt_epochs` consecutive epochs before the switch is actually made.

Either alone helps; together they are what real networks use. Hysteresis
rejects momentary fades; TTT rejects brief excursions across the boundary.

WHY THIS IS SEPARATE FROM THE MODE-CHANGE PENALTY
They are different costs charged for different events, and conflating them
would hide which one a policy is actually responding to:

  * mode change  = a D2D pair switching DM <-> RM <-> CM. Costs the signalling
    of eq. (7)-(8). Already implemented, charged in the reward.
  * handover     = a user changing which gNB serves it. Costs a separate
    signalling exchange, and is driven by geometry rather than by any decision
    the PPO agent makes.

Keep them separately counted in your results. "PPO reduced mode changes" is a
claim about the policy; "handovers went up at 30 m/s" is a claim about the
scenario. Merging them into one number makes both unfalsifiable.
"""

import numpy as np

from config import db_to_linear
from topology import distances_to_all_gnbs


class HandoverManager:
    """Tracks serving-cell association for one population of users."""

    def __init__(self, n_users, gnbs, cfg, initial_positions):
        self.cfg = cfg
        self.gnbs = gnbs
        self.n_users = n_users
        self.hysteresis_db = cfg.handover_hysteresis_db
        self.ttt = cfg.handover_ttt_epochs

        d = distances_to_all_gnbs(initial_positions, gnbs)
        self.serving = np.argmin(d, axis=1)          # initial: plain nearest
        self._candidate = self.serving.copy()
        self._streak = np.zeros(n_users, dtype=int)
        self.n_handovers_last_epoch = 0

    def update(self, positions, path_loss_to_gnbs_db):
        """
        Re-evaluate association for every user.

        `path_loss_to_gnbs_db` is (n_users, n_cells). We compare on PATH LOSS,
        not raw distance, so shadowing participates — that is what makes
        hysteresis necessary in the first place. A distance-only rule would be
        perfectly stable and would make this whole module pointless (and would
        also be unrealistic: real handover decisions are driven by measured
        signal quality, not GPS).

        Returns the number of handovers committed this epoch.
        """
        n = self.n_users
        rows = np.arange(n)
        serving_pl = path_loss_to_gnbs_db[rows, self.serving]

        # Best alternative cell (lowest path loss), excluding the current one.
        pl = path_loss_to_gnbs_db.copy()
        pl[rows, self.serving] = np.inf
        best_alt = np.argmin(pl, axis=1)
        best_alt_pl = pl[rows, best_alt]

        # Candidate must beat serving by the hysteresis margin, in dB.
        # Lower path loss is better, so the margin is subtracted.
        beats = best_alt_pl < (serving_pl - self.hysteresis_db)

        # Time-to-trigger: the SAME candidate must win for ttt consecutive
        # epochs. A different candidate winning resets the streak.
        same_candidate = beats & (best_alt == self._candidate)
        self._streak = np.where(same_candidate, self._streak + 1, 0)
        self._candidate = np.where(beats, best_alt, self.serving)
        self._streak = np.where(beats, self._streak, 0)

        commit = beats & (self._streak >= self.ttt)
        self.n_handovers_last_epoch = int(commit.sum())
        self.serving = np.where(commit, self._candidate, self.serving)
        self._streak = np.where(commit, 0, self._streak)
        return self.n_handovers_last_epoch
