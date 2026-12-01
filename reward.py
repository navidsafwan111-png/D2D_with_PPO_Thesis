"""
reward.py — the QoS math, deliberately kept free of any Gym/RL dependency.

WHY THIS IS ITS OWN FILE
`d2d_env.py` does `import gymnasium as gym` at the top, so nothing defined
only inside it can be unit-tested without Gymnasium installed. The two
functions below are exactly the kind of thing you want pinned down with a
plain assert BEFORE running PPO: get either of them wrong and your agent
optimises against the wrong signal for 300k timesteps before anyone notices.
Keeping them here means `smoke_test.py` can check them directly, with no RL
library required — same philosophy as `runner.py`.

Both the greedy baseline (`baselines.py`) and the deterministic controller
used under PPO (`heuristic.py`) route their feasibility check through
`effective_rmin()`. Before this file existed, greedy computed its margined
threshold inline and the heuristic controller didn't apply a margin at all —
two independent implementations of "how careful should scheduling be" that
had quietly drifted apart. Routing both through one function makes that class
of bug structurally impossible: there is now exactly one place that answers
"how much headroom does a scheduling decision need to keep."
"""

import numpy as np


def effective_rmin(rmin, qos_margin):
    """
    The safety-margined threshold used for FEASIBILITY checks.

    `rmin` is the actual QoS requirement (constraint 9h) and is never changed.
    `qos_margin` (>= 1.0) is a scheduling safety buffer: with margin=1.3, a
    scheduler only admits a (pair, CUE) combination if the CUE would still
    clear 130% of R_min on the CSI available at decision time. Because
    decisions are made on ESTIMATED CSI but graded on the REALISED channel
    (see channel.py), a margin of exactly 1.0 means any CSI error at all can
    tip a CUE below the real R_min. The margin is what buys robustness against
    that gap; it costs a little admitted D2D traffic for it.

    Both `greedy_jmsra` and `DeterministicController` call this function with
    `cfg.qos_margin`. If you want greedy and PPO's low-level controller to be
    scheduling under different safety standards for some deliberate
    experiment, pass an explicit margin to whichever one you want to change —
    but do that consciously, because leaving one at a different margin than
    the other is exactly the bug this function exists to prevent.
    """
    return qos_margin * rmin


def qos_deficit_penalty(cue_rate_after, rmin, qos_penalty):
    """
    Continuous, severity-scaled QoS penalty for the CUE affected by the
    CURRENT decision.

    Returns a value in [0, qos_penalty]: 0 when the CUE is at or above R_min,
    rising linearly to `qos_penalty` as the CUE's realised rate falls to zero.

    =====================================================================
    WHY THIS REPLACED A "DID THIS DECISION FLIP THE CUE BELOW R_min" TEST
    =====================================================================
    The previous reward only penalised the FIRST pair that pushed a CUE below
    R_min in a given epoch:

        if cue_after < rmin <= cue_before:
            reward -= qos_penalty

    Every SUBSEQUENT pair reusing that same already-broken CUE incurred ZERO
    marginal penalty, because `cue_before` was already below `rmin`, so the
    flip condition could never fire again for the rest of the epoch. A policy
    was therefore free to keep piling additional pairs onto a CUE that was
    already violated, collecting full rate reward for each one, at zero
    additional cost. That is precisely how a policy can end up matching (or
    beating) greedy's sum rate while causing MORE QoS violations — not
    because it learned anything smarter about the radio environment, but
    because the reward function stopped charging it after the first offence.

    Scaling continuously with the deficit, and evaluating it on EVERY step
    that reuses a given CUE (not only on the transition into violation),
    closes that loophole: camping on an already-broken CUE keeps costing
    reward for as long as the policy keeps doing it, and pushing a CUE
    further below R_min costs strictly more than leaving it just barely
    under. This is also why the penalty no longer needs `cue_before` at all —
    delete that computation wherever you see it left over from the old logic.
    """
    if rmin <= 0:
        return 0.0
    deficit_ratio = (rmin - cue_rate_after) / rmin
    return float(qos_penalty * np.clip(deficit_ratio, 0.0, 1.0))
