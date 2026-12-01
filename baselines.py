"""
baselines.py — Phase 2: the schemes PPO has to beat.

Four schemes, mirroring Section V-A of Nugraha et al.:

  greedy_jmsra      the paper's Algorithm 1 (joint mode + relay + RB)
  distance_based    mode chosen purely on distance, one CUE per pair
  conventional      only DM and CM, random RB reuse
  random_scheme     uniformly random everything (sanity floor)

Every scheme has the same signature:

    scheme(net) -> Assignment

so `evaluate.py` can loop over `{name: fn}` without special cases. Getting
this interface right early is what lets you add GRU-PPO in Phase 5 by writing
one more function.
"""

import numpy as np

from heuristic import DeterministicController
from network import Assignment, UNASSIGNED
from reward import effective_rmin


# ==========================================================================
def greedy_jmsra(net, qos_margin=None, allowed_modes=None, variant="consistent"):
    """
    The paper's Algorithm 1.

    VARIANTS (v2 upgrade). The paper is not self-consistent about multi-CUE
    reuse: Algorithm 1, line 7 zeroes the whole row of R once a pair is
    served (one CUE per pair), yet Section V explains the flat JMSRA curve of
    Fig. 10 by JMSRA reusing "the RBs of more CUEs" (constraints 9f/9g).

      "consistent" (DEFAULT) -- multi-CUE reuse applied consistently: a served
          pair stays eligible on every CUE it does not yet hold, and the QoS
          test uses the exact allocation list (including the power split).
          This is the STRONGEST variant measured and the benchmark to report.
      "literal"   -- Algorithm 1 exactly as printed: one CUE per pair.
      "legacy"    -- the pre-v2 implementation. Multi-CUE was switched on, but
          every column refresh zeroed already-served pairs (via is_assigned),
          so a pair could only gain extra CUEs whose columns had never been
          refreshed. Measured 2-29% below "consistent". Kept ONLY so the old
          thesis numbers can be reproduced.

    Sketch:
      1. Build matrix R (M x K): R[m, k] = best rate pair m could get on CUE k
         over all mode/relay choices  (this is eq. (11)-(12)).
      2. Take the global maximum -> commits one pair's mode, relay and CUE.
      3. Zero that pair's whole row (each pair gets resources once).
      4. If a relay was used, that relay is now unavailable (constraint 9e):
         re-select for every pair that was counting on it.
      5. Recompute column k, since the new transmitter adds interference.
      6. Zero any entry that would push CUE k below R_min (constraint 9h).
      7. Repeat while any positive entry remains.

    `qos_margin` multiplies R_min in the feasibility test, via the shared
    `effective_rmin()` helper in reward.py. `DeterministicController` in
    heuristic.py calls that SAME function with the SAME `cfg.qos_margin`, so
    greedy and PPO's low-level controller are always held to the same
    scheduling standard — they used to read two independently-maintained
    margins (PPO's side had none at all) and had silently drifted apart,
    which is what let PPO match greedy's sum rate while causing 30-50% more
    QoS violations at every speed. With margin = 1.0 greedy packs each CUE
    right up to the constraint boundary, so ANY CSI error flips roughly half
    of them into violation. Tune `SimConfig.qos_margin` for the baseline the
    same way you tune hyperparameters for your own method, and report the
    value you used — a win against a hobbled baseline is not a result.

    Complexity O(K * M^2 / 2) as derived in Section IV-C of the paper.

    WHY THIS IS A STRONG BASELINE: it sees the *exact current* channel and
    greedily exploits it. Its weakness — and your PPO opening — is that it is
    memoryless: it re-solves from scratch every slot, so at high speed it
    thrashes between modes and pays the signalling overhead of eq. (7)-(8)
    over and over.
    """
    cfg = net.cfg
    M, K = cfg.n_pairs, cfg.n_cues
    margin = qos_margin if qos_margin is not None else cfg.qos_margin
    rmin_eff = effective_rmin(cfg.rmin_cue_bps, margin)
    if variant not in ("consistent", "literal", "legacy"):
        raise ValueError(f"unknown JMSRA variant {variant!r}")
    multi = bool(getattr(cfg, "multi_cue_reuse", False)) and variant != "literal"
    keep = variant == "consistent"     # served pairs stay eligible on new CUEs
    exact = variant == "consistent"    # QoS test on the exact allocation list
    qcache = net.cue_check_cache() if exact else None
    # `allowed_modes` restricts which transmission modes may be selected. It
    # exists so `wo_relaying` can be the SAME algorithm with relay mode simply
    # removed, rather than a separately-written scheme. Re-implementing greedy
    # a second time just to delete one mode would mean any difference between
    # the two curves could be an implementation discrepancy rather than the
    # value of relaying — which is the one thing that figure is meant to show.
    allowed = set(allowed_modes) if allowed_modes is not None else {
        cfg.MODE_DM, cfg.MODE_RM, cfg.MODE_CM}
    assignment = Assignment(M)

    # ---- step 1: best (rate, mode, relay) for each (pair, CUE) combination ----
    best_rate = np.zeros((M, K))
    best_mode = np.zeros((M, K), dtype=int)
    best_relay = np.full((M, K), UNASSIGNED, dtype=int)

    for k in range(K):
        _fill_column(net, k, {}, best_rate, best_mode, best_relay, allowed=allowed)

    # ---- steps 2-7 ----
    while True:
        flat = int(np.argmax(best_rate))
        m, k = np.unravel_index(flat, best_rate.shape)
        if best_rate[m, k] <= 0.0:
            break

        # Constraint (9h) must hold for the very first pair on this CUE too,
        # not only for later candidates. Without this pre-check the greedy
        # scheme happily starves a CUE with its opening move.
        if _cue_after(net, assignment.allocations(), int(m), int(best_mode[m, k]),
                      int(best_relay[m, k]), int(k), exact, qcache) < rmin_eff:
            best_rate[m, k] = 0.0
            continue

        mode = int(best_mode[m, k])
        relay = int(best_relay[m, k])
        assignment.set(m, mode, relay if mode == cfg.MODE_RM else UNASSIGNED, int(k))

        # Step 3. Constraints (9f)/(9g) let a pair reuse the RBs of SEVERAL
        # CUEs -- "the m-th DUE can reuse at most the RBs of all the CUEs".
        # With multi-CUE reuse enabled we retire only the (pair, CUE) entry
        # just taken, so the pair stays eligible on OTHER CUEs; this is what
        # keeps JMSRA flat as K grows in the paper's Fig. 10, while the
        # fixed-threshold schemes decline because each CUE holds fewer RBs.
        # With it disabled the pair's whole row is retired (one CUE per pair).
        if multi:
            best_rate[m, k] = 0.0
        else:
            best_rate[m, :] = 0.0
        committed = assignment.allocations()

        # step 4: this relay is now spoken for -> anyone relying on it re-selects
        if mode == cfg.MODE_RM and relay != UNASSIGNED:
            stale = np.where(
                (best_relay == relay) & (best_mode == cfg.MODE_RM) & (best_rate > 0)
            )
            for kk in np.unique(stale[1]):
                _fill_column(net, int(kk), committed, best_rate, best_mode,
                             best_relay, assignment=assignment, allowed=allowed,
                             keep_assigned=keep)

        # step 5: extra interference on CUE k changes everyone else's options
        _fill_column(net, int(k), committed, best_rate, best_mode, best_relay,
                     assignment=assignment, allowed=allowed, keep_assigned=keep)

        # step 6: forbid entries that would break CUE k's QoS floor
        check = [other for other in range(M) if best_rate[other, k] > 0
                 and (multi or not assignment.is_assigned(other))]
        if exact and check:
            rates = net.cue_rates_if_added(
                int(k), committed,
                [(o, int(best_mode[o, k]),
                  int(best_relay[o, k]) if best_mode[o, k] == cfg.MODE_RM else UNASSIGNED)
                 for o in check], cache=qcache)
            for o, r in zip(check, rates):
                if r < rmin_eff:
                    best_rate[o, k] = 0.0
        else:
            for other in check:
                if _cue_after(net, committed, int(other), int(best_mode[other, k]),
                              int(best_relay[other, k]), int(k), exact) < rmin_eff:
                    best_rate[other, k] = 0.0

        # Under one-CUE-per-pair, an assigned pair must never be picked again.
        # Under multi-CUE reuse it may be, but never on a CUE it already holds.
        if multi:
            for (p, _, _, kk) in committed:
                best_rate[p, kk] = 0.0
        else:
            for (p, _, _, _) in committed:
                best_rate[p, :] = 0.0

    return assignment


def _cue_after(net, committed, m, mode, relay, k, exact, cache=None):
    """CUE k's estimated rate if pair m is added on k. `exact` evaluates the
    full allocation list including m's new allocation (so m's power split is
    applied, as net.evaluate() does); otherwise the legacy approximation."""
    if exact:
        r = int(relay) if mode == net.cfg.MODE_RM else UNASSIGNED
        return float(net.cue_rates_if_added(int(k), committed, [(int(m), int(mode), r)],
                                            cache=cache)[0])
    return net.cue_rate(int(k), committed, extra_pair=int(m), extra_mode=int(mode))


def _fill_column(net, k, committed, best_rate, best_mode, best_relay,
                 assignment=None, allowed=None, keep_assigned=False):
    """Recompute column k of R: the best option each unassigned pair has on CUE k.

    keep_assigned=True (consistent multi-CUE JMSRA): an already-served pair is
    NOT zeroed; it stays eligible on CUE k unless it already holds k."""
    cfg = net.cfg
    M = cfg.n_pairs
    R = net.rate_options(k, committed)          # (M, M+1)

    # MULTI-CELL: pair m may only reuse a CUE served by m's OWN cell. Without
    # this mask greedy would schedule across cell boundaries, which no gNB can
    # do unilaterally — and it would beat the federated PPO for a reason that
    # has nothing to do with the algorithm (it would simply be allowed to make
    # decisions PPO is architecturally forbidden from making). With n_cells=1
    # every pair is in the same cell as every CUE and the mask is a no-op.
    cell_of_cue = int(net.ho_cue.serving[k])
    in_cell = net.ho_src.serving == cell_of_cue

    # Mask out relays that are already serving someone else (constraint 9e)
    # and relays that are themselves assigned pairs.
    usable = R.copy()
    if allowed is not None:
        if cfg.MODE_DM not in allowed:
            usable[np.arange(M), np.arange(M)] = 0.0
        if cfg.MODE_CM not in allowed:
            usable[:, M] = 0.0
        if cfg.MODE_RM not in allowed:
            off = np.ones((M, M), dtype=bool)
            np.fill_diagonal(off, False)
            usable[:, :M] = np.where(off, 0.0, usable[:, :M])
    if assignment is not None:
        for m_prime in range(M):
            if assignment.relay_taken(m_prime):
                usable[:, m_prime] = 0.0

    held_k = set()
    if assignment is not None and keep_assigned:
        held_k = {p for (p, _, _, kk) in assignment.allocations() if kk == k}
    for m in range(M):
        if assignment is not None and (
                (not keep_assigned and assignment.is_assigned(m)) or m in held_k):
            best_rate[m, k] = 0.0
            continue
        if not in_cell[m]:
            best_rate[m, k] = 0.0
            continue
        col = int(np.argmax(usable[m]))
        best_rate[m, k] = usable[m, col]
        if col == M:
            best_mode[m, k], best_relay[m, k] = cfg.MODE_CM, UNASSIGNED
        elif col == m:
            best_mode[m, k], best_relay[m, k] = cfg.MODE_DM, UNASSIGNED
        else:
            best_mode[m, k], best_relay[m, k] = cfg.MODE_RM, col


# ==========================================================================
def _admit_first_feasible(net, assignment, m, mode, relay, cue_order, rmin_eff):
    """
    Try CUEs in the given order; commit pair m to the first one whose uplink
    still meets the QoS floor (constraint 9h) with m added. Returns True if the
    pair was admitted, False if it was left unserved.

    This is the SAME admission test every other scheme uses (same
    `effective_rmin`, same `extra_mode`). The external benchmarks differ from
    JMSRA only in HOW they pick mode and RB order -- never in whether they are
    allowed to break the CUE's rate guarantee. A benchmark that ignores (9h)
    is not a weaker method, it is solving an easier problem, and any sum-rate
    it reports is not comparable.
    """
    committed = assignment.allocations()
    for k in cue_order:
        k = int(k)
        if net.cue_rate(k, committed, extra_pair=m, extra_mode=mode) >= rmin_eff:
            assignment.set(m, mode, relay, k)
            return True
    return False


def _dm_threshold(cfg):
    """
    Separation below which the CSI-blind benchmarks call a pair "close enough
    for direct mode". Scales with the scenario instead of being a magic 40.0:
    it was written as 0.8 * max_pair_distance back when that was 50 m.

    FIX (scenario review): left hard-coded at 40.0 when max_pair_distance
    moved 50 -> 200, it would have classed only 3.9% of pairs as DM instead
    of 64%, pushing ~96% of pairs into cellular mode and turning
    `conventional` into a straw man.
    """
    return 0.8 * cfg.max_pair_distance


def _local_cues(net, m):
    """CUEs served by pair m's own cell (all CUEs when n_cells = 1)."""
    my_cell = int(net.ho_src.serving[m])
    return np.where(net.ho_cue.serving == my_cell)[0]


def distance_based(net):
    """
    Mode from geometry alone -- the paper's "Distance-based MS" benchmark.

    Mode rule (unchanged, CSI-blind): if the pair is close, use DM. If a third
    DUE sits usefully between Source and Destination, use RM. Otherwise CM.

    RB rule: geometric too. CUEs are tried in order of DECREASING distance
    from the pair's Destination (a far-away CUE interferes least with the D2D
    receiver), and the pair is admitted on the first one that keeps the CUE
    above R_min.

    FIX (Step 2 review): the previous version took the CUE NEAREST the source
    with no QoS check. That (a) ignored R_min entirely, so the figure showed
    identical curves in every R_min panel, (b) caused 15-33 CUE violations per
    epoch, and (c) piled pairs onto a CUE sitting right next to them, pinning
    the scheme at an interference floor (~38 Mbps) that no amount of CSI
    staleness could lower -- which is why it "did not fall with speed".
    """
    cfg = net.cfg
    M = cfg.n_pairs
    assignment = Assignment(M)
    rmin_eff = effective_rmin(cfg.rmin_cue_bps, cfg.qos_margin)
    direct_d = np.linalg.norm(net.src_pos - net.dst_pos, axis=1)
    src_to_src = np.linalg.norm(
        net.src_pos[:, None, :] - net.src_pos[None, :, :], axis=-1
    )
    src_to_dst = np.linalg.norm(
        net.src_pos[:, None, :] - net.dst_pos[None, :, :], axis=-1
    )
    cue_to_dst = np.linalg.norm(
        net.dst_pos[:, None, :] - net.cue_pos[None, :, :], axis=-1
    )                                                         # (M, K)

    for m in range(M):
        local = _local_cues(net, m)
        if local.size == 0:
            continue
        cue_order = local[np.argsort(-cue_to_dst[m, local])]   # farthest first

        if direct_d[m] < _dm_threshold(cfg):
            mode, relay = cfg.MODE_DM, UNASSIGNED
        else:
            hop_cost = np.maximum(src_to_src[m], src_to_dst[:, m])
            hop_cost[m] = np.inf
            mode, relay = cfg.MODE_CM, UNASSIGNED
            for cand in np.argsort(hop_cost):
                cand = int(cand)
                if hop_cost[cand] >= direct_d[m]:
                    break
                if not assignment.relay_taken(cand):
                    mode, relay = cfg.MODE_RM, cand
                    break
        _admit_first_feasible(net, assignment, m, mode, relay, cue_order, rmin_eff)
    return assignment


def conventional(net):
    """
    "Conventional MS": only DM and CM, decided by a distance threshold.

    RB rule: CUEs tried in random order; the pair is admitted on the first one
    that keeps the CUE above R_min.

    FIX (Step 2 review): the previous version picked one random CUE and never
    checked R_min, so its curves were identical in every R_min panel and it
    caused 15-50 CUE violations per epoch. See `_admit_first_feasible`.
    """
    cfg = net.cfg
    assignment = Assignment(cfg.n_pairs)
    rmin_eff = effective_rmin(cfg.rmin_cue_bps, cfg.qos_margin)
    direct_d = np.linalg.norm(net.src_pos - net.dst_pos, axis=1)
    for m in range(cfg.n_pairs):
        local = _local_cues(net, m)
        if local.size == 0:
            continue
        mode = cfg.MODE_DM if direct_d[m] < _dm_threshold(cfg) else cfg.MODE_CM
        cue_order = net.rng.permutation(local)
        _admit_first_feasible(net, assignment, m, mode, UNASSIGNED, cue_order, rmin_eff)
    return assignment


def jmsra_plus(net):
    """
    Greedy JMSRA + a second admission pass: a FAIR multi-cell baseline.

    JMSRA was designed for a single cell. Its loop ends when its rate matrix
    holds no positive entry, which in a multi-cell cluster leaves pairs
    unserved that a later pass can still admit -- measured at M=60, K=20 over
    7 cells, greedy served 29-42 of 60 pairs and a second pass admitted 4-6
    more with zero or one extra violation.

    Beating plain JMSRA outside the setting it was designed for proves little.
    This variant is the honest benchmark: same algorithm, same QoS admission
    test, plus the obvious repair. Report learned schemes against BOTH.
    """
    cfg = net.cfg
    assignment = greedy_jmsra(net)
    controller = DeterministicController(cfg)
    served = set(assignment.as_dict().keys())
    for m in range(cfg.n_pairs):
        if m in served:
            continue
        out = controller.fallback(net, assignment, m)
        if out["feasible"]:
            assignment.set(m, out["mode"], out["relay"], out["cue"])
    return assignment


def random_scheme(net):
    """Uniformly random mode/relay/CUE. The floor any method must beat."""
    cfg = net.cfg
    assignment = Assignment(cfg.n_pairs)
    for m in range(cfg.n_pairs):
        mode = int(net.rng.integers(cfg.n_modes))
        relay = UNASSIGNED
        if mode == cfg.MODE_RM:
            cand = [j for j in range(cfg.n_pairs)
                    if j != m and not assignment.relay_taken(j)]
            if cand:
                relay = int(net.rng.choice(cand))
            else:
                mode = cfg.MODE_DM
        assignment.set(m, mode, relay, int(net.rng.integers(cfg.n_cues)))
    return assignment


# ==========================================================================
# The three extra schemes Figs. 5-8 of the paper compare against. These are
# ABLATIONS of the proposal, not weaker external methods: each one removes a
# single ingredient so the figure can attribute the gain to that ingredient.
# ==========================================================================

def proposed_ms(net):
    """
    "Proposed MS" (Figs. 5-7): mode/relay selection exactly as in JMSRA, but
    the CUE whose RBs get reused is chosen AT RANDOM instead of optimised.

    Isolates the contribution of resource allocation: the gap between this and
    full JMSRA is precisely what the RB-selection step buys you.
    """
    cfg = net.cfg
    assignment = Assignment(cfg.n_pairs)
    rmin_eff = effective_rmin(cfg.rmin_cue_bps, cfg.qos_margin)
    order = net.rng.permutation(cfg.n_pairs)
    for m in order:
        m = int(m)
        my_cell = int(net.ho_src.serving[m])
        local = np.where(net.ho_cue.serving == my_cell)[0]
        if local.size == 0:
            continue
        k = int(net.rng.choice(local))               # RANDOM RB choice
        committed = assignment.allocations()
        row = net.rate_options(k, committed)[m]
        mode, relay = _best_mode_from_row(row, m, cfg, assignment)
        if mode is None:
            continue
        if net.cue_rate(k, committed, extra_pair=m, extra_mode=mode) < rmin_eff:
            continue
        assignment.set(m, mode, relay, k)
    return assignment


def proposed_ms_ra(net):
    """
    "Proposed MS-RA" (Figs. 5-7): mode is selected FIRST, ignoring resource
    allocation; RBs are allocated afterwards to whatever mode was already
    fixed.

    Isolates the contribution of JOINTNESS. JMSRA picks mode, relay and RB
    together; this picks mode, then RB. Any gap between them is the cost of
    decomposing a joint problem into two sequential ones, which is exactly the
    claim the paper makes with this baseline.
    """
    cfg = net.cfg
    assignment = Assignment(cfg.n_pairs)
    rmin_eff = effective_rmin(cfg.rmin_cue_bps, cfg.qos_margin)

    # --- stage 1: pick a mode per pair, interference-free (no RB context) ---
    chosen = {}
    for m in range(cfg.n_pairs):
        my_cell = int(net.ho_src.serving[m])
        local = np.where(net.ho_cue.serving == my_cell)[0]
        if local.size == 0:
            continue
        probe = net.rate_options(int(local[0]), {})[m]
        mode, relay = _best_mode_from_row(probe, m, cfg, assignment)
        if mode is not None:
            chosen[m] = (mode, relay)

    # --- stage 2: now allocate RBs to those already-fixed modes ---
    for m, (mode, relay) in chosen.items():
        my_cell = int(net.ho_src.serving[m])
        local = np.where(net.ho_cue.serving == my_cell)[0]
        best_k, best_rate = None, 0.0
        for k in local:
            k = int(k)
            committed = assignment.allocations()
            if net.cue_rate(k, committed, extra_pair=m, extra_mode=mode) < rmin_eff:
                continue
            row = net.rate_options(k, committed)[m]
            rate = row[m] if mode == cfg.MODE_DM else (
                row[cfg.n_pairs] if mode == cfg.MODE_CM else
                (row[relay] if relay != UNASSIGNED else 0.0))
            if rate > best_rate:
                best_k, best_rate = k, float(rate)
        if best_k is not None:
            assignment.set(m, mode, relay, best_k)
    return assignment


def wo_relaying(net):
    """
    "w/o Relaying" (Figs. 8-11): joint mode selection and resource allocation,
    but ONLY direct and cellular modes — no relay mode at all.

    Isolates the contribution of relaying. This is the strongest of the three
    external benchmarks in the paper and the one that runs closest to JMSRA,
    so it is the one worth watching.
    """
    return greedy_jmsra(net, allowed_modes=(net.cfg.MODE_DM, net.cfg.MODE_CM))


def _best_mode_from_row(row, m, cfg, assignment):
    """Pick the best legal (mode, relay) from one row of a rate matrix."""
    M = cfg.n_pairs
    cand = row[:M].copy()
    cand[m] = 0.0
    for j in range(M):
        if assignment.relay_taken(j) or assignment.is_assigned(j):
            cand[j] = 0.0
    best_relay = int(np.argmax(cand)) if np.any(cand > 0) else UNASSIGNED
    options = [(float(row[m]), cfg.MODE_DM, UNASSIGNED),
               (float(row[M]), cfg.MODE_CM, UNASSIGNED)]
    if best_relay != UNASSIGNED:
        options.append((float(cand[best_relay]), cfg.MODE_RM, best_relay))
    rate, mode, relay = max(options)
    if rate <= 0.0:
        return None, UNASSIGNED
    return mode, relay


def jmsra_literal(net):
    """Algorithm 1 exactly as printed (one CUE per pair). See greedy_jmsra."""
    return greedy_jmsra(net, variant="literal")


def jmsra_legacy(net):
    """Pre-v2 JMSRA, kept only to reproduce the old thesis numbers."""
    return greedy_jmsra(net, variant="legacy")


BASELINES = {
    "greedy_jmsra": greedy_jmsra,
    "jmsra_literal": jmsra_literal,
    "jmsra_legacy": jmsra_legacy,
    "jmsra_plus": jmsra_plus,
    "proposed_ms": proposed_ms,
    "proposed_ms_ra": proposed_ms_ra,
    "wo_relaying": wo_relaying,
    "distance_based": distance_based,
    "conventional": conventional,
    "random": random_scheme,
}

# Figures 5-7 compare the proposal against its own ablations; Figs. 8-11
# compare it against external schemes. Keeping these lists here means
# make_figures.py never has to hardcode scheme names.
ABLATION_SCHEMES = ["greedy_jmsra", "jmsra_plus", "proposed_ms", "proposed_ms_ra"]
EXTERNAL_SCHEMES = ["greedy_jmsra", "jmsra_plus", "wo_relaying", "distance_based", "conventional"]
