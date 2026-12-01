"""
config.py — every tunable number in one place.

WHY A DATACLASS AND NOT GLOBALS?
Your thesis will need to sweep parameters (speed 1..30 m/s, M = 20..160 pairs,
R_min = 5..15 Mbps) exactly like Figs. 5-11 of Nugraha et al. A frozen-ish
dataclass lets you write:

    cfg = SimConfig(n_pairs=60, ue_speed=30.0)

...and get a fully independent scenario with no hidden global state. Hidden
global state is the #1 cause of "my baseline and my RL agent secretly ran on
different environments" bugs.

All values follow Table III of:
  T. A. Nugraha, P. Mach, Z. Becvar, "Mobility-Aware Mode Selection, Relay
  Selection, and Resource Allocation for D2D Communication," IEEE TNSE, 2025.

Deviations from the paper are marked with  # SIMPLIFICATION
"""

from dataclasses import dataclass, field


@dataclass
class SimConfig:
    # ---------------- Topology ----------------
    # n_cells = 1 reproduces the paper's single-cell figures EXACTLY and is
    # your regression test that the multi-cell code did not break the physics.
    # n_cells = 7 is the hexagonal cluster (centre + first tier) that the
    # thesis contributes. Always be explicit about which one a result came
    # from — they are different networks, not different settings.
    n_cells: int = 1
    cell_radius: float = 500.0      # metres, centre-to-vertex per cell
    n_cues: int = 10                # K, cellular UEs NETWORK-WIDE (not per cell)
    n_pairs: int = 20               # M, D2D pairs NETWORK-WIDE
    # Initial max separation of Source/Dest DUE.
    #
    # WAS 50.0. At 50 m, direct mode is optimal for essentially every pair:
    # measured at M=60/K=20/v=10, "always DM" scored 205.4 Mbps against
    # greedy JMSRA's 204.9 -- i.e. NEGATIVE headroom, nothing for a mode
    # selector to learn. Federated PPO duly converged to a constant
    # always-DM policy (byte-identical output, and identical across three
    # training seeds), and relay mode was picked <4% of the time, which is
    # also why `wo_relaying` scored within ~1% of full JMSRA.
    #
    # At 200 m relay mode is selected ~27% of the time and greedy beats
    # always-DM by ~12% (12.6% at M=160/K=100), so mode selection becomes a
    # real decision with real headroom. Relay-assisted D2D only makes sense
    # when pairs can be too far apart to talk directly, which is the premise
    # of the paper this work extends.
    #
    # NOTE: this is a SCENARIO parameter. It is NOT tied to
    # `d2d_breakpoint_m`, which is a property of the propagation model --
    # see the note there before changing either.
    max_pair_distance: float = 200.0
    # D2D pairs are never placed closer than this. The path-loss model
    # 89.5 + 16 log10(d) is not valid at centimetre range, and a pair placed
    # 0.79 m apart produced an extreme outlier (bug #16).
    min_pair_distance: float = 10.0

    # ---------------- Training-time domain randomisation ----------------
    # OFF by default, so evaluation and every seeded reset behave exactly as
    # before. train_fed.py --randomize turns it on, and then each TRAINING
    # episode (an unseeded reset) draws a fresh operating point from the
    # ranges below -- the same ranges the Fig. 5-11 sweeps cover.
    #
    # WHY (bug #15): trained at the single point M=60/K=20/v=10/R_min=10, the
    # policy learned a rule for that regime only. It used relay mode 12.8% of
    # the time there and matched greedy JMSRA (89.1 vs 89.3 Mbps), but at
    # M=160/K=100 it reverted to 99% direct mode and scored exactly
    # always-DM (458.0 vs greedy's 551.6). A model evaluated zero-shot over
    # ~550 operating points has to be TRAINED over a spread of them.
    # ---------------- Joint agent (mode + relay + RB) ----------------
    # Size of the candidate shortlist the joint agent chooses from, and how
    # many CUEs are probed to build it. The action space is
    # Discrete(n_candidates + 1) -- the +1 is DEFER -- and stays that size at
    # every operating point, which is what keeps zero-shot evaluation valid.
    # Constraints (9f)/(9g): a D2D pair may reuse the RBs of MULTIPLE CUEs.
    # The reference paper allows this for JMSRA and w/o Relaying, and it is
    # why their curves stay flat as K grows (Fig. 10) while Distance-based and
    # Conventional MS decline -- the paper states those two "cannot reuse the
    # RBs assigned to more than one CUE", so they stay single-CUE here too.
    # Constraints (9f)/(9g). Safe to use: `D2DNetwork._tx_power` enforces a
    # TOTAL power budget, so a pair holding N CUEs transmits at p_due / N on
    # each rather than N x 23 dBm. Without that constraint multi-CUE reuse
    # was unphysical -- `wo_relaying` reported 380 Mbps with 35 QoS violations
    # per epoch at K=100; with it, 110 Mbps and 3.5.
    multi_cue_reuse: bool = True
    # v2: a relay DUE's power is split over every CUE it forwards on (one
    # amplifier, same rule as the source). False reproduces pre-v2 numbers.
    relay_power_split: bool = True

    joint_agent: bool = False       # set by train_fed.py --joint
    # How many times the joint agent visits each pair per epoch. >1 lets it
    # accumulate the RBs of several CUEs, matching what greedy JMSRA may do
    # under constraints (9f)/(9g). Only takes effect with multi_cue_reuse.
    # Taking another CUE is NOT free once power is split: measured at K=100,
    # always-take-the-best scored 116 / 129 / 122 / 114 / 100 Mbps at 1 / 2 /
    # 3 / 4 / 6 rounds, against greedy's 125. The optimum is interior, so when
    # to STOP is a real per-pair decision -- which is what DEFER is for, and
    # what a fixed heuristic cannot express. 3 rounds leaves room to learn it.
    n_alloc_rounds: int = 3
    # Serve pairs best-option-first at each allocation round, as greedy
    # JMSRA does. See joint_env._maybe_reorder for the measured reason.
    greedy_pair_order: bool = True
    n_candidates: int = 8
    n_cue_probe: int = 8
    cue_probe_frac: float = 0.3     # probe max(n_cue_probe, 0.3*K) CUEs

    randomize_train: bool = False
    train_pairs: tuple = (20, 40, 60, 80, 100, 120, 140, 160)
    train_cues: tuple = (10, 20, 40, 60, 80, 100)
    train_speeds: tuple = (1.0, 5.0, 10.0, 20.0, 30.0)
    train_rmin: tuple = (5.0, 10.0, 15.0)

    # ---------------- Handover (multi-cell only) ----------------
    # See handover.py. These suppress ping-pong association flips at cell
    # boundaries, and are deliberately SEPARATE from the mode-change overhead:
    # a handover is driven by geometry, a mode change by the policy. Count and
    # report them separately or neither claim is falsifiable.
    handover_hysteresis_db: float = 3.0   # candidate must beat serving by this
    handover_ttt_epochs: int = 2          # ...for this many consecutive epochs

    # ---------------- Mobility / timescales ----------------
    # See the long comment at the top of channel.py: these are TWO different
    # timescales and conflating them silently kills the mobility effect.
    # HOMOGENEOUS speed only: every user moves at exactly `ue_speed`. This is
    # what makes the x-axis of Figs. 7 and 11 ("speed = 1, 5, 10, 20, 30 m/s")
    # meaningful — there has to be one number that IS the speed of the run.
    # A heterogeneous population (each user drawing its own speed from
    # U(1,30)) is a different experiment answering a different question, and
    # cannot be plotted on those axes. Do not mix the two.
    ue_speed: float = 1.0           # m/s, random-walk speed (paper: 1..30)
    epoch_duration: float = 1.0     # s per env step (mode-decision epoch)
    csi_age: float = 5e-3           # s between CSI measurement and transmission
    n_steps: int = 100              # epochs per episode (paper: 100)

    # ---------------- Radio ----------------
    bandwidth_rb: float = 180e3     # Hz per resource block (12 x 15 kHz)
    # RBs allocated to each CUE. The reference paper divides a 20 MHz pool
    # (111 RBs of 180 kHz) among the K CUEs, which is why its Fig. 10 shows
    # Distance-based and Conventional MS DECLINING as K grows: each CUE gets
    # fewer RBs, and those schemes cannot reuse more than one CUE. A fixed
    # 10 RBs/CUE cannot reproduce that shape, and at K=100 it would imply
    # 180 MHz of spectrum. Set `n_rb_per_cue = 0` to derive it from the pool
    # (`system_bandwidth_hz`), which is what paper_config() does.
    n_rb_per_cue: int = 10
    system_bandwidth_hz: float = 20e6

    # Signalling overhead of a mode change, charged in RESOURCE BLOCKS as in
    # the paper: measurement report, mode command, mode confirmation. These
    # RBs are consumed by signalling, so they are deducted from the RBs left
    # for data whenever a pair changes mode between epochs. Applied to EVERY
    # scheme, learned or heuristic.
    rb_measrpt: int = 1
    rb_modecmd: int = 2
    rb_modecnf: int = 1
    noise_dbm_hz: float = -174.0    # thermal noise density
    tx_power_gnb_dbm: float = 30.0  # gNB downlink power (used in CM 2nd hop)

    # ---------------- Open-loop power control (3GPP TS 36.213 style) --------
    # P_tx = clip(P0 + alpha * PL,  P_min,  P_max)     [dBm]
    #
    # WHY THIS IS NOT OPTIONAL. With a fixed transmit power for everyone, a
    # D2D source that happens to sit 34 m from the gNB arrives ~27 dB stronger
    # than a CUE 223 m away that it is reusing. One interferer then wipes the
    # CUE out and constraint (9h) becomes unsatisfiable — the simulation
    # collapses to "one D2D pair per CUE, ever". That is the textbook near-far
    # problem, and every real uplink solves it with power control.
    #
    # alpha = 1.0 is full path-loss compensation: every CUE lands at the gNB
    # at P0, regardless of distance.
    p0_cue_dbm: float = -85.0       # target received power at the gNB
    alpha_cue: float = 1.0
    tx_power_cue_max_dbm: float = 23.0

    # A D2D transmitter aims for a target received power at its OWN receiver.
    # Because D2D links are short and PL_D is friendly, this comes out very
    # low (~-10 dBm for a 30 m link), which is exactly why underlay D2D is
    # viable at all: it is quiet at the base station.
    p0_due_dbm: float = -75.0       # target received power at the D2D receiver
    alpha_due: float = 1.0
    tx_power_due_max_dbm: float = 23.0
    tx_power_min_dbm: float = -40.0

    # Path-loss models, eq. (13) and (14) of the paper. Distance in km.
    #   PL_C = 128.1 + 37.6 log10(d_km)      UE <-> gNB
    #   PL_D =  89.5 + 16.0 log10(d_km)      UE <-> UE
    pl_c_intercept: float = 128.1
    pl_c_slope: float = 37.6
    pl_d_intercept: float = 89.5
    pl_d_slope: float = 16.0
    # Breakpoint for the UE-to-UE model. eq. (14)'s slope of 16 is a
    # short-range, near-free-space exponent: it is calibrated for D2D links of
    # a few tens of metres and is wildly optimistic past that. In a single
    # 600 m cell you can just about get away with it; across a 2.7 km
    # seven-cell cluster you cannot — it makes a CUE 1.4 km away arrive ~45 dB
    # above the noise floor at every D2D receiver, which collapsed the whole
    # cluster's sum rate by ~55x for a purely artefactual reason. Beyond the
    # breakpoint we switch to the cellular slope, which is the standard
    # dual-slope treatment: inside a short D2D link, the short-range model;
    # beyond it (i.e. for INTERFERENCE), the realistic one.
    #
    # DO NOT tie this to `max_pair_distance`. An earlier version of this note
    # said to set them equal, which was written when both happened to be 50.
    # This value is a property of the PROPAGATION MODEL -- eq. (14)'s slope of
    # 16 is calibrated for a few tens of metres. At 200 m it predicts 78.3 dB
    # where the cellular model gives 101.8 dB, a 23.5 dB gap, and that
    # optimism applies to INTERFERERS too. Measured: raising the breakpoint to
    # 200 alongside max_pair_distance=200 halved the sum rate (99.5 -> 50.4
    # Mbps) and collapsed the learning headroom from 12.0% to 3.6%, because
    # every interferer within 200 m became far louder. Leave it at 50.
    d2d_breakpoint_m: float = 50.0

    shadowing_std_db: float = 8.0   # log-normal slow fading
    shadow_decorr_distance: float = 50.0  # m, Gudmundson correlation distance
    carrier_freq_hz: float = 2.0e9  # for the Doppler term in fast fading

    # ---------------- QoS ----------------
    rmin_cue_mbps: float = 5.0      # R_min^k, guaranteed CUE rate (5/10/15)

    # Safety margin kept above R_min for FEASIBILITY checks. 1.0 = schedule
    # right up to the boundary (and violate constantly once CSI is stale);
    # 1.3 = keep 30% headroom. Tune it, and report the value you used.
    #
    # BUG THIS FIELD USED TO CAUSE (fixed — read this before changing it back):
    # this field was named `greedy_qos_margin` and was read ONLY by the
    # greedy baseline. The deterministic heuristic controller underneath PPO
    # (heuristic.py) had NO margin at all — it scheduled right up to the raw
    # R_min boundary. Since decisions everywhere are made on ESTIMATED CSI but
    # graded on the REALISED channel, that meant PPO's low-level controller
    # was structurally more reckless than greedy's before either policy
    # network had learned anything. It is what produced PPO matching greedy's
    # sum rate while causing 30-50% MORE QoS violations at every speed — not
    # a smarter policy, just a less careful scheduler underneath it. Both
    # `greedy_jmsra` (baselines.py) and `DeterministicController`
    # (heuristic.py) now read this ONE field via `reward.effective_rmin()`,
    # so they can never drift apart like this again.
    qos_margin: float = 1.3

    # ---------------- Signalling overhead ----------------
    # eq. (7)-(8): each mode change costs RBs. We model it as a flat RB cost.
    rb_cost_per_mode_change: float = 0.5

    # ---------------- Reproducibility ----------------
    seed: int = 0

    # ---------------- Mode encoding ----------------
    # Keep these as plain ints — Gymnasium's Discrete space speaks integers.
    MODE_DM: int = field(default=0, init=False)   # direct  Source -> Dest
    MODE_RM: int = field(default=1, init=False)   # relay   Source -> Relay -> Dest
    MODE_CM: int = field(default=2, init=False)   # cellular Source -> gNB -> Dest
    n_modes: int = field(default=3, init=False)

    # ---------------- Derived helpers ----------------
    @property
    def rbs_per_cue(self) -> int:
        """RBs each CUE owns: fixed, or the system pool divided by K when
        `n_rb_per_cue == 0` (the reference paper's model)."""
        if self.n_rb_per_cue:
            return int(self.n_rb_per_cue)
        total_rb = int(self.system_bandwidth_hz // self.bandwidth_rb)
        return max(1, total_rb // max(1, self.n_cues))

    @property
    def noise_power_watt(self) -> float:
        """Noise power over the RB group a CUE owns, in watts."""
        noise_dbm = self.noise_dbm_hz + 10.0 * _log10(
            self.bandwidth_rb * self.rbs_per_cue
        )
        return dbm_to_watt(noise_dbm)

    @property
    def rmin_cue_bps(self) -> float:
        return self.rmin_cue_mbps * 1e6

    @property
    def cluster_radius(self) -> float:
        """Radius of the disc users are scattered in. See topology.py."""
        from topology import cluster_radius
        return cluster_radius(self.n_cells, self.cell_radius)

    @property
    def greedy_qos_margin(self) -> float:
        """Deprecated alias for `qos_margin`, kept so old scripts/notebooks
        that read `cfg.greedy_qos_margin` keep working. New code should read
        `cfg.qos_margin` directly — see the long comment above that field."""
        return self.qos_margin


# --- tiny unit helpers, kept here so every module imports them from one place ---
import math
from math import sqrt as _sqrt, pi as _pi


def _log10(x: float) -> float:
    return math.log10(x)


def dbm_to_watt(dbm):
    """dBm -> watt. Works on floats and NumPy arrays."""
    return 10.0 ** ((dbm - 30.0) / 10.0)


def db_to_linear(db):
    """dB -> linear power ratio."""
    return 10.0 ** (db / 10.0)


def paper_config(**kw):
    """
    SimConfig matching Table III of Nugraha et al. (the single-cell setting in
    which greedy JMSRA was established). Use this for single-cell work:
    a comparison made here is one a reviewer can check against the published
    figures.

    Differences from this module's own defaults, and why each matters:
      max_pair_distance  the paper places DUEs uniformly with NO cap. Our cap
                         was an assumption of ours. Under uniform placement the
                         mean pair separation is ~250 m, and only then does
                         relaying pay: JMSRA beats `wo_relaying` by 26-39%,
                         reproducing the paper's Fig. 9. At a 50 m cap relaying
                         was worth ~1% and the figure did not reproduce.
      d2d_breakpoint_m   the paper uses eq. (14) at every D2D distance. The
                         dual slope exists for CROSS-CELL interference and is
                         not needed in a single cell.
      power control      the paper transmits at maximum power; alpha = 0 with a
                         high P0 reproduces that.
      gNB power,         43 dBm, 3 dB and -173 dBm/Hz per Table III.
      shadowing, noise

    Still NOT modelled, both of which favour JMSRA -- state them as
    limitations: a pair reusing the RBs of MULTIPLE CUEs, and signalling
    overhead charged in RBs (measrpt 1, modecmd 2, modecnf 1).
    """
    radius = _sqrt(600.0 * 600.0 / _pi)          # 600 m x 600 m, equal area
    base = dict(
        n_cells=1,
        cell_radius=radius,
        max_pair_distance=2 * radius,            # i.e. no effective cap
        tx_power_gnb_dbm=43.0,
        shadowing_std_db=3.0,
        noise_dbm_hz=-173.0,
        d2d_breakpoint_m=1e9,
        multi_cue_reuse=True,
        # NOTE: n_rb_per_cue stays FIXED, it is not divided from the pool.
        # The paper divides a 20 MHz pool among the K CUEs (pass
        # n_rb_per_cue=0 for that), but dividing WITHOUT multi-CUE reuse is
        # degenerate: at K=40 each CUE holds 2 RBs and cannot reach R_min on
        # its own, so no reuse is ever feasible and every scheme -- measured --
        # drops to ~0 Mbps by K=40. The paper's Fig. 10 stays flat only
        # because a pair accumulates rate over the RBs of MANY CUEs
        # (constraints 9f, 9g), which this model does not yet implement.
        # Enable n_rb_per_cue=0 once multi-CUE reuse exists.
        p0_cue_dbm=100.0, alpha_cue=0.0,
        p0_due_dbm=100.0, alpha_due=0.0,
    )
    base.update(kw)
    return SimConfig(**base)
