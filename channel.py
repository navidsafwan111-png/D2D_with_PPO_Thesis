r"""
channel.py — Phase 1b: the core channel equations.

Reviewers will check this file line by line against eq. (13)-(14) of Nugraha
et al., so every formula names the equation it implements.

THREE MULTIPLICATIVE COMPONENTS OF CHANNEL GAIN
    g = 10^(-PL/10) * 10^(zeta/10) * |h|^2
        path loss     shadowing      fast fading

=========================================================================
THE TWO-TIMESCALE PROBLEM (read this, it is the heart of the project)
=========================================================================
The paper quotes T_RB = 0.5 ms. That is the duration of a *resource block*,
NOT the interval at which mode decisions are made or users visibly move. If
you use 0.5 ms as your simulation step, users move half a millimetre per step
and mobility does nothing. If you use 0.5 s, the Rayleigh fading is completely
decorrelated between steps at EVERY speed, so speed does nothing either.
Both choices silently destroy the phenomenon you are trying to study.

The resolution is to model the two timescales separately:

  epoch_duration (default 1 s)
      One env step = one mode-selection epoch. Users move v * epoch_duration
      metres. Because the channel coherence time at 2 GHz is ~63 ms at 1 m/s
      and ~2 ms at 30 m/s, fast fading is genuinely independent from one epoch
      to the next at all speeds. So we redraw it.

  csi_age (default 5 ms)
      The gNB decides using CSI measured a short time BEFORE transmission
      (measurement + reporting + decision latency: the measrpt/modecmd/modecnf
      exchange of Fig. 4 in the paper). During that gap the channel drifts:

          h_actual = rho * h_estimated + sqrt(1 - rho^2) * w,  w ~ CN(0,1)
          rho = J0(2 * pi * f_d * csi_age),   f_d = v * fc / c

WHY THIS IS YOUR RESEARCH OPENING
  v = 1 m/s   -> f_d ~   6.7 Hz -> rho ~ 0.999  -> CSI is trustworthy.
  v = 30 m/s  -> f_d ~ 200   Hz -> rho ~ 0.22   -> CSI is largely fiction.

The greedy JMSRA algorithm trusts its CSI completely: it picks whichever mode
looks best *right now*. At 30 m/s "right now" has already expired by the time
the mode command is confirmed, so greedy's advantage erodes — which is exactly
the degradation the paper reports in Figs. 7 and 11.

A learned policy is not forced to trust instantaneous CSI. It can learn that
relay mode via a *nearby, stable* relay beats direct mode on a *momentarily
excellent but fragile* channel. That robustness-under-stale-CSI argument is a
defensible contribution, and it is why your Phase 5 GRU-PPO (which integrates
observations over time) is more than a buzzword.

Everything here is arranged so you can test that claim: decisions are made on
`est_gain`, rates are earned on `act_gain`.
"""

import numpy as np
from scipy.special import j0

from config import db_to_linear

SPEED_OF_LIGHT = 3.0e8


# --------------------------------------------------------------------------
# Path loss
# --------------------------------------------------------------------------
def path_loss_db(distance_m, intercept, slope, min_distance_m=1.0):
    """
    Log-distance path loss:   PL = intercept + slope * log10(d_km)

    `min_distance_m` guards against d -> 0, which gives PL -> -inf and an
    infinite gain. Two users on the same spot is a real possibility in a random
    simulation; without this clamp you get NaN rewards and a PPO run that
    silently collapses two hours in.
    """
    d_km = np.maximum(distance_m, min_distance_m) / 1000.0
    return intercept + slope * np.log10(d_km)


def cellular_path_loss_db(distance_m, cfg):
    """eq. (13): PL_C = 128.1 + 37.6 log10(l_C)  — any UE to/from the gNB."""
    return path_loss_db(distance_m, cfg.pl_c_intercept, cfg.pl_c_slope)


def d2d_path_loss_db(distance_m, cfg):
    """
    Dual-slope UE-to-UE path loss.

        d <= d_break :  PL = 89.5 + 16.0 * log10(d_km)          eq. (14)
        d >  d_break :  PL = PL(d_break) + 37.6 * log10(d/d_break)

    WHY NOT JUST eq. (14) EVERYWHERE — this one cost a debugging session.
    A slope of 16 is a short-range exponent, valid for the tens-of-metres D2D
    links the paper actually models (short D2D links; the breakpoint is
    `cfg.d2d_breakpoint_m`, NOT `cfg.max_pair_distance` -- see config). Applied
    unchanged to INTERFERENCE paths it claims a transmitter 1.4 km away is
    only ~89 dB down, i.e. still ~45 dB above the noise floor. In one 600 m
    cell that exaggeration is survivable. Across a 2.7 km seven-cell cluster
    it is not: every D2D receiver drowns in phantom interference from CUEs in
    distant cells and the cluster sum rate collapses by a factor of ~55 for
    reasons that have nothing to do with any scheduler.

    Past the breakpoint we fall back to the cellular slope (37.6). This is the
    standard dual-slope treatment and it leaves genuine short D2D links —
    everything within `max_pair_distance` — governed by eq. (14) exactly as
    the paper intends. Report it as a stated deviation: the paper never
    evaluates a multi-cell layout, so the question of eq. (14)'s validity at
    kilometre range simply never arises there.
    """
    d = np.maximum(np.asarray(distance_m, dtype=float), 1.0)
    d_break = cfg.d2d_breakpoint_m
    near = cfg.pl_d_intercept + cfg.pl_d_slope * np.log10(d / 1000.0)
    pl_at_break = cfg.pl_d_intercept + cfg.pl_d_slope * np.log10(d_break / 1000.0)
    far = pl_at_break + cfg.pl_c_slope * np.log10(np.maximum(d, d_break) / d_break)
    return np.where(d <= d_break, near, far)


# --------------------------------------------------------------------------
# Fading
# --------------------------------------------------------------------------
class FadingProcess:
    """
    Shadowing (slow, spatially correlated) + Rayleigh fast fading, with an
    explicit split between the CSI the scheduler SEES and the channel that
    actually MATERIALISES.

    Attributes
    ----------
    rho : float
        CSI reliability, J0(2*pi*f_d*csi_age). 1.0 = perfect CSI, 0.0 = the
        estimate carries no information about the realised channel.
    shadow_corr : float
        Epoch-to-epoch shadowing correlation (Gudmundson). This is the piece a
        recurrent policy can learn to track.
    """

    def __init__(self, shape, cfg, rng):
        self.shape = shape
        self.cfg = cfg
        self.rng = rng
        self.rho = self._csi_correlation()
        self.shadow_corr = self._shadow_correlation()
        self.shadow_db = rng.normal(0.0, cfg.shadowing_std_db, size=shape)
        self.h_est = self._draw_complex(shape)
        self.h_act = self._degrade(self.h_est)

    # ---- correlation coefficients -------------------------------------
    def _csi_correlation(self):
        """Jakes' correlation over the CSI acquisition delay."""
        f_d = self.cfg.ue_speed * self.cfg.carrier_freq_hz / SPEED_OF_LIGHT
        return float(j0(2.0 * np.pi * f_d * self.cfg.csi_age))

    def _shadow_correlation(self):
        """Gudmundson: a = exp(-v * T_epoch / d_corr)."""
        travel = self.cfg.ue_speed * self.cfg.epoch_duration
        return float(np.exp(-travel / self.cfg.shadow_decorr_distance))

    # ---- sampling ------------------------------------------------------
    def _draw_complex(self, shape):
        """Circularly-symmetric complex Gaussian with unit average power."""
        real = self.rng.normal(0.0, np.sqrt(0.5), size=shape)
        imag = self.rng.normal(0.0, np.sqrt(0.5), size=shape)
        return real + 1j * imag

    def _degrade(self, h_est):
        """Apply CSI ageing to obtain the channel actually experienced."""
        w = self._draw_complex(self.shape)
        return self.rho * h_est + np.sqrt(max(0.0, 1.0 - self.rho ** 2)) * w

    def step(self):
        """Advance one decision epoch."""
        a = self.shadow_corr
        fresh = self.rng.normal(0.0, self.cfg.shadowing_std_db, size=self.shape)
        self.shadow_db = a * self.shadow_db + np.sqrt(max(0.0, 1.0 - a ** 2)) * fresh
        self.h_est = self._draw_complex(self.shape)
        self.h_act = self._degrade(self.h_est)

    # ---- gains ---------------------------------------------------------
    @property
    def shadow_gain(self):
        return db_to_linear(self.shadow_db)

    @property
    def est_gain(self):
        """|h_est|^2 — what the scheduler believes. Use for DECISIONS."""
        return np.abs(self.h_est) ** 2

    @property
    def act_gain(self):
        """|h_act|^2 — what really happens. Use for RATES / REWARD."""
        return np.abs(self.h_act) ** 2


def channel_gain(path_loss_db_matrix, fading: FadingProcess, actual: bool):
    """
    Combine path loss, shadowing and fading into a linear channel gain.

    actual=False -> estimated channel the scheduler optimises against.
    actual=True  -> realised channel that determines the delivered rate.
    """
    small_scale = fading.act_gain if actual else fading.est_gain
    return db_to_linear(-path_loss_db_matrix) * fading.shadow_gain * small_scale


# --------------------------------------------------------------------------
# Rate
# --------------------------------------------------------------------------
# Highest spectral efficiency of the 3GPP CQI table below (64-QAM, CQI 15).
MAX_SPECTRAL_EFFICIENCY = 5.5547      # bit/s/Hz


def shannon_rate(sinr, bandwidth_hz, max_se=None):
    """
    R = B * log2(1 + SINR), in bit/s. Optionally truncated at `max_se`
    bit/s/Hz ("truncated Shannon", 3GPP TR 36.942).

    UNCAPPED by default, deliberately. A cap at the top MCS level
    (MAX_SPECTRAL_EFFICIENCY) was tried for bug 16 and rejected: with 10 RBs a
    CUE's rate cannot then exceed 10 Mbps, so the reference paper's own
    R_min = 10 and 15 Mbps (13 and 19.5 with the QoS margin) became
    infeasible and two-thirds of training episodes served nobody. The paper's
    R_min range is only feasible with uncapped rates. The outlier that
    motivated the cap is handled at its source instead: a minimum D2D pair
    separation (`min_pair_distance`) plus independent random streams.

    SIMPLIFICATION vs the paper: Nugraha et al. map SINR -> MCS -> rate via
    eq. (5) and 3GPP tables. Shannon is smooth, which suits a policy-gradient
    method -- a step-shaped MCS reward gives PPO wide flat regions with no
    gradient signal. State this as a limitation.
    """
    se = np.log2(1.0 + np.maximum(sinr, 0.0))
    if max_se is not None:
        se = np.minimum(se, max_se)
    return bandwidth_hz * se


# 3GPP-style CQI table: (SINR threshold dB, spectral efficiency bit/s/Hz).
_MCS_TABLE = np.array([
    (-6.94, 0.1523), (-5.15, 0.2344), (-3.18, 0.3770), (-1.25, 0.6016),
    (0.76, 0.8770), (2.70, 1.1758), (4.70, 1.4766), (6.55, 1.9141),
    (8.57, 2.4063), (10.37, 2.7305), (12.30, 3.3223), (14.18, 3.9023),
    (15.89, 4.5234), (17.82, 5.1152), (19.83, 5.5547),
])


def mcs_rate(sinr, bandwidth_hz):
    """Discrete MCS-based rate — the paper's eq. (5) in spirit."""
    sinr_db = 10.0 * np.log10(np.maximum(sinr, 1e-12))
    thresholds = _MCS_TABLE[:, 0]
    efficiencies = _MCS_TABLE[:, 1]
    idx = np.searchsorted(thresholds, sinr_db, side="right") - 1
    eff = np.where(idx < 0, 0.0, efficiencies[np.clip(idx, 0, len(efficiencies) - 1)])
    return bandwidth_hz * eff
