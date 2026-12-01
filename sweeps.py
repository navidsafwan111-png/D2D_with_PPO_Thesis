"""
sweeps.py — one declarative spec per figure. No execution here.

WHY DECLARE THE SWEEPS INSTEAD OF WRITING SEVEN SCRIPTS
Each figure freezes some parameters and varies others. Written as seven
separate scripts, the frozen values drift apart the moment you edit one — and
a figure whose "K=10" is silently a different K from another figure's is worse
than no figure at all. Declaring them as data means `run_sweeps.py` executes
them through one code path and `make_figures.py` plots them through one code
path, so a frozen value is stated exactly once.

THE FROZEN VALUES COME FROM THE PAPER, NOT FROM CONVENIENCE
Every `fixed` dict below is transcribed from the corresponding figure caption
of Nugraha et al. If you change one, you are no longer reproducing that
figure — say so in the report rather than quietly editing it.

FIGURE MAP
  Fig 5   sum rate vs R_min          ablations   M in {20,60,120}, K=10, v=1
  Fig 6   sum rate vs M              ablations   R_min in {5,10,15}, K=10, v=1
  Fig 7   sum rate vs speed          ablations   R_min in {5,10,15}, M=160, K=100
  Fig 8   sum rate vs R_min          external    M in {20,60,120}, K=10, v=1
  Fig 9   sum rate vs M              external    R_min in {5,10,15}, K=10, v=1
  Fig 10  sum rate vs K              external    R_min in {5,10,15}, M=20, v=1
  Fig 11  sum rate vs speed          external    R_min in {5,10,15}, M=160, K=100

"ablations" = JMSRA vs Proposed MS vs Proposed MS-RA   (Figs 5-7)
"external"  = JMSRA vs w/o Relaying vs Distance-based vs Conventional (Figs 8-11)
PPO is added to every figure as the proposed method.
"""

from baselines import ABLATION_SCHEMES, EXTERNAL_SCHEMES

PPO_SCHEME = "ppo"
PPO_JOINT_SCHEME = "ppo_joint"   # mode + relay + RB agent (joint_env.py)


def _schemes(kind):
    base = ABLATION_SCHEMES if kind == "ablation" else EXTERNAL_SCHEMES
    return [PPO_SCHEME, PPO_JOINT_SCHEME] + list(base)


FIGURES = {
    # ---------------------------------------------------------------- Fig 5
    "fig5": dict(
        title="Sum rate vs minimum CUE rate (ablations)",
        xvar="rmin_cue_mbps",
        xlabel="Minimum CUE rate $R_{min}$ (Mbps)",
        xvalues=[5, 10, 15],
        panelvar="n_pairs",
        panellabel="M",
        panelvalues=[20, 60, 120],
        fixed=dict(n_cues=10, ue_speed=1.0),
        schemes=_schemes("ablation"),
    ),
    # ---------------------------------------------------------------- Fig 6
    "fig6": dict(
        title="Sum rate vs number of D2D pairs (ablations)",
        xvar="n_pairs",
        xlabel="Number of D2D pairs $M$",
        xvalues=[20, 40, 60, 80, 100, 120, 140, 160],
        panelvar="rmin_cue_mbps",
        panellabel="$R_{min}$ (Mbps)",
        panelvalues=[5, 10, 15],
        fixed=dict(n_cues=10, ue_speed=1.0),
        schemes=_schemes("ablation"),
    ),
    # ---------------------------------------------------------------- Fig 7
    "fig7": dict(
        title="Sum rate vs UE speed (ablations)",
        xvar="ue_speed",
        xlabel="UE speed (m/s)",
        xvalues=[1, 5, 10, 20, 30],
        panelvar="rmin_cue_mbps",
        panellabel="$R_{min}$ (Mbps)",
        panelvalues=[5, 10, 15],
        fixed=dict(n_pairs=160, n_cues=100),
        schemes=_schemes("ablation"),
    ),
    # ---------------------------------------------------------------- Fig 8
    "fig8": dict(
        title="Sum rate vs minimum CUE rate (vs state of the art)",
        xvar="rmin_cue_mbps",
        xlabel="Minimum CUE rate $R_{min}$ (Mbps)",
        xvalues=[5, 10, 15],
        panelvar="n_pairs",
        panellabel="M",
        panelvalues=[20, 60, 120],
        fixed=dict(n_cues=10, ue_speed=1.0),
        schemes=_schemes("external"),
    ),
    # ---------------------------------------------------------------- Fig 9
    "fig9": dict(
        title="Sum rate vs number of D2D pairs (vs state of the art)",
        xvar="n_pairs",
        xlabel="Number of D2D pairs $M$",
        xvalues=[20, 40, 60, 80, 100, 120, 140, 160],
        panelvar="rmin_cue_mbps",
        panellabel="$R_{min}$ (Mbps)",
        panelvalues=[5, 10, 15],
        fixed=dict(n_cues=10, ue_speed=1.0),
        schemes=_schemes("external"),
    ),
    # ---------------------------------------------------------------- Fig 10
    "fig10": dict(
        title="Sum rate vs number of CUEs (vs state of the art)",
        xvar="n_cues",
        xlabel="Number of CUEs $K$",
        xvalues=[10, 20, 40, 60, 80, 100],
        panelvar="rmin_cue_mbps",
        panellabel="$R_{min}$ (Mbps)",
        panelvalues=[5, 10, 15],
        fixed=dict(n_pairs=20, ue_speed=1.0),
        schemes=_schemes("external"),
    ),
    # ---------------------------------------------------------------- Fig 11
    "fig11": dict(
        title="Sum rate vs UE speed (vs state of the art)",
        xvar="ue_speed",
        xlabel="UE speed (m/s)",
        xvalues=[1, 5, 10, 20, 30],
        panelvar="rmin_cue_mbps",
        panellabel="$R_{min}$ (Mbps)",
        panelvalues=[5, 10, 15],
        fixed=dict(n_pairs=160, n_cues=100),
        schemes=_schemes("external"),
    ),
}


def iter_points(figure_key):
    """Yield (panel_value, x_value, config_overrides) for one figure."""
    spec = FIGURES[figure_key]
    for panel in spec["panelvalues"]:
        for x in spec["xvalues"]:
            overrides = dict(spec["fixed"])
            overrides[spec["panelvar"]] = panel
            overrides[spec["xvar"]] = x
            yield panel, x, overrides


def total_points(figure_keys=None):
    keys = figure_keys or list(FIGURES)
    return sum(len(FIGURES[k]["panelvalues"]) * len(FIGURES[k]["xvalues"]) for k in keys)


# Reference configuration the single federated model is TRAINED at. Chosen to
# sit in the middle of every sweep range rather than at any figure's endpoint,
# so no figure gets a home-field advantage. Evaluation everywhere else is
# zero-shot: the model is never retrained per sweep point.
TRAIN_REFERENCE = dict(n_pairs=60, n_cues=20, ue_speed=10.0, rmin_cue_mbps=10.0)
