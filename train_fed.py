"""
train_fed.py — train ONE federated PPO model, once.

    python train_fed.py --cells 7 --timesteps 400000 --rounds 20

That single model is then evaluated zero-shot at every sweep point of every
figure by run_sweeps.py. It is NOT retrained per figure: there are ~550 sweep
points across the seven figures, and "one policy generalises across M, K,
speed and R_min" is both cheaper and a stronger claim than "we trained a
specialist for every configuration."

TRAINING CONFIGURATION
`sweeps.TRAIN_REFERENCE` (M=60, K=20, v=10 m/s, R_min=10 Mbps) sits in the
middle of every sweep range on purpose. Training at any figure's endpoint
would hand that figure a home-field advantage and make the zero-shot claim
much weaker.

WHAT GOOD TRAINING LOOKS LIKE
Watch `mean_sum_rate` rise and `mean_viol` stay low ACROSS ROUNDS. If sum rate
climbs while violations climb too, the policy is buying rate with QoS — the
exact failure the deficit-scaled penalty in reward.py was written to prevent,
so that would mean a regression rather than progress.
"""

import argparse

from config import SimConfig, paper_config
from dataclasses import replace

from sweeps import TRAIN_REFERENCE


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cells", type=int, default=7, choices=[1, 7])
    p.add_argument("--timesteps", type=int, default=400_000)
    p.add_argument("--rounds", type=int, default=20,
                   help="federated aggregation rounds; more = tighter sync, "
                        "less per-cell specialisation between merges")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--unweighted", action="store_true",
                   help="plain mean instead of experience-weighted FedAvg")
    p.add_argument("--out", type=str, default="results/fed_ppo")
    p.add_argument("--paper-env", action="store_true", dest="paper_env",
                   help="use the reference paper's Table III environment "
                        "(single cell, uniform pair placement, 43 dBm gNB, "
                        "3 dB shadowing, max-power transmission)")
    p.add_argument("--joint", action="store_true",
                   help="train the JOINT agent (mode + relay + resource block) "
                        "instead of the mode-only agent")
    p.add_argument("--randomize-qos", action="store_true", dest="randomize_qos",
                   help="TARGETED randomisation: each training episode draws "
                        "R_min from {5,10,15} and K from {10,20,40}, keeping M "
                        "and speed at the training reference. The first joint "
                        "agent, trained at R_min=10 only, reached 92-108%% of "
                        "greedy at R_min=5 but 54-86%% at R_min=15, where it did "
                        "WORSE than always-take-the-best-candidate -- it had "
                        "never seen a tight constraint. Broad randomisation "
                        "over every parameter hurt the earlier mode-only agent, "
                        "so only the parameters where it fails are varied.")
    p.add_argument("--v3-recipe", action="store_true", dest="v3_recipe",
                   help="reproduce the TRAINING setup of joint_v3: fixed pair "
                        "serving order and a fixed 8-CUE probe. v3 was trained "
                        "before best-option-first ordering and K-scaled probing "
                        "existed; both are evaluation-time settings, applied "
                        "identically to every model at evaluation. Use this to "
                        "train additional seeds of the SAME method as v3.")
    p.add_argument("--randomize", action="store_true",
                   help="draw a fresh operating point (M, K, speed, R_min) for "
                        "every TRAINING episode instead of training at the "
                        "single TRAIN_REFERENCE point. Needed for a model that "
                        "is evaluated zero-shot across the whole sweep range.")
    args = p.parse_args()

    cfg = SimConfig(n_cells=args.cells, n_steps=args.epochs,
                    seed=args.seed, **TRAIN_REFERENCE)
    if args.paper_env:
        if args.cells != 1:
            raise SystemExit("--paper-env is a SINGLE-cell setting; pass --cells 1")
        cfg = paper_config(n_steps=args.epochs, seed=args.seed, **TRAIN_REFERENCE)
        print("Reference-paper environment (Table III): uniform pair placement, "
              "43 dBm gNB, 3 dB shadowing, max-power transmission")

    print(f"Federated PPO: {cfg.n_cells} cells, "
          f"M={cfg.n_pairs}, K={cfg.n_cues}, v={cfg.ue_speed} m/s, "
          f"R_min={cfg.rmin_cue_mbps} Mbps")
    print(f"{args.timesteps} total timesteps over {args.rounds} FedAvg rounds\n")

    from fed_ppo import FederatedPPO
    if args.joint:
        cfg = replace(cfg, joint_agent=True)
        print("JOINT agent: action = one of %d candidate (mode, relay, RB) "
              "triples, or DEFER" % cfg.n_candidates)
    if args.randomize_qos:
        cfg = replace(cfg, randomize_train=True,
                      train_pairs=(cfg.n_pairs,),
                      train_speeds=(cfg.ue_speed,),
                      train_cues=(10, 20, 40),
                      train_rmin=(5.0, 10.0, 15.0))
        print("Targeted randomisation: R_min in %s, K in %s (M=%d, v=%.0f fixed)"
              % (cfg.train_rmin, cfg.train_cues, cfg.n_pairs, cfg.ue_speed))
    if args.randomize:
        cfg = replace(cfg, randomize_train=True)
        print("Domain randomisation ON: M in %s, K in %s, v in %s, R_min in %s"
              % (cfg.train_pairs, cfg.train_cues, cfg.train_speeds, cfg.train_rmin))
    if args.v3_recipe:
        cfg = replace(cfg, greedy_pair_order=False, cue_probe_frac=0.0)
        print("v3 training recipe: fixed serving order, 8-CUE probe "
              "(evaluation still uses the defaults)")
    fed = FederatedPPO(cfg, seed=args.seed, verbose=1)
    fed.learn(total_timesteps=args.timesteps, rounds=args.rounds,
              weighted=not args.unweighted)
    path = fed.save(args.out)

    print(f"\nSaved global model to {path}")
    print(f"Now run:  python run_sweeps.py --cells {args.cells} "
          f"--model {args.out} --tag {args.cells}cell_ppo")


if __name__ == "__main__":
    main()
