"""Simulate one baseline or random-policy episode and save a trajectory."""

import argparse
import json
import numpy as np
from .environment import SpacecraftEnv
from .experiments import load_settings, new_output_directory, plot_trajectory, rollout, save_json, write_csv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--controller", choices=sorted(SpacecraftEnv.MODES), default="lqr")
    parser.add_argument("--config")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--random-policy", action="store_true")
    parser.add_argument("--nominal", action="store_true", help="Disable initial-position randomization")
    args = parser.parse_args()
    config, _ = load_settings(args.config)
    env = SpacecraftEnv(config, args.controller)
    rng = np.random.default_rng(args.seed)
    policy = (lambda obs: rng.uniform(-1, 1, env.action_space.shape).astype(np.float32)
              if args.random_policy else np.zeros(env.action_space.shape, dtype=np.float32))
    records, metrics = rollout(env, policy, args.seed, randomize=not args.nominal)
    output = new_output_directory("results", f"demo_{args.controller}")
    write_csv(output / "trajectory.csv", records)
    save_json(output / "metrics.json", metrics)
    save_json(output / "environment.json", config.to_dict())
    label = "baseline" if args.controller in {"lqr", "clf"} else "untrained policy"
    plot_trajectory(records, output / "trajectory.png", config, f"{args.controller}: {label} demonstration")
    print(json.dumps(metrics, indent=2))
    print(f"Saved: {output.resolve()}")
    env.close()


if __name__ == "__main__":
    main()

