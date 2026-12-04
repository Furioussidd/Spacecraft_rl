"""Evaluate a saved policy or a fixed baseline on repeatable initial states."""

import argparse
import json
from pathlib import Path
import numpy as np

from .environment import SpacecraftEnv
from .experiments import load_policy_for_evaluation, load_settings, new_output_directory, plot_trajectory, rollout, saved_environment, save_json, write_csv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--run", help="Run directory containing model.zip and settings.json")
    group.add_argument("--controller", choices=["lqr", "clf"])
    parser.add_argument("--config", help="Environment configuration, only for a fixed baseline")
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--seed", type=int, default=10000)
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be positive")
    if args.run and args.config:
        parser.error("Saved models use their saved environment configuration; omit --config")
    if args.run:
        run = Path(args.run)
        settings = json.loads((run / "settings.json").read_text(encoding="utf-8"))
        config = saved_environment(settings["environment"])
        mode = settings["mode"]
        model = load_policy_for_evaluation(run / "model")
        policy = lambda obs: model.predict(obs, deterministic=True)[0]
    else:
        config, _ = load_settings(args.config)
        mode = args.controller
        policy = lambda obs: np.zeros(1, dtype=np.float32)
    env = SpacecraftEnv(config, mode)
    output = new_output_directory("results", f"evaluation_{mode}")
    metrics = []
    for i in range(args.episodes):
        records, episode_metrics = rollout(env, policy, seed=args.seed + i)
        metrics.append(episode_metrics)
        if i == 0:
            write_csv(output / "trajectory.csv", records)
            plot_trajectory(records, output / "trajectory.png", config, f"{mode}: deterministic evaluation")
    successes = [m for m in metrics if m["success"]]
    summary = dict(episodes=args.episodes, successes=len(successes),
                   success_rate=len(successes) / args.episodes,
                   mean_time_revolutions_success=(float(np.mean([m["time_revolutions"] for m in successes]))
                                                  if successes else None),
                   mean_delta_v_m_s_success=(float(np.mean([m["delta_v_m_s"] for m in successes]))
                                            if successes else None))
    write_csv(output / "episodes.csv", metrics)
    save_json(output / "summary.json", summary)
    save_json(output / "environment.json", config.to_dict())
    print(json.dumps(summary, indent=2))
    print(f"Saved: {output.resolve()}")
    env.close()


if __name__ == "__main__":
    main()
