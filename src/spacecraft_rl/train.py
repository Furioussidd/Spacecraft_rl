"""Train PPO. This file can run directly from VS Code or as a Python module."""

import argparse
from importlib.metadata import version
import math
from pathlib import Path
import sys

# Let VS Code's Run Python File button use the same package imports as -m.
if __name__ == "__main__" and __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "spacecraft_rl"

# Change these settings when running this file with the play button.
PROJECT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_MODE = "rl_clf"  # Change to "rl_clf" for the CLF experiment.
DEFAULT_STEPS = 40000
DEFAULT_SEED = 2
DEFAULT_CONFIG = PROJECT_DIR / "configs" / "course_comparison.json"

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.monitor import Monitor

from .environment import SpacecraftEnv
from .experiments import load_settings, new_output_directory, save_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["rl_lqr", "rl_clf", "rl_only"], default=DEFAULT_MODE)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--steps", type=int, default=DEFAULT_STEPS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--smoke", action="store_true", help="Short wiring check; overrides rollout/epoch settings")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    config, settings = load_settings(args.config)
    if args.smoke:
        settings.update(n_steps=50, batch_size=50, n_epochs=1)
    if settings["n_steps"] % settings["batch_size"]:
        parser.error("n_steps must be divisible by batch_size in this single-environment starter")
    output = new_output_directory(PROJECT_DIR / "runs", f"{args.mode}_seed{args.seed}")
    print(f"Training {args.mode}: {args.steps} requested interactions, seed {args.seed}")
    print(f"Configuration: {args.config.resolve()}")
    print(f"Run directory: {output}")
    torch.set_num_threads(1)
    check_env(SpacecraftEnv(config, args.mode), warn=True, skip_render_check=True)
    monitor_fields = ("success", "delta_v_m_s", "time_revolutions")
    if args.mode == "rl_clf":
        monitor_fields += ("episode_clf_infeasible_sample_fraction", "episode_clf_violation_sample_fraction")
        print(f"CLF formulation: {config.clf_form}; decay {config.baseline_decay_per_s:g} /s")
    train_env = Monitor(SpacecraftEnv(config, args.mode), str(output / "train.monitor.csv"),
                        info_keywords=monitor_fields)
    eval_env = Monitor(SpacecraftEnv(config, args.mode))
    eval_env.reset(seed=10000 + args.seed)
    callback = None if args.smoke else EvalCallback(
        eval_env, best_model_save_path=str(output / "best"),
        log_path=str(output / "evaluation"), eval_freq=settings["eval_freq"],
        n_eval_episodes=settings["eval_episodes"], deterministic=True)
    policy_kwargs = dict(
        activation_fn=torch.nn.ReLU,
        net_arch=dict(pi=[settings["width"]] * settings["hidden_layers"],
                      vf=[settings["width"]] * settings["hidden_layers"]),
        log_std_init=math.log(settings["initial_std"]))
    model = PPO(
        "MlpPolicy", train_env, policy_kwargs=policy_kwargs,
        learning_rate=lambda progress: settings["learning_rate"] * progress,
        clip_range=lambda progress: settings["clip_range"] * progress,
        n_steps=settings["n_steps"], batch_size=settings["batch_size"],
        n_epochs=settings["n_epochs"], gamma=settings["gamma"],
        gae_lambda=settings["gae_lambda"], ent_coef=settings["ent_coef"],
        seed=args.seed, device="cpu", verbose=1)
    save_json(output / "settings.json", dict(
        environment=config.to_dict(), ppo=settings, mode=args.mode,
        seed=args.seed, requested_steps=args.steps, smoke_test=args.smoke,
        config_file=str(args.config.resolve()),
        versions={name: version(name) for name in
                  ["stable-baselines3", "torch", "gymnasium", "numpy", "scipy"]}))
    model.learn(total_timesteps=args.steps, callback=callback)
    model.save(output / "model")
    save_json(output / "training_summary.json", dict(actual_steps=model.num_timesteps,
                                                     smoke_test=args.smoke))
    train_env.close()
    eval_env.close()
    print(f"Saved model and run settings: {output.resolve()}")
    if args.smoke:
        print("Smoke test only: this does not establish rendezvous performance.")


if __name__ == "__main__":
    main()

