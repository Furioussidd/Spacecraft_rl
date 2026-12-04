"""Shared experiment loading, trajectory recording, and plotting."""

import csv
from datetime import datetime
import json
from pathlib import Path
import numpy as np

from .config import EnvironmentConfig


DEFAULT_PPO = dict(hidden_layers=4, width=64, n_steps=200, batch_size=50,
                   n_epochs=10, learning_rate=3e-4, clip_range=0.2, gamma=1.0,
                   gae_lambda=0.95, ent_coef=0.0, initial_std=0.1,
                   eval_freq=2000, eval_episodes=5)


def load_policy_for_evaluation(path):
    """Load weights without unpickling training functions from another Python.

    Schedules do not affect predict(). This loader is for evaluation/export,
    not for resuming PPO training.
    """
    from stable_baselines3 import PPO
    return PPO.load(path, device="cpu", custom_objects={
        "learning_rate": 0.0, "lr_schedule": lambda _: 0.0, "clip_range": 0.2})


def load_settings(path=None):
    source = json.loads(Path(path).read_text(encoding="utf-8")) if path else {}
    environment = EnvironmentConfig(**source.get("environment", {}))
    ppo = {**DEFAULT_PPO, **source.get("ppo", {})}
    return environment, ppo


def saved_environment(values):
    """Pre-filter saved runs used minimum-effort CLF; preserve their behavior."""
    return EnvironmentConfig(**{"clf_form": "minimum_effort", **values})


def new_output_directory(parent, label):
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    path = Path(parent) / f"{stamp}_{label}"
    path.mkdir(parents=True, exist_ok=False)
    return path


def save_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path, records):
    if not records:
        raise ValueError("No records to write")
    with Path(path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def rollout(env, policy, seed=0, randomize=True):
    observation, info = env.reset(seed=seed, options={"randomize": randomize})

    def row(information, reward):
        x = information["state_si"]
        return dict(time_s=information["time_s"],
                    time_revolutions=information["time_revolutions"],
                    x_m=x[0], y_m=x[1], z_m=x[2], vx_m_s=x[3], vy_m_s=x[4], vz_m_s=x[5],
                    mass_kg=information["mass_kg"], delta_v_m_s=information["delta_v_m_s"],
                    distance_m=information["distance_m"], speed_m_s=information["speed_m_s"],
                    reward=reward,
                    V_frozen_P=information.get("V_frozen_P", ""),
                    clf_residual_frozen_P=information.get("clf_residual_frozen_P", ""),
                    clf_min_residual_frozen_P=information.get("clf_min_residual_frozen_P", ""),
                    clf_feasible=information.get("clf_feasible", ""),
                    clf_condition_satisfied=information.get("clf_condition_satisfied", ""),
                    clf_fallback_active=information.get("clf_fallback_active", ""))

    trajectory = [row(info, 0.0)]
    total_reward, violation_fractions = 0.0, []
    while True:
        action = policy(observation)
        observation, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        segment = env.last_segment
        # Retain both sides of decision boundaries: P can change there.
        first = 0 if segment["diagnostics"] else 1 if len(segment["times_s"]) > 1 else 0
        for j in range(first, len(segment["times_s"])):
            state = segment["states"][:, j]
            time_s = float(segment["times_s"][j])
            residual = segment["clf_residuals"][j]
            sample_info = {**info, "state_si": state[:6], "mass_kg": state[6],
                           "delta_v_m_s": state[7], "time_s": time_s,
                           "time_revolutions": time_s / env.config.orbit_period_s,
                           "distance_m": float(np.linalg.norm(state[:3])),
                           "speed_m_s": float(np.linalg.norm(state[3:6])),
                           "clf_residual_frozen_P": float(residual) if np.isfinite(residual) else ""}
            if segment["diagnostics"]:
                sample_info.update(segment["diagnostics"][j])
            trajectory.append(row(sample_info, reward if j == len(segment["times_s"]) - 1 else 0.0))
        if env.mode in {"clf", "rl_clf"}:
            violation_fractions.append(info.get("clf_violation_sample_fraction", 0.0))
        if terminated or truncated:
            break
    metrics = dict(seed=seed, success=info["success"],
                   termination_reason=info["termination_reason"],
                   reward=total_reward, time_revolutions=info["time_revolutions"],
                   delta_v_m_s=info["delta_v_m_s"], distance_m=info["distance_m"],
                   speed_m_s=info["speed_m_s"],
                   clf_violation_fraction_mean=(float(np.mean(violation_fractions))
                                                if violation_fractions else ""),
                   clf_form=env.config.clf_form if env.mode in {"clf", "rl_clf"} else "",
                   clf_infeasible_sample_fraction=info.get("episode_clf_infeasible_sample_fraction", ""),
                   clf_violation_sample_fraction=info.get("episode_clf_violation_sample_fraction", ""))
    return trajectory, metrics


def plot_trajectory(records, destination, config, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = [r["time_revolutions"] for r in records]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), constrained_layout=True)
    axes[0, 0].plot([r["x_m"] for r in records], [r["y_m"] for r in records])
    axes[0, 0].scatter([0], [0], marker="x", color="black", label="Target")
    axes[0, 0].set(xlabel="Relative x (m)", ylabel="Relative y (m)", title="Relative trajectory")
    axes[0, 0].legend()
    for ax, key, threshold, label in [
        (axes[0, 1], "distance_m", config.position_tolerance_m, "Position error (m)"),
        (axes[1, 0], "speed_m_s", config.velocity_tolerance_m_s, "Relative speed (m/s)")
    ]:
        ax.semilogy(t, [max(r[key], 1e-12) for r in records])
        ax.axhline(threshold, linestyle="--", color="gray", label="Individual tolerance")
        ax.set(xlabel="Time (orbital revolutions)", ylabel=label)
        ax.legend()
    axes[1, 1].plot(t, [r["delta_v_m_s"] for r in records])
    axes[1, 1].set(xlabel="Time (orbital revolutions)", ylabel="Accumulated delta-v (m/s)")
    for ax in axes.flat:
        ax.grid(alpha=0.25)
    fig.suptitle(title)
    fig.savefig(destination, dpi=150)
    plt.close(fig)

