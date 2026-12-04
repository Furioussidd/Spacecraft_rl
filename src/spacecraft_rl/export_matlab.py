"""Export a deterministic PPO actor and reference calculations for MATLAB."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
from scipy.io import savemat
import torch
from torch import nn

from .controllers import log_scale, make_control
from .dynamics import augmented_derivative
from .environment import SpacecraftEnv
from .experiments import load_policy_for_evaluation, saved_environment
from .rewards import rendezvous_error


def actor_arrays(model):
    """Only the actor's Linear/ReLU layers are needed for deterministic use."""
    weights, biases = [], []
    layers = list(model.policy.mlp_extractor.policy_net)
    if len(layers) % 2 or any(not isinstance(layer, nn.Linear if i % 2 == 0 else nn.ReLU)
                             for i, layer in enumerate(layers)):
        raise ValueError("Export supports an alternating Linear/ReLU actor only")
    for layer in [*layers[::2], model.policy.action_net]:
        if not isinstance(layer, nn.Linear):
            raise ValueError("Expected a linear action-mean layer")
        weights.append(layer.weight.detach().cpu().numpy())
        biases.append(layer.bias.detach().cpu().numpy().reshape(-1, 1))
    return weights, biases


def as_cells(arrays):
    cells = np.empty((1, len(arrays)), dtype=object)
    for i, array in enumerate(arrays):
        cells[0, i] = array
    return cells


def export_policy(run, output, checkpoint="final"):
    run, output = Path(run).resolve(), Path(output).resolve()
    settings = json.loads((run / "settings.json").read_text(encoding="utf-8"))
    summary_path = run / "training_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    config = saved_environment(settings["environment"])
    mode = settings["mode"]
    if mode not in {"rl_lqr", "rl_clf"}:
        raise ValueError("This MATLAB comparison supports rl_lqr and rl_clf")
    model_path = run / ("model.zip" if checkpoint == "final" else "best/best_model.zip")
    model = load_policy_for_evaluation(model_path)
    env = SpacecraftEnv(config, mode)
    if model.observation_space.shape != env.observation_space.shape or model.action_space.shape != env.action_space.shape:
        raise ValueError("Model dimensions do not match its saved environment settings")
    weights, biases = actor_arrays(model)

    # Same individual states can be checked without relying on MATLAB's RNG.
    rng = np.random.default_rng(17)
    states, times, best_errors, observations, actions = [], [], [], [], []
    matrices = {name: [] for name in ("Q", "R", "K", "P")}
    accelerations, derivatives = [], []
    for i in range(16):
        env.reset(seed=50000 + i)
        if i:
            env.state[:6] = rng.normal(size=6) * np.asarray(config.state_scale)
            env.state[6] = rng.uniform(0.9, 1.0) * config.initial_mass_kg
            env.time_s = rng.uniform(0, 0.8) * env.horizon_s
            env.best_error = rendezvous_error(env.state[:6], config) * 0.5
        obs = env._observation()
        action = model.predict(obs, deterministic=True)[0]
        # Decode in float64 exactly as make_control receives it from step().
        law = make_control(mode, action.astype(float), config, env.A, env.B)
        action64 = action.astype(float)
        multipliers = log_scale(action64[:9], config.weight_log10_bounds)
        q = np.diag(multipliers[:6] / np.asarray(config.state_scale)**2)
        r = np.diag(multipliers[6:] / (config.thrust_n / config.initial_mass_kg)**2)
        u = law.acceleration(env.state[:6], env.state[6])
        states.append(env.state.copy())
        times.append(env.time_s)
        best_errors.append(env.best_error)
        observations.append(obs)
        actions.append(action)
        accelerations.append(u)
        derivatives.append(augmented_derivative(env.state, u, config, env.A, env.B))
        for name, value in (("Q", q), ("R", r), ("K", law.K), ("P", law.P)):
            matrices[name].append(value)

    # Two decisions exercise re-observation and feedback inside each interval.
    observation, _ = env.reset(options={"randomize": False})
    count = 0
    for _ in range(2):
        action = model.predict(observation, deterministic=True)[0]
        observation, _, ended, _, _ = env.step(action)
        count += 1
        if ended:
            break
    reference = dict(state=np.asarray(states), time_s=np.asarray(times),
                     A=env.A, B=env.B,
                     best_error=np.asarray(best_errors), observation=np.asarray(observations),
                     action=np.asarray(actions), acceleration=np.asarray(accelerations),
                     derivative=np.asarray(derivatives),
                     **{name: np.stack(values, axis=2) for name, values in matrices.items()})
    actor = dict(weights=as_cells(weights), biases=as_cells(biases))
    payload = dict(format_version=1, actor=actor, config=asdict(config), mode=mode,
                   smoke_test=bool(settings.get("smoke_test", False)),
                   training_steps=int(summary.get("actual_steps", -1)),
                   requested_steps=int(settings.get("requested_steps", 0)),
                   source_run=str(run), checkpoint=checkpoint,
                   reference=reference,
                   trajectory_reference=dict(decisions=count, state=env.state,
                                             time_s=env.time_s))
    output.parent.mkdir(parents=True, exist_ok=True)
    savemat(output, payload, long_field_names=True, oned_as="row", do_compression=True)
    env.close()
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--output", default="matlab/exports/policy.mat")
    parser.add_argument("--checkpoint", choices=["final", "best"], default="final")
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(f"Exported: {export_policy(args.run, args.output, args.checkpoint)}")


if __name__ == "__main__":
    main()
