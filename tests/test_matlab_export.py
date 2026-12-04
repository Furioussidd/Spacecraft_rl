from dataclasses import asdict
import json
import numpy as np
from numpy.testing import assert_allclose
from scipy.io import loadmat
import torch
import pytest
from stable_baselines3 import PPO

from spacecraft_rl.config import EnvironmentConfig
from spacecraft_rl.environment import SpacecraftEnv
from spacecraft_rl.export_matlab import export_policy


@pytest.mark.parametrize("mode,observation_mode,auxiliary", [
    ("rl_lqr", "paper7", False), ("rl_clf", "markov9", False),
    ("rl_lqr", "paper7", True)])
def test_mat_export_reconstructs_deterministic_actions(tmp_path, mode, observation_mode, auxiliary):
    torch.set_num_threads(1)
    config = EnvironmentConfig(learn_auxiliary_parameters=auxiliary, observation_mode=observation_mode,
                               fixed_lqr_form="direction",
                               baseline_throttle=0.5)
    env = SpacecraftEnv(config, mode)
    model = PPO("MlpPolicy", env, n_steps=50, batch_size=50, seed=3,
                policy_kwargs=dict(activation_fn=torch.nn.ReLU,
                                   net_arch=dict(pi=[8, 8], vf=[8, 8])))
    model.save(tmp_path / "model")
    (tmp_path / "settings.json").write_text(json.dumps(dict(
        environment=asdict(config), mode=mode, smoke_test=True, requested_steps=0)))
    destination = export_policy(tmp_path, tmp_path / "actor.mat")
    bundle = loadmat(destination, simplify_cells=True)
    hidden = bundle["reference"]["observation"]
    weights, biases = bundle["actor"]["weights"], bundle["actor"]["biases"]
    for i, (weight, bias) in enumerate(zip(weights, biases)):
        hidden = hidden @ weight.T + bias
        if i < len(weights)-1:
            hidden = np.maximum(hidden, 0)
    assert_allclose(np.clip(hidden, -1, 1), bundle["reference"]["action"], atol=1e-6)
    assert bundle["reference"]["K"].shape == (3, 6, 16)
    assert bundle["trajectory_reference"]["decisions"] == 2
    assert bundle["config"]["learn_auxiliary_parameters"] == auxiliary
