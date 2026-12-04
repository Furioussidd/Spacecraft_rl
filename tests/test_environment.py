from dataclasses import replace
import numpy as np
from numpy.testing import assert_allclose
import pytest

from spacecraft_rl import EnvironmentConfig, SpacecraftEnv
from spacecraft_rl.rewards import terminal_reward
from spacecraft_rl.experiments import rollout


def test_seeded_reset_and_observation_options():
    env = SpacecraftEnv()
    a, info_a = env.reset(seed=8)
    b, _ = env.reset(seed=8)
    c, _ = env.reset(seed=9)
    assert_allclose(a, b)
    assert not np.array_equal(a, c)
    assert a.shape == (7,) and a.dtype == np.float32
    augmented = SpacecraftEnv(replace(env.config, observation_mode="markov9"))
    observation, _ = augmented.reset(seed=8)
    assert observation.shape == (9,)
    assert_allclose(observation[:7], a)
    assert observation[7] == 1.0
    assert np.all(np.isfinite(info_a["state_si"]))


def test_docking_event_is_detected_inside_a_policy_interval():
    config = EnvironmentConfig(velocity_tolerance_m_s=0.1)
    env = SpacecraftEnv(config, "rl_only")
    env.reset(options={"state_si": [2., 0., 0., -0.01, 0., 0.]})
    _, reward, terminated, truncated, info = env.step(np.zeros(4))
    assert terminated and not truncated and info["success"]
    assert 0 < info["time_s"] < config.rl_only_interval_revolutions * config.orbit_period_s
    assert_allclose(info["rendezvous_error"], 1.0, atol=1e-7)
    assert reward > 0


def test_task_horizon_produces_a_terminal_failure_reward():
    env = SpacecraftEnv(EnvironmentConfig(max_revolutions=0.001), "rl_only")
    env.reset(options={"randomize": False})
    _, reward, terminated, truncated, info = env.step(np.zeros(4))
    assert terminated and not truncated
    assert not info["success"] and info["termination_reason"] == "horizon"
    assert reward < 0
    with pytest.raises(RuntimeError):
        env.step(np.zeros(4))


def test_terminal_reward_objectives_and_best_approach():
    time_config = EnvironmentConfig(objective="time")
    assert terminal_reward(True, 3, 1, 0, time_config) == 7
    fuel_config = replace(time_config, objective="fuel")
    assert terminal_reward(True, 3, 2, 0, fuel_config) == 50
    assert terminal_reward(False, 10, 2, 10, time_config) > terminal_reward(False, 10, 2, 100, time_config)
    assert np.isfinite(terminal_reward(True, 0, 0, 0, fuel_config))


def test_invalid_actions_fail_and_finite_actions_are_clipped():
    env = SpacecraftEnv(EnvironmentConfig(max_revolutions=0.001), "rl_only")
    env.reset(seed=0)
    with pytest.raises(ValueError):
        env.step(np.array([np.nan, 0, 0, 0]))
    _, _, _, _, info = env.step(np.array([2., 0., 0., 0.]))
    assert info["action_clipped"]


def test_clf_trajectory_and_episode_expose_infeasibility():
    env = SpacecraftEnv(EnvironmentConfig(max_revolutions=.001), "clf")
    records, metrics = rollout(env, lambda obs: np.zeros(1), randomize=False)
    samples = [r for r in records if r["clf_feasible"] != ""]
    assert samples and not samples[0]["clf_feasible"]
    assert samples[0]["clf_fallback_active"]
    assert metrics["clf_form"] == "lqr_reference"
    assert metrics["clf_infeasible_sample_fraction"] > 0
    assert metrics["clf_violation_sample_fraction"] >= metrics["clf_infeasible_sample_fraction"]

