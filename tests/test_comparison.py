from dataclasses import replace
import numpy as np
from numpy.testing import assert_allclose
import pytest

from spacecraft_rl.config import EnvironmentConfig
from spacecraft_rl.controllers import make_control
from spacecraft_rl.dynamics import cwh_matrices
from spacecraft_rl.environment import SpacecraftEnv
from spacecraft_rl.experiments import saved_environment


@pytest.mark.parametrize("fixed,learned", [("lqr", "rl_lqr"), ("clf", "rl_clf")])
def test_equal_weights_give_equal_fixed_and_learned_controls(fixed, learned):
    config = EnvironmentConfig(fixed_lqr_form="direction", learn_auxiliary_parameters=False,
                               baseline_throttle=0.5)
    A, B = cwh_matrices(config.mean_motion)
    fixed_law = make_control(fixed, np.zeros(1), config, A, B)
    learned_law = make_control(learned, np.zeros(9), config, A, B)
    for state in [np.asarray(config.initial_state), np.ones(6), np.zeros(6)]:
        assert_allclose(fixed_law.acceleration(state, 30),
                        learned_law.acceleration(state, 30), atol=1e-14)
    assert SpacecraftEnv(config, learned).action_space.shape == (9,)


def test_fixed_weight_settings_reach_the_controller():
    config = EnvironmentConfig(baseline_q_multipliers=(2, 2, 2, 3, 3, 3),
                               baseline_r_multipliers=(4, 4, 4))
    A, B = cwh_matrices(config.mean_motion)
    fixed = make_control("clf", np.zeros(1), config, A, B)
    learned = make_control("rl_clf", np.r_[np.log10([2]*3+[3]*3+[4]*3)/2, 0, 0], config, A, B)
    assert_allclose(fixed.K, learned.K, rtol=1e-9, atol=1e-12)


def test_invalid_manual_weights_are_rejected():
    with pytest.raises(ValueError):
        replace(EnvironmentConfig(), baseline_r_multipliers=(0, 1, 1))


def test_new_clf_settings_and_old_saved_run_compatibility():
    assert EnvironmentConfig().clf_form == "lqr_reference"
    assert saved_environment({"baseline_throttle": .5}).clf_form == "minimum_effort"
    assert saved_environment({"clf_form": "lqr_reference"}).clf_form == "lqr_reference"
    with pytest.raises(ValueError):
        replace(EnvironmentConfig(), clf_form="unknown")
