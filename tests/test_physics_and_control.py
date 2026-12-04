from dataclasses import replace
import numpy as np
from numpy.testing import assert_allclose
from scipy.integrate import solve_ivp
from scipy.linalg import expm

from spacecraft_rl.config import EnvironmentConfig
from spacecraft_rl.controllers import ControlLaw, make_control, project_clf_control
from spacecraft_rl.dynamics import augmented_derivative, cwh_matrices


def test_unforced_cwh_matches_matrix_exponential():
    config = EnvironmentConfig()
    A, B = cwh_matrices(config.mean_motion)
    x0 = np.asarray(config.initial_state)
    y0 = np.r_[x0, config.initial_mass_kg, 0.0]
    solution = solve_ivp(lambda t, y: augmented_derivative(y, np.zeros(3), config, A, B),
                         (0, 1000), y0, rtol=1e-10, atol=1e-12)
    assert_allclose(solution.y[:6, -1], expm(A * 1000) @ x0, rtol=1e-8, atol=1e-8)
    assert_allclose(solution.y[6:, -1], [config.initial_mass_kg, 0])


def test_lqr_and_lyapunov_equation_residual():
    config = EnvironmentConfig()
    A, B = cwh_matrices(config.mean_motion)
    law = make_control("lqr", np.zeros(1), config, A, B)
    closed_loop = A - B @ law.K
    Q = np.diag(1 / np.asarray(config.state_scale)**2)
    residual = closed_loop.T @ law.P + law.P @ closed_loop + Q
    assert np.linalg.norm(residual) / np.linalg.norm(Q) < 1e-7
    assert np.max(np.linalg.eigvals(closed_loop).real) < 0
    assert np.min(np.linalg.eigvalsh(law.P)) > 0


def test_thrust_bounds_for_all_controllers():
    config = EnvironmentConfig()
    A, B = cwh_matrices(config.mean_motion)
    rng = np.random.default_rng(18)
    for mode, size in [("lqr", 1), ("clf", 1), ("rl_lqr", 11), ("rl_clf", 11), ("rl_only", 4)]:
        law = make_control(mode, rng.uniform(-1, 1, size), config, A, B)
        for _ in range(10):
            x = rng.normal(size=6) * np.asarray(config.state_scale)
            mass = rng.uniform(25, 30)
            assert np.linalg.norm(law.acceleration(x, mass)) <= config.thrust_n / mass * (1 + 1e-12)


def test_clf_condition_detects_insufficient_thrust():
    A = np.zeros((6, 6))
    B = np.vstack((np.zeros((3, 3)), np.eye(3)))
    x = np.array([0, 0, 0, 1, 0, 0], dtype=float)
    config = EnvironmentConfig(thrust_n=3.0)
    feasible = ControlLaw("clf", config, A, B, K=np.zeros((3, 6)), P=np.eye(6), decay=0.1)
    assert feasible.diagnostics(x, 30)["clf_condition_satisfied"]
    insufficient = ControlLaw("clf", replace(config, thrust_n=0.03), A, B,
                              K=np.zeros((3, 6)), P=np.eye(6), decay=0.1)
    assert not insufficient.diagnostics(x, 30)["clf_condition_satisfied"]
    assert np.linalg.norm(insufficient.acceleration(x, 30)) <= 0.001 * (1 + 1e-12)
    assert feasible.diagnostics(x, 30)["clf_feasible"]
    assert insufficient.diagnostics(x, 30)["clf_fallback_active"]


def test_clf_projection_keeps_reference_or_projects_onto_plane_and_ball():
    g = np.array([1., 0., 0.])
    assert_allclose(project_clf_control(np.array([-.2, .1, 0]), g, .1, 1), [-.2, .1, 0])
    assert_allclose(project_clf_control(np.array([.4, .2, 0]), g, .3, 1), [-.3, .2, 0])
    # Simply clipping the plane projection would violate x <= -0.9.
    expected = [-.9, np.sqrt(1-.9**2), 0]
    for scale in [1e-20, 1., 1e20]:
        assert_allclose(project_clf_control(np.array([.6, .8, 0]), scale*g, scale*.9, 1), expected)
    assert_allclose(project_clf_control(np.array([.6, .8, 0]), g, 2., 1), [-1, 0, 0])
    assert_allclose(project_clf_control(np.array([.6, .8, 0]), g, 1., 1), [-1, 0, 0])
    assert_allclose(project_clf_control(np.array([.6, .8, 0]), np.zeros(3), 2., 1), [.6, .8, 0])


def test_lqr_reference_clf_does_not_coast_when_reference_is_admissible():
    config = EnvironmentConfig(thrust_n=3., baseline_throttle=.5)
    A, B = -np.eye(6), np.vstack((np.zeros((3, 3)), np.eye(3)))
    K = np.hstack((np.zeros((3, 3)), np.eye(3)))
    x = np.array([0., 0., 0., 1., 0., 0.])
    filtered = ControlLaw("clf", config, A, B, K=K, P=np.eye(6), decay=.1)
    reference = ControlLaw("rl_lqr", config, A, B, K=K, throttle=filtered.throttle)
    assert_allclose(filtered.acceleration(x, 30), reference.acceleration(x, 30))
    assert np.linalg.norm(filtered.acceleration(x, 30)) > 0
    legacy = replace(filtered, config=replace(config, clf_form="minimum_effort"))
    assert_allclose(legacy.acceleration(x, 30), np.zeros(3))


def test_initial_clf_infeasibility_is_reported_separately_from_control_failure():
    config = EnvironmentConfig()
    A, B = cwh_matrices(config.mean_motion)
    law = make_control("clf", np.zeros(1), config, A, B)
    x = np.asarray(config.initial_state)
    d = law.diagnostics(x, config.initial_mass_kg)
    assert d["clf_min_residual_frozen_P"] > 0
    assert not d["clf_feasible"] and not d["clf_condition_satisfied"]
    assert d["clf_fallback_active"]
    assert_allclose(d["clf_residual_frozen_P"], d["clf_min_residual_frozen_P"], rtol=1e-12)
    assert_allclose(law.acceleration(np.zeros(6), 30), np.zeros(3))


def test_constant_thrust_mass_and_delta_v_match_rocket_equation():
    config = EnvironmentConfig()
    A, B = cwh_matrices(config.mean_motion)
    law = ControlLaw("rl_only", config, A, B, throttle=0.7, direction=np.array([1., 0., 0.]))
    initial = np.r_[np.zeros(6), config.initial_mass_kg, 0.0]
    solution = solve_ivp(lambda t, y: augmented_derivative(y, law.acceleration(y[:6], y[6]), config, A, B),
                         (0, 1000), initial, rtol=1e-10, atol=1e-12)
    mass, delta_v = solution.y[6:, -1]
    expected_mass = config.initial_mass_kg - 0.7 * config.thrust_n * 1000 / (config.isp_s * config.g0_m_s2)
    assert_allclose(mass, expected_mass, atol=1e-10)
    assert_allclose(delta_v, config.isp_s * config.g0_m_s2 * np.log(config.initial_mass_kg / mass),
                    rtol=1e-8, atol=1e-9)

