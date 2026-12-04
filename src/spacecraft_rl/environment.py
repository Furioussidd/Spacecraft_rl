"""Gymnasium adapter around the continuous spacecraft simulation."""

import gymnasium as gym
from gymnasium import spaces
import numpy as np
from scipy.integrate import solve_ivp

from .config import EnvironmentConfig
from .controllers import make_control
from .dynamics import augmented_derivative, cwh_matrices
from .rewards import rendezvous_error, terminal_reward


class SpacecraftEnv(gym.Env):
    metadata = {"render_modes": []}
    MODES = {"lqr", "clf", "rl_lqr", "rl_clf", "rl_only"}

    def __init__(self, config=None, mode="rl_lqr"):
        super().__init__()
        if mode not in self.MODES:
            raise ValueError(f"mode must be one of {sorted(self.MODES)}")
        self.config = config or EnvironmentConfig()
        self.mode = mode
        self.A, self.B = cwh_matrices(self.config.mean_motion)
        parameter_dim = 11 if self.config.learn_auxiliary_parameters else 9
        action_dim = 4 if mode == "rl_only" else parameter_dim if mode.startswith("rl_") else 1
        observation_dim = 7 if self.config.observation_mode == "paper7" else 9
        self.action_space = spaces.Box(-1.0, 1.0, shape=(action_dim,), dtype=np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf,
                                            shape=(observation_dim,), dtype=np.float32)
        self._ended = True

    def _observation(self):
        scaled = np.r_[self.state[:6] / np.asarray(self.config.state_scale),
                       self.state[6] / self.config.initial_mass_kg]
        if self.config.observation_mode == "markov9":
            scaled = np.r_[scaled,
                           max(0.0, 1 - self.time_s / self.horizon_s),
                           np.log1p(self.best_error / 100.0)]
        return scaled.astype(np.float32)

    def _info(self, reason=None):
        return {"state_si": self.state[:6].copy(), "mass_kg": float(self.state[6]),
                "delta_v_m_s": float(self.state[7]), "time_s": self.time_s,
                "time_revolutions": self.time_s / self.config.orbit_period_s,
                "distance_m": float(np.linalg.norm(self.state[:3])),
                "speed_m_s": float(np.linalg.norm(self.state[3:6])),
                "rendezvous_error": rendezvous_error(self.state[:6], self.config),
                "best_error": self.best_error, "success": reason == "success",
                "termination_reason": reason}

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        x = np.asarray(options.get("state_si", self.config.initial_state), dtype=float).copy()
        if x.shape != (6,) or not np.all(np.isfinite(x)):
            raise ValueError("reset state_si must contain six finite SI values")
        if "state_si" not in options and options.get("randomize", True):
            spread = np.asarray(self.config.position_spread_m)
            x[:3] += self.np_random.uniform(-spread, spread)
        self.state = np.r_[x, self.config.initial_mass_kg, 0.0]
        self.time_s = 0.0
        self.horizon_s = self.config.max_revolutions * self.config.orbit_period_s
        self.best_error = rendezvous_error(x, self.config)
        self._clf_sample_count = 0
        self._clf_infeasible_count = 0
        self._clf_violation_count = 0
        self.last_segment = {"times_s": np.array([0.0]), "states": self.state[:, None].copy(),
                             "clf_residuals": np.array([np.nan])}
        self._ended = False
        return self._observation(), self._info()

    def step(self, action):
        if self._ended:
            raise RuntimeError("Call reset() before stepping a new or completed episode")
        action = np.asarray(action, dtype=float)
        if action.shape != self.action_space.shape or not np.all(np.isfinite(action)):
            raise ValueError(f"action must have shape {self.action_space.shape} and finite values")
        clipped = np.clip(action, -1.0, 1.0)
        law = make_control(self.mode, clipped, self.config, self.A, self.B)
        interval_revolutions = (self.config.rl_only_interval_revolutions
                                if self.mode == "rl_only"
                                else self.config.control_interval_revolutions)
        end_time = min(self.horizon_s, self.time_s
                       + interval_revolutions * self.config.orbit_period_s)

        evaluations = 0

        def rhs(t, state):
            nonlocal evaluations
            evaluations += 1
            if evaluations > self.config.integration_max_evaluations:
                raise RuntimeError("Integration exceeded its evaluation budget. Inspect controller "
                                   "switching, action scales, and direction regularization.")
            u = law.acceleration(state[:6], state[6])
            return augmented_derivative(state, u, self.config, self.A, self.B)

        def docking(t, state):
            return rendezvous_error(state[:6], self.config) - 1.0

        def mass_floor(t, state):
            return state[6] - self.config.minimum_mass_kg

        docking.terminal, docking.direction = True, -1
        mass_floor.terminal, mass_floor.direction = True, -1
        if self.best_error <= 1.0:
            samples = self.state[:, None]
            sample_times = np.array([self.time_s])
            reason = "success"
        else:
            solution = solve_ivp(rhs, (self.time_s, end_time), self.state,
                                 method="RK45", rtol=self.config.rtol, atol=self.config.atol,
                                 max_step=self.config.orbit_period_s
                                 / self.config.integration_steps_per_orbit,
                                 events=(docking, mass_floor))
            if not solution.success or not np.all(np.isfinite(solution.y)):
                raise RuntimeError(f"Spacecraft integration failed: {solution.message}")
            samples = solution.y
            sample_times = solution.t
            self.state = samples[:, -1].copy()
            self.time_s = float(solution.t[-1])
            reason = ("success" if len(solution.t_events[0]) else
                      "mass_floor" if len(solution.t_events[1]) else
                      "horizon" if self.time_s >= self.horizon_s - 1e-8 else None)
        errors = [rendezvous_error(s[:6], self.config) for s in samples.T]
        self.best_error = min(self.best_error, min(errors))
        self._ended = reason is not None
        reward = (terminal_reward(reason == "success", self.time_s / self.config.orbit_period_s,
                                  self.state[7], self.best_error, self.config)
                  if self._ended else 0.0)
        info = self._info(reason)
        info["integrator_evaluations"] = evaluations
        info["action_clipped"] = bool(np.any(action != clipped))
        residuals = np.full(samples.shape[1], np.nan)
        diagnostics = []
        if law.P is not None:
            diagnostics = [law.diagnostics(s[:6], s[6]) for s in samples.T]
            info.update(diagnostics[-1])
            info["clf_violation_sample_fraction"] = float(np.mean(
                [not d["clf_condition_satisfied"] for d in diagnostics]))
            info["max_clf_residual_frozen_P"] = max(d["clf_residual_frozen_P"] for d in diagnostics)
            residuals = np.array([d["clf_residual_frozen_P"] for d in diagnostics])
            info["clf_infeasible_sample_fraction"] = float(np.mean(
                [not d["clf_feasible"] for d in diagnostics]))
            info["max_clf_min_residual_frozen_P"] = max(d["clf_min_residual_frozen_P"] for d in diagnostics)
            if self.mode in {"clf", "rl_clf"}:
                self._clf_sample_count += len(diagnostics)
                self._clf_infeasible_count += sum(not d["clf_feasible"] for d in diagnostics)
                self._clf_violation_count += sum(not d["clf_condition_satisfied"] for d in diagnostics)
                info["episode_clf_infeasible_sample_fraction"] = self._clf_infeasible_count / self._clf_sample_count
                info["episode_clf_violation_sample_fraction"] = self._clf_violation_count / self._clf_sample_count
        self.last_segment = {"times_s": sample_times.copy(), "states": samples.copy(),
                             "clf_residuals": residuals, "diagnostics": diagnostics}
        # The horizon is part of this task: it ends with a terminal failure reward.
        # See README for the partial-observation issue with the paper's 7 inputs.
        return self._observation(), reward, self._ended, False, info
