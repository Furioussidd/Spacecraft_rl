"""LQR feedback and a CLF filter with an explicit bounded-thrust fallback.

The CLF calculation freezes P during each policy interval. A nonpositive
frozen-P residual is not a certificate across changes in P between intervals.
"""

from dataclasses import dataclass
import numpy as np
from scipy.linalg import solve_continuous_are, solve_continuous_lyapunov


def log_scale(action, bounds):
    low, high = bounds
    return np.power(10.0, low + (np.asarray(action) + 1.0) * 0.5 * (high - low))


def solve_lqr_and_clf(A, B, Q, R):
    S = solve_continuous_are(A, B, Q, R)
    K = np.linalg.solve(R, B.T @ S)
    closed_loop = A - B @ K
    # SciPy solves A*X + X*A.T = Q; transposition gives Ac.T*P + P*Ac = -Q.
    P = solve_continuous_lyapunov(closed_loop.T, -Q)
    return K, (P + P.T) / 2


def limit_norm(vector, maximum):
    vector = np.asarray(vector, dtype=float)
    norm = float(np.linalg.norm(vector))
    return vector * min(1.0, maximum / max(norm, 1e-30))


def project_clf_control(reference, g, b, maximum):
    """Project a bounded reference onto g.u + b <= 0 and ||u|| <= maximum.

    When the halfspace misses the thrust ball, return the bounded command
    minimizing g.u + b. That fallback does not satisfy the requested decay.
    Work in unit-ball coordinates to avoid a poorly scaled numerical QP.
    """
    reference = limit_norm(reference, maximum) / maximum
    length = float(np.linalg.norm(g))
    if length == 0.0:
        return maximum * reference  # Control cannot change this derivative.
    normal = g / length
    threshold = -b / (maximum * length)
    parallel = float(normal @ reference)
    if parallel <= threshold:
        return maximum * reference
    if threshold <= -1.0:
        return -maximum * normal  # Feasible at equality; otherwise fallback.

    # Project onto the CLF plane. If outside the ball, use its boundary circle.
    tangent = reference - parallel * normal
    projected = threshold * normal + tangent
    if float(projected @ projected) <= 1.0:
        return maximum * projected
    radius = np.sqrt(max(0.0, (1.0 - threshold) * (1.0 + threshold)))
    return maximum * (threshold * normal + radius * tangent / np.linalg.norm(tangent))


@dataclass
class ControlLaw:
    mode: str
    config: object
    A: np.ndarray
    B: np.ndarray
    K: object = None
    P: object = None
    throttle: float = 1.0
    decay: float = 0.0
    direction: object = None

    def lqr_reference(self, x, maximum):
        direction = -self.K @ x
        # Fade thrust near Kx=0 to avoid discontinuous direction switching.
        epsilon = maximum * self.config.direction_regularization_fraction
        denominator = np.sqrt(float(direction @ direction) + epsilon**2)
        return self.throttle * maximum * direction / denominator

    def acceleration(self, x, mass):
        maximum = self.config.thrust_n / max(mass, self.config.minimum_mass_kg)
        if self.mode == "rl_only":
            norm = np.linalg.norm(self.direction)
            return self.throttle * maximum * self.direction / max(norm, 1e-30)
        if self.mode == "lqr" and self.config.fixed_lqr_form == "clipped":
            return limit_norm(-self.K @ x, maximum)
        if self.mode in {"lqr", "rl_lqr"}:
            return self.lqr_reference(x, maximum)
        g = 2 * self.B.T @ self.P @ x
        V = float(x @ self.P @ x)
        b = float(2 * x @ self.P @ self.A @ x + self.decay * V)
        if self.config.clf_form == "lqr_reference":
            return project_clf_control(self.lqr_reference(x, maximum), g, b, maximum)
        # Keep the original minimum-effort behavior for older saved runs.
        g_squared = float(g @ g)
        if b <= 0 or g_squared < 1e-30:
            return np.zeros(3)
        return limit_norm(-b * g / g_squared, maximum)

    def diagnostics(self, x, mass):
        if self.P is None:
            return {}
        u = self.acceleration(x, mass)
        V = float(x @ self.P @ x)
        drift = float(2 * x @ self.P @ self.A @ x)
        g = 2 * self.B.T @ self.P @ x
        maximum = self.config.thrust_n / max(mass, self.config.minimum_mass_kg)
        authority = maximum * float(np.linalg.norm(g))
        derivative = float(drift + g @ u)
        residual = derivative + self.decay * V
        minimum_residual = drift + self.decay * V - authority
        # Relative tolerance is invariant to a common scaling of Q and R.
        tolerance = 1e-8 * max(abs(drift), abs(self.decay * V), authority, np.finfo(float).tiny)
        feasible = bool(minimum_residual <= tolerance)
        return {"V_frozen_P": V, "clf_residual_frozen_P": residual,
                "clf_condition_satisfied": bool(residual <= tolerance),
                "clf_min_residual_frozen_P": minimum_residual,
                "clf_feasible": feasible,
                "clf_fallback_active": bool(self.mode in {"clf", "rl_clf"} and not feasible)}


def make_control(mode, action, config, A, B):
    if mode == "rl_only":
        return ControlLaw(mode, config, A, B, direction=action[:3],
                          throttle=float((action[3] + 1) / 2))
    scales = np.asarray(config.state_scale)
    acceleration_scale = config.thrust_n / config.initial_mass_kg
    q_multiplier = np.asarray(config.baseline_q_multipliers)
    r_multiplier = np.asarray(config.baseline_r_multipliers)
    decay, throttle = config.baseline_decay_per_s, config.baseline_throttle
    if mode.startswith("rl_"):
        q_multiplier = log_scale(action[:6], config.weight_log10_bounds)
        r_multiplier = log_scale(action[6:9], config.weight_log10_bounds)
        if config.learn_auxiliary_parameters:
            decay = float(log_scale(action[9], config.decay_log10_bounds))
            throttle = float((action[10] + 1) / 2)
    Q = np.diag(q_multiplier / scales**2)
    R = np.diag(r_multiplier / acceleration_scale**2)
    K, P = solve_lqr_and_clf(A, B, Q, R)
    return ControlLaw(mode, config, A, B, K=K, P=P, throttle=throttle,
                      decay=decay if mode in {"clf", "rl_clf"} else 0.0)

