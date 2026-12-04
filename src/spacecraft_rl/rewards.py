"""Terminal reward equations (31)-(32), with explicit numerical safeguards."""

import numpy as np


def rendezvous_error(x, config):
    return float(np.sum(np.asarray(x[:3])**2) / config.position_tolerance_m**2
                 + np.sum(np.asarray(x[3:6])**2) / config.velocity_tolerance_m_s**2)


def terminal_reward(success, elapsed_revolutions, delta_v_m_s, best_error, config):
    if success:
        if config.objective == "time":
            return float(config.max_revolutions - elapsed_revolutions)
        # Avoid division by zero for an already-docked or entirely ballistic case.
        return float(100.0 / max(delta_v_m_s, 1e-6))
    # Taking log to mean natural logarithm is an explicit reconstruction choice.
    return float(-10.0 * np.log1p(max(best_error, 0.0) / 100.0))

