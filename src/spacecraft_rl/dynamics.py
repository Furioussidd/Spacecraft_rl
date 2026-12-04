"""Clohessy-Wiltshire-Hill dynamics, in meters and seconds."""

import numpy as np


def cwh_matrices(mean_motion):
    n = float(mean_motion)
    A = np.zeros((6, 6), dtype=float)
    A[:3, 3:] = np.eye(3)
    A[3, 0], A[3, 4] = 3 * n**2, 2 * n
    A[4, 3], A[5, 2] = -2 * n, -n**2
    B = np.vstack((np.zeros((3, 3)), np.eye(3)))
    return A, B


def augmented_derivative(state, acceleration, config, A, B):
    """Integrate [relative state(6), mass, accumulated delta-v]."""
    x, mass = state[:6], max(state[6], config.minimum_mass_kg)
    acceleration_norm = float(np.linalg.norm(acceleration))
    # Actual thrust magnitude is m*|u|, including CLF-imposed/coasting actions.
    mass_rate = -mass * acceleration_norm / (config.isp_s * config.g0_m_s2)
    return np.r_[A @ x + B @ acceleration, mass_rate, acceleration_norm]

