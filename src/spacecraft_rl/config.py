"""Physical parameters and explicit choices made for this reconstruction."""

from dataclasses import asdict, dataclass
import math


@dataclass(frozen=True)
class EnvironmentConfig:
    # Table I, converted to SI units.
    mu_m3_s2: float = 3.986e14
    orbit_radius_m: float = 6_871_000.0
    thrust_n: float = 0.0025
    initial_mass_kg: float = 30.0
    isp_s: float = 3300.0
    g0_m_s2: float = 9.80665
    initial_state: tuple = (500.0, -500.0, 0.0, 1.0, -1.0, 0.0)
    position_spread_m: tuple = (40.0, 100.0, 0.0)
    position_tolerance_m: float = 1.0
    velocity_tolerance_m_s: float = 0.001
    max_revolutions: float = 10.0
    control_interval_revolutions: float = 0.25
    rl_only_interval_revolutions: float = 0.05

    # Reconstruction choices: the paper does not specify these mappings.
    state_scale: tuple = (1000.0, 1000.0, 1000.0, 1.0, 1.0, 1.0)
    weight_log10_bounds: tuple = (-2.0, 2.0)
    decay_log10_bounds: tuple = (-6.0, -2.0)  # lambda in 1/s
    baseline_decay_per_s: float = 1e-4
    baseline_q_multipliers: tuple = (1., 1., 1., 1., 1., 1.)
    baseline_r_multipliers: tuple = (1., 1., 1.)
    baseline_throttle: float = 1.0
    fixed_lqr_form: str = "clipped"  # "direction" matches the RL-LQR law
    clf_form: str = "lqr_reference"  # Or "minimum_effort" for the original law.
    learn_auxiliary_parameters: bool = True  # False: learn only the 9 Q/R entries
    observation_mode: str = "paper7"  # "markov9" adds time and best error
    objective: str = "time"  # "time" or "fuel"
    rtol: float = 1e-7
    atol: float = 1e-9
    integration_steps_per_orbit: int = 128
    integration_max_evaluations: int = 20000
    direction_regularization_fraction: float = 0.01
    minimum_mass_kg: float = 1.0

    def __post_init__(self):
        if self.objective not in {"time", "fuel"}:
            raise ValueError("objective must be time or fuel")
        if self.observation_mode not in {"paper7", "markov9"}:
            raise ValueError("observation_mode must be paper7 or markov9")
        if self.fixed_lqr_form not in {"clipped", "direction"}:
            raise ValueError("fixed_lqr_form must be clipped or direction")
        if self.clf_form not in {"lqr_reference", "minimum_effort"}:
            raise ValueError("clf_form must be lqr_reference or minimum_effort")
        if not isinstance(self.learn_auxiliary_parameters, bool):
            raise ValueError("learn_auxiliary_parameters must be a boolean")
        for values, size in ((self.baseline_q_multipliers, 6), (self.baseline_r_multipliers, 3)):
            if len(values) != size or any(not math.isfinite(v) or v <= 0 for v in values):
                raise ValueError("baseline Q/R multipliers must have positive finite entries")
        if not math.isfinite(self.baseline_throttle) or not 0 <= self.baseline_throttle <= 1:
            raise ValueError("baseline_throttle must be between 0 and 1")
        if not math.isfinite(self.baseline_decay_per_s) or self.baseline_decay_per_s <= 0:
            raise ValueError("baseline_decay_per_s must be positive")
        if len(self.initial_state) != 6 or len(self.state_scale) != 6:
            raise ValueError("initial_state and state_scale must each have six entries")
        if len(self.position_spread_m) != 3 or any(s < 0 for s in self.position_spread_m):
            raise ValueError("position_spread_m must contain three nonnegative values")
        positive = (self.mu_m3_s2, self.orbit_radius_m, self.thrust_n,
                    self.initial_mass_kg, self.isp_s, self.g0_m_s2,
                    self.position_tolerance_m, self.velocity_tolerance_m_s,
                    self.max_revolutions, self.control_interval_revolutions,
                    self.rl_only_interval_revolutions, self.rtol, self.atol,
                    self.integration_steps_per_orbit, self.integration_max_evaluations,
                    self.direction_regularization_fraction, self.minimum_mass_kg,
                    *self.state_scale)
        if any(not math.isfinite(float(v)) or v <= 0 for v in positive):
            raise ValueError("physical scales, time intervals, and tolerances must be positive")
        if self.minimum_mass_kg >= self.initial_mass_kg:
            raise ValueError("minimum_mass_kg must be below initial_mass_kg")
        for bounds in (self.weight_log10_bounds, self.decay_log10_bounds):
            if len(bounds) != 2 or bounds[0] >= bounds[1]:
                raise ValueError("logarithmic bounds must be an increasing pair")

    @property
    def mean_motion(self):
        return math.sqrt(self.mu_m3_s2 / self.orbit_radius_m**3)

    @property
    def orbit_period_s(self):
        return 2 * math.pi / self.mean_motion

    def to_dict(self):
        return asdict(self)

