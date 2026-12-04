function c = spacecraft_config(overrides)
%SPACECRAFT_CONFIG All physical constants and manual tuning are here (SI units).
c.mu_m3_s2 = 3.986e14;
c.orbit_radius_m = 6871000;
c.thrust_n = 0.0025;
c.initial_mass_kg = 30;
c.isp_s = 3300;
c.g0_m_s2 = 9.80665;
c.initial_state = [500; -500; 0; 1; -1; 0];
c.position_spread_m = [40; 100; 0];
c.position_tolerance_m = 1;
c.velocity_tolerance_m_s = 0.001;
c.max_revolutions = 10;
c.control_interval_revolutions = 0.25;
c.state_scale = [1000; 1000; 1000; 1; 1; 1];
c.weight_log10_bounds = [-2, 2];
c.decay_log10_bounds = [-6, -2];

% Manual Q/R shaping: change these relative penalties, then rerun.
c.baseline_q_multipliers = [1; 1; 1; 1; 1; 1];
c.baseline_r_multipliers = [1; 1; 1];
c.baseline_throttle = 0.5;
c.baseline_decay_per_s = 1e-4;
c.fixed_lqr_form = 'direction';
c.clf_form = 'lqr_reference'; % Original law: 'minimum_effort'.
c.learn_auxiliary_parameters = false; % Course comparison learns Q/R only.
c.observation_mode = 'paper7';
c.objective = 'time';
c.rtol = 1e-7;
c.atol = 1e-9;
c.integration_steps_per_orbit = 128;
c.integration_max_evaluations = 20000;
c.direction_regularization_fraction = 0.01;
c.minimum_mass_kg = 1;

% A policy export supplies its exact training settings.
if nargin > 0
    names = fieldnames(overrides);
    for k = 1:numel(names)
        c.(names{k}) = overrides.(names{k});
    end
end
% Python integer settings arrive as int64; ode45 options must be floating point.
names = fieldnames(c);
for k = 1:numel(names)
    if isnumeric(c.(names{k}))
        c.(names{k}) = double(c.(names{k}));
    end
end
vectors = {'initial_state','position_spread_m','state_scale', ...
    'baseline_q_multipliers','baseline_r_multipliers'};
for k = 1:numel(vectors)
    c.(vectors{k}) = double(c.(vectors{k})(:));
end
validateattributes(c.initial_state, {'numeric'}, {'numel',6,'finite'});
validateattributes(c.state_scale, {'numeric'}, {'numel',6,'positive','finite'});
validateattributes(c.baseline_q_multipliers, {'numeric'}, {'numel',6,'positive','finite'});
validateattributes(c.baseline_r_multipliers, {'numeric'}, {'numel',3,'positive','finite'});
validateattributes(c.baseline_throttle, {'numeric'}, {'scalar','>=',0,'<=',1});
positive = {'mu_m3_s2','orbit_radius_m','thrust_n','initial_mass_kg','isp_s', ...
    'g0_m_s2','position_tolerance_m','velocity_tolerance_m_s','max_revolutions', ...
    'control_interval_revolutions','rtol','atol','integration_steps_per_orbit', ...
    'integration_max_evaluations','direction_regularization_fraction', ...
    'baseline_decay_per_s','minimum_mass_kg'};
for k = 1:numel(positive)
    validateattributes(c.(positive{k}),{'numeric'},{'scalar','positive','finite'});
end
assert(c.minimum_mass_kg < c.initial_mass_kg, 'Minimum mass must be below initial mass.');
assert(ismember(c.fixed_lqr_form, {'direction','clipped'}), 'Unknown fixed LQR form.');
assert(ismember(c.clf_form, {'lqr_reference','minimum_effort'}), 'Unknown CLF form.');
assert(ismember(c.objective, {'time','fuel'}), 'Unknown objective.');
assert(ismember(c.observation_mode, {'paper7','markov9'}), 'Unknown observation mode.');
c.mean_motion = sqrt(c.mu_m3_s2/c.orbit_radius_m^3);
c.orbit_period_s = 2*pi/c.mean_motion;
[c.A,c.B] = cwh_matrices(c.mean_motion);
end
