function result = simulate_transfer(c,mode,x0,actor,maxDecisions)
%SIMULATE_TRANSFER One closed-loop transfer. Read this file for the main loop.
% State: [x y z vx vy vz mass delta_v], all in SI units.
if nargin < 3 || isempty(x0), x0 = c.initial_state; end
if nargin < 4, actor = []; end
if nargin < 5, maxDecisions = Inf; end
validateattributes(x0,{'numeric'},{'numel',6,'finite'});
if startsWith(mode,'rl_')
    assert(~isempty(actor), 'RL needs an exported actor.');
end
state = [double(x0(:)); c.initial_mass_kg; 0];
time = 0;
horizon = c.max_revolutions*c.orbit_period_s;
bestError = error_value(state,c);
reason = 'decision_limit';
times = []; states = []; controls = []; values = []; residuals = []; intervals = [];
violationFractions = [];
minimumResiduals = []; feasibility = []; satisfaction = []; fallbacks = [];
decisions = struct('time_s',{},'observation',{},'action',{}, ...
    'q_multipliers',{},'r_multipliers',{},'decay',{},'throttle',{},'K',{},'P',{});

if bestError <= 1
    reason = 'success';
end
while time < horizon && numel(decisions) < maxDecisions && ~strcmp(reason,'success')
    % 1. Choose parameters ONCE at the beginning of this decision interval.
    observation = policy_observation(state,time,bestError,c);
    action = [];
    if startsWith(mode,'rl_')
        action = policy_forward(observation,actor);
    end
    law = make_controller(mode,action,c);
    k = numel(decisions)+1;
    decisions(k) = struct('time_s',time,'observation',observation, ...
        'action',action,'q_multipliers',law.q_multipliers, ...
        'r_multipliers',law.r_multipliers,'decay',law.decay, ...
        'throttle',law.throttle,'K',law.K,'P',law.P);

    % 2. Integrate feedback with those parameters held fixed.
    evaluations = 0;
    stop = min(horizon,time+c.control_interval_revolutions*c.orbit_period_s);
    options = odeset('RelTol',c.rtol,'AbsTol',c.atol,'Refine',1, ...
        'MaxStep',c.orbit_period_s/c.integration_steps_per_orbit,'Events',@events);
    [t,y,eventTime,eventState,eventId] = ode45(@rhs,[time stop],state,options);
    assert(all(isfinite(y),'all') && (t(end) >= stop-1e-8 || ~isempty(eventId)), ...
        'ODE integration did not reach the interval end or a terminal event.');
    if ~isempty(eventId)
        % Retain the first event even if ode45 treats a first-step event as nonterminal.
        keep = t < eventTime(1);
        t = [t(keep); eventTime(1)];
        y = [y(keep,:); eventState(1,:)];
        eventId = eventId(1);
    end

    % 3. Record actual acceleration and the frozen-P decrease residual.
    u = zeros(numel(t),3); V = zeros(numel(t),1); rho = V; rhoMin = V;
    satisfied = true(numel(t),1);
    feasible = satisfied; fallback = ~satisfied;
    for j = 1:numel(t)
        x = y(j,1:6)';
        [acceleration,d] = control_acceleration(x,y(j,7),law,c);
        u(j,:) = acceleration';
        V(j) = d.V_frozen_P; rho(j) = d.clf_residual_frozen_P;
        rhoMin(j) = d.clf_min_residual_frozen_P;
        satisfied(j) = d.clf_condition_satisfied;
        feasible(j) = d.clf_feasible; fallback(j) = d.clf_fallback_active;
    end
    % Duplicate interval boundaries retain both sides of a possible P change.
    times = [times; t]; states = [states; y]; controls = [controls; u]; %#ok<AGROW>
    values = [values; V]; residuals = [residuals; rho]; %#ok<AGROW>
    minimumResiduals = [minimumResiduals; rhoMin]; %#ok<AGROW>
    feasibility = [feasibility; feasible]; satisfaction = [satisfaction; satisfied]; %#ok<AGROW>
    fallbacks = [fallbacks; fallback]; %#ok<AGROW>
    intervals = [intervals; repmat(k,numel(t),1)]; %#ok<AGROW>
    violationFractions(end+1) = mean(~satisfied); %#ok<AGROW>
    errors = sum(y(:,1:3).^2,2)/c.position_tolerance_m^2 ...
        + sum(y(:,4:6).^2,2)/c.velocity_tolerance_m_s^2;
    bestError = min(bestError,min(errors));
    state = y(end,:)';
    time = t(end);
    if ~isempty(eventId)
        if eventId(end) == 1, reason = 'success'; else, reason = 'mass_floor'; end
        break
    elseif time >= horizon-1e-8
        reason = 'horizon';
        break
    end
end

if isempty(times) % Initially inside the rendezvous ellipsoid.
    times = time; states = state'; controls = zeros(1,3);
    values = NaN; residuals = NaN; intervals = 0;
    minimumResiduals = NaN; feasibility = NaN; satisfaction = NaN; fallbacks = NaN;
end
success = strcmp(reason,'success');
reward = 0;
if success
    if strcmp(c.objective,'time')
        reward = c.max_revolutions-time/c.orbit_period_s;
    else
        reward = 100/max(state(8),1e-6);
    end
elseif ~strcmp(reason,'decision_limit')
    reward = -10*log1p(bestError/100);
end
violation = NaN;
infeasibleSamples = NaN; violationSamples = NaN; clfForm = '';
if ismember(mode,{'clf','rl_clf'}) && ~isempty(violationFractions)
    violation = mean(violationFractions);
    infeasibleSamples = mean(~feasibility); violationSamples = mean(~satisfaction);
    clfForm = c.clf_form;
end
result.time_s = times;
result.state = states;
result.acceleration = controls;
result.V_frozen_P = values;
result.clf_residual_frozen_P = residuals;
result.clf_min_residual_frozen_P = minimumResiduals;
result.clf_feasible = feasibility;
result.clf_condition_satisfied = satisfaction;
result.clf_fallback_active = fallbacks;
result.clf_form = c.clf_form;
result.interval = intervals;
result.decisions = decisions;
result.metrics = struct('success',success,'termination_reason',reason, ...
    'time_revolutions',time/c.orbit_period_s,'delta_v_m_s',state(8), ...
    'distance_m',norm(state(1:3)),'speed_m_s',norm(state(4:6)), ...
    'rendezvous_error',error_value(state,c),'best_error',bestError, ...
    'reward',reward,'clf_violation_fraction',violation,'clf_form',clfForm, ...
    'clf_infeasible_sample_fraction',infeasibleSamples, ...
    'clf_violation_sample_fraction',violationSamples);

    function dy = rhs(~,y)
        evaluations = evaluations+1;
        assert(evaluations <= c.integration_max_evaluations, ...
            'Integration budget exceeded: inspect switching and action scales.');
        acceleration = control_acceleration(y(1:6),y(7),law,c);
        dy = spacecraft_dynamics(y,acceleration,c);
    end

    function [value,terminal,direction] = events(~,y)
        value = [error_value(y,c)-1; y(7)-c.minimum_mass_kg];
        terminal = [1;1];
        direction = [-1;-1];
    end
end

function d = error_value(state,c)
d = sum(state(1:3).^2)/c.position_tolerance_m^2 ...
    + sum(state(4:6).^2)/c.velocity_tolerance_m_s^2;
end
