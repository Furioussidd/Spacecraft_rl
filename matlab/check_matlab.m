function check_matlab()
%CHECK_MATLAB Numerical checks against analytical dynamics and constraints.
c = spacecraft_config();
y0 = [c.initial_state; c.initial_mass_kg; 0];
options = odeset('RelTol',1e-10,'AbsTol',1e-12);
[~,y] = ode45(@(~,s) spacecraft_dynamics(s,zeros(3,1),c),[0 1000],y0,options);
expected = expm(c.A*1000)*c.initial_state;
assert(norm((y(end,1:6)'-expected)./c.state_scale) < 1e-7);
assert(abs(y(end,7)-c.initial_mass_kg) < 1e-10 && y(end,8) == 0);
fprintf('PASS: unforced CWH versus matrix exponential\n');

% Known constant-thrust mass loss and rocket equation.
[~,y] = ode45(@(~,s) spacecraft_dynamics(s, ...
    [0.7*c.thrust_n/s(7);0;0],c),[0 1000],y0,options);
mass = c.initial_mass_kg-0.7*c.thrust_n*1000/(c.isp_s*c.g0_m_s2);
dv = c.isp_s*c.g0_m_s2*log(c.initial_mass_kg/mass);
assert(abs(y(end,7)-mass) < 1e-9 && abs(y(end,8)-dv) < 1e-8);
fprintf('PASS: thrust, mass, and rocket equation\n');

modes = {'lqr','clf','rl_lqr','rl_clf'};
for k = 1:numel(modes)
    law = make_controller(modes{k},zeros(9,1),c);
    u = control_acceleration(c.initial_state,30,law,c);
    assert(norm(u) <= c.thrust_n/30*(1+1e-12));
end
for pair = {{'lqr','rl_lqr'},{'clf','rl_clf'}}
    modes = pair{1};
    fixed = make_controller(modes{1},[],c);
    learned = make_controller(modes{2},zeros(9,1),c);
    assert(norm(control_acceleration(c.initial_state,30,fixed,c) ...
        - control_acceleration(c.initial_state,30,learned,c)) < 1e-13);
end
fprintf('PASS: matrix residuals, positive P, thrust bounds, and matched control laws\n');

% Exercise the allowed weight extremes, not only the default weights.
for scale = [-1,1]
    for split = [0,3,6,9]
        action = scale*[ones(split,1); -ones(9-split,1)];
        make_controller('rl_clf',action,c);
    end
end
fprintf('PASS: Riccati/Lyapunov solves at Q/R range extremes\n');

% A feasible CLF inequality and one made infeasible by weak thrust.
test = c; test.A = zeros(6); test.thrust_n = 3;
law.mode = 'clf'; law.P = eye(6); law.K = zeros(3,6); law.decay = 0.1;
x = [0;0;0;1;0;0];
[u,d] = control_acceleration(x,30,law,test);
assert(d.clf_feasible && ~d.clf_fallback_active);
assert(2*x'*law.P*(test.B*u)+law.decay*(x'*law.P*x) <= 1e-12);
test.thrust_n = 0.03;
[u,d] = control_acceleration(x,30,law,test);
assert(~d.clf_feasible && d.clf_fallback_active);
assert(2*x'*law.P*(test.B*u)+law.decay*(x'*law.P*x) > 0);
assert(norm(u) <= test.thrust_n/30*(1+1e-12));
fprintf('PASS: CLF infeasibility is detected without exceeding thrust\n');

% Plane projection outside the thrust ball must stay on the CLF plane.
test.A = zeros(6); test.thrust_n = 30; test.clf_form = 'lqr_reference';
law.throttle = 1; law.K = zeros(3,6); law.K(:,4) = [-.6;-.8;0];
law.decay = 1.8;
[u,d] = control_acceleration(x,30,law,test);
assert(norm(u-[-.9;sqrt(1-.9^2);0]) < 1e-10);
assert(d.clf_feasible && d.clf_condition_satisfied && norm(u) <= 1+1e-12);
test.A = -eye(6); law.decay = .1;
[u,d] = control_acceleration(x,30,law,test);
assert(norm(u) > 0 && d.clf_condition_satisfied);
test.clf_form = 'minimum_effort';
assert(norm(control_acceleration(x,30,law,test)) == 0);
fprintf('PASS: CLF plane/ball projection and legacy minimum-effort option\n');

test = c; test.baseline_throttle = 0; test.velocity_tolerance_m_s = 0.1;
r = simulate_transfer(test,'lqr',[2;0;0;-0.01;0;0]);
assert(r.metrics.success && r.time_s(end) > 0 ...
    && r.time_s(end) < c.control_interval_revolutions*c.orbit_period_s);
assert(abs(r.metrics.rendezvous_error-1) < 1e-4);
test.max_revolutions = 0.001;
r = simulate_transfer(test,'lqr',c.initial_state);
assert(~r.metrics.success && strcmp(r.metrics.termination_reason,'horizon'));
assert(r.metrics.reward < 0);
r = simulate_transfer(c,'lqr',zeros(6,1));
assert(r.metrics.success && r.time_s(end) == 0);
fprintf('PASS: docking event, deadline failure, and initially docked case\n');
end
