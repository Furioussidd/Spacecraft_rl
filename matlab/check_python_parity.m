function report = check_python_parity(policyFile)
%CHECK_PYTHON_PARITY Verify exported reference cases before a comparison.
if nargin < 1
    policyFile = fullfile(fileparts(mfilename('fullpath')),'exports','policy.mat');
    if ~isfile(policyFile)
        policyFile = fullfile(fileparts(mfilename('fullpath')),'exports','course_smoke_lqr.mat');
    end
elseif ~isfile(policyFile)
    policyFile = fullfile(fileparts(mfilename('fullpath')),policyFile);
end
p = load(policyFile);
assert(p.format_version == 1, 'Unknown policy export format.');
if ~isfield(p.config,'clf_form'), p.config.clf_form = 'minimum_effort'; end
c = spacecraft_config(p.config);
ref = p.reference;
assert(norm(c.A-ref.A,'fro') < 1e-14 && isequal(c.B,ref.B));
maxObservation = 0; maxAction = 0; maxMatrix = 0; maxAcceleration = 0; maxDerivative = 0;
for k = 1:size(ref.state,1)
    state = ref.state(k,:)';
    observation = policy_observation(state,ref.time_s(k),ref.best_error(k),c);
    action = policy_forward(observation,p.actor);
    law = make_controller(char(p.mode),action,c);
    u = control_acceleration(state(1:6),state(7),law,c);
    dy = spacecraft_dynamics(state,u,c);
    maxObservation = max(maxObservation,max(abs(double(observation)-double(ref.observation(k,:)'))));
    maxAction = max(maxAction,max(abs(action-double(ref.action(k,:)'))));
    for name = {'Q','R','K','P'}
        expected = ref.(name{1})(:,:,k);
        relative = norm(law.(name{1})-expected,'fro')/max(norm(expected,'fro'),realmin);
        maxMatrix = max(maxMatrix,relative);
    end
    maxAcceleration = max(maxAcceleration,max(abs(u-ref.acceleration(k,:)')));
    maxDerivative = max(maxDerivative,max(abs(dy-ref.derivative(k,:)')));
end
assert(maxObservation < 1e-6 && maxAction < 1e-6,'Observation or actor mismatch.');
assert(maxMatrix < 2e-5,'Q/R, LQR gain, or Lyapunov matrix mismatch.');
assert(maxAcceleration < 1e-9 && maxDerivative < 1e-8,'Physics/control mismatch.');
fprintf('PASS: %d Python/MATLAB state, actor, matrix, and control cases\n',size(ref.state,1));

r = simulate_transfer(c,char(p.mode),c.initial_state,p.actor,p.trajectory_reference.decisions);
delta = abs(r.state(end,:)'-p.trajectory_reference.state(:));
% Separate adaptive solvers sample CLF switching at different internal times.
% Bounds: 2 cm, 20 micrometres/s, 1e-7 kg, and 0.002 mm/s delta-v.
tolerance = [0.02;0.02;0.02;2e-5;2e-5;2e-5;1e-7;2e-6];
assert(abs(r.time_s(end)-p.trajectory_reference.time_s) < 1e-3 ...
    && all(delta < tolerance),'Closed-loop trajectory mismatch.');
fprintf('PASS: closed-loop trajectory over %d decision intervals\n',p.trajectory_reference.decisions);
report = struct('cases',size(ref.state,1),'max_observation_error',maxObservation, ...
    'max_action_error',maxAction,'max_matrix_relative_error',maxMatrix, ...
    'max_acceleration_error',maxAcceleration,'max_derivative_error',maxDerivative, ...
    'trajectory_absolute_error',delta);
disp(report);
end
