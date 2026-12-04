function [u,d] = control_acceleration(x,mass,law,c)
%CONTROL_ACCELERATION Feedback is recomputed at every ODE evaluation.
umax = c.thrust_n/max(mass,c.minimum_mass_kg);
direction = -law.K*x;
epsilon = umax*c.direction_regularization_fraction;
reference = law.throttle*umax*direction/sqrt(direction'*direction+epsilon^2);
if ismember(law.mode,{'lqr','rl_lqr'})
    if strcmp(law.mode,'lqr') && strcmp(c.fixed_lqr_form,'clipped')
        u = limit_norm(direction,umax);
    else
        u = reference;
    end
else
    g = 2*c.B'*law.P*x;
    b = 2*x'*law.P*c.A*x + law.decay*(x'*law.P*x);
    if strcmp(c.clf_form,'lqr_reference')
        u = project_clf_control(reference,g,b,umax);
    elseif b <= 0 || g'*g < 1e-30
        u = zeros(3,1); % Coasting, or no effective control direction.
    else
        u = limit_norm(-b*g/(g'*g),umax);
    end
end
if nargout > 1
    V = x'*law.P*x;
    drift = 2*x'*law.P*c.A*x;
    g = 2*c.B'*law.P*x;
    authority = umax*norm(g);
    rho = drift+g'*u+law.decay*V;
    minimum = drift+law.decay*V-authority;
    tolerance = 1e-8*max([abs(drift),abs(law.decay*V),authority,realmin]);
    feasible = minimum <= tolerance;
    d = struct('V_frozen_P',V,'clf_residual_frozen_P',rho, ...
        'clf_min_residual_frozen_P',minimum,'clf_feasible',feasible, ...
        'clf_condition_satisfied',rho <= tolerance, ...
        'clf_fallback_active',ismember(law.mode,{'clf','rl_clf'}) && ~feasible);
end
end

function u = project_clf_control(reference,g,b,maximum)
% Exact projection onto a halfspace intersected with the thrust ball.
reference = limit_norm(reference,maximum)/maximum;
length = norm(g);
if length == 0
    u = maximum*reference; % No control authority over this V derivative.
    return
end
normal = g/length;
threshold = -b/(maximum*length);
parallel = normal'*reference;
if parallel <= threshold
    u = maximum*reference;
elseif threshold <= -1
    % If infeasible, maximize decrease without exceeding available thrust.
    u = -maximum*normal;
else
    tangent = reference-parallel*normal;
    projected = threshold*normal+tangent;
    if projected'*projected <= 1
        u = maximum*projected;
    else
        radius = sqrt(max(0,(1-threshold)*(1+threshold)));
        u = maximum*(threshold*normal+radius*tangent/norm(tangent));
    end
end
end

function u = limit_norm(u,maximum)
u = u*min(1,maximum/max(norm(u),1e-30));
end
