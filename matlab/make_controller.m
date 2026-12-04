function law = make_controller(mode,action,c)
%MAKE_CONTROLLER Decode weights once per decision, then calculate K and P.
mode = char(mode);
assert(ismember(mode,{'lqr','clf','rl_lqr','rl_clf'}), 'Unknown controller mode.');
q = c.baseline_q_multipliers;
r = c.baseline_r_multipliers;
law.throttle = c.baseline_throttle;
law.decay = c.baseline_decay_per_s;
if startsWith(mode,'rl_')
    expected = 9 + 2*logical(c.learn_auxiliary_parameters);
    validateattributes(action,{'numeric'},{'numel',expected,'finite'});
    a = min(1,max(-1,double(action(:))));
    q = log_scale(a(1:6),c.weight_log10_bounds);
    r = log_scale(a(7:9),c.weight_log10_bounds);
    if c.learn_auxiliary_parameters
        law.decay = log_scale(a(10),c.decay_log10_bounds);
        law.throttle = (a(11)+1)/2;
    end
end
law.mode = mode;
law.q_multipliers = q;
law.r_multipliers = r;
law.Q = diag(q./c.state_scale.^2);
law.R = diag(r/(c.thrust_n/c.initial_mass_kg)^2);
[law.K,law.P] = lqr_clf_matrices(law.Q,law.R,c);
if ismember(mode,{'lqr','rl_lqr'})
    law.decay = 0;
end
end

function value = log_scale(a,bounds)
value = 10.^(bounds(1)+(a+1)/2*(bounds(2)-bounds(1)));
end
