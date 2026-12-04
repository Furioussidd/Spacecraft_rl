function observation = policy_observation(state,time_s,best_error,c)
%POLICY_OBSERVATION Exactly the observation scaling used during training.
observation = [state(1:6)./c.state_scale; state(7)/c.initial_mass_kg];
if strcmp(c.observation_mode,'markov9')
    remaining = max(0,1-time_s/(c.max_revolutions*c.orbit_period_s));
    observation = [observation; remaining; log1p(best_error/100)];
end
observation = single(observation);
end
