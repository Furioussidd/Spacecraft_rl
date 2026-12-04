function action = policy_forward(observation,actor)
%POLICY_FORWARD Deterministic actor: linear/ReLU hidden layers, linear head.
h = single(observation(:));
assert(size(actor.weights{1},2) == numel(h), 'Policy observation size mismatch.');
for k = 1:numel(actor.weights)
    h = single(actor.weights{k})*h + single(actor.biases{k}(:));
    if k < numel(actor.weights)
        h = max(h,0);
    end
end
action = double(min(1,max(-1,h))); % SB3's continuous-action bounds.
end
