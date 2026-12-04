function summary = compare_controllers(policyFiles,numberCases,outputFolder)
%COMPARE_CONTROLLERS Fixed LQR/CLF and exported policies on identical cases.
% Example: compare_controllers({'exports/policy.mat'},5)
if nargin < 1, policyFiles = {}; end
if nargin < 2, numberCases = 5; end
if ischar(policyFiles) || isstring(policyFiles), policyFiles = cellstr(policyFiles); end
validateattributes(numberCases,{'numeric'},{'scalar','integer','positive'});
folder = fileparts(mfilename('fullpath'));
if nargin < 3
    outputFolder = fullfile(folder,'results',char(datetime('now','Format','yyyyMMdd_HHmmss_SSS')));
end
assert(~isfolder(outputFolder), 'Use a new output directory to preserve prior results.');

manual = spacecraft_config();
c = manual;
policies = cell(size(policyFiles));
for k = 1:numel(policyFiles)
    if ~isfile(policyFiles{k})
        policyFiles{k} = fullfile(folder,policyFiles{k});
    end
    policies{k} = load(policyFiles{k});
    assert(policies{k}.format_version == 1, 'Unknown policy export format.');
    if ~isfield(policies{k}.config,'clf_form')
        policies{k}.config.clf_form = 'minimum_effort'; % Preserve old actors' control law.
    end
    candidate = spacecraft_config(policies{k}.config);
    if k == 1
        c = candidate;
    else
        % Do not silently compare policies trained for different tasks.
        fields = {'mu_m3_s2','orbit_radius_m','thrust_n','initial_mass_kg', ...
            'isp_s','g0_m_s2','initial_state','position_spread_m', ...
            'position_tolerance_m','velocity_tolerance_m_s','max_revolutions', ...
            'control_interval_revolutions','state_scale','direction_regularization_fraction', ...
            'learn_auxiliary_parameters','baseline_throttle','baseline_decay_per_s'};
        for j = 1:numel(fields)
            assert(isequal(c.(fields{j}),candidate.(fields{j})), ...
                'Policies disagree on %s. Use matching training settings.',fields{j});
        end
        assert(strcmp(c.objective,candidate.objective), 'Policies have different objectives.');
    end
    if policies{k}.smoke_test
        fprintf('NOTE: %s is a smoke-test policy, not a trained result.\n',policyFiles{k});
    end
end

% Use manual Q/R but the exported task's physics and fixed auxiliary settings.
c.baseline_q_multipliers = manual.baseline_q_multipliers;
c.baseline_r_multipliers = manual.baseline_r_multipliers;
c.fixed_lqr_form = 'direction'; % Match the RL-LQR low-level formulation.
c.clf_form = manual.clf_form;
modes = {'lqr','clf'};
labels = {'Fixed LQR',['Fixed CLF (' c.clf_form ')']};
actors = {[],[]};
configs = {c,c};
for k = 1:numel(policies)
    p = policies{k};
    modes{end+1} = char(p.mode); %#ok<AGROW>
    label = upper(strrep(char(p.mode),'_','-'));
    if strcmp(char(p.mode),'rl_clf')
        label = [label ' (' char(p.config.clf_form) ')']; %#ok<AGROW>
        if ~strcmp(p.config.clf_form,c.clf_form)
            fprintf('NOTE: imported CLF uses %s; fixed CLF uses %s.\n',p.config.clf_form,c.clf_form);
        end
    end
    if p.smoke_test, label = [label ' [SMOKE]']; end %#ok<AGROW>
    labels{end+1} = label; %#ok<AGROW>
    actors{end+1} = p.actor; %#ok<AGROW>
    configs{end+1} = spacecraft_config(p.config); %#ok<AGROW>
end

% Case 1 is nominal; remaining cases use the same saved position samples.
stream = RandStream('mt19937ar','Seed',50000);
initialStates = repmat(c.initial_state,1,numberCases);
if numberCases > 1
    initialStates(1:3,2:end) = initialStates(1:3,2:end) ...
        + (2*rand(stream,3,numberCases-1)-1).*c.position_spread_m;
end
mkdir(outputFolder);
caseTable = array2table([(1:numberCases)',initialStates'], ...
    'VariableNames',{'case_id','x_m','y_m','z_m','vx_m_s','vy_m_s','vz_m_s'});
writetable(caseTable,fullfile(outputFolder,'initial_states.csv'));
records = struct([]);
examples = cell(1,numel(modes));
for m = 1:numel(modes)
    for k = 1:numberCases
        fprintf('%s: case %d/%d\n',labels{m},k,numberCases);
        result = simulate_transfer(configs{m},modes{m},initialStates(:,k),actors{m});
        row = result.metrics;
        row.method_id = m;
        row.controller = string(labels{m});
        row.case_id = k;
        if isempty(records), records = row; else, records(end+1) = row; end %#ok<AGROW>
        stem = sprintf('method_%02d_case_%03d',m,k);
        save(fullfile(outputFolder,[stem '.mat']),'result');
        history = array2table([result.time_s,result.state,result.acceleration, ...
            result.state(:,7).*vecnorm(result.acceleration,2,2), ...
            result.V_frozen_P,result.clf_residual_frozen_P, ...
            result.clf_min_residual_frozen_P,result.clf_feasible, ...
            result.clf_condition_satisfied,result.clf_fallback_active,result.interval], ...
            'VariableNames',{'time_s','x_m','y_m','z_m','vx_m_s','vy_m_s','vz_m_s', ...
            'mass_kg','delta_v_m_s','ux_m_s2','uy_m_s2','uz_m_s2','thrust_n', ...
            'V_frozen_P','clf_residual_frozen_P','clf_min_residual_frozen_P', ...
            'clf_feasible','clf_condition_satisfied','clf_fallback_active','interval'});
        writetable(history,fullfile(outputFolder,[stem '.csv']));
        if k == 1, examples{m} = result; end
    end
end
episodes = struct2table(records);
writetable(episodes,fullfile(outputFolder,'episodes.csv'));
rows = struct([]);
for m = 1:numel(modes)
    attempts = episodes(episodes.method_id == m,:);
    good = attempts(attempts.success,:);
    row = struct('controller',string(labels{m}),'attempts',numberCases, ...
        'success_rate',mean(attempts.success),'mean_time_rev_success',mean(good.time_revolutions), ...
        'mean_delta_v_m_s_success',mean(good.delta_v_m_s));
    if isempty(rows), rows = row; else, rows(end+1) = row; end %#ok<AGROW>
end
summary = struct2table(rows);
writetable(summary,fullfile(outputFolder,'summary.csv'));
metadata = struct('config',c,'policy_files',{policyFiles},'labels',{labels}, ...
    'initial_states',initialStates,'case_rng_seed',50000,'policies',{policies});
save(fullfile(outputFolder,'experiment.mat'),'metadata','summary','episodes');
plot_comparison(examples,labels,c,fullfile(outputFolder,'comparison.png'));
disp(summary);
fprintf('Saved comparison: %s\n',outputFolder);
end
