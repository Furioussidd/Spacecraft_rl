% Run this file. All settings your team needs are here.
folder = fileparts(mfilename('fullpath'));
addpath(folder);

settings.number_cases = 30;
settings.run_checks = true;
settings.initial_states_file = fullfile(folder,'initial_states.csv');
settings.output_folder = fullfile(folder,'results', ...
    char(datetime('now','Format','yyyyMMdd_HHmmss_SSS')));
% Set to a saved experiment.mat path to export just the report figures.
settings.saved_experiment_file = '';

% LQR weights selected on the earlier six validation cases, before testing.
settings.lqr_q = [0.3; 0.3; 0.3; 1; 1; 1];
settings.lqr_r = [0.3; 0.3; 0.3];
% CLF has its own weights. These remain the current default baseline.
settings.clf_q = ones(6,1);
settings.clf_r = ones(3,1);

% Final 40,000-step models: include every training seed.
names = {'trained_rl_lqr_40k_seed0.mat','trained_rl_lqr_40k_seed1.mat', ...
    'trained_rl_lqr_40k_seed2.mat','trained_rl_clf_40k_seed0.mat', ...
    'trained_rl_clf_40k_seed1.mat','trained_rl_clf_40k_seed2.mat'};
settings.policy_files = cellfun(@(name) fullfile(folder,'exports',name), ...
    names,'UniformOutput',false);

[summary,outputFolder] = spacecraft_compare(settings);
disp(summary);
fprintf('\nSaved output: %s\n',outputFolder);
