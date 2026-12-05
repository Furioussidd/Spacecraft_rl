function [summary,outputFolder] = spacecraft_compare(settings)
%SPACECRAFT_COMPARE Shared cases, independent fixed baselines, all RL seeds.
% Local functions below contain the simulator, controller, actor, and checks.
outputFolder = settings.output_folder;
assert(~isfolder(outputFolder),'Choose a new output folder to preserve earlier runs.');
if isfield(settings,'saved_experiment_file') && strlength(settings.saved_experiment_file) > 0
    saved = load(settings.saved_experiment_file,'results','methods','cases','summary');
    export_report_figures(saved.results,saved.methods,saved.cases,outputFolder);
    summary = saved.summary;
    return
end

validateattributes(settings.number_cases,{'numeric'},{'scalar','integer','positive'});
cases = readtable(settings.initial_states_file);
assert(height(cases) >= settings.number_cases,'Not enough saved initial states.');
cases = cases(1:settings.number_cases,:);
initialStates = cases{:,{'x_m','y_m','z_m','vx_m_s','vy_m_s','vz_m_s'}}';
assert(all(isfinite(initialStates),'all'),'Initial states must be finite.');

% 1. Load the exact saved policies and verify that they share the same task.
policies = cell(size(settings.policy_files));
for k = 1:numel(policies)
    p = load(settings.policy_files{k});
    assert(p.format_version == 1 && ~p.smoke_test,'Use real exported policies, not smoke models.');
    assert(strcmp(p.checkpoint,'final') && p.training_steps == 40000, ...
        'This comparison expects final 40,000-step checkpoints.');
    if ~isfield(p.config,'clf_form'), p.config.clf_form = 'minimum_effort'; end
    policies{k} = p;
    candidate = spacecraft_config(p.config);
    if k == 1
        c = candidate;
    else
        fields = {'mu_m3_s2','orbit_radius_m','thrust_n','initial_mass_kg', ...
            'isp_s','g0_m_s2','initial_state','position_spread_m', ...
            'position_tolerance_m','velocity_tolerance_m_s','max_revolutions', ...
            'control_interval_revolutions','state_scale','weight_log10_bounds', ...
            'direction_regularization_fraction','learn_auxiliary_parameters', ...
            'baseline_throttle','baseline_decay_per_s','objective'};
        for j = 1:numel(fields)
            assert(isequal(c.(fields{j}),candidate.(fields{j})), ...
                'Policies disagree on task setting %s.',fields{j});
        end
    end
end
assert(~isempty(policies),'Supply at least one exported policy.');
assert(~c.learn_auxiliary_parameters,'Use the matched Q/R-only policies.');

% 2. Build separate fixed LQR/CLF baselines, then add each learned policy.
lqrConfig = c;
lqrConfig.fixed_lqr_form = 'direction';
lqrConfig.baseline_q_multipliers = settings.lqr_q(:);
lqrConfig.baseline_r_multipliers = settings.lqr_r(:);
clfConfig = c;
clfConfig.clf_form = 'lqr_reference';
clfConfig.baseline_q_multipliers = settings.clf_q(:);
clfConfig.baseline_r_multipliers = settings.clf_r(:);
methods = struct('mode',{'lqr','clf'},'family',{'Fixed LQR','Fixed CLF'}, ...
    'label',{'Fixed LQR (shaped Q/R)','Fixed CLF (default Q/R)'}, ...
    'seed',{NaN,NaN},'config',{lqrConfig,clfConfig},'actor',{[],[]}, ...
    'source',{'manual','manual'});
for k = 1:numel(policies)
    p = policies{k};
    mode = char(p.mode);
    assert(ismember(mode,{'rl_lqr','rl_clf'}),'Unsupported policy mode.');
    if strcmp(mode,'rl_clf')
        assert(strcmp(p.config.clf_form,'lqr_reference'),'Use the updated RL-CLF models.');
    end
    token = regexp(char(p.source_run),'_seed(\d+)$','tokens','once');
    assert(~isempty(token),'Policy provenance must identify its training seed.');
    seed = str2double(token{1});
    family = upper(strrep(mode,'_','-'));
    methods(end+1) = struct('mode',mode,'family',family, ...
        'label',sprintf('%s seed %d',family,seed),'seed',seed, ...
        'config',spacecraft_config(p.config),'actor',p.actor,'source',p.source_run); %#ok<AGROW>
end

% 3. Checks use these same local functions, without the modular MATLAB folder.
parityReports = {};
if settings.run_checks
    check_matlab();
    for k = 1:numel(policies)
        parityReports{k} = check_python_parity(settings.policy_files{k}); %#ok<AGROW>
    end
end
mkdir(outputFolder);
writetable(cases,fullfile(outputFolder,'initial_states.csv'));

% 4. Simulate all cases. Numerical failures stay in the reported attempts.
results = cell(numel(methods),height(cases));
records = struct([]);
for m = 1:numel(methods)
    method = methods(m);
    template = simulate_transfer(method.config,method.mode,zeros(6,1),method.actor,0);
    template = template.metrics;
    fields = fieldnames(template);
    for j = 1:numel(fields)
        if isnumeric(template.(fields{j})), template.(fields{j}) = NaN; end
    end
    template.success = false;
    template.termination_reason = 'numerical_error';
    completed = 0;
    for k = 1:height(cases)
        row = template;
        maxThrust = NaN; feasibleViolations = NaN; message = '';
        try
            r = simulate_transfer(method.config,method.mode,initialStates(:,k),method.actor);
            results{m,k} = r;
            ratio = r.state(:,7).*vecnorm(r.acceleration,2,2)/method.config.thrust_n;
            maxThrust = max(ratio);
            assert(maxThrust <= 1+1e-10,'Physical thrust limit exceeded.');
            if ismember(method.mode,{'clf','rl_clf'})
                feasibleViolations = sum(r.clf_feasible & ~r.clf_condition_satisfied);
                assert(feasibleViolations == 0,'A feasible CLF condition was violated.');
            end
            row = r.metrics;
        catch error
            message = error.message;
        end
        row.family = string(method.family); row.controller = string(method.label);
        row.training_seed = method.seed; row.case_id = k; row.case_seed = cases.case_seed(k);
        row.max_thrust_ratio = maxThrust;
        row.feasible_clf_violations = feasibleViolations;
        row.numerical_error = string(message);
        if isempty(records), records = row; else, records(end+1) = row; end %#ok<AGROW>
        completed = completed+row.success;
    end
    fprintf('%s: %d/%d docked\n',method.label,completed,height(cases));
end

% 5. Save one set of tables and one MAT file containing every trajectory.
episodes = struct2table(records);
perSeed = summarize_methods(episodes,false);
summary = summarize_methods(episodes,true);
writetable(episodes,fullfile(outputFolder,'episodes.csv'));
writetable(perSeed,fullfile(outputFolder,'per_seed.csv'));
writetable(summary,fullfile(outputFolder,'summary.csv'));
save(fullfile(outputFolder,'experiment.mat'),'settings','methods','cases', ...
    'results','episodes','perSeed','summary','parityReports','-v7');
plot_final_comparison(results,methods,fullfile(outputFolder,'comparison.png'));
export_report_figures(results,methods,cases,fullfile(outputFolder,'report_figures'));
end

function tableOut = summarize_methods(episodes,byFamily)
if byFamily, key = 'family'; else, key = 'controller'; end
labels = unique(episodes.(key),'stable');
rows = struct([]);
for k = 1:numel(labels)
    subset = episodes(episodes.(key) == labels(k),:);
    good = subset(subset.success,:);
    controllers = unique(subset.controller,'stable');
    seedTimes = NaN(numel(controllers),1); seedDV = seedTimes;
    for j = 1:numel(controllers)
        seedGood = good(good.controller == controllers(j),:);
        seedTimes(j) = mean(seedGood.time_revolutions);
        seedDV(j) = mean(seedGood.delta_v_m_s);
    end
    row = struct('controller',labels(k),'model_count',numel(controllers), ...
        'attempts',height(subset),'successes',height(good),'success_rate',mean(subset.success), ...
        'numerical_errors',sum(strlength(subset.numerical_error)>0), ...
        'mean_time_rev_success',mean(good.time_revolutions), ...
        'mean_delta_v_m_s_success',mean(good.delta_v_m_s), ...
        'std_between_seed_mean_time',NaN,'std_between_seed_mean_delta_v',NaN, ...
        'mean_clf_infeasible_sample_fraction',mean(subset.clf_infeasible_sample_fraction,'omitnan'), ...
        'max_thrust_ratio',max(subset.max_thrust_ratio));
    if numel(controllers)>1
        row.std_between_seed_mean_time = std(seedTimes);
        row.std_between_seed_mean_delta_v = std(seedDV);
    end
    if isempty(rows), rows = row; else, rows(end+1) = row; end %#ok<AGROW>
end
tableOut = struct2table(rows);
end

function plot_final_comparison(results,methods,destination)
% The first common case; seed 0 is the predetermined example for each RL family.
pick = [1,2];
for family = {'RL-LQR','RL-CLF'}
    index = find(strcmp({methods.family},family{1}) & [methods.seed]==0,1);
    if ~isempty(index), pick(end+1) = index; end %#ok<AGROW>
end
fig = figure('Visible','off','Color','w','Position',[80,80,1200,900]);
layout = tiledlayout(fig,3,2,'TileSpacing','compact');
axesList = gobjects(6,1);
for k = 1:6
    axesList(k) = nexttile(layout); hold(axesList(k),'on'); grid(axesList(k),'on');
    set(axesList(k),'Color','w','XColor',[.1 .1 .1],'YColor',[.1 .1 .1], ...
        'GridColor',[.6 .6 .6],'GridAlpha',.25,'MinorGridAlpha',.12);
end
colors = [0 .35 .70; .85 .33 .10; .10 .55 .20; .55 .20 .70];
labels = {}; handles = gobjects(0);
clfLabels = {}; clfHandles = gobjects(0);
for j = 1:numel(pick)
    m = pick(j); r = results{m,1};
    if isempty(r), continue; end
    c = methods(m).config; t = r.time_s/c.orbit_period_s;
    style = '-'; if j>2, style = '--'; end
    args = {'Color',colors(j,:),'LineWidth',1.4,'LineStyle',style};
    handles(end+1) = plot(axesList(1),r.state(:,1),r.state(:,2),args{:}); %#ok<AGROW>
    labels{end+1} = methods(m).label; %#ok<AGROW>
    plot(axesList(2),t,max(vecnorm(r.state(:,1:3),2,2),1e-12),args{:});
    plot(axesList(3),t,max(vecnorm(r.state(:,4:6),2,2),1e-12),args{:});
    plot(axesList(4),t,r.state(:,8),args{:});
    plot(axesList(5),t,r.state(:,7).*vecnorm(r.acceleration,2,2)/c.thrust_n,args{:});
    if ismember(methods(m).mode,{'clf','rl_clf'})
        relativeResidual = r.clf_residual_frozen_P./max(r.V_frozen_P,realmin);
        clfHandles(end+1) = plot(axesList(6),t,relativeResidual,args{:}); %#ok<AGROW>
        clfLabels{end+1} = methods(m).label; %#ok<AGROW>
    end
end
set(axesList(2:3),'YScale','log');
yline(axesList(2),methods(1).config.position_tolerance_m,'k:','HandleVisibility','off');
yline(axesList(3),methods(1).config.velocity_tolerance_m_s,'k:','HandleVisibility','off');
yline(axesList(5),1,'k:','HandleVisibility','off');
yline(axesList(6),0,'k:','HandleVisibility','off');
titles = {'Relative trajectory','Position error','Relative speed','Accumulated control effort', ...
    'Thrust / physical limit','CLF decay residual: positive = violation'};
ylabels = {'y (m)','Distance (m)','Speed (m/s)','Delta-v (m/s)','Thrust fraction','Residual / V (1/s)'};
for k = 1:6
    title(axesList(k),titles{k},'Interpreter','none','Color',[.1 .1 .1]);
    ylabel(axesList(k),ylabels{k}); xlabel(axesList(k),'Time (orbits)');
end
xlabel(axesList(1),'x (m)');
axesList(6).YAxis.Exponent = 0;
legend(axesList(1),handles,labels,'Location','best','Interpreter','none', ...
    'Color','w','TextColor',[.1 .1 .1]);
legend(axesList(6),clfHandles,clfLabels,'Location','best','Interpreter','none', ...
    'Color','w','TextColor',[.1 .1 .1]);
title(layout,'Same saved starting state; seed 0 examples. Tables report all seeds and cases.', ...
    'Color',[.1 .1 .1]);
set(findall(fig,'Type','text'),'Color',[.1 .1 .1]);
exportgraphics(fig,destination,'Resolution',150);
close(fig);
end

function export_report_figures(results,methods,cases,folder)
% Prefer seed 0 for each learned controller. Use the first common saved case.
learned = zeros(1,2);
families = {'RL-LQR','RL-CLF'};
for j = 1:2
    candidates = find(strcmp({methods.family},families{j}));
    if ~isempty(candidates)
        [~,first] = min([methods(candidates).seed]);
        learned(j) = candidates(first);
    end
end
baselines = find(ismember({methods.mode},{'lqr','clf'}));
available = find(learned > 0);
selected = [baselines,learned(available)];
commonCase = find(all(~cellfun(@isempty,results(selected,:)),1),1);
if ~isfolder(folder), mkdir(folder); end
if ~isempty(available) && ~isempty(commonCase)
    plot_report_controls(results,methods,available,learned,commonCase,cases,folder);
end
if ~isempty(available) && any(~cellfun(@isempty,results(learned(available),:)),'all')
    plot_report_trajectories(results,methods,learned(available),commonCase,folder);
end
if ~isempty(commonCase)
    clfMethods = selected(ismember({methods(selected).mode},{'clf','rl_clf'}));
    plot_report_clf(results,methods,clfMethods,commonCase,cases,folder);
end
end

function plot_report_controls(results,methods,available,learned,caseIndex,cases,folder)
fig = report_figure([1100,840]);
cleanup = onCleanup(@() close(fig));
layout = tiledlayout(fig,2,numel(available),'TileSpacing','compact','Padding','compact');
caseNote = sprintf('Shared test case %d (initial-state seed %d)',caseIndex,cases.case_seed(caseIndex));
title(layout,caseNote,'Color',[.1 .1 .1]);

allPaths = results([available,learned(available)],caseIndex);
[xLimits,yLimits] = report_trajectory_limits(allPaths);
rlPaths = results(learned(available),caseIndex);
durations = cellfun(@(r) r.metrics.time_revolutions,rlPaths);
endOrbit = max(1,ceil(max(durations)));
axisColors = [0 .38 .66; .78 .31 .14; .16 .55 .37];
familyColors = [0 .38 .66; .48 .27 .68];
for k = 1:numel(available)
    baseline = available(k);
    rl = learned(baseline);
    ax = report_axes(layout,k);
    fixed = results{baseline,caseIndex};
    r = results{rl,caseIndex};
    plot(ax,fixed.state(:,1),fixed.state(:,2),'--','Color',[.33 .36 .40], ...
        'LineWidth',1.45,'DisplayName',methods(baseline).family);
    plot(ax,r.state(:,1),r.state(:,2),'Color',familyColors(baseline,:), ...
        'LineWidth',1.7,'DisplayName',methods(rl).family);
    mark_report_endpoints(ax,r);
    set_report_xy(ax,xLimits,yLimits);
    title(ax,sprintf('(%c) %s trajectories','a'+k-1,upper(methods(baseline).mode)));
    legend(ax,'Location','northoutside','Orientation','horizontal','NumColumns',2);

    ax = report_axes(layout,k+numel(available));
    config = methods(rl).config;
    orbit = r.time_s/config.orbit_period_s;
    components = {'$u_x$','$u_y$','$u_z$'};
    for dimension = 1:3
        plot(ax,orbit,1e5*r.acceleration(:,dimension),'Color',axisColors(dimension,:), ...
            'LineWidth',1.25,'DisplayName',components{dimension});
    end
    plot(ax,orbit,1e5*vecnorm(r.acceleration,2,2),'Color',[.17 .17 .17], ...
        'LineWidth',1.45,'DisplayName','$\|u\|$');
    cap = config.thrust_n./max(r.state(:,7),config.minimum_mass_kg);
    plot(ax,orbit,1e5*cap,':','Color',[.26 .26 .26],'LineWidth',1.55, ...
        'DisplayName','$T_{\max}/m(t)$');
    xlim(ax,[0,endOrbit]);
    capMax = max(1e5*cap);
    ylim(ax,[-1.12,1.12]*capMax);
    xlabel(ax,'Elapsed orbits');
    ylabel(ax,'Acceleration (10^{-5} m/s^2)');
    title(ax,sprintf('(%c) %s acceleration','a'+k+numel(available)-1,methods(rl).label));
    legend(ax,'Location','southoutside','Orientation','horizontal', ...
        'NumColumns',5,'Interpreter','latex');
end
save_report_figure(fig,folder,'01_trajectories_and_acceleration');
end

function plot_report_trajectories(results,methods,indices,highlightCase,folder)
fig = report_figure([1100,570]);
cleanup = onCleanup(@() close(fig));
layout = tiledlayout(fig,1,numel(indices),'TileSpacing','compact','Padding','compact');
title(layout,'Rendezvous trajectories across the saved starting states','Color',[.1 .1 .1]);
[xLimits,yLimits] = report_trajectory_limits(results(indices,:));
for k = 1:numel(indices)
    m = indices(k);
    ax = report_axes(layout,k);
    valid = find(~cellfun(@isempty,results(m,:)));
    if isempty(valid), continue; end
    example = highlightCase;
    if isempty(example), example = valid(1); end
    for j = valid
        r = results{m,j};
        plot(ax,r.state(:,1),r.state(:,2),'Color',[.76 .78 .82], ...
            'LineWidth',.7,'HandleVisibility','off');
    end
    r = results{m,example};
    color = [0 .38 .66];
    if strcmp(methods(m).mode,'rl_clf'), color = [.48 .27 .68]; end
    plot(ax,r.state(:,1),r.state(:,2),'Color',color,'LineWidth',1.8, ...
        'DisplayName',sprintf('Example case %d',example));
    mark_report_endpoints(ax,r);
    set_report_xy(ax,xLimits,yLimits);
    title(ax,sprintf('(%c) %s (%d cases)','a'+k-1,methods(m).label,numel(valid)));
    legend(ax,'Location','northoutside','Orientation','horizontal');
end
save_report_figure(fig,folder,'02_test_trajectory_overlays');
end

function plot_report_clf(results,methods,indices,caseIndex,cases,folder)
if isempty(indices), return; end
fig = report_figure([1100,420]);
cleanup = onCleanup(@() close(fig));
layout = tiledlayout(fig,1,numel(indices),'TileSpacing','compact','Padding','compact');
title(layout,sprintf('CLF decay on shared test case %d (initial-state seed %d)', ...
    caseIndex,cases.case_seed(caseIndex)),'Color',[.1 .1 .1]);
axesList = gobjects(1,numel(indices));
for k = 1:numel(indices)
    m = indices(k);
    r = results{m,caseIndex};
    ax = report_axes(layout,k);
    axesList(k) = ax;
    orbit = r.time_s/methods(m).config.orbit_period_s;
    residual = NaN(size(r.V_frozen_P));
    positiveV = r.V_frozen_P > 0;
    residual(positiveV) = 1e3*r.clf_residual_frozen_P(positiveV)./r.V_frozen_P(positiveV);
    yline(ax,0,':','Color',[.25 .25 .25],'HandleVisibility','off');
    plot(ax,orbit,residual,'Color',[0 .38 .66],'LineWidth',1.3,'DisplayName','Decay residual');
    infeasible = r.clf_feasible == 0 & positiveV;
    plot(ax,orbit(infeasible),residual(infeasible),'.','Color',[.78 .31 .14], ...
        'MarkerSize',8,'DisplayName','Infeasible samples');
    xlabel(ax,'Elapsed orbits');
    ylabel(ax,'$(\dot V + \lambda V)/V\ (10^{-3}\,\mathrm{s}^{-1})$','Interpreter','latex');
    title(ax,methods(m).label,'Interpreter','none');
    legend(ax,'Location','southoutside','Orientation','horizontal');
end
linkaxes(axesList,'xy');
save_report_figure(fig,folder,'03_clf_decay_residual');
end

function fig = report_figure(sizePixels)
fig = figure('Visible','off','Color','w','Position',[50,50,sizePixels]);
end

function ax = report_axes(layout,index)
ax = nexttile(layout,index);
hold(ax,'on'); grid(ax,'on'); box(ax,'on');
set(ax,'Color','w','XColor',[.12 .12 .12],'YColor',[.12 .12 .12], ...
    'GridAlpha',.15,'FontSize',12,'LineWidth',.8,'TickDir','out');
end

function [xLimits,yLimits] = report_trajectory_limits(trajectories)
trajectories = trajectories(~cellfun(@isempty,trajectories));
paths = cellfun(@(r) r.state(:,1:2),trajectories(:),'UniformOutput',false);
xy = [zeros(1,2);vertcat(paths{:})];
low = min(xy,[],1);
high = max(xy,[],1);
center = (low+high)/2;
radius = .56*max([high-low,1]);
xLimits = center(1) + [-radius,radius];
yLimits = center(2) + [-radius,radius];
end

function set_report_xy(ax,xLimits,yLimits)
axis(ax,'equal');
xlim(ax,xLimits); ylim(ax,yLimits);
xlabel(ax,'Relative x (m)'); ylabel(ax,'Relative y (m)');
end

function mark_report_endpoints(ax,result)
plot(ax,result.state(1,1),result.state(1,2),'o','Color',[.15 .15 .15], ...
    'MarkerFaceColor','w','MarkerSize',6,'LineWidth',1.15,'DisplayName','Start');
plot(ax,0,0,'+','Color',[.15 .15 .15],'MarkerSize',8,'LineWidth',1.4,'DisplayName','Target');
end

function save_report_figure(fig,folder,stem)
set(findall(fig,'Type','text'),'Color',[.1 .1 .1]);
set(findall(fig,'Type','legend'),'Color','w','TextColor',[.1 .1 .1],'Box','off');
exportgraphics(fig,fullfile(folder,[stem '.png']),'Resolution',300,'BackgroundColor','white');
exportgraphics(fig,fullfile(folder,[stem '.pdf']),'ContentType','vector','BackgroundColor','white');
end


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


function [A,B] = cwh_matrices(n)
%CWH_MATRICES x = [position(3); velocity(3)], input u = acceleration(3).
A = zeros(6);
A(1:3,4:6) = eye(3);
A(4,1) = 3*n^2;
A(4,5) = 2*n;
A(5,4) = -2*n;
A(6,3) = -n^2;
B = [zeros(3); eye(3)];
end


function dy = spacecraft_dynamics(y,u,c)
%SPACECRAFT_DYNAMICS Relative motion, actual-thrust mass loss, and delta-v.
mass = max(y(7),c.minimum_mass_kg);
dy = [c.A*y(1:6)+c.B*u; ...
    -mass*norm(u)/(c.isp_s*c.g0_m_s2); norm(u)];
end


function [K,P,S] = lqr_clf_matrices(Q,R,c)
%LQR_CLF_MATRICES LQR gain, then the separate Lyapunov matrix used for CLF.
% Uses toolbox functions when present; otherwise solves the same equations.
A = c.A; B = c.B;
D = diag(c.state_scale);
us = c.thrust_n/c.initial_mass_kg;
Qn = D'*Q*D;

if exist('lqr','file') == 2
    [K,S] = lqr(A,B,Q,R);
else
    % Normalize units and time before the Hamiltonian/Schur CARE solve.
    ts = 1/c.mean_motion;
    An = ts*(D\A*D);
    Bn = ts*(D\B)*us;
    Rn = R*us^2;
    H = [An, -Bn*(Rn\Bn'); -Qn, -An'];
    [U,T] = schur(H,'real');
    assert(sum(real(ordeig(T)) < 0) == 6, 'CARE stable subspace is not separated.');
    [U,~] = ordschur(U,T,'lhp');
    assert(rcond(U(1:6,1:6)) > 1e-12, 'CARE subspace is ill-conditioned.');
    Sn = real(U(7:12,1:6)/U(1:6,1:6));
    Sn = (Sn+Sn')/2;
    S = D'\(ts*Sn)/D;
    K = R\(B'*S);
end

Ac = A-B*K;
assert(all(real(eig(Ac)) < 0), 'The unsaturated LQR closed loop is not stable.');
if exist('lyap','file') == 2
    P = lyap(Ac',Q); % Ac'*P + P*Ac = -Q
else
    Acn = D\Ac*D;
    L = kron(eye(6),Acn') + kron(Acn',eye(6));
    Pn = reshape(-L\Qn(:),6,6);
    P = D'\Pn/D;
end
P = (P+P')/2;

% Reject a bad numerical solve instead of silently applying its controller.
care = A'*S+S*A-S*B*(R\B')*S+Q;
lyapunov = Ac'*P+P*Ac+Q;
assert(norm(D'*care*D,'fro')/norm(Qn,'fro') < 1e-6, 'Large CARE residual.');
assert(norm(D'*lyapunov*D,'fro')/norm(Qn,'fro') < 1e-7, 'Large Lyapunov residual.');
assert(all(eig(D'*P*D) > 0), 'P is not positive definite.');
end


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


function observation = policy_observation(state,time_s,best_error,c)
%POLICY_OBSERVATION Exactly the observation scaling used during training.
observation = [state(1:6)./c.state_scale; state(7)/c.initial_mass_kg];
if strcmp(c.observation_mode,'markov9')
    remaining = max(0,1-time_s/(c.max_revolutions*c.orbit_period_s));
    observation = [observation; remaining; log1p(best_error/100)];
end
observation = single(observation);
end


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
