function summary = run_demo(policyFiles)
%RUN_DEMO Run this first. With no export, it compares the two fixed controls.
folder = fileparts(mfilename('fullpath'));
if nargin < 1
    policyFiles = {};
    clfName = 'course_smoke_clf_lqr_reference.mat';
    if ~isfile(fullfile(folder,'exports',clfName)), clfName = 'course_smoke_clf.mat'; end
    for name = {'policy.mat','course_smoke_lqr.mat',clfName}
        path = fullfile(folder,'exports',name{1});
        if isfile(path), policyFiles{end+1} = path; end %#ok<AGROW>
        if strcmp(name{1},'policy.mat') && ~isempty(policyFiles), break; end
    end
end
if isempty(policyFiles)
    fprintf('No exported policy found. Running fixed LQR and CLF only.\n');
end
summary = compare_controllers(policyFiles,1);
end
