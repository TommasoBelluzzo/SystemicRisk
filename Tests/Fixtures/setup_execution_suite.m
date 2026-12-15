function setup_execution_suite(test_case,root)

    paths = {
        fullfile(root,'Core','Data')
        fullfile(root,'Core','Metrics')
        fullfile(root,'Core','Models')
        fullfile(root,'Core','Stats')
        fullfile(root,'Functions','Data')
        fullfile(root,'Functions','Dataset')
        fullfile(root,'Functions','Plotting')
        fullfile(root,'Functions','Measures')
        fullfile(root,'Functions','Utilities')
        fullfile(root,'Functions','Validation')
        fullfile(root,'Tests','Utilities')
    };

    for i = 1:numel(paths)
        test_case.applyFixture(matlab.unittest.fixtures.PathFixture(paths{i}));
    end

    raw = jsondecode(fileread(fullfile(root,'Tests','Fixtures','configuration.json')));
    raw.execution.dataset = 'source.mat';
    raw.execution.mode = 'serial';
    raw.analysis.dataset = false;
    raw.analysis.comparison = false;
    raw.analysis.measures = [];
    raw.execution.show_progress = false;
    raw.execution.output_directory = 'Output';
    raw.comparison.cutoff = 101;
    raw.comparison.max_lag = 1;
    raw.comparison.logistic_weight = 0;
    raw.comparison.predictive_power_weight = 0;
    raw.comparison.price_discovery_weight = 0;
    % Borrow an existing compatible pool; the build task owns pool creation and cleanup.
    pool = [];

    if (~strcmp(getenv('SYSTEMICRISK_TEST_SERIAL'),'1') && ~isempty(which('gcp')) && license('test','Distrib_Computing_Toolbox'))
        try
            pool = gcp('nocreate');

            if (~isempty(pool) && ~isa(pool,'parallel.ThreadPool') && pool.Connected && ~pool.Busy && isa(pool.Cluster,'parallel.cluster.Local'))
                raw.execution.mode = 'parallel';
                raw.execution.parallel_profile = pool.Cluster.Profile;
                raw.execution.workers = pool.NumWorkers;
            else
                pool = [];
            end
        catch exception
            warning('SystemicRisk:TestParallelUnavailable','Using serial tests:\n%s', ...
                getReport(exception,'extended','hyperlinks','off'));
            pool = [];
        end
    end

    test_case.TestData.Pool = pool;
    test_case.TestData.ReferenceConfiguration = raw;
    test_case.TestData.VersionPath = fullfile(root,'VERSION');

end
