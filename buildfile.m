function plan = buildfile()

    if (isMATLABReleaseOlderThan("R2022b"))
        error('SystemicRisk:UnsupportedVersion','The minimum required MATLAB version is R2022b.');
    end

    plan = buildplan(localfunctions);
    plan.DefaultTasks = ["check" "test"];

end

function checkTask(context)

    sources = ["Core" "Functions" "Tests" "analyze.m" "initialize.m" "run.m" "buildfile.m"];
    errors = 0;

    for i = 1:numel(sources)
        issues = codeIssues(fullfile(context.Plan.RootFolder,sources(i)));
        errors = errors + nnz(string(issues.Issues.Severity) == "error");

        if (~isempty(issues.Issues))
            disp(issues.Issues);
        end
    end

    if (errors > 0)
        error('SystemicRisk:CodeIssues','Code Analyzer reported %d error(s).',errors);
    end

end

function coverageTask(context)

    run_tests(context.Plan.RootFolder,true);

end

function testTask(context)

    run_tests(context.Plan.RootFolder,false);

end

function run_tests(root,coverage)

    original_path = path();
    cleanup = onCleanup(@()path(original_path));

    addpath(fullfile(root,"Core","Metrics"),fullfile(root,"Core","Models"),fullfile(root,"Core","Utilities"));

    output_dir = fullfile(root,"build");

    if (~isfolder(output_dir))
        mkdir(output_dir);
    end

    suite = matlab.unittest.TestSuite.fromFolder(fullfile(root,"Tests"),IncludingSubfolders=true);

    if (isempty(suite))
        error('SystemicRisk:EmptyTestSuite','No automated tests were discovered.');
    end

    runner = matlab.unittest.TestRunner.withTextOutput();
    runner.addPlugin(matlab.unittest.plugins.XMLPlugin.producingJUnitFormat(fullfile(output_dir,"test-results.xml")));

    if (coverage)
        format = matlab.unittest.plugins.codecoverage.CoberturaFormat(fullfile(output_dir,"coverage.xml"));
        plugin = matlab.unittest.plugins.CodeCoveragePlugin.forFolder(fullfile(root,"Core"),IncludingSubfolders=true,Producing=format);
        runner.addPlugin(plugin);
    end

    results = runner.run(suite);
    assertSuccess(results);

end