function tests = test_execution()

    tests = functiontests(localfunctions);

end

function setupOnce(test_case)

    root = string(fileparts(fileparts(mfilename('fullpath'))));
    test_case.applyFixture(matlab.unittest.fixtures.PathFixture(fullfile(root,'Tests','Fixtures')));
    setup_execution_suite(test_case,root);
    test_case.TestData.ReferenceDataset = load_test_dataset(false);

end

function clear_test_functions(names)

    for i = 1:numel(names)
        clear(char(names(i)));
    end

end

function [results,directory] = execute_expected_diagnostic(test_case,configuration,message) %#ok<INUSD>

    % Capture deliberate failure, cancellation or partial plotting diagnostics.
    [diagnostics,results,directory] = evalc('execute_measures(configuration,test_case.TestData.Dataset,test_case.TestData.Root,fullfile(test_case.TestData.Root,''configuration.json''))');
    verifyTrue(test_case,contains(diagnostics,message),diagnostics);

end

function value = failing_task(~) %#ok<STOUT>

    error('SystemicRisk:TestTaskFailure','Expected task failure.');

end

function install_analysis_fixtures(test_case,names,override_name,override_body)

    % Only lifecycle tests that assert analysis behavior create these doubles.
    directory = fullfile(test_case.TestData.Root,'analysis_stubs');
    mkdir(directory);

    for i = 1:numel(names)
        name = names(i);
        identifier = erase(erase(name,"analyze_"),"_result");
        body = "    plotter(@(id)figure('Name','" + identifier + "_fixture','Tag',id,'Visible','off'));";

        if (name == override_name)
            body = override_body;
        end

        path = fullfile(directory,name + ".m");
        file_id = fopen(path,'wt');
        assertNotEqual(test_case,file_id,-1);
        cleanup = onCleanup(@()fclose(file_id));

        if (name == "analyze_dataset")
            fprintf(file_id,'function %s(~,~,~,plotter)\n',name);
        else
            fprintf(file_id,'function %s(~,~,~,~,plotter)\n',name);
        end

        for j = 1:numel(body)
            fprintf(file_id,'%s\n',body(j));
        end

        fprintf(file_id,'end\n');
        clear cleanup;
    end

    test_case.applyFixture(matlab.unittest.fixtures.PathFixture(directory));
    rehash();
    clear_test_functions(names);
    test_case.addTeardown(@()clear_test_functions(names));

    for i = 1:numel(names)
        assertEqual(test_case,string(which(char(names(i)))),fullfile(directory,names(i) + ".m"));
    end

end

function install_runner_override(test_case,name,body)

    % Failure/cancellation only; the real preflight remains active.
    directory = fullfile(test_case.TestData.Root,'runner_stub');
    mkdir(directory);
    path = fullfile(directory,name + ".m");
    file_id = fopen(path,'wt');
    assertNotEqual(test_case,file_id,-1);
    cleanup = onCleanup(@()fclose(file_id));
    fprintf(file_id,'function [result,stopped] = %s(~,~,~)\n',name);

    for i = 1:numel(body)
        fprintf(file_id,'%s\n',body(i));
    end

    fprintf(file_id,'end\n');
    clear cleanup;
    test_case.applyFixture(matlab.unittest.fixtures.PathFixture(directory));
    rehash();
    clear_test_functions(name);
    test_case.addTeardown(@()clear_test_functions(name));
    assertEqual(test_case,string(which(char(name))),path);

end

function value = parallel_recovery_task(delay)

    if (delay == 0)
        error('SystemicRisk:TestTaskFailure','Expected parallel task failure.');
    end

    pause(delay);
    value = delay;

end

function prepare_case(test_case)

    % Retain the reference sample and only fields required by the real workflow families.
    % The configured full rolling window must support the GPD tail fraction.
    dataset = test_case.TestData.ReferenceDataset;
    fields = {'SchemaVersion','Dates','FirmNames','Returns','DefaultDates','IndexName','IndexReturns', ...
        'Capitalizations','Liabilities','Currency'};
    dataset = orderfields(rmfield(dataset,setdiff(fieldnames(dataset),fields)),fields);
    dataset.DefaultDates(4) = dataset.Dates(241);
    raw = test_case.TestData.ReferenceConfiguration;
    raw.measures.component.window_length = 126;
    raw.measures.component.catfin_gpd_threshold = 0.10;
    setup_execution_case(test_case,raw,dataset);
    decision = preflight_component(test_case.TestData.Dataset,test_case.TestData.Configuration.Measures.Component);
    assertTrue(test_case,decision.Eligible,decision.Message);

end

function bytes = read_bytes(path)

    file_id = fopen(path,'rb');
    assert(file_id ~= -1);
    cleanup = onCleanup(@()fclose(file_id));
    bytes = fread(file_id,Inf,'*uint8');

end

function [execution,dataset,configuration,results] = read_test_execution(project_root,result_directory)

    % Read this test's own output directly; there is no production archive loader.
    contents = load(fullfile(result_directory,'execution.mat'),'execution');
    execution = contents.execution;
    dataset = load_dataset(fullfile(result_directory,'dataset.mat'),true);
    configuration = load_configuration(project_root,fullfile(result_directory,'configuration.json'));
    families = get_measure_families();
    [~,order] = sort([families.Identifier]);
    families = families(order);
    results = struct();

    for i = 1:numel(families)
        family = families(i);

        if (ismember(family.Identifier,execution.CompletedFamilies))
            contents = load(fullfile(result_directory,family.Identifier + ".mat"),'result');
            family.Validate(contents.result,dataset,configuration.Measures.(family.Name));
            results.(family.Name) = contents.result;
        end
    end

    if (ismember("comparison",execution.CompletedFamilies))
        contents = load(fullfile(result_directory,'comparison.mat'),'result');
        validate_comparison_result(contents.result,dataset,configuration.Comparison,results);
        results.Comparison = contents.result;
    end

end

function test_analysis_failure_does_not_block_measures(test_case)

    prepare_case(test_case);
    raw = jsondecode(fileread(fullfile(test_case.TestData.Root,'configuration.json')));
    raw.analysis.dataset = true;
    raw.analysis.measures = {'component'};
    raw.analysis.comparison = true;
    raw.analysis.smoothing_window = 253;
    configuration = write_configuration(test_case.TestData.Root,raw);

    assertGreaterThan(test_case,configuration.Analysis.SmoothingWindow,size(test_case.TestData.Dataset.Returns,1));

    [diagnostics,results,directory] = evalc('execute_measures(configuration,test_case.TestData.Dataset,test_case.TestData.Root,fullfile(test_case.TestData.Root,''configuration.json''))');

    verifyTrue(test_case,contains(diagnostics,'SystemicRisk:InvalidSmoothingWindow'));
    verifyFalse(test_case,contains(diagnostics,'Error in execute_measures'));

    contents = load(fullfile(directory,'execution.mat'),'execution');
    execution = contents.execution;

    verifyEqual(test_case,execution.Status,"partial");
    verifyEqual(test_case,execution.ExpectedFamilies,"component");
    verifyEqual(test_case,execution.CompletedFamilies,"component");
    verifyEmpty(test_case,execution.SkippedFamilies);

    verifyFalse(test_case,execution.DatasetAnalyzed);
    verifyEmpty(test_case,execution.AnalyzedFamilies);

    verifyTrue(test_case,isfield(results,'Component'));
    verifyTrue(test_case,isfile(fullfile(directory,'component.mat')));

    assertEqual(test_case,numel(execution.Errors),1);

    diagnostic = execution.Errors(1);

    verifyEqual(test_case,diagnostic.Family,"");
    verifyEqual(test_case,diagnostic.Stage,"analysis");
    verifyEqual(test_case,diagnostic.Identifier,"SystemicRisk:InvalidSmoothingWindow");
    verifyEqual(test_case,diagnostic.Message,"The smoothing window must not exceed the number of observations.");
    verifyNotEmpty(test_case,diagnostic.Stack);

end

function test_analysis_failure_recovery(test_case)

    prepare_case(test_case);
    raw = jsondecode(fileread(fullfile(test_case.TestData.Root,'configuration.json')));
    raw.measures.cross_sectional.enabled = true;
    raw.analysis.dataset = true;
    raw.analysis.measures = {'component','cross_sectional'};
    raw.analysis.comparison = true;
    configuration = write_configuration(test_case.TestData.Root,raw);
    install_analysis_fixtures(test_case,["analyze_dataset","analyze_component_result","analyze_cross_sectional_result","analyze_comparison_result"],"analyze_component_result",...
        "    plotter(@(~)error('SystemicRisk:TestPlotFailure','Expected plotting failure.'));");
    state = warning('on','MATLAB:SystemicRisk');
    test_case.addTeardown(@warning,state);

    [results,directory] = execute_expected_diagnostic(test_case,configuration,'Expected plotting failure.');
    contents = load(fullfile(directory,'execution.mat'),'execution');
    execution = contents.execution;

    verifyEqual(test_case,execution.Status,"partial");
    verifyEqual(test_case,execution.CompletedFamilies,["component","cross_sectional","comparison"]);

    verifyEqual(test_case,execution.ExpectedAnalysisFamilies,["component","cross_sectional","comparison"]);
    verifyEqual(test_case,execution.AnalyzedFamilies,["cross_sectional","comparison"]);
    verifyEqual(test_case,fieldnames(results),{'Component';'CrossSectional';'Comparison'});

    verifyEqual(test_case,[execution.PlotCounts.Family],["dataset","component","cross_sectional","comparison"]);
    verifyEqual(test_case,[execution.PlotCounts.Saved],[1 0 1 1]);
    verifyEqual(test_case,[execution.PlotCounts.Failed],[0 1 0 0]);

    assertEqual(test_case,numel(execution.Errors),1);
    verifyEqual(test_case,execution.Errors.Family,"component");
    verifyEqual(test_case,execution.Errors.Stage,"analysis");
    verifyEqual(test_case,execution.Errors.Identifier,"SystemicRisk:TestPlotFailure");
    verifyEqual(test_case,execution.Errors.Message,"Expected plotting failure.");
    verifyNotEmpty(test_case,execution.Errors.Stack);
    verifyTrue(test_case,contains(execution.Errors.Report,"Expected plotting failure."));

    verifyTrue(test_case,isfile(fullfile(directory,'component.mat')));
    verifyTrue(test_case,isfile(fullfile(directory,'cross_sectional.mat')));

end

function test_analysis_order(test_case)

    prepare_case(test_case);
    raw = jsondecode(fileread(fullfile(test_case.TestData.Root,'configuration.json')));
    raw.measures.cross_sectional.enabled = true;
    raw.analysis.dataset = true;
    raw.analysis.measures = {'cross_sectional','component'};
    raw.analysis.comparison = true;
    configuration = write_configuration(test_case.TestData.Root,raw);
    install_analysis_fixtures(test_case,["analyze_dataset","analyze_component_result","analyze_cross_sectional_result","analyze_comparison_result"],"analyze_component_result",...
        ["    root = fileparts(fileparts(mfilename('fullpath')));"; ...
         "    assert(numel(dir(fullfile(root,'Output','*','analysis','dataset_*.fig'))) == 1);"; ...
         "    assert(numel(dir(fullfile(root,'Output','*','component.mat'))) == 1);"; ...
         "    assert(isempty(dir(fullfile(root,'Output','*','cross_sectional.mat'))));"; ...
         "    plotter(@(id)figure('Name','component_fixture','Tag',id,'Visible','off'));" ]);
    [~,directory] = execute(test_case,configuration);
    contents = load(fullfile(directory,'execution.mat'),'execution');
    execution = contents.execution;

    verifyEqual(test_case,execution.Status,"completed");
    verifyTrue(test_case,execution.DatasetAnalyzed);
    verifyTrue(test_case,isfile(fullfile(directory,'comparison.mat')));
    verifyNotEmpty(test_case,dir(fullfile(directory,'analysis','comparison_*.fig')));
    verifyEqual(test_case,execution.AnalyzedFamilies,["component","cross_sectional","comparison"]);

end

function test_cancelled_execution(test_case)

    prepare_case(test_case);
    configuration = test_case.TestData.Configuration;

    decision = preflight_component(test_case.TestData.Dataset,configuration.Measures.Component);

    assertTrue(test_case,decision.Eligible);

    install_runner_override(test_case,"run_component",["    result = [];";"    stopped = true;"]);
    rng_before = rng();

    [results,directory] = execute_expected_diagnostic(test_case,configuration,'Component Measures execution was cancelled.');

    verifyEqual(test_case,rng(),rng_before);
    verifyEmpty(test_case,fieldnames(results));

    contents = load(fullfile(directory,'execution.mat'),'execution');

    verifyEqual(test_case,contents.execution.Status,"cancelled");
    verifyEmpty(test_case,contents.execution.Errors);
    verifyEmpty(test_case,contents.execution.CompletedFamilies);
    verifyEmpty(test_case,contents.execution.AnalyzedFamilies);
    verifyFalse(test_case,isfile(fullfile(directory,'component.mat')));

end

function test_comparison_cross_quantilogram_family(test_case)

    prepare_case(test_case);
    raw = jsondecode(fileread(fullfile(test_case.TestData.Root,'configuration.json')));
    raw.measures.cross_sectional.enabled = true;
    raw.measures.cross_quantilogram.enabled = true;
    raw.measures.cross_quantilogram.window_length = raw.measures.component.window_length;
    raw.measures.cross_quantilogram.max_lag = 10;
    raw.measures.cross_quantilogram.bootstrap_iterations = 10;
    raw.measures.cross_quantilogram.min_subsample_fraction = 0;
    raw.comparison.cutoff = raw.measures.component.window_length + 1;
    configuration = write_configuration(test_case.TestData.Root,raw);
    dataset = rmfield(test_case.TestData.Dataset,{'Capitalizations','Liabilities','Currency'});

    test_case.TestData.Dataset = persist_test_dataset(configuration.Execution.Dataset,dataset);
    [results,directory] = execute_expected_diagnostic(test_case,configuration,'cross_sectional (skipped):');
    contents = load(fullfile(directory,'execution.mat'),'execution');
    execution = contents.execution;

    verifyEqual(test_case,execution.Status,"partial");
    verifyEqual(test_case,execution.ExpectedFamilies,["component","cross_quantilogram","cross_sectional","comparison"]);
    verifyEqual(test_case,execution.CompletedFamilies,["component","cross_quantilogram","comparison"]);
    verifyEqual(test_case,fieldnames(results),{'Component';'CrossQuantilogram';'Comparison'});
    verifyEmpty(test_case,execution.Errors);

    assertEqual(test_case,numel(execution.SkippedFamilies),1);
    verifyEqual(test_case,execution.SkippedFamilies.Family,"cross_sectional");
    verifyEqual(test_case,execution.SkippedFamilies.Identifier,"SystemicRisk:InvalidCrossSectionalDataset");
    verifyTrue(test_case,isfile(fullfile(directory,'comparison.mat')));
    verifyTrue(test_case,ismember("CQ-CQI",results.Comparison.MeasureLabels));
    verifyFalse(test_case,ismember("CQ-PCQI",results.Comparison.MeasureLabels));
    verifyEqual(test_case,results.Component.ExecutionSerial,results.CrossQuantilogram.ExecutionSerial);

    [manifest,~,~,loaded] = read_test_execution(test_case.TestData.Root,directory);

    verifyEqual(test_case,manifest,execution);
    verifyTrue(test_case,isequaln(loaded,results));

end

function test_comparison_failure_recovery(test_case)

    prepare_case(test_case);
    raw = jsondecode(fileread(fullfile(test_case.TestData.Root,'configuration.json')));
    raw.measures.cross_sectional.enabled = true;
    raw.analysis.dataset = true;
    raw.analysis.measures = {'component','cross_sectional'};
    raw.analysis.comparison = true;
    raw.comparison.cutoff = numel(test_case.TestData.Dataset.Dates);
    configuration = write_configuration(test_case.TestData.Root,raw);
    install_analysis_fixtures(test_case,["analyze_dataset","analyze_component_result","analyze_cross_sectional_result","analyze_comparison_result"],"",strings(0,1));

    [results,directory] = execute_expected_diagnostic(test_case,configuration,'comparison (computation):');
    contents = load(fullfile(directory,'execution.mat'),'execution');
    execution = contents.execution;

    verifyEqual(test_case,execution.Status,"partial");
    verifyEqual(test_case,execution.ExpectedFamilies,["component","cross_sectional","comparison"]);
    verifyEqual(test_case,execution.CompletedFamilies,["component","cross_sectional"]);
    verifyEqual(test_case,execution.AnalyzedFamilies,execution.CompletedFamilies);

    assertEqual(test_case,numel(execution.Errors),1);
    verifyEqual(test_case,execution.Errors.Family,"comparison");
    verifyEqual(test_case,execution.Errors.Stage,"computation");
    verifyEqual(test_case,execution.Errors.Identifier,"SystemicRisk:InvalidComparisonDataset");
    verifyEqual(test_case,execution.Errors.Message,"At least 100 observations must remain after the comparison cutoff.");
    verifyNotEmpty(test_case,execution.Errors.Stack);
    verifyFalse(test_case,isfield(results,'Comparison'));
    verifyFalse(test_case,isfile(fullfile(directory,'comparison.mat')));

end

function test_completed_execution_round_trip(test_case)

    prepare_case(test_case);
    raw = jsondecode(fileread(fullfile(test_case.TestData.Root,'configuration.json')));
    raw.analysis.dataset = true;
    raw.analysis.measures = {'component'};
    raw.analysis.comparison = true;
    raw.execution.output_directory = 'Archived Results';
    configuration = write_configuration(test_case.TestData.Root,raw);
    install_analysis_fixtures(test_case,["analyze_dataset","analyze_component_result"],"",strings(0,1));
    source_bytes = read_bytes(configuration.Execution.Dataset);
    configuration_bytes = read_bytes(fullfile(test_case.TestData.Root,'configuration.json'));
    rng_before = rng();

    [results,directory] = execute(test_case,configuration);

    verifyEqual(test_case,rng(),rng_before);
    assertTrue(test_case,isfolder(directory));
    verifyEqual(test_case,string(fileparts(directory)),configuration.Execution.OutputDirectory);

    verifyTrue(test_case,isfile(fullfile(directory,'component.mat')));
    verify_archived_dataset(test_case,directory,source_bytes);

    verifyEqual(test_case,read_bytes(fullfile(directory,'configuration.json')),configuration_bytes);
    verifyEqual(test_case,read_bytes(fullfile(test_case.TestData.Root,'configuration.json')),configuration_bytes);

    variables = whos('-file',fullfile(directory,'component.mat'));

    verifyEqual(test_case,{variables.name},{'result'});

    % Saved executions must not silently preprocess an unmasked archive.
    contents = load(configuration.Execution.Dataset,'dataset');
    dataset = contents.dataset;
    save(fullfile(directory,'dataset.mat'),'dataset');

    assertError(test_case,@()load_dataset(fullfile(directory,'dataset.mat'),true),"SystemicRisk:InvalidDatasetValue");

    dataset = test_case.TestData.Dataset;
    save(fullfile(directory,'dataset.mat'),'dataset','-v7.3');

    delete(configuration.Execution.Dataset);
    delete(fullfile(test_case.TestData.Root,'configuration.json'));

    [manifest,dataset,archived,loaded] = read_test_execution(test_case.TestData.Root,directory);

    verifyEqual(test_case,manifest.Status,"completed");
    verifyEqual(test_case,manifest.SchemaVersion,5);

    verifyTrue(test_case,manifest.DatasetAnalysisRequested);
    verifyTrue(test_case,manifest.ComparisonAnalysisRequested);
    verifyEqual(test_case,manifest.ExpectedAnalysisFamilies,"component");
    verifyTrue(test_case,manifest.DatasetAnalyzed);
    verifyEqual(test_case,manifest.AnalyzedFamilies,"component");

    verifyEqual(test_case,[manifest.PlotCounts.Saved],[1 1]);
    verifyEqual(test_case,[manifest.PlotCounts.Failed],[0 0]);
    verifyEqual(test_case,numel(dir(fullfile(directory,'analysis','*.fig'))),2);

    verifyEqual(test_case,manifest.LibraryVersion,string(strtrim(fileread(test_case.TestData.VersionPath))));

    local_date = datetime('now','TimeZone','local');

    verifyEqual(test_case,manifest.ExecutionDate.TimeZone,local_date.TimeZone);
    verifyEqual(test_case,manifest.ExecutionEndDate.TimeZone,local_date.TimeZone);
    verifyEqual(test_case,loaded.Component.ExecutionDate.TimeZone,local_date.TimeZone);
    verifyEqual(test_case,loaded.Component.ResultDate.TimeZone,local_date.TimeZone);
    verifyNotEmpty(test_case,regexp(char(manifest.ExecutionSerial),'^[0-9a-f]{32}$','once'));

    [~,directory_name] = fileparts(directory);

    verifyNotEmpty(test_case,regexp(char(directory_name),'^[0-9]{8}_[0-9]{6}_[0-9]{3}_[0-9a-f]{32}$','once'));
    verifyEqual(test_case,directory_name,string(manifest.ExecutionDate,"yyyyMMdd_HHmmss_SSS") + "_" + manifest.ExecutionSerial);

    verifyEqual(test_case,dataset,test_case.TestData.Dataset);
    verifyEqual(test_case,archived,configuration);
    verifyTrue(test_case,isequaln(loaded,results));

    verifyEqual(test_case,loaded.Component.ExecutionSerial,manifest.ExecutionSerial);
    verifyEqual(test_case,loaded.Component.ExecutionDate,manifest.ExecutionDate);
    verifyTrue(test_case,loaded.Component.ResultDate <= manifest.ExecutionEndDate);

end

function test_configuration_snapshot_mismatch(test_case)

    prepare_case(test_case);
    configuration = test_case.TestData.Configuration;
    raw = jsondecode(fileread(fullfile(test_case.TestData.Root,'configuration.json')));
    raw.execution.random_seed = raw.execution.random_seed + 1;
    write_configuration(test_case.TestData.Root,raw);

    assertError(test_case,@()execute(test_case,configuration),"SystemicRisk:ExecutionInputChanged");
    verifyEmpty(test_case,dir(fullfile(configuration.Execution.OutputDirectory,'*','execution.mat')));

end

function test_dataset_analysis_failure_recovery(test_case)

    prepare_case(test_case);
    raw = jsondecode(fileread(fullfile(test_case.TestData.Root,'configuration.json')));
    raw.analysis.dataset = true;
    raw.analysis.measures = {'component'};
    raw.analysis.comparison = true;
    configuration = write_configuration(test_case.TestData.Root,raw);
    install_analysis_fixtures(test_case,["analyze_dataset","analyze_component_result"],"analyze_dataset",...
        "    error('SystemicRisk:TestDatasetAnalysisFailure','Expected dataset analysis failure.');");
    [results,directory] = execute_expected_diagnostic(test_case,configuration,'Expected dataset analysis failure.');
    contents = load(fullfile(directory,'execution.mat'),'execution');
    execution = contents.execution;

    verifyEqual(test_case,execution.Status,"partial");

    verifyFalse(test_case,execution.DatasetAnalyzed);
    verifyEqual(test_case,execution.AnalyzedFamilies,"component");
    verifyEqual(test_case,fieldnames(results),{'Component'});

    assertEqual(test_case,numel(execution.Errors),1);
    verifyEqual(test_case,execution.Errors.Family,"dataset");
    verifyEqual(test_case,execution.Errors.Stage,"analysis");
    verifyEqual(test_case,execution.Errors.Identifier,"SystemicRisk:TestDatasetAnalysisFailure");
    verifyEqual(test_case,execution.Errors.Message,"Expected dataset analysis failure.");
    verifyNotEmpty(test_case,execution.Errors.Stack);

end

function test_dataset_only_analysis(test_case)

    prepare_case(test_case);
    raw = jsondecode(fileread(fullfile(test_case.TestData.Root,'configuration.json')));
    raw.analysis.dataset = true;
    raw.analysis.comparison = true;
    raw.analysis.measures = [];
    configuration = write_configuration(test_case.TestData.Root,raw);
    install_analysis_fixtures(test_case,"analyze_dataset","",strings(0,1));

    [results,directory] = execute(test_case,configuration);
    contents = load(fullfile(directory,'execution.mat'),'execution');
    execution = contents.execution;

    verifyEqual(test_case,execution.Status,"completed");
    verifyEqual(test_case,execution.CompletedFamilies,"component");
    verifyTrue(test_case,execution.DatasetAnalysisRequested);
    verifyTrue(test_case,execution.DatasetAnalyzed);
    verifyTrue(test_case,execution.ComparisonAnalysisRequested);
    verifyEqual(test_case,execution.ExpectedAnalysisFamilies,strings(1,0));
    verifyEqual(test_case,execution.AnalyzedFamilies,strings(1,0));

    verifyEqual(test_case,[execution.PlotCounts.Family],"dataset");
    verifyFalse(test_case,isfield(results,'Comparison'));
    verifyEmpty(test_case,execution.Errors);

end

function test_dataset_snapshot_independence(test_case)

    prepare_case(test_case);
    configuration = test_case.TestData.Configuration;
    contents = load(configuration.Execution.Dataset,'dataset');
    dataset = contents.dataset;
    dataset.Returns(1,1) = dataset.Returns(1,1) + 0.01;
    save(configuration.Execution.Dataset,'dataset');
    source_bytes = read_bytes(configuration.Execution.Dataset);

    [results,directory] = execute(test_case,configuration);

    verifyTrue(test_case,isfield(results,'Component'));
    verify_archived_dataset(test_case,directory,source_bytes);

    verifyNotEqual(test_case,dataset.Returns(1,1),test_case.TestData.Dataset.Returns(1,1));

    contents = load(configuration.Execution.Dataset,'dataset');

    verifyTrue(test_case,isequaln(contents.dataset,dataset));

end

function test_execute_family_tasks_error_propagation(test_case)

    assertError(test_case,@()execute_family_tasks(@failing_task,{{1}},"serial",[],[],[0 1]),"SystemicRisk:TestTaskFailure");

end

function test_execute_family_tasks_invalid_progress_interval(test_case)

    assertError(test_case,@()execute_family_tasks(@plus,{{1,2}},"serial",[],[],[0.8 0.2]),"SystemicRisk:InvalidProgressRange");

end

function test_execute_family_tasks_parallel_failure_recovery(test_case)

    pool = test_case.TestData.Pool;
    assumeFalse(test_case,isempty(pool),"A compatible process pool is required for parallel verification.");
    assertTrue(test_case,isvalid(pool));
    assumeGreaterThanOrEqual(test_case,pool.NumWorkers,2,"At least two workers are required for parallel verification.");
    assertFalse(test_case,pool.Busy);

    task_arguments = {{0},{10},{10}};
    exception = [];

    try
        execute_family_tasks(@parallel_recovery_task,task_arguments,"parallel",pool,[],[0 1]);
    catch caught_exception
        exception = caught_exception;
    end

    assertClass(test_case,exception,'MException');
    report = getReport(exception,'extended','hyperlinks','off');
    verifyTrue(test_case,contains(report,"Expected parallel task failure."));
    verifyTrue(test_case,contains(report,"parallel_recovery_task"));

    assertTrue(test_case,isvalid(pool));
    assertTrue(test_case,pool.Connected);
    assertFalse(test_case,pool.Busy);
    verifyTrue(test_case,isequal(gcp('nocreate'),pool));

    [results,stopped] = execute_family_tasks(@plus,{{1,2},{3,4};{5,6},{7,8}},"parallel",pool,[],[0 1]);

    verifyFalse(test_case,stopped);
    verifyEqual(test_case,results,{3,7;11,15});

end

function test_execute_family_tasks_parallel_requires_pool(test_case)

    assertError(test_case,@()execute_family_tasks(@plus,{{1,2}},"parallel",[],[],[0 1]),"SystemicRisk:InvalidExecutionPool");

end

function test_execute_family_tasks_serial_multiple_stages(test_case)

    [first,stopped] = execute_family_tasks(@plus,{{1,2};{3,4}},"serial",[],[],[0 0.25]);

    verifyFalse(test_case,stopped);

    task_arguments = {{first{1},2};{first{2},2}};

    [second,stopped] = execute_family_tasks(@times,task_arguments,"serial",[],[],[0.25 1]);

    verifyFalse(test_case,stopped);
    verifyEqual(test_case,second,{6;14});

end

function test_execute_family_tasks_serial_order_and_shape(test_case)

    task_arguments = {{1,2},{3,4};{5,6},{7,8}};

    [results,stopped] = execute_family_tasks(@plus,task_arguments,"serial",[],[],[0 1]);

    verifyEqual(test_case,results,{3,7;11,15});
    verifyFalse(test_case,stopped);

end

function test_failed_execution_directory_uniqueness(test_case)

    prepare_case(test_case);
    raw = jsondecode(fileread(fullfile(test_case.TestData.Root,'configuration.json')));
    raw.measures.component.window_length = numel(test_case.TestData.Dataset.Dates);
    configuration = write_configuration(test_case.TestData.Root,raw);
    source_bytes = read_bytes(configuration.Execution.Dataset);
    configuration_bytes = read_bytes(fullfile(test_case.TestData.Root,'configuration.json'));
    rng_before = rng();

    [results,first_directory] = execute_expected_diagnostic(test_case,configuration,'component (skipped):');

    verifyEmpty(test_case,fieldnames(results));
    verifyEqual(test_case,rng(),rng_before);

    [results,second_directory] = execute_expected_diagnostic(test_case,configuration,'component (skipped):');

    verifyEmpty(test_case,fieldnames(results));
    verifyEqual(test_case,rng(),rng_before);
    verifyNotEqual(test_case,first_directory,second_directory);

    entries = dir(fullfile(configuration.Execution.OutputDirectory,'*','execution.mat'));

    assertEqual(test_case,numel(entries),2);

    directories = [string(first_directory) string(second_directory)];
    serials = strings(1,numel(directories));

    for i = 1:numel(directories)
        directory = directories(i);
        contents = load(fullfile(directory,'execution.mat'),'execution');
        execution = contents.execution;
        serials(i) = execution.ExecutionSerial;
        verifyEqual(test_case,execution.Status,"failed");
        verifyEqual(test_case,execution.LibraryVersion,string(strtrim(fileread(test_case.TestData.VersionPath))));
        verifyEmpty(test_case,execution.Errors);
        assertEqual(test_case,numel(execution.SkippedFamilies),1);
        verifyEqual(test_case,execution.SkippedFamilies.Family,"component");
        verifyEqual(test_case,execution.SkippedFamilies.Identifier,"SystemicRisk:InvalidComponentDataset");
        verifyNotEmpty(test_case,execution.SkippedFamilies.Reason);
        verifyEmpty(test_case,execution.CompletedFamilies);
        verifyEmpty(test_case,execution.AnalyzedFamilies);
        verifyFalse(test_case,isfile(fullfile(directory,'component.mat')));
        verify_archived_dataset(test_case,directory,source_bytes);
        verifyEqual(test_case,read_bytes(fullfile(directory,'configuration.json')),configuration_bytes);
    end

    verifyNotEqual(test_case,serials(1),serials(2));
    verifyTrue(test_case,isequaln(load_dataset(configuration.Execution.Dataset),test_case.TestData.Dataset));
    verifyEqual(test_case,read_bytes(fullfile(test_case.TestData.Root,'configuration.json')),configuration_bytes);

end

function test_invalid_library_version(test_case)

    prepare_case(test_case);
    configuration = test_case.TestData.Configuration;
    file_id = fopen(fullfile(test_case.TestData.Root,'VERSION'),'wt');

    assertNotEqual(test_case,file_id,-1);

    cleanup = onCleanup(@()fclose(file_id));
    fprintf(file_id,'invalid version');
    clear cleanup;

    assertError(test_case,@()execute(test_case,configuration),"SystemicRisk:InvalidLibraryVersion");
    verifyFalse(test_case,isfolder(configuration.Execution.OutputDirectory));

end

function test_multi_family_cancellation(test_case)

    prepare_case(test_case);
    raw = jsondecode(fileread(fullfile(test_case.TestData.Root,'configuration.json')));
    raw.measures.cross_sectional.enabled = true;
    raw.measures.spillover.enabled = true;
    raw.measures.spillover.window_length = raw.measures.component.window_length;
    raw.measures.spillover.var_lags = 1;
    configuration = write_configuration(test_case.TestData.Root,raw);

    decision = preflight_cross_sectional(test_case.TestData.Dataset,configuration.Measures.CrossSectional);

    assertTrue(test_case,decision.Eligible);

    decision = preflight_spillover(test_case.TestData.Dataset,configuration.Measures.Spillover);

    assertTrue(test_case,decision.Eligible);

    install_runner_override(test_case,"run_cross_sectional",["    result = [];";"    stopped = true;"]);
    rng_before = rng();

    [results,directory] = execute_expected_diagnostic(test_case,configuration,'CrossSectional Measures execution was cancelled.');

    verifyEqual(test_case,rng(),rng_before);
    verifyEqual(test_case,fieldnames(results),{'Component'});

    contents = load(fullfile(directory,'execution.mat'),'execution');
    execution = contents.execution;

    verifyEqual(test_case,execution.Status,"cancelled");
    verifyEqual(test_case,execution.ExpectedFamilies,["component","cross_sectional","spillover"]);
    verifyEqual(test_case,execution.CompletedFamilies,"component");
    verifyEmpty(test_case,execution.Errors);
    verifyEmpty(test_case,execution.SkippedFamilies);
    verifyEmpty(test_case,execution.AnalyzedFamilies);

    verifyTrue(test_case,isfile(fullfile(directory,'component.mat')));
    verifyFalse(test_case,isfile(fullfile(directory,'cross_sectional.mat')));
    verifyFalse(test_case,isfile(fullfile(directory,'spillover.mat')));
    verifyFalse(test_case,isfile(fullfile(directory,'comparison.mat')));

end

function test_multi_family_computation_failure(test_case)

    prepare_case(test_case);
    raw = jsondecode(fileread(fullfile(test_case.TestData.Root,'configuration.json')));
    raw.measures.cross_sectional.enabled = true;
    raw.measures.connectedness.enabled = true;
    raw.measures.connectedness.window_length = raw.measures.component.window_length;
    configuration = write_configuration(test_case.TestData.Root,raw);

    decision = preflight_connectedness(test_case.TestData.Dataset,configuration.Measures.Connectedness);

    assertTrue(test_case,decision.Eligible);
    install_runner_override(test_case,"run_connectedness", ...
        ["    try"; ...
         "        error('SystemicRisk:TestRootFailure','Expected original failure.');"; ...
         "    catch exception"; ...
         "        throw(addCause(MException('SystemicRisk:TestComputationFailure','Expected computation failure.'),exception));"; ...
         "    end"]);
    rng_before = rng();

    [results,directory] = execute_expected_diagnostic(test_case,configuration,'Expected original failure.');

    verifyEqual(test_case,rng(),rng_before);

    contents = load(fullfile(directory,'execution.mat'),'execution');
    execution = contents.execution;

    verifyEqual(test_case,execution.Status,"partial");
    verifyEqual(test_case,execution.ExpectedFamilies,["component","connectedness","cross_sectional","comparison"]);
    verifyEqual(test_case,execution.CompletedFamilies,["component","cross_sectional","comparison"]);
    verifyEmpty(test_case,execution.SkippedFamilies);
    verifyEqual(test_case,fieldnames(results),{'Component';'CrossSectional';'Comparison'});

    verifyTrue(test_case,isfile(fullfile(directory,'component.mat')));
    verifyFalse(test_case,isfile(fullfile(directory,'connectedness.mat')));
    verifyTrue(test_case,isfile(fullfile(directory,'cross_sectional.mat')));
    verifyTrue(test_case,isfile(fullfile(directory,'comparison.mat')));

    assertEqual(test_case,numel(execution.Errors),1);

    diagnostic = execution.Errors(1);

    verifyEqual(test_case,diagnostic.Family,"connectedness");
    verifyEqual(test_case,diagnostic.Stage,"computation");
    verifyEqual(test_case,diagnostic.Identifier,"SystemicRisk:TestComputationFailure");
    verifyEqual(test_case,diagnostic.Message,"Expected computation failure.");
    verifyNotEmpty(test_case,diagnostic.Stack);
    verifyEqual(test_case,string(diagnostic.Stack(1).name),"run_connectedness");
    assertEqual(test_case,numel(diagnostic.Causes),1);
    cause = diagnostic.Causes{1};
    verifyEqual(test_case,cause.Identifier,"SystemicRisk:TestRootFailure");
    verifyEqual(test_case,cause.Message,"Expected original failure.");
    verifyNotEmpty(test_case,cause.Stack);
    verifyEmpty(test_case,cause.Causes);
    verifyTrue(test_case,contains(diagnostic.Report,"Expected original failure."));
    verifyTrue(test_case,contains(diagnostic.Report,"run_connectedness"));

end

function test_computation_and_manifest_failure(test_case)

    prepare_case(test_case);
    configuration = test_case.TestData.Configuration;
    directory = replace(string(configuration.Execution.OutputDirectory), '"','""');
    install_runner_override(test_case,"run_component", ...
        ["    entries = dir(fullfile(""" + directory + """,""*"",""execution.mat""));"; ...
         "    assert(isscalar(entries));"; ...
         "    rmdir(entries.folder,'s');"; ...
         "    error('SystemicRisk:TestComputationFailure','Expected computation failure.');"]);
    exception = [];

    try
        execute_measures(configuration,test_case.TestData.Dataset,test_case.TestData.Root, ...
            fullfile(test_case.TestData.Root,'configuration.json'));
    catch caught_exception
        exception = caught_exception;
    end

    assertClass(test_case,exception,'MException');
    verifyNotEqual(test_case,exception.identifier,'SystemicRisk:TestComputationFailure');
    verifyNotEmpty(test_case,exception.stack);
    assertNotEmpty(test_case,exception.cause);
    cause = exception.cause{1};
    verifyEqual(test_case,cause.identifier,'SystemicRisk:TestComputationFailure');
    verifyEqual(test_case,cause.message,'Expected computation failure.');
    verifyNotEmpty(test_case,cause.stack);
    verifyEqual(test_case,string(cause.stack(1).name),"run_component");
    verifyTrue(test_case,contains(getReport(exception,'extended','hyperlinks','off'),"Expected computation failure."));

end

function test_multi_family_execution(test_case)

    prepare_case(test_case);
    raw = jsondecode(fileread(fullfile(test_case.TestData.Root,'configuration.json')));
    raw.measures.cross_sectional.enabled = true;
    configuration = write_configuration(test_case.TestData.Root,raw);
    rng_before = rng();

    [results,directory] = execute(test_case,configuration);

    verifyEqual(test_case,rng(),rng_before);
    assertEqual(test_case,fieldnames(results),{'Component';'CrossSectional';'Comparison'});

    verifyTrue(test_case,isfile(fullfile(directory,'component.mat')));
    verifyTrue(test_case,isfile(fullfile(directory,'cross_sectional.mat')));

    verifyEqual(test_case,results.Component.ExecutionSerial,results.CrossSectional.ExecutionSerial);
    verifyEqual(test_case,results.Component.ExecutionDate,results.CrossSectional.ExecutionDate);

    [manifest,~,~,loaded] = read_test_execution(test_case.TestData.Root,directory);

    verifyEqual(test_case,manifest.ExpectedFamilies,["component","cross_sectional","comparison"]);
    verifyEqual(test_case,manifest.CompletedFamilies,manifest.ExpectedFamilies);
    verifyEqual(test_case,manifest.Status,"completed");
    verifyTrue(test_case,isfile(fullfile(directory,'comparison.mat')));
    verifyEqual(test_case,results.Comparison.ExecutionSerial,results.Component.ExecutionSerial);
    verifyEqual(test_case,unique(results.Comparison.MeasureFamilies,'stable'),["component","cross_sectional"]);
    verifyEqual(test_case,results.Comparison.ObservationIndices,(configuration.Comparison.Cutoff:numel(test_case.TestData.Dataset.Dates)).');
    verifyTrue(test_case,isequaln(loaded,results));

end

function test_multi_family_preflight_rejection(test_case)

    prepare_case(test_case);
    raw = jsondecode(fileread(fullfile(test_case.TestData.Root,'configuration.json')));
    raw.measures.cross_sectional.enabled = true;
    raw.measures.connectedness.enabled = true;
    raw.measures.connectedness.window_length = numel(test_case.TestData.Dataset.Dates);
    configuration = write_configuration(test_case.TestData.Root,raw);

    [results,directory] = execute_expected_diagnostic(test_case,configuration,'connectedness (skipped):');
    contents = load(fullfile(directory,'execution.mat'),'execution');
    execution = contents.execution;

    verifyEqual(test_case,execution.Status,"partial");
    verifyEqual(test_case,execution.ExpectedFamilies,["component","connectedness","cross_sectional","comparison"]);
    verifyEqual(test_case,execution.CompletedFamilies,["component","cross_sectional","comparison"]);
    verifyEmpty(test_case,execution.AnalyzedFamilies);
    verifyEmpty(test_case,execution.PlotCounts);
    verifyEqual(test_case,fieldnames(results),{'Component';'CrossSectional';'Comparison'});

    verifyTrue(test_case,isfile(fullfile(directory,'component.mat')));
    verifyFalse(test_case,isfile(fullfile(directory,'connectedness.mat')));
    verifyTrue(test_case,isfile(fullfile(directory,'cross_sectional.mat')));
    verifyTrue(test_case,isfile(fullfile(directory,'comparison.mat')));
    verifyEqual(test_case,unique(results.Comparison.MeasureFamilies,'stable'),["component","cross_sectional"]);
    verifyEmpty(test_case,execution.Errors);

    assertEqual(test_case,numel(execution.SkippedFamilies),1);
    verifyEqual(test_case,execution.SkippedFamilies.Family,"connectedness");
    verifyEqual(test_case,execution.SkippedFamilies.Identifier,"SystemicRisk:InvalidConnectednessDataset");
    verifyNotEmpty(test_case,execution.SkippedFamilies.Reason);

end

function test_no_analysis(test_case)

    prepare_case(test_case);
    raw = jsondecode(fileread(fullfile(test_case.TestData.Root,'configuration.json')));
    raw.measures.cross_sectional.enabled = true;
    raw.analysis.dataset = false;
    raw.analysis.comparison = false;
    raw.analysis.measures = [];
    raw.analysis.smoothing_window = 253;
    configuration = write_configuration(test_case.TestData.Root,raw);

    [results,directory] = execute(test_case,configuration);
    contents = load(fullfile(directory,'execution.mat'),'execution');
    execution = contents.execution;

    verifyEqual(test_case,execution.Status,"completed");
    verifyEqual(test_case,execution.CompletedFamilies,["component","cross_sectional","comparison"]);

    verifyEqual(test_case,execution.ExpectedAnalysisFamilies,strings(1,0));
    verifyEmpty(test_case,execution.AnalyzedFamilies);
    verifyFalse(test_case,execution.DatasetAnalysisRequested);
    verifyFalse(test_case,execution.DatasetAnalyzed);
    verifyFalse(test_case,execution.ComparisonAnalysisRequested);
    verifyEmpty(test_case,execution.PlotCounts);
    verifyEmpty(test_case,execution.Errors);
    verifyTrue(test_case,isfield(results,'Comparison'));
    verifyTrue(test_case,isfile(fullfile(directory,'comparison.mat')));
    verifyEmpty(test_case,dir(fullfile(directory,'analysis','*.fig')));

end

function test_no_enabled_families(test_case)

    prepare_case(test_case);
    configuration = test_case.TestData.Configuration;
    configuration.Measures.Component.Enabled = false;

    assertError(test_case,@()execute(test_case,configuration),"SystemicRisk:UnsupportedExecution");
    verifyFalse(test_case,isfolder(configuration.Execution.OutputDirectory));

end

function test_open_family_progress_disabled(test_case)

    [bar,cleanup] = open_family_progress(false,'Calculating test measures...');

    verifyEmpty(test_case,bar);
    verifyEmpty(test_case,cleanup);
    verifyFalse(test_case,update_family_progress(bar));
    verifyFalse(test_case,update_family_progress(bar,1,'Finished.'));

end

function test_parallel_execution_equivalence(test_case)

    pool = test_case.TestData.Pool;
    assumeFalse(test_case,isempty(pool),"A compatible process pool is required for parallel verification.");
    assertTrue(test_case,isvalid(pool));
    assumeGreaterThanOrEqual(test_case,pool.NumWorkers,2,"At least two workers are required for parallel verification.");
    assertFalse(test_case,pool.Busy);

    workers = pool.NumWorkers;
    profile = string(pool.Cluster.Profile);

    prepare_case(test_case);
    raw = jsondecode(fileread(fullfile(test_case.TestData.Root,'configuration.json')));
    raw.execution.mode = 'serial';
    configuration = write_configuration(test_case.TestData.Root,raw);
    rng_before = rng();

    [serial_results,serial_directory] = execute(test_case,configuration);

    verifyEqual(test_case,rng(),rng_before);
    contents = load(fullfile(serial_directory,'execution.mat'),'execution');
    verifyEqual(test_case,contents.execution.Workers,0);

    raw.execution.mode = 'parallel';
    configuration = write_configuration(test_case.TestData.Root,raw);

    [parallel_results,parallel_directory] = execute(test_case,configuration);

    verifyEqual(test_case,rng(),rng_before);
    contents = load(fullfile(parallel_directory,'execution.mat'),'execution');
    assertEqual(test_case,contents.execution.Workers,workers);
    verifyEqual(test_case,contents.execution.ParallelProfile,profile);

    assertTrue(test_case,isvalid(pool));
    verifyTrue(test_case,isequal(gcp('nocreate'),pool));

    assertEqual(test_case,fieldnames(serial_results),{'Component'});
    assertEqual(test_case,fieldnames(parallel_results),{'Component'});
    serial_result = serial_results.Component;
    parallel_result = parallel_results.Component;

    metadata = {'ExecutionSerial','ExecutionDate','ResultDate'};
    serial_result = rmfield(serial_result,metadata);
    parallel_result = rmfield(parallel_result,metadata);
    assertEqual(test_case,fieldnames(parallel_result),fieldnames(serial_result));

    indicators = {'AbsorptionRatio','CATFIN','CorrelationSurprise','TurbulenceIndex','CATFINReturns'};

    for i = 1:numel(indicators)
        assertTrue(test_case,any(isfinite(serial_result.(indicators{i}))));
    end

    continuous = [indicators {'CATFINVaRs','CATFINFirstCoefficients','CATFINFirstExplained', ...
        'PCACoefficients','PCAExplained','PCAScores','PCACoefficientsOverall','PCAExplainedOverall','PCAScoresOverall'}];

    for i = 1:numel(continuous)
        field = continuous{i};
        expected = serial_result.(field);
        actual = parallel_result.(field);
        assertSize(test_case,actual,size(expected));

        if (~iscell(expected))
            expected = {expected};
            actual = {actual};
        end

        for j = 1:numel(expected)
            assertSize(test_case,actual{j},size(expected{j}));
            verifyEqual(test_case,isnan(actual{j}),isnan(expected{j}));
            verifyEqual(test_case,isinf(actual{j}),isinf(expected{j}));
            verifyEqual(test_case,actual{j}(isinf(expected{j})),expected{j}(isinf(expected{j})));

            verifyEqual(test_case,actual{j}(isfinite(expected{j})),expected{j}(isfinite(expected{j})),AbsTol=1e-10,RelTol=1e-10);
        end
    end

    verifyTrue(test_case,isequaln(rmfield(parallel_result,continuous),rmfield(serial_result,continuous)));

end

function test_partial_plot_success(test_case)

    prepare_case(test_case);
    raw = jsondecode(fileread(fullfile(test_case.TestData.Root,'configuration.json')));
    raw.analysis.dataset = true;
    raw.analysis.measures = {'component'};
    raw.analysis.comparison = true;
    configuration = write_configuration(test_case.TestData.Root,raw);
    install_analysis_fixtures(test_case,["analyze_dataset","analyze_component_result"],"analyze_component_result",...
        ["    plotter(@(~)error('SystemicRisk:TestPlotFailure','Expected plotting failure.'));"; ...
         "    plotter(@(id)figure('Name','component_fixture','Tag',id,'Visible','off'));" ]);
    state = warning('on','MATLAB:SystemicRisk');
    test_case.addTeardown(@warning,state);

    [~,directory] = execute_expected_diagnostic(test_case,configuration,'Expected plotting failure.');
    contents = load(fullfile(directory,'execution.mat'),'execution');
    execution = contents.execution;

    verifyEqual(test_case,execution.Status,"completed");
    verifyEqual(test_case,execution.AnalyzedFamilies,"component");

    counts = execution.PlotCounts([execution.PlotCounts.Family] == "component");

    verifyEqual(test_case,counts.Saved,1);
    verifyEqual(test_case,counts.Failed,1);
    assertEqual(test_case,numel(execution.Errors),1);
    verifyEqual(test_case,execution.Errors.Family,"component");
    verifyEqual(test_case,execution.Errors.Stage,"analysis");
    verifyEqual(test_case,execution.Errors.Identifier,"SystemicRisk:TestPlotFailure");
    verifyEqual(test_case,execution.Errors.Message,"Expected plotting failure.");
    verifyNotEmpty(test_case,execution.Errors.Stack);
    verifyTrue(test_case,contains(execution.Errors.Report,"Expected plotting failure."));
    verifyEqual(test_case,numel(dir(fullfile(directory,'analysis','component_*.fig'))),1);

end

function test_selected_analysis(test_case)

    prepare_case(test_case);
    raw = jsondecode(fileread(fullfile(test_case.TestData.Root,'configuration.json')));
    raw.measures.cross_sectional.enabled = true;
    raw.analysis.dataset = false;
    raw.analysis.comparison = true;
    raw.analysis.measures = {'cross_sectional','liquidity','cross_sectional'};
    configuration = write_configuration(test_case.TestData.Root,raw);
    install_analysis_fixtures(test_case,["analyze_cross_sectional_result","analyze_comparison_result"],"",strings(0,1));

    [results,directory] = execute(test_case,configuration);
    contents = load(fullfile(directory,'execution.mat'),'execution');
    execution = contents.execution;

    verifyEqual(test_case,execution.Status,"completed");
    verifyEqual(test_case,execution.CompletedFamilies,["component","cross_sectional","comparison"]);

    verifyEqual(test_case,execution.ExpectedAnalysisFamilies,["cross_sectional","comparison"]);
    verifyEqual(test_case,execution.AnalyzedFamilies,execution.ExpectedAnalysisFamilies);

    verifyEqual(test_case,[execution.PlotCounts.Family],execution.ExpectedAnalysisFamilies);
    verifyFalse(test_case,execution.DatasetAnalyzed);
    verifyTrue(test_case,execution.ComparisonAnalysisRequested);
    verifyEmpty(test_case,execution.Errors);
    verifyEqual(test_case,unique(results.Comparison.MeasureFamilies,'stable'),["component","cross_sectional"]);
    verifyEmpty(test_case,dir(fullfile(directory,'analysis','component_*.fig')));
    verifyNotEmpty(test_case,dir(fullfile(directory,'analysis','cross_sectional_*.fig')));
    verifyNotEmpty(test_case,dir(fullfile(directory,'analysis','comparison_*.fig')));

end

function test_single_family_skips_comparison(test_case)

    prepare_case(test_case);
    raw = jsondecode(fileread(fullfile(test_case.TestData.Root,'configuration.json')));
    raw.analysis.comparison = true;
    configuration = write_configuration(test_case.TestData.Root,raw);

    [results,directory] = execute(test_case,configuration);

    verifyFalse(test_case,isfield(results,'Comparison'));
    verifyFalse(test_case,isfile(fullfile(directory,'comparison.mat')));

    contents = load(fullfile(directory,'execution.mat'),'execution');

    verifyEqual(test_case,contents.execution.ExpectedFamilies,"component");

end

function verify_archived_dataset(test_case,directory,source_bytes)

    path = fullfile(directory,'dataset.mat');
    contents = load(path,'dataset');
    verifyTrue(test_case,isequaln(contents.dataset,test_case.TestData.Dataset));
    verifyTrue(test_case,isequaln(load_dataset(path,true),test_case.TestData.Dataset));
    verifyEqual(test_case,read_bytes(fullfile(test_case.TestData.Root,'source.mat')),source_bytes);

end
