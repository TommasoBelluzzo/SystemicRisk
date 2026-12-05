function tests = test_execute_measures()

    tests = functiontests(localfunctions);

end

function setupOnce(test_case)

    root = string(fileparts(fileparts(fileparts(mfilename('fullpath')))));
    paths = {
        fullfile(root,'Core','Metrics')
        fullfile(root,'Core','Models')
        fullfile(root,'Core','Utilities')
        fullfile(root,'Functions','Data')
        fullfile(root,'Functions','Dataset')
        fullfile(root,'Functions','Plotting')
        fullfile(root,'Functions','Measures')
        fullfile(root,'Functions','Utilities')
        fullfile(root,'Functions','Validation')
        fullfile(root,'Tests','Fixtures')
    };

    for i = 1:numel(paths)
        test_case.applyFixture(matlab.unittest.fixtures.PathFixture(paths{i}));
    end

    test_case.TestData.Source = fileread(fullfile(root,'Tests','Integration','Fixtures','configuration.json'));
    test_case.TestData.VersionPath = fullfile(root,'VERSION');
    test_case.TestData.PlottingPath = fullfile(root,'Functions','Plotting');
    test_case.TestData.PlotStubPath = fullfile(root,'Tests','Fixtures','Plotting');
    install_analysis_fixtures(test_case);

end

function setup(test_case)

    fixture = test_case.applyFixture(matlab.unittest.fixtures.TemporaryFolderFixture());
    root = string(fixture.Folder);
    copyfile(test_case.TestData.VersionPath,fullfile(root,'VERSION'));
    dataset = working_test_dataset();
    dataset_path = fullfile(root,'source.mat');
    save(dataset_path,'dataset');

    raw = jsondecode(test_case.TestData.Source);
    raw.execution.dataset = 'source.mat';
    raw.execution.mode = 'serial';
    raw.execution.show_progress = false;
    raw.execution.output_directory = 'Output';
    raw.comparison.cutoff = 101;
    raw.comparison.max_lag = 1;
    raw.comparison.logistic_weight = 0;
    raw.comparison.predictive_power_weight = 0;
    raw.comparison.price_discovery_weight = 0;
    test_case.TestData.Root = root;
    test_case.TestData.Path = fullfile(root,'configuration.json');
    test_case.TestData.Raw = raw;
    test_case.TestData.Dataset = load_dataset(dataset_path);
    test_case.TestData.SourceBytes = read_bytes(dataset_path);
    test_case.TestData.Configuration = write_configuration(test_case,raw);

end

function test_no_enabled_families(test_case)

    configuration = test_case.TestData.Configuration;
    configuration.Measures.Component.Enabled = false;
    verifyError(test_case,@()execute(test_case,configuration),'SystemicRisk:UnsupportedExecution');
    verifyFalse(test_case,isfolder(configuration.Execution.OutputDirectory));

end

function test_single_family_skips_comparison(test_case)

    [configuration,~] = install_component_fixture(test_case,false);
    [results,directory] = execute(test_case,configuration);
    verifyFalse(test_case,isfield(results,'Comparison'));
    verifyFalse(test_case,isfile(fullfile(directory,'comparison.mat')));
    contents = load(fullfile(directory,'execution.mat'),'execution');
    verifyEqual(test_case,contents.execution.ExpectedFamilies,"component");

end

function test_no_analysis(test_case)

    install_component_fixture(test_case,false);
    install_connectedness_dataset(test_case,true);
    raw = test_case.TestData.Raw;
    raw.analysis.dataset = false;
    raw.analysis.comparison = false;
    raw.analysis.measures = [];
    raw.analysis.smoothing_window = 253;
    configuration = write_configuration(test_case,raw);
    [results,directory] = execute_with_plots(test_case,configuration);
    contents = load(fullfile(directory,'execution.mat'),'execution');
    execution = contents.execution;
    verifyEqual(test_case,execution.Status,"completed");
    verifyEqual(test_case,execution.CompletedFamilies,["component","connectedness","comparison"]);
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

function test_selected_analysis(test_case)

    install_component_fixture(test_case,false);
    install_connectedness_dataset(test_case,true);
    raw = test_case.TestData.Raw;
    raw.analysis.dataset = false;
    raw.analysis.comparison = true;
    raw.analysis.measures = {'connectedness','liquidity','connectedness'};
    configuration = write_configuration(test_case,raw);
    [results,directory] = execute_with_plots(test_case,configuration);
    contents = load(fullfile(directory,'execution.mat'),'execution');
    execution = contents.execution;
    verifyEqual(test_case,execution.Status,"completed");
    verifyEqual(test_case,execution.CompletedFamilies,["component","connectedness","comparison"]);
    verifyEqual(test_case,execution.ExpectedAnalysisFamilies,["connectedness","comparison"]);
    verifyEqual(test_case,execution.AnalyzedFamilies,execution.ExpectedAnalysisFamilies);
    verifyEqual(test_case,[execution.PlotCounts.Family],execution.ExpectedAnalysisFamilies);
    verifyFalse(test_case,execution.DatasetAnalyzed);
    verifyTrue(test_case,execution.ComparisonAnalysisRequested);
    verifyEmpty(test_case,execution.Errors);
    verifyEqual(test_case,unique(results.Comparison.MeasureFamilies,'stable'),["component","connectedness"]);
    verifyEmpty(test_case,dir(fullfile(directory,'analysis','component_*.fig')));
    verifyNotEmpty(test_case,dir(fullfile(directory,'analysis','connectedness_*.fig')));
    verifyNotEmpty(test_case,dir(fullfile(directory,'analysis','comparison_*.fig')));

end

function test_dataset_only_analysis(test_case)

    install_component_fixture(test_case,false);
    raw = test_case.TestData.Raw;
    raw.analysis.dataset = true;
    raw.analysis.comparison = true;
    raw.analysis.measures = [];
    configuration = write_configuration(test_case,raw);
    [results,directory] = execute_with_plots(test_case,configuration);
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

function test_analysis_smoothing_window(test_case)

    raw = test_case.TestData.Raw;
    raw.analysis.smoothing_window = 253;
    test_case.TestData.Raw = raw;
    [configuration,~] = install_component_fixture(test_case,false);
    verifyError(test_case,@()validate_analysis_smoothing(configuration,test_case.TestData.Dataset),'SystemicRisk:InvalidSmoothingWindow');
    verifyError(test_case,@()execute(test_case,configuration),'SystemicRisk:InvalidSmoothingWindow');
    verifyFalse(test_case,isfolder(configuration.Execution.OutputDirectory));

end

function test_insufficient_component_sample(test_case)

    configuration = test_case.TestData.Configuration;
    rng_before = rng();
    [results,~] = execute_expected_diagnostic(test_case,configuration,'component (computation):');
    verifyEmpty(test_case,fieldnames(results));
    verifyEqual(test_case,rng(),rng_before);
    verifyEqual(test_case,load_dataset(configuration.Execution.Dataset),test_case.TestData.Dataset);
    entries = dir(fullfile(configuration.Execution.OutputDirectory,'*','execution.mat'));
    assertEqual(test_case,numel(entries),1);
    directory = string(entries(1).folder);
    contents = load(fullfile(directory,'execution.mat'),'execution');
    verifyEqual(test_case,contents.execution.Status,"failed");
    verifyEqual(test_case,contents.execution.LibraryVersion,string(strtrim(fileread(test_case.TestData.VersionPath))));
    errors = contents.execution.Errors;
    error_index = [errors.Stage] == "computation";
    verifyEqual(test_case,[errors(error_index).Identifier],"SystemicRisk:InvalidComponentDataset");
    verifyNotEmpty(test_case,errors(error_index).Stack);
    verifyEmpty(test_case,contents.execution.CompletedFamilies);
    verifyEmpty(test_case,contents.execution.AnalyzedFamilies);
    verify_archived_dataset(test_case,directory);
    verifyEqual(test_case,read_bytes(fullfile(directory,'configuration.json')),read_bytes(test_case.TestData.Path));
    verifyFalse(test_case,isfile(fullfile(directory,'component.mat')));

end

function test_invalid_library_version(test_case)

    configuration = test_case.TestData.Configuration;
    file_id = fopen(fullfile(test_case.TestData.Root,'VERSION'),'wt');
    assertNotEqual(test_case,file_id,-1);
    cleanup = onCleanup(@()fclose(file_id));
    fprintf(file_id,'invalid version');
    clear cleanup;
    verifyError(test_case,@()execute(test_case,configuration),'SystemicRisk:InvalidLibraryVersion');
    verifyFalse(test_case,isfolder(configuration.Execution.OutputDirectory));

end

function test_changed_configuration(test_case)

    configuration = test_case.TestData.Configuration;
    raw = test_case.TestData.Raw;
    raw.execution.random_seed = raw.execution.random_seed + 1;
    write_configuration(test_case,raw);
    verifyError(test_case,@()execute(test_case,configuration),'SystemicRisk:ExecutionInputChanged');
    verifyEmpty(test_case,dir(fullfile(configuration.Execution.OutputDirectory,'*','execution.mat')));

end

function test_changed_dataset(test_case)

    [configuration,~] = install_component_fixture(test_case,false);
    contents = load(configuration.Execution.Dataset,'dataset');
    dataset = contents.dataset;
    dataset.Returns(1,1) = dataset.Returns(1,1) + 0.01;
    save(configuration.Execution.Dataset,'dataset');
    test_case.TestData.SourceBytes = read_bytes(configuration.Execution.Dataset);

    [results,directory] = execute(test_case,configuration);
    verifyTrue(test_case,isfield(results,'Component'));
    verify_archived_dataset(test_case,directory);
    verifyNotEqual(test_case,dataset.Returns(1,1),test_case.TestData.Dataset.Returns(1,1));
    contents = load(configuration.Execution.Dataset,'dataset');
    verifyTrue(test_case,isequaln(contents.dataset,dataset));

end

function test_failed_executions_are_distinct(test_case)

    configuration = test_case.TestData.Configuration;
    [results,~] = execute_expected_diagnostic(test_case,configuration,'component (computation):');
    verifyEmpty(test_case,fieldnames(results));
    [results,~] = execute_expected_diagnostic(test_case,configuration,'component (computation):');
    verifyEmpty(test_case,fieldnames(results));
    entries = dir(fullfile(configuration.Execution.OutputDirectory,'*','execution.mat'));
    assertEqual(test_case,numel(entries),2);
    first = load(fullfile(entries(1).folder,'execution.mat'),'execution');
    second = load(fullfile(entries(2).folder,'execution.mat'),'execution');
    verifyNotEqual(test_case,first.execution.ExecutionSerial,second.execution.ExecutionSerial);

end

function test_completed_execution_round_trip(test_case)

    % Test the persistence layer with a deterministic family fixture, not the
    % expensive financial estimators. The real runner is exercised by the
    % insufficient-sample tests and the separate numerical regression test.
    raw = test_case.TestData.Raw;
    raw.execution.output_directory = 'Archived Results';
    test_case.TestData.Raw = raw;
    [configuration,fixture_result] = install_component_fixture(test_case,false);
    [results,directory] = execute_with_plots(test_case,configuration);
    assertTrue(test_case,isfolder(directory));
    verifyEqual(test_case,string(fileparts(directory)),configuration.Execution.OutputDirectory);
    verifyTrue(test_case,isfile(fullfile(directory,'component.mat')));
    verify_archived_dataset(test_case,directory);
    verifyEqual(test_case,read_bytes(fullfile(directory,'configuration.json')),read_bytes(test_case.TestData.Path));
    variables = whos('-file',fullfile(directory,'component.mat'));
    verifyEqual(test_case,{variables.name},{'result'});
    verifyEqual(test_case,results.Component.AbsorptionRatio,fixture_result.AbsorptionRatio);
    verifyFalse(test_case,isfield(results.Component,'Returns'));
    verifyFalse(test_case,isfield(results.Component,'BW'));
    % Saved executions must not silently preprocess an unmasked archive.
    contents = load(configuration.Execution.Dataset,'dataset');
    dataset = contents.dataset;
    save(fullfile(directory,'dataset.mat'),'dataset');
    verifyError(test_case,@()load_dataset(fullfile(directory,'dataset.mat'),true),'SystemicRisk:InvalidDatasetValue');
    dataset = test_case.TestData.Dataset;
    save(fullfile(directory,'dataset.mat'),'dataset','-v7.3');

    delete(configuration.Execution.Dataset);
    delete(test_case.TestData.Path);
    [manifest,dataset,archived,loaded,selected] = read_test_execution(test_case.TestData.Root,directory);
    verifyEqual(test_case,selected,directory);
    verifyEqual(test_case,manifest.Status,"completed");
    verifyEqual(test_case,manifest.SchemaVersion,3);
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
    verifyEqual(test_case,loaded,results);
    verifyEqual(test_case,loaded.Component.ExecutionSerial,manifest.ExecutionSerial);
    verifyEqual(test_case,loaded.Component.ExecutionDate,manifest.ExecutionDate);
    verifyTrue(test_case,loaded.Component.ResultDate <= manifest.ExecutionEndDate);


end

function test_persisted_result(test_case)

    [~,fixture_result] = install_component_fixture(test_case,false);
    raw = test_case.TestData.Raw;
    configuration = write_configuration(test_case,raw);
    [results,directory] = execute(test_case,configuration);
    verifyTrue(test_case,isfolder(directory));
    verifyTrue(test_case,isfile(fullfile(directory,'execution.mat')));
    verifyEqual(test_case,results.Component.CATFIN,fixture_result.CATFIN);
    verifyEqual(test_case,string(fileparts(directory)),configuration.Execution.OutputDirectory);

    [manifest,~,~,loaded] = read_test_execution(test_case.TestData.Root,directory);
    verifyEqual(test_case,manifest.Status,"completed");
    verifyTrue(test_case,isequaln(loaded,results));

end

function test_cancelled_execution(test_case)

    [configuration,~] = install_component_fixture(test_case,true);
    [results,directory] = execute_expected_diagnostic(test_case,configuration,'Component Measures execution was cancelled.');
    verifyEmpty(test_case,fieldnames(results));
    contents = load(fullfile(directory,'execution.mat'),'execution');
    verifyEqual(test_case,contents.execution.Status,"cancelled");
    verifyEmpty(test_case,contents.execution.Errors);
    verifyEmpty(test_case,contents.execution.CompletedFamilies);
    verifyEmpty(test_case,contents.execution.AnalyzedFamilies);
    verifyFalse(test_case,isfile(fullfile(directory,'component.mat')));

end

function test_connectedness_execution_round_trip(test_case)

    configuration = install_connectedness_dataset(test_case,false);
    dataset = test_case.TestData.Dataset;
    [results,directory] = execute(test_case,configuration);
    assertEqual(test_case,fieldnames(results),{'Connectedness'});
    verifyTrue(test_case,isfile(fullfile(directory,'connectedness.mat')));
    verifyFalse(test_case,isfile(fullfile(directory,'component.mat')));
    result = results.Connectedness;
    settings = configuration.Measures.Connectedness;
    returns = dataset.Returns;
    windows = extract_rolling_windows(returns,settings.WindowLength);
    cross_group = dataset.Groups.Membership(:) ~= dataset.Groups.Membership;

    for i = 1:numel(windows)
        am = causal_adjacency(windows{i},settings.GrangerSignificance,settings.RobustPValues);
        verifyEqual(test_case,result.AdjacencyMatrices{i},am);
        verifyEqual(test_case,result.DCI(i),sum(am(:)) / 12);
        verifyEqual(test_case,result.ConnectionsInOut(i),sum(am(:)) / 3);
        verifyEqual(test_case,result.ConnectionsInOutOther(i),sum(am(cross_group)) / 4);
    end

    verifyEqual(test_case,result.ObservationIndices,extract_rolling_windows((1:252).',settings.WindowLength));
    verifyEqual(test_case,load_dataset(configuration.Execution.Dataset),dataset);
    verify_archived_dataset(test_case,directory);
    verifyEqual(test_case,read_bytes(fullfile(directory,'configuration.json')),read_bytes(test_case.TestData.Path));
    delete(configuration.Execution.Dataset);
    delete(test_case.TestData.Path);
    [manifest,archived_dataset,archived_configuration,loaded] = read_test_execution(test_case.TestData.Root,directory);
    verifyEqual(test_case,manifest.ExpectedFamilies,"connectedness");
    verifyEqual(test_case,manifest.CompletedFamilies,"connectedness");
    verifyEqual(test_case,manifest.Status,"completed");
    verifyEqual(test_case,archived_dataset,dataset);
    verifyEqual(test_case,archived_configuration,configuration);
    verifyTrue(test_case,isequaln(loaded,results));

    result.AdjacencyMatrices{1} = zeros(2);
    save(fullfile(directory,'connectedness.mat'),'result');
    verifyError(test_case,@()read_test_execution(test_case.TestData.Root,directory),'SystemicRisk:InvalidConnectednessResult');

end

function test_connectedness_group_delimiter(test_case)

    am = [0 1 1 0;0 0 0 1;0 1 0 1;0 0 0 0];
    [dci,cio,cioo] = connectedness_metrics(am,2);
    verifyEqual(test_case,dci,5 / 12);
    verifyEqual(test_case,cio,5 / 3);
    verifyEqual(test_case,cioo,3 / 4);

end

function test_connectedness_group_availability(test_case)

    configuration = install_connectedness_dataset(test_case,false);
    dataset = test_case.TestData.Dataset;
    dataset = rmfield(dataset,'Groups');
    [result,stopped] = run_connectedness(dataset,configuration,[]);
    verifyFalse(test_case,stopped);
    verifyTrue(test_case,all(isnan(result.ConnectionsInOutOther)));
    dataset.Groups = struct('Names',"Group A",'ShortNames',"GA",'Membership',[1 1 1 1]);
    [result_single,stopped] = run_connectedness(dataset,configuration,[]);
    verifyFalse(test_case,stopped);
    verifyEqual(test_case,result_single.ConnectionsInOutOther,zeros(252,1));
    verifyEqual(test_case,result_single.AdjacencyMatrices,result.AdjacencyMatrices);

end

function test_connectedness_persisted_execution(test_case)

    configuration = install_connectedness_dataset(test_case,false);
    raw = test_case.TestData.Raw;
    configuration = write_configuration(test_case,raw);
    [results,directory] = execute(test_case,configuration);
    verifyTrue(test_case,isfolder(directory));
    verifyTrue(test_case,isfile(fullfile(directory,'execution.mat')));
    verifyEqual(test_case,fieldnames(results),{'Connectedness'});
    verifyEqual(test_case,string(fileparts(directory)),configuration.Execution.OutputDirectory);

    [manifest,~,~,loaded] = read_test_execution(test_case.TestData.Root,directory);
    verifyEqual(test_case,manifest.Status,"completed");
    verifyTrue(test_case,isequaln(loaded,results));

end

function test_multi_family_execution(test_case)

    [~,fixture_result] = install_component_fixture(test_case,false);
    configuration = install_connectedness_dataset(test_case,true);
    [results,directory] = execute(test_case,configuration);
    assertEqual(test_case,fieldnames(results),{'Component';'Connectedness';'Comparison'});
    verifyTrue(test_case,isfile(fullfile(directory,'component.mat')));
    verifyTrue(test_case,isfile(fullfile(directory,'connectedness.mat')));
    verifyEqual(test_case,results.Component.AbsorptionRatio,fixture_result.AbsorptionRatio);
    verifyEqual(test_case,results.Component.ExecutionSerial,results.Connectedness.ExecutionSerial);
    verifyEqual(test_case,results.Component.ExecutionDate,results.Connectedness.ExecutionDate);
    [manifest,~,~,loaded] = read_test_execution(test_case.TestData.Root,directory);
    verifyEqual(test_case,manifest.ExpectedFamilies,["component","connectedness","comparison"]);
    verifyEqual(test_case,manifest.CompletedFamilies,manifest.ExpectedFamilies);
    verifyEqual(test_case,manifest.Status,"completed");
    verifyTrue(test_case,isfile(fullfile(directory,'comparison.mat')));
    verifyEqual(test_case,results.Comparison.ExecutionSerial,results.Component.ExecutionSerial);
    verifyEqual(test_case,unique(results.Comparison.MeasureFamilies,'stable'),["component","connectedness"]);
    verifyEqual(test_case,results.Comparison.ObservationIndices,(configuration.Comparison.Cutoff:numel(test_case.TestData.Dataset.Dates)).');
    verifyTrue(test_case,isequaln(loaded,results));

end

function test_comparison_failure_recovery(test_case)

    install_component_fixture(test_case,false);
    install_connectedness_dataset(test_case,true);
    raw = test_case.TestData.Raw;
    raw.comparison.cutoff = numel(test_case.TestData.Dataset.Dates);
    configuration = write_configuration(test_case,raw);
    [results,directory] = execute_expected_diagnostic(test_case,configuration,'comparison (computation):');
    contents = load(fullfile(directory,'execution.mat'),'execution');
    execution = contents.execution;
    verifyEqual(test_case,execution.Status,"partial");
    verifyEqual(test_case,execution.ExpectedFamilies,["component","connectedness","comparison"]);
    verifyEqual(test_case,execution.CompletedFamilies,["component","connectedness"]);
    verifyEqual(test_case,execution.AnalyzedFamilies,execution.CompletedFamilies);
    verifyEqual(test_case,[execution.Errors.Identifier],"SystemicRisk:InvalidComparisonDataset");
    verifyFalse(test_case,isfield(results,'Comparison'));
    verifyFalse(test_case,isfile(fullfile(directory,'comparison.mat')));

end

function test_multi_family_failure(test_case)

    install_component_fixture(test_case,false);
    install_spillover_dataset(test_case,true);
    raw = test_case.TestData.Raw;
    raw.measures.connectedness.window_length = 252;
    configuration = write_configuration(test_case,raw);
    [results,directory] = execute_expected_diagnostic(test_case,configuration,'connectedness (computation):');
    contents = load(fullfile(directory,'execution.mat'),'execution');
    execution = contents.execution;
    verifyEqual(test_case,execution.Status,"partial");
    verifyEqual(test_case,execution.ExpectedFamilies,["component","connectedness","spillover","comparison"]);
    verifyEqual(test_case,execution.CompletedFamilies,["component","spillover","comparison"]);
    verifyEqual(test_case,execution.AnalyzedFamilies,execution.CompletedFamilies);
    verifyEqual(test_case,[execution.PlotCounts.Family],["dataset","component","spillover","comparison"]);
    verifyEqual(test_case,fieldnames(results),{'Component';'Spillover';'Comparison'});
    verifyTrue(test_case,isfile(fullfile(directory,'component.mat')));
    verifyFalse(test_case,isfile(fullfile(directory,'connectedness.mat')));
    verifyEqual(test_case,unique(results.Comparison.MeasureFamilies,'stable'),["component","spillover"]);
    verifyTrue(test_case,isfile(fullfile(directory,'spillover.mat')));
    verifyEqual(test_case,[execution.Errors.Identifier],"SystemicRisk:InvalidConnectednessDataset");

end

function test_partial_plot_success(test_case)

    [configuration,~] = install_component_fixture(test_case,false);
    install_analysis_override(test_case,"analyze_component_result", ...
        ["    plotter(@(~)error('SystemicRisk:TestPlotFailure','Expected plotting failure.'));"; ...
         "    plotter(@(id)figure('Name','component_fixture','Tag',id,'Visible','off'));" ]);
    [~,directory] = execute_expected_diagnostic(test_case,configuration,'Expected plotting failure.');
    contents = load(fullfile(directory,'execution.mat'),'execution');
    execution = contents.execution;
    verifyEqual(test_case,execution.Status,"completed");
    verifyEqual(test_case,execution.AnalyzedFamilies,"component");
    counts = execution.PlotCounts([execution.PlotCounts.Family] == "component");
    verifyEqual(test_case,counts.Saved,1);
    verifyEqual(test_case,counts.Failed,1);
    verifyEqual(test_case,numel(dir(fullfile(directory,'analysis','component_*.fig'))),1);

end

function test_analysis_failure_recovery(test_case)

    install_component_fixture(test_case,false);
    configuration = install_connectedness_dataset(test_case,true);
    install_analysis_override(test_case,"analyze_component_result", ...
        "    plotter(@(~)error('SystemicRisk:TestPlotFailure','Expected plotting failure.'));");
    [results,directory] = execute_expected_diagnostic(test_case,configuration,'Expected plotting failure.');
    contents = load(fullfile(directory,'execution.mat'),'execution');
    execution = contents.execution;
    verifyEqual(test_case,execution.Status,"partial");
    verifyEqual(test_case,execution.CompletedFamilies,["component","connectedness","comparison"]);
    verifyEqual(test_case,execution.ExpectedAnalysisFamilies,["component","connectedness","comparison"]);
    verifyEqual(test_case,execution.AnalyzedFamilies,["connectedness","comparison"]);
    verifyEqual(test_case,fieldnames(results),{'Component';'Connectedness';'Comparison'});
    verifyEqual(test_case,[execution.PlotCounts.Family],["dataset","component","connectedness","comparison"]);
    verifyEqual(test_case,[execution.PlotCounts.Saved],[1 0 1 1]);
    verifyEqual(test_case,[execution.PlotCounts.Failed],[0 1 0 0]);
    verifyEqual(test_case,[execution.Errors.Identifier],"SystemicRisk:AnalysisFailed");
    verifyTrue(test_case,isfile(fullfile(directory,'component.mat')));
    verifyTrue(test_case,isfile(fullfile(directory,'connectedness.mat')));

end

function test_dataset_analysis_failure_recovery(test_case)

    [configuration,~] = install_component_fixture(test_case,false);
    install_analysis_override(test_case,"analyze_dataset", ...
        "    error('SystemicRisk:TestDatasetAnalysisFailure','Expected dataset analysis failure.');");
    [results,directory] = execute_expected_diagnostic(test_case,configuration,'Expected dataset analysis failure.');
    contents = load(fullfile(directory,'execution.mat'),'execution');
    execution = contents.execution;
    verifyEqual(test_case,execution.Status,"partial");
    verifyFalse(test_case,execution.DatasetAnalyzed);
    verifyEqual(test_case,execution.AnalyzedFamilies,"component");
    verifyEqual(test_case,fieldnames(results),{'Component'});
    verifyEqual(test_case,[execution.Errors.Identifier],"SystemicRisk:TestDatasetAnalysisFailure");

end

function test_analysis_order(test_case)

    install_component_fixture(test_case,false);
    install_connectedness_dataset(test_case,true);
    raw = test_case.TestData.Raw;
    raw.analysis.measures = {'connectedness','component'};
    configuration = write_configuration(test_case,raw);
    install_analysis_override(test_case,"analyze_component_result", ...
        ["    root = fileparts(fileparts(mfilename('fullpath')));"; ...
         "    assert(numel(dir(fullfile(root,'Output','*','analysis','dataset_*.fig'))) == 1);"; ...
         "    assert(numel(dir(fullfile(root,'Output','*','component.mat'))) == 1);"; ...
         "    assert(isempty(dir(fullfile(root,'Output','*','connectedness.mat'))));"; ...
         "    plotter(@(id)figure('Name','component_fixture','Tag',id,'Visible','off'));" ]);
    [~,directory] = execute_with_plots(test_case,configuration);
    contents = load(fullfile(directory,'execution.mat'),'execution');
    execution = contents.execution;
    verifyEqual(test_case,execution.Status,"completed");
    verifyTrue(test_case,execution.DatasetAnalyzed);
    verifyTrue(test_case,isfile(fullfile(directory,'comparison.mat')));
    verifyNotEmpty(test_case,dir(fullfile(directory,'analysis','comparison_*.fig')));
    verifyEqual(test_case,execution.AnalyzedFamilies,["component","connectedness","comparison"]);

end

function test_multi_family_cancellation(test_case)

    install_component_fixture(test_case,false);
    configuration = install_connectedness_dataset(test_case,true);
    stub_directory = fullfile(test_case.TestData.Root,'connectedness_stub');
    mkdir(stub_directory);
    stub_path = fullfile(stub_directory,'run_connectedness.m');
    file_id = fopen(stub_path,'wt');
    assert(file_id ~= -1);
    cleanup = onCleanup(@()fclose(file_id));
    fprintf(file_id,'function [result,stopped] = run_connectedness(~,~,~)\n    result = [];\n    stopped = true;\nend\n');
    clear cleanup;
    test_case.applyFixture(matlab.unittest.fixtures.PathFixture(stub_directory));
    clear run_connectedness;
    test_case.addTeardown(@()clear_connectedness_runner());
    assertEqual(test_case,string(which('run_connectedness')),stub_path);
    [results,directory] = execute_expected_diagnostic(test_case,configuration,'Connectedness Measures execution was cancelled.');
    verifyEqual(test_case,fieldnames(results),{'Component'});
    contents = load(fullfile(directory,'execution.mat'),'execution');
    verifyEqual(test_case,contents.execution.Status,"cancelled");
    verifyEmpty(test_case,contents.execution.Errors);
    verifyEqual(test_case,contents.execution.CompletedFamilies,"component");
    verifyEqual(test_case,contents.execution.AnalyzedFamilies,"component");
    verifyTrue(test_case,isfile(fullfile(directory,'component.mat')));
    verifyFalse(test_case,isfile(fullfile(directory,'connectedness.mat')));

end

function test_spillover_execution_round_trip(test_case)

    configuration = install_spillover_dataset(test_case,false);
    dataset = test_case.TestData.Dataset;
    settings = configuration.Measures.Spillover;
    rng_before = rng();
    [results,directory] = execute(test_case,configuration);
    verifyEqual(test_case,rng(),rng_before);
    assertEqual(test_case,fieldnames(results),{'Spillover'});
    verifyTrue(test_case,isfile(fullfile(directory,'spillover.mat')));
    result = results.Spillover;

    indices = unique([1:settings.WindowStep:252 252]);
    verifyEqual(test_case,result.WindowsIndices,indices);
    windows = extract_rolling_windows((1:252).',settings.WindowLength);
    verifyEqual(test_case,result.ObservationIndices,windows(indices));
    returns = dataset.Returns;
    windows = extract_rolling_windows(returns,settings.WindowLength);

    previous_stream = RandStream.getGlobalStream();
    cleanup_stream = onCleanup(@()RandStream.setGlobalStream(previous_stream));
    for i = indices
        stream = RandStream('Threefry','Seed',configuration.Execution.RandomSeed);
        stream.Substream = i;
        RandStream.setGlobalStream(stream);
        vd = variance_decomposition(windows{i},'G',settings.VARLags,settings.ForecastHorizon);
        verifyEqual(test_case,result.VarianceDecompositions{i},vd,AbsTol=1e-10);
    end
    clear cleanup_stream;

    x = datenum(dataset.Dates); %#ok<DATNM>
    for i = setdiff(1:252,indices)
        expected = zeros(4);
        for j = 1:4
            for k = 1:4
                values = cellfun(@(vd)vd(j,k),result.VarianceDecompositions(indices));
                expected(j,k) = spline(x(indices),values,x(i));
            end
        end
        expected = expected ./ sum(expected,2);
        verifyEqual(test_case,result.VarianceDecompositions{i},expected,AbsTol=1e-10);
    end

    for i = 1:252
        [sf,st,sn,si] = spillover_metrics(result.VarianceDecompositions{i});
        if (i >= 241)
            sf(4) = NaN;
            st(4) = NaN;
            sn(4) = NaN;
        end
        verifyTrue(test_case,isequaln(result.SpilloversFrom(i,:),sf));
        verifyTrue(test_case,isequaln(result.SpilloversTo(i,:),st));
        verifyTrue(test_case,isequaln(result.SpilloversNet(i,:),sn));
        verifyEqual(test_case,result.SpilloverIndex(i),si);
    end

    verifyEqual(test_case,load_dataset(configuration.Execution.Dataset),dataset);
    verify_archived_dataset(test_case,directory);
    verifyEqual(test_case,read_bytes(fullfile(directory,'configuration.json')),read_bytes(test_case.TestData.Path));
    delete(configuration.Execution.Dataset);
    delete(test_case.TestData.Path);
    [manifest,archived_dataset,archived_configuration,loaded] = read_test_execution(test_case.TestData.Root,directory);
    verifyEqual(test_case,manifest.ExpectedFamilies,"spillover");
    verifyEqual(test_case,manifest.CompletedFamilies,"spillover");
    verifyEqual(test_case,manifest.Status,"completed");
    verifyEqual(test_case,archived_dataset,dataset);
    verifyEqual(test_case,archived_configuration,configuration);
    verifyTrue(test_case,isequaln(loaded,results));

    original_result = result;
    result.WindowsIndices(end) = 251;
    save(fullfile(directory,'spillover.mat'),'result');
    verifyError(test_case,@()read_test_execution(test_case.TestData.Root,directory),'SystemicRisk:InvalidSpilloverResult');
    result = original_result;
    result.SpilloversFrom(end,4) = 0;
    save(fullfile(directory,'spillover.mat'),'result');
    verifyError(test_case,@()read_test_execution(test_case.TestData.Root,directory),'SystemicRisk:InvalidSpilloverResult');

end

function test_spillover_persisted_execution(test_case)

    configuration = install_spillover_dataset(test_case,false);
    raw = test_case.TestData.Raw;
    raw.measures.spillover.fevd_type = 'orthogonal';
    raw.measures.spillover.window_step = 1;
    configuration = write_configuration(test_case,raw);
    [results,directory] = execute(test_case,configuration);
    verifyTrue(test_case,isfolder(directory));
    verifyTrue(test_case,isfile(fullfile(directory,'execution.mat')));
    verifyEqual(test_case,fieldnames(results),{'Spillover'});
    verifyEqual(test_case,results.Spillover.WindowsIndices,1:252);
    verifyEqual(test_case,string(fileparts(directory)),configuration.Execution.OutputDirectory);

    [manifest,~,~,loaded] = read_test_execution(test_case.TestData.Root,directory);
    verifyEqual(test_case,manifest.Status,"completed");
    verifyTrue(test_case,isequaln(loaded,results));

end

function test_spillover_invalid_dataset(test_case)

    configuration = install_spillover_dataset(test_case,false);
    dataset = minimal_test_dataset();
    dataset.FirmNames = dataset.FirmNames([1 2 4]);
    dataset.Returns = dataset.Returns(:,[1 2 4]);
    dataset.DefaultDates = [NaT(1,2) dataset.Dates(220)];
    dataset = load_variant(test_case,dataset);
    verifyError(test_case,@()run_spillover(dataset,configuration,[]),'SystemicRisk:InvalidSpilloverDataset');
    dataset = test_case.TestData.Dataset;
    configuration.Measures.Spillover.WindowLength = 252;
    verifyError(test_case,@()run_spillover(dataset,configuration,[]),'SystemicRisk:InvalidSpilloverDataset');

end

function test_spillover_multi_family_execution(test_case)

    install_component_fixture(test_case,false);
    configuration = install_spillover_dataset(test_case,true);
    [results,directory] = execute(test_case,configuration);
    assertEqual(test_case,fieldnames(results),{'Component';'Connectedness';'Spillover';'Comparison'});
    verifyEqual(test_case,results.Component.ExecutionSerial,results.Spillover.ExecutionSerial);
    verifyEqual(test_case,results.Connectedness.ExecutionSerial,results.Spillover.ExecutionSerial);
    [manifest,~,~,loaded] = read_test_execution(test_case.TestData.Root,directory);
    verifyEqual(test_case,manifest.ExpectedFamilies,["component","connectedness","spillover","comparison"]);
    verifyEqual(test_case,manifest.CompletedFamilies,manifest.ExpectedFamilies);
    verifyTrue(test_case,isequaln(loaded,results));

end

function test_tail_dependence_execution_round_trip(test_case)

    configuration = install_tail_dependence_dataset(test_case,false);
    dataset = test_case.TestData.Dataset;
    settings = configuration.Measures.TailDependence;
    rng_before = rng();
    [results,directory] = execute(test_case,configuration);
    verifyEqual(test_case,rng(),rng_before);
    assertEqual(test_case,fieldnames(results),{'TailDependence'});
    verifyTrue(test_case,isfile(fullfile(directory,'tail_dependence.mat')));
    result = results.TailDependence;
    verifyEqual(test_case,result.EffectiveTailWindowLength,84);

    % Compare the scheduled pair calculations with the full matrix estimator.
    returns = dataset.Returns;
    [chi,~] = asymptotic_tail_dependence(returns,'L',settings.WindowLength,settings.TailFraction,settings.InitialSamplePenalty);
    [achi,adr] = chi_metrics(chi);
    verifyTrue(test_case,isequaln(result.AverageChi,achi));
    verifyTrue(test_case,isequaln(result.AsymptoticDependenceRate,adr));

    % Independently reconstruct the legacy firm tasks, including distress
    % masking and the seed/substream used by each task.
    previous_stream = RandStream.getGlobalStream();
    cleanup_stream = onCleanup(@()RandStream.setGlobalStream(previous_stream));
    expected = NaN(252,4);
    for i = 1:4
        stream = RandStream('Threefry','Seed',configuration.Execution.RandomSeed);
        stream.Substream = i;
        RandStream.setGlobalStream(stream);
        offset = 252;
        if (i == 4)
            offset = 240;
        end
        y = extract_rolling_windows(returns(1:offset,i),settings.WindowLength);
        x = extract_rolling_windows(returns(1:offset,[1:i-1 i+1:4]),settings.WindowLength);
        for j = 1:offset
            predictors = x{j};
            predictors(isnan(predictors)) = 0;
            [~,lambda] = lasso_quantile_regression(y{j},predictors,settings.FRMQuantile,settings.FRMMaxSteps);
            expected(j,i) = abs(lambda);
        end
    end
    clear cleanup_stream;
    verifyTrue(test_case,isequaln(result.FRMLambdas,expected));
    verifyTrue(test_case,isequaln(result.FinancialRiskMeter,mean(expected,2,'omitnan')));
    verifyTrue(test_case,all(isnan(result.FRMLambdas(241:end,4))));
    verifyEqual(test_case,load_dataset(configuration.Execution.Dataset),dataset);
    verify_archived_dataset(test_case,directory);
    verifyEqual(test_case,read_bytes(fullfile(directory,'configuration.json')),read_bytes(test_case.TestData.Path));
    delete(configuration.Execution.Dataset);
    delete(test_case.TestData.Path);
    [manifest,archived_dataset,archived_configuration,loaded] = read_test_execution(test_case.TestData.Root,directory);
    verifyEqual(test_case,manifest.ExpectedFamilies,"tail_dependence");
    verifyEqual(test_case,manifest.CompletedFamilies,"tail_dependence");
    verifyEqual(test_case,manifest.Status,"completed");
    verifyEqual(test_case,archived_dataset,dataset);
    verifyEqual(test_case,archived_configuration,configuration);
    verifyTrue(test_case,isequaln(loaded,results));

    original_result = result;
    result.FRMLambdas(end,4) = 0;
    save(fullfile(directory,'tail_dependence.mat'),'result');
    verifyError(test_case,@()read_test_execution(test_case.TestData.Root,directory),'SystemicRisk:InvalidTailDependenceResult');
    result = original_result;
    result.EffectiveTailWindowLength = 21;
    save(fullfile(directory,'tail_dependence.mat'),'result');
    verifyError(test_case,@()read_test_execution(test_case.TestData.Root,directory),'SystemicRisk:InvalidTailDependenceResult');

end

function test_tail_dependence_distress_alignment(test_case)

    install_tail_dependence_dataset(test_case,false);
    dataset = load_test_dataset();
    returns = dataset.Returns;
    [chi,chi_bar] = asymptotic_tail_dependence(returns,'L',21,0.1,0.5);
    returns(241:end,4) = NaN;
    [masked,masked_bar] = asymptotic_tail_dependence(returns,'L',21,0.1,0.5);

    % A missing observation must not invalidate earlier date pages.
    verifyTrue(test_case,isequaln(masked(:,:,1:240),chi(:,:,1:240)));
    verifyTrue(test_case,isequaln(masked_bar(:,:,1:240),chi_bar(:,:,1:240)));
    verifyTrue(test_case,all(isnan(masked(4,:,241:end)),'all'));
    verifyTrue(test_case,all(isnan(masked(:,4,241:end)),'all'));
    verifyTrue(test_case,all(isnan(masked_bar(4,:,241:end)),'all'));
    verifyTrue(test_case,all(isnan(masked_bar(:,4,241:end)),'all'));
    verifyTrue(test_case,isequaln(masked(1:3,1:3,:),chi(1:3,1:3,:)));
    verifyTrue(test_case,isequaln(masked_bar(1:3,1:3,:),chi_bar(1:3,1:3,:)));

end

function test_tail_dependence_persisted_execution(test_case)

    install_tail_dependence_dataset(test_case,true);
    raw = test_case.TestData.Raw;
    configuration = write_configuration(test_case,raw);
    rng_before = rng();
    [first,directory] = execute(test_case,configuration);
    [second,second_directory] = execute(test_case,configuration);
    verifyEqual(test_case,rng(),rng_before);
    verifyTrue(test_case,isfolder(directory));
    verifyTrue(test_case,isfile(fullfile(directory,'execution.mat')));
    verifyTrue(test_case,isfolder(second_directory));
    verifyNotEqual(test_case,directory,second_directory);
    verifyEqual(test_case,fieldnames(first),{'TailDependence'});
    verifyTrue(test_case,isequaln(first.TailDependence.FRMLambdas,second.TailDependence.FRMLambdas));
    verifyTrue(test_case,isequaln(first.TailDependence.FinancialRiskMeter,second.TailDependence.FinancialRiskMeter));
    verifyEqual(test_case,string(fileparts(directory)),configuration.Execution.OutputDirectory);

    [manifest,~,~,loaded] = read_test_execution(test_case.TestData.Root,directory);
    verifyEqual(test_case,manifest.Status,"completed");
    verifyTrue(test_case,isequaln(loaded,first));

end

function test_tail_dependence_invalid_dataset(test_case)

    configuration = install_tail_dependence_dataset(test_case,false);
    dataset = load_test_dataset();
    dataset.DefaultDates(4) = dataset.Dates(61);
    dataset = load_variant(test_case,dataset);
    verifyError(test_case,@()run_tail_dependence(dataset,configuration,[]),'SystemicRisk:InvalidTailDependenceDataset');

    dataset = load_test_dataset();
    dataset.DefaultDates(4) = dataset.Dates(101);
    dataset = load_variant(test_case,dataset);
    configuration.Measures.TailDependence.WindowLength = 100;
    verifyError(test_case,@()run_tail_dependence(dataset,configuration,[]),'SystemicRisk:InvalidTailDependenceDataset');

    dataset = test_case.TestData.Dataset;
    configuration.Measures.TailDependence.WindowLength = 126;
    verifyError(test_case,@()run_tail_dependence(dataset,configuration,[]),'SystemicRisk:InvalidTailDependenceDataset');

end

function test_tail_dependence_multi_family_execution(test_case)

    install_tail_dependence_dataset(test_case,false);
    raw = test_case.TestData.Raw;
    raw.measures.connectedness.enabled = true;
    raw.measures.connectedness.window_length = 21;
    raw.measures.spillover.enabled = true;
    raw.measures.spillover.window_length = 21;
    raw.measures.spillover.var_lags = 1;
    configuration = write_configuration(test_case,raw);
    [results,directory] = execute(test_case,configuration);
    assertEqual(test_case,fieldnames(results),{'Connectedness';'Spillover';'TailDependence';'Comparison'});
    verifyEqual(test_case,results.Connectedness.ExecutionSerial,results.TailDependence.ExecutionSerial);
    verifyEqual(test_case,results.Spillover.ExecutionSerial,results.TailDependence.ExecutionSerial);
    [manifest,~,~,loaded] = read_test_execution(test_case.TestData.Root,directory);
    verifyEqual(test_case,manifest.ExpectedFamilies,["connectedness","spillover","tail_dependence","comparison"]);
    verifyEqual(test_case,manifest.CompletedFamilies,manifest.ExpectedFamilies);
    verifyTrue(test_case,isequaln(loaded,results));

end

function test_cross_quantilogram_execution_round_trip(test_case)

    configuration = install_cross_quantilogram_dataset(test_case,true,"stationary_bootstrap");
    dataset = test_case.TestData.Dataset;
    settings = configuration.Measures.CrossQuantilogram;
    before = rng();
    [results,directory] = execute(test_case,configuration);
    verifyEqual(test_case,rng(),before);
    assertEqual(test_case,fieldnames(results),{'CrossQuantilogram'});
    result = results.CrossQuantilogram;
    verifyEqual(test_case,result.ObservationIndices,{(1:252).';(1:252).';(1:252).';(1:240).'});
    verifySize(test_case,result.CQFullFrom,[10 4 3]);
    verifySize(test_case,result.CQFullTo,[10 4 3]);
    verifySize(test_case,result.CQPartialFrom,[10 4 3]);
    verifySize(test_case,result.CQPartialTo,[10 4 3]);

    previous_stream = RandStream.getGlobalStream();
    cleanup_stream = onCleanup(@()RandStream.setGlobalStream(previous_stream));
    stream = RandStream('Threefry','Seed',configuration.Execution.RandomSeed);
    stream.Substream = 1;
    RandStream.setGlobalStream(stream);
    [cq,ci] = cross_quantilograms_sb([dataset.Returns(:,1) dataset.IndexReturns],settings.Quantile,1,settings.SignificanceLevelSB,settings.BootstrapIterations);
    verifyTrue(test_case,isequaln(reshape(result.CQFullFrom(1,1,:),1,3),[cq ci]));
    [cq,ci] = cross_quantilograms_sb([dataset.IndexReturns dataset.Returns(:,1)],settings.Quantile,1,settings.SignificanceLevelSB,settings.BootstrapIterations);
    verifyTrue(test_case,isequaln(reshape(result.CQFullTo(1,1,:),1,3),[cq ci]));
    clear cleanup_stream;

    [manifest,~,~,loaded] = read_test_execution(test_case.TestData.Root,directory);
    verifyEqual(test_case,manifest.CompletedFamilies,"cross_quantilogram");
    verifyTrue(test_case,isequaln(loaded,results));
    verifyTrue(test_case,isfile(fullfile(directory,'cross_quantilogram.mat')));

    result.ObservationIndices{4}(end) = 241;
    save(fullfile(directory,'cross_quantilogram.mat'),'result');
    verifyError(test_case,@()read_test_execution(test_case.TestData.Root,directory),'SystemicRisk:InvalidCrossQuantilogramResult');

end

function test_cross_quantilogram_persisted_execution(test_case)

    install_cross_quantilogram_dataset(test_case,false,"stationary_bootstrap");
    raw = test_case.TestData.Raw;
    configuration = write_configuration(test_case,raw);
    [first,directory] = execute(test_case,configuration);
    [second,~] = execute(test_case,configuration);
    verifyTrue(test_case,isfolder(directory));
    verifyTrue(test_case,isfile(fullfile(directory,'execution.mat')));
    verifyEqual(test_case,string(fileparts(directory)),configuration.Execution.OutputDirectory);
    verifyFalse(test_case,isfield(first.CrossQuantilogram,'CQPartialFrom'));
    verifyFalse(test_case,isfield(first.CrossQuantilogram,'CQPartialTo'));
    verifyTrue(test_case,isequaln(first.CrossQuantilogram.CQFullFrom,second.CrossQuantilogram.CQFullFrom));
    verifyTrue(test_case,isequaln(first.CrossQuantilogram.CQFullTo,second.CrossQuantilogram.CQFullTo));

    [manifest,~,~,loaded] = read_test_execution(test_case.TestData.Root,directory);
    verifyEqual(test_case,manifest.Status,"completed");
    verifyTrue(test_case,isequaln(loaded,first));

end

function test_cross_quantilogram_self_normalization(test_case)

    configuration = install_cross_quantilogram_dataset(test_case,true,"self_normalization");
    dataset = test_case.TestData.Dataset;
    settings = configuration.Measures.CrossQuantilogram;
    [results,~] = execute(test_case,configuration);
    result = results.CrossQuantilogram;
    [cq,ci] = cross_quantilograms_sn([dataset.Returns(:,1) dataset.IndexReturns dataset.StateVariables],settings.Quantile,10,settings.SignificanceLevelSN,0);
    verifyTrue(test_case,isequaln(reshape(result.CQPartialFrom(10,1,:),1,3),[cq ci]));
    verifyTrue(test_case,isfinite(cq));
    verifySize(test_case,result.CQPartialTo,[10 4 3]);

end

function test_cross_quantilogram_invalid_dataset(test_case)

    configuration = install_cross_quantilogram_dataset(test_case,false,"stationary_bootstrap");
    dataset = load_test_dataset();
    dataset.DefaultDates(4) = dataset.Dates(61);
    dataset = load_variant(test_case,dataset);
    configuration.Measures.CrossQuantilogram.MaxLag = 60;
    verifyError(test_case,@()run_cross_quantilogram(dataset,configuration,[]),'SystemicRisk:InvalidCrossQuantilogramDataset');
    configuration.Measures.CrossQuantilogram.MaxLag = 51;
    verifyError(test_case,@()run_cross_quantilogram(dataset,configuration,[]),'SystemicRisk:InvalidCrossQuantilogramDataset');

end

function test_cross_quantilogram_multi_family_execution(test_case)

    install_cross_quantilogram_dataset(test_case,false,"stationary_bootstrap");
    raw = test_case.TestData.Raw;
    raw.measures.connectedness.enabled = true;
    raw.measures.connectedness.window_length = 21;
    configuration = write_configuration(test_case,raw);
    [results,directory] = execute(test_case,configuration);
    assertEqual(test_case,fieldnames(results),{'Connectedness';'CrossQuantilogram'});
    verifyEqual(test_case,results.Connectedness.ExecutionSerial,results.CrossQuantilogram.ExecutionSerial);
    [manifest,~,~,loaded] = read_test_execution(test_case.TestData.Root,directory);
    verifyEqual(test_case,manifest.ExpectedFamilies,["connectedness","cross_quantilogram"]);
    verifyEqual(test_case,manifest.CompletedFamilies,manifest.ExpectedFamilies);
    verifyTrue(test_case,isequaln(loaded,results));
    verifyFalse(test_case,isfile(fullfile(directory,'comparison.mat')));

end

function test_regime_switching_execution_round_trip(test_case)

    configuration = install_regime_switching_dataset(test_case,[true true true]);
    before = rng();
    [results,directory] = execute(test_case,configuration);
    verifyEqual(test_case,rng(),before);
    assertEqual(test_case,fieldnames(results),{'RegimeSwitching'});
    result = results.RegimeSwitching;
    verifyEqual(test_case,result.StateCounts,[2 3 4]);
    verifyEqual(test_case,result.ObservationIndices,{(1:252).';(1:252).';(1:252).';(1:240).'});
    verifySize(test_case,result.AverageProbabilities,[252 3]);
    verifySize(test_case,result.JointProbabilities,[252 3]);

    for j = 1:3
        k = result.StateCounts(j);
        high = NaN(252,4);

        for i = 1:4
            verifySize(test_case,result.MeanParams{j,i},[1 k]);
            verifySize(test_case,result.VarianceParams{j,i},[1 k]);
            verifySize(test_case,result.TransitionMatrices{j,i},[k k]);
            verifySize(test_case,result.SmoothedProbabilities{j,i},[252 k]);
            verifySize(test_case,result.Durations{j,i},[1 k]);
            verifySize(test_case,result.ConditionalMeans{j,i},[252 1]);
            verifySize(test_case,result.ConditionalVariances{j,i},[252 1]);
            mu = result.MeanParams{j,i};
            s2 = result.VarianceParams{j,i};
            expected_cs2 = mean(s2 + (mu - mean(mu)).^2);
            verifyEqual(test_case,result.ConditionalVariances{j,i}(1),expected_cs2,'AbsTol',1e-12);
            verifyEqual(test_case,result.Durations{j,i},round(1 ./ (1 - diag(result.TransitionMatrices{j,i}).'),0));
            high(:,i) = result.SmoothedProbabilities{j,i}(:,1);

            if (k == 4)
                high(:,i) = high(:,i) + result.SmoothedProbabilities{j,i}(:,2);
            end
        end

        verifyTrue(test_case,all(isnan(result.ConditionalMeans{j,4}(241:end))));
        verifyTrue(test_case,all(isnan(result.ConditionalVariances{j,4}(241:end))));
        verifyTrue(test_case,all(isnan(result.SmoothedProbabilities{j,4}(241:end,:)),'all'));
        verifyTrue(test_case,isequaln(result.AverageProbabilities(:,j),mean(high,2,'omitnan')));
        high(isnan(high)) = 1;
        verifyTrue(test_case,isequaln(result.JointProbabilities(:,j),prod(high,2)));
    end

    [manifest,~,~,loaded] = read_test_execution(test_case.TestData.Root,directory);
    verifyEqual(test_case,manifest.CompletedFamilies,"regime_switching");
    verifyTrue(test_case,isequaln(loaded,results));
    verifyTrue(test_case,isfile(fullfile(directory,'regime_switching.mat')));

    result.ConditionalMeans{1,4}(241) = 0;
    save(fullfile(directory,'regime_switching.mat'),'result');
    verifyError(test_case,@()read_test_execution(test_case.TestData.Root,directory),'SystemicRisk:InvalidRegimeSwitchingResult');

end

function test_regime_switching_persisted_execution(test_case)

    install_regime_switching_dataset(test_case,[true false true]);
    raw = test_case.TestData.Raw;
    configuration = write_configuration(test_case,raw);
    [results,directory] = execute(test_case,configuration);
    result = results.RegimeSwitching;
    verifyTrue(test_case,isfolder(directory));
    verifyTrue(test_case,isfile(fullfile(directory,'execution.mat')));
    verifyEqual(test_case,string(fileparts(directory)),configuration.Execution.OutputDirectory);
    verifyEqual(test_case,result.StateCounts,[2 4]);
    verifySize(test_case,result.TransitionMatrices,[2 4]);
    verifySize(test_case,result.TransitionMatrices{2,1},[4 4]);
    verifySize(test_case,result.AverageProbabilities,[252 2]);
    result.StateCounts = [2 3];
    verifyError(test_case,@()validate_regime_switching_result(result,test_case.TestData.Dataset,configuration.Measures.RegimeSwitching),'SystemicRisk:InvalidRegimeSwitchingResult');

    [manifest,~,~,loaded] = read_test_execution(test_case.TestData.Root,directory);
    verifyEqual(test_case,manifest.Status,"completed");
    verifyTrue(test_case,isequaln(loaded,results));

end

function test_regime_switching_invalid_dataset(test_case)

    configuration = install_regime_switching_dataset(test_case,[true false false]);
    dataset = test_case.TestData.Dataset;
    dataset.Returns(:,1) = 0;
    dataset = load_variant(test_case,dataset);
    verifyError(test_case,@()run_regime_switching(dataset,configuration,[]),'SystemicRisk:InvalidRegimeSwitchingDataset');
    raw = test_case.TestData.Raw;
    raw.measures.regime_switching.two_states = false;
    verifyError(test_case,@()write_configuration(test_case,raw),'SystemicRisk:InvalidConfigurationValue');

end

function test_regime_switching_multi_family_execution(test_case)

    install_regime_switching_dataset(test_case,[true false false]);
    raw = test_case.TestData.Raw;
    raw.measures.connectedness.enabled = true;
    raw.measures.connectedness.window_length = 21;
    configuration = write_configuration(test_case,raw);
    [results,directory] = execute(test_case,configuration);
    assertEqual(test_case,fieldnames(results),{'Connectedness';'RegimeSwitching';'Comparison'});
    verifyEqual(test_case,results.Connectedness.ExecutionSerial,results.RegimeSwitching.ExecutionSerial);
    [manifest,~,~,loaded] = read_test_execution(test_case.TestData.Root,directory);
    verifyEqual(test_case,manifest.ExpectedFamilies,["connectedness","regime_switching","comparison"]);
    verifyEqual(test_case,manifest.CompletedFamilies,manifest.ExpectedFamilies);
    verifyTrue(test_case,isequaln(loaded,results));

end

function test_bubbles_detection_execution_round_trip(test_case)

    configuration = install_bubbles_detection_dataset(test_case);
    before = rng();
    [results,directory] = execute(test_case,configuration);
    verifyEqual(test_case,rng(),before);
    assertEqual(test_case,fieldnames(results),{'BubblesDetection'});
    result = results.BubblesDetection;
    verifyEqual(test_case,result.ObservationIndices,{(1:252).';(1:252).';(1:252).';(1:240).'});
    verifySize(test_case,result.BSADFS,[252 4]);
    verifySize(test_case,result.CVS,[252 4]);
    verifySize(test_case,result.Breakdowns,[1 4]);
    verifyTrue(test_case,all(isnan(result.BUB(241:end,4))));
    verifyTrue(test_case,all(isnan(result.BMPH(241:end,4))));
    verifyTrue(test_case,all(isnan(result.BRPH(241:end,4))));
    caps = test_case.TestData.Dataset.Capitalizations;
    expected = sum(result.BUB .* caps,2,'omitnan');
    verifyEqual(test_case,result.BubbleCapitalization,expected);
    verifyEqual(test_case,result.BubbleCapitalizationFraction,expected ./ sum(caps,2,'omitnan'));
    [manifest,~,~,loaded] = read_test_execution(test_case.TestData.Root,directory);
    verifyEqual(test_case,manifest.CompletedFamilies,"bubbles_detection");
    verifyTrue(test_case,isequaln(loaded,results));
    verifyTrue(test_case,isfile(fullfile(directory,'bubbles_detection.mat')));

    result.BUB(241,4) = 0;
    save(fullfile(directory,'bubbles_detection.mat'),'result');
    verifyError(test_case,@()read_test_execution(test_case.TestData.Root,directory),'SystemicRisk:InvalidBubblesDetectionResult');

end

function test_bubbles_detection_persisted_execution(test_case)

    install_bubbles_detection_dataset(test_case);
    raw = test_case.TestData.Raw;
    configuration = write_configuration(test_case,raw);
    before = rng();
    [results,directory] = execute(test_case,configuration);
    verifyEqual(test_case,rng(),before);
    verifyTrue(test_case,isfolder(directory));
    verifyTrue(test_case,isfile(fullfile(directory,'execution.mat')));
    verifyEqual(test_case,string(fileparts(directory)),configuration.Execution.OutputDirectory);
    [repeat,stopped] = run_bubbles_detection(test_case.TestData.Dataset,configuration,[]);
    verifyFalse(test_case,stopped);
    result = results.BubblesDetection;
    fields = fieldnames(repeat);

    for i = 1:numel(fields)
        verifyTrue(test_case,isequaln(result.(fields{i}),repeat.(fields{i})));
    end

    [manifest,~,~,loaded] = read_test_execution(test_case.TestData.Root,directory);
    verifyEqual(test_case,manifest.Status,"completed");
    verifyTrue(test_case,isequaln(loaded,results));

end

function test_bubbles_detection_finite_sample(test_case)

    configuration = install_bubbles_detection_dataset(test_case);
    settings = configuration.Measures.BubblesDetection;
    dataset = test_case.TestData.Dataset;

    % Finite-sample critical values use 2000 simulations of the full PSY test.
    % Exercise the standalone estimator on a short slice of the fixture.
    previous_stream = RandStream.getGlobalStream();
    cleanup_stream = onCleanup(@()RandStream.setGlobalStream(previous_stream));
    for i = 1:size(dataset.Prices,2)
        stream = RandStream('Threefry','Seed',configuration.Execution.RandomSeed);
        stream.Substream = i;
        RandStream.setGlobalStream(stream);
        [bsadfs,cvs,~,~] = psy_bubbles_detection(dataset.Prices(1:12,i),'FS',settings.CVQuantile,settings.MaxLag,'FIX',NaN);
        verifySize(test_case,bsadfs,[12 1]);
        verifySize(test_case,cvs,[12 1]);
        verifyTrue(test_case,all(isnan(cvs(1:5))));
        verifyTrue(test_case,all(isfinite(cvs(6:end))));
    end
    clear cleanup_stream;

end

function test_bubbles_detection_invalid_dataset(test_case)

    configuration = install_bubbles_detection_dataset(test_case);
    dataset = rmfield(test_case.TestData.Dataset,'Prices');
    verifyError(test_case,@()run_bubbles_detection(dataset,configuration,[]),'SystemicRisk:InvalidBubblesDetectionDataset');
    dataset = rmfield(test_case.TestData.Dataset,'Capitalizations');
    verifyError(test_case,@()run_bubbles_detection(dataset,configuration,[]),'SystemicRisk:InvalidBubblesDetectionDataset');
    dataset = test_case.TestData.Dataset;
    dataset.Prices(:,1) = 100;
    dataset = load_variant(test_case,dataset);
    verifyError(test_case,@()run_bubbles_detection(dataset,configuration,[]),'SystemicRisk:InvalidBubblesDetectionDataset');
    dataset = load_test_dataset();
    dataset.DefaultDates(4) = dataset.Dates(61);
    dataset = load_variant(test_case,dataset);
    configuration.Measures.BubblesDetection.MaxLag = 10;
    verifyError(test_case,@()run_bubbles_detection(dataset,configuration,[]),'SystemicRisk:InvalidBubblesDetectionDataset');

end

function test_bubbles_detection_multi_family_execution(test_case)

    install_bubbles_detection_dataset(test_case);
    raw = test_case.TestData.Raw;
    raw.measures.connectedness.enabled = true;
    raw.measures.connectedness.window_length = 21;
    configuration = write_configuration(test_case,raw);
    [results,directory] = execute(test_case,configuration);
    assertEqual(test_case,fieldnames(results),{'BubblesDetection';'Connectedness';'Comparison'});
    verifyEqual(test_case,results.Connectedness.ExecutionSerial,results.BubblesDetection.ExecutionSerial);
    [manifest,~,~,loaded] = read_test_execution(test_case.TestData.Root,directory);
    verifyEqual(test_case,manifest.CompletedFamilies,["bubbles_detection","connectedness","comparison"]);
    verifyTrue(test_case,isequaln(loaded,results));

end

function test_liquidity_execution_round_trip(test_case)

    configuration = install_liquidity_dataset(test_case,false,'baseline');
    before = rng();
    [results,directory] = execute(test_case,configuration);
    verifyEqual(test_case,rng(),before);
    assertEqual(test_case,fieldnames(results),{'Liquidity'});
    result = results.Liquidity;
    verifyEqual(test_case,result.ObservationIndices,{(1:252).';(1:252).';(1:252).';(1:240).'});
    verifyFalse(test_case,isfield(result,'ILLIQC'));
    verifyFalse(test_case,isfield(result,'ILLIQKnots'));
    fields = {'HHLR','ILLIQ','RIS','TR','VR'};
    caps = test_case.TestData.Dataset.Capitalizations;
    weights = max(0,caps ./ sum(caps,2,'omitnan'));

    for j = 1:numel(fields)
        field = fields{j};
        values = result.(field);
        verifySize(test_case,values,[252 4]);
        verifyTrue(test_case,all(isnan(values(241:end,4))));
        expected = sum(values .* weights,2,'omitnan');

        if (ismember(field,{'HHLR','ILLIQ','TR'}))
            expected = (expected - min(expected)) ./ (max(expected) - min(expected));
        end

        verifyTrue(test_case,isequaln(result.(['Average' field]),expected));
    end

    verifyTrue(test_case,all(isfinite(result.RIS(1:240,:)),'all'));
    verifyGreaterThan(test_case,min(result.RIS(1:240,:),[],'all'),0);
    [manifest,~,~,loaded] = read_test_execution(test_case.TestData.Root,directory);
    verifyEqual(test_case,manifest.CompletedFamilies,"liquidity");
    verifyTrue(test_case,isequaln(loaded,results));
    verifyTrue(test_case,isfile(fullfile(directory,'liquidity.mat')));

    result.RIS(241,4) = 0;
    save(fullfile(directory,'liquidity.mat'),'result');
    verifyError(test_case,@()read_test_execution(test_case.TestData.Root,directory),'SystemicRisk:InvalidLiquidityResult');

end

function test_liquidity_persisted_execution(test_case)

    install_liquidity_dataset(test_case,true,'asymmetric');
    raw = test_case.TestData.Raw;
    configuration = write_configuration(test_case,raw);
    before = rng();
    [results,directory] = execute(test_case,configuration);
    verifyEqual(test_case,rng(),before);
    verifyTrue(test_case,isfolder(directory));
    verifyTrue(test_case,isfile(fullfile(directory,'execution.mat')));
    verifyEqual(test_case,string(fileparts(directory)),configuration.Execution.OutputDirectory);
    result = results.Liquidity;
    verifySize(test_case,result.ILLIQC,[252 4]);
    verifySize(test_case,result.AverageILLIQC,[252 1]);
    verifyTrue(test_case,all(isnan(result.ILLIQC(241:end,4))));
    caps = test_case.TestData.Dataset.Capitalizations;
    weights = max(0,caps ./ sum(caps,2,'omitnan'));
    expected = sum(result.ILLIQC .* weights,2,'omitnan');
    expected = (expected - min(expected)) ./ (max(expected) - min(expected));
    verifyTrue(test_case,isequaln(result.AverageILLIQC,expected));
    [repeat,stopped] = run_liquidity(test_case.TestData.Dataset,configuration,[]);
    verifyFalse(test_case,stopped);
    fields = fieldnames(repeat);

    for i = 1:numel(fields)
        verifyTrue(test_case,isequaln(result.(fields{i}),repeat.(fields{i})));
    end

    verifyEqual(test_case,rng(),before);

    [manifest,~,~,loaded] = read_test_execution(test_case.TestData.Root,directory);
    verifyEqual(test_case,manifest.Status,"completed");
    verifyTrue(test_case,isequaln(loaded,results));

end

function test_liquidity_mem_variants(test_case)

    configuration = install_liquidity_dataset(test_case,true,'spline');
    dataset = test_case.TestData.Dataset;
    [result,stopped] = run_liquidity(dataset,configuration,[]);
    verifyFalse(test_case,stopped);
    verifySize(test_case,result.ILLIQKnots,[1 4]);
    verifySize(test_case,result.ILLIQCKnots,[1 4]);
    verifyTrue(test_case,all(ismember(result.ILLIQKnots,2:15)));
    verifyTrue(test_case,all(ismember(result.ILLIQCKnots,2:15)));
    verifySize(test_case,result.ILLIQC,[252 4]);

    configuration.Measures.Liquidity.MEMType = "asymmetric_power";
    [result,stopped] = run_liquidity(dataset,configuration,[]);
    verifyFalse(test_case,stopped);
    verifyFalse(test_case,isfield(result,'ILLIQKnots'));
    verifySize(test_case,result.ILLIQ,[252 4]);
    verifySize(test_case,result.ILLIQC,[252 4]);

end

function test_liquidity_invalid_dataset(test_case)

    configuration = install_liquidity_dataset(test_case,false,'baseline');
    dataset = test_case.TestData.Dataset;
    fields = {'Prices','Volumes','Capitalizations'};

    for i = 1:numel(fields)
        invalid = rmfield(dataset,fields{i});
        verifyError(test_case,@()run_liquidity(invalid,configuration,[]),'SystemicRisk:InvalidLiquidityDataset');
    end

    invalid = load_test_dataset();
    invalid.DefaultDates(4) = invalid.Dates(91);
    invalid = load_variant(test_case,invalid);
    verifyError(test_case,@()run_liquidity(invalid,configuration,[]),'SystemicRisk:InvalidLiquidityDataset');
    invalid = dataset;
    invalid.Volumes(:,1) = 0;
    invalid = load_variant(test_case,invalid);
    verifyError(test_case,@()run_liquidity(invalid,configuration,[]),'SystemicRisk:InvalidLiquidityDataset');

end

function test_liquidity_multi_family_execution(test_case)

    install_liquidity_dataset(test_case,false,'baseline');
    raw = test_case.TestData.Raw;
    raw.measures.connectedness.enabled = true;
    raw.measures.connectedness.window_length = raw.measures.liquidity.long_window_length;
    configuration = write_configuration(test_case,raw);
    [results,directory] = execute(test_case,configuration);
    assertEqual(test_case,fieldnames(results),{'Connectedness';'Liquidity';'Comparison'});
    verifyEqual(test_case,results.Connectedness.ExecutionSerial,results.Liquidity.ExecutionSerial);
    [manifest,~,~,loaded] = read_test_execution(test_case.TestData.Root,directory);
    verifyEqual(test_case,manifest.CompletedFamilies,["connectedness","liquidity","comparison"]);
    verifyTrue(test_case,isequaln(loaded,results));

end

function test_bubbles_detection_breakdown_durations(test_case)

    configuration = install_bubbles_detection_dataset(test_case);
    [results,~] = execute(test_case,configuration);
    result = results.BubblesDetection;
    indices = result.ObservationIndices{1};
    result.BUB(indices,1) = 0;
    result.BMPH(indices,1) = 0;
    result.BRPH(indices,1) = 0;
    result.BUB(40:45,1) = 1;
    result.BMPH(40:43,1) = 1;
    result.BRPH(44:45,1) = 1;
    result.Breakdowns{1} = [40 43 45 6 4 2];
    dataset = test_case.TestData.Dataset;
    caps = dataset.Capitalizations;
    result.BubbleCapitalization = sum(result.BUB .* caps,2,'omitnan');
    result.BubbleCapitalizationFraction = result.BubbleCapitalization ./ sum(caps,2,'omitnan');
    validate_bubbles_detection_result(result,dataset,configuration.Measures.BubblesDetection);
    result.Breakdowns{1} = [40 43 45 6 3 3];
    verifyError(test_case,@()validate_bubbles_detection_result(result,dataset,configuration.Measures.BubblesDetection),'SystemicRisk:InvalidBubblesDetectionResult');

end

function test_cross_sectional_execution_round_trip(test_case)

    configuration = install_cross_sectional_dataset(test_case,true);
    before = rng();
    [results,directory] = execute(test_case,configuration);
    verifyEqual(test_case,rng(),before);
    assertEqual(test_case,fieldnames(results),{'CrossSectional'});
    result = results.CrossSectional;
    verifyEqual(test_case,result.ObservationIndices,{(1:252).';(1:252).';(1:252).';(1:240).'});
    verifySize(test_case,result.RankingConcordance,[9 9]);
    verifySize(test_case,result.RankingStability,[1 9]);
    verifySize(test_case,result.CAViaRIRFM,[4 1]);
    verifySize(test_case,result.CAViaRIRMF,[4 1]);
    dataset = test_case.TestData.Dataset;
    settings = configuration.Measures.CrossSectional;
    lb = dataset.Liabilities;
    sa = dataset.SeparateAccounts;
    expected = lb - ((1 - settings.SeparateAccountsFraction) .* sa);
    verifyTrue(test_case,isequaln(result.TargetLiabilities,expected));
    dates = datenum(dataset.Dates); %#ok<DATNM>
    expected = forward_roll_data(lb,dates,settings.LiabilityRollMonths) - ((1 - settings.SeparateAccountsFraction) .* forward_roll_data(sa,dates,settings.LiabilityRollMonths));
    verifyTrue(test_case,isequaln(result.TargetLiabilitiesRolled,expected));
    caps = dataset.Capitalizations;
    weights = max(0,caps ./ repmat(sum(caps,2,'omitnan'),1,4));
    measures = {'Beta','VaR','ES','CAViaR','CoVaR','DeltaCoVaR','MES','SES','SRISK'};

    for j = 1:numel(measures)
        field = measures{j};
        values = result.(field);
        verifySize(test_case,values,[252 4]);
        verifyTrue(test_case,all(isnan(values(241:end,4))));
        verifyTrue(test_case,isequaln(result.(['Average' field]),sum(values .* weights,2,'omitnan')));
    end

    for i = 1:4
        verifySize(test_case,result.CAViaRIRFM{i},[200 3]);
        verifySize(test_case,result.CAViaRIRMF{i},[200 3]);
    end

    [manifest,~,~,loaded] = read_test_execution(test_case.TestData.Root,directory);
    verifyEqual(test_case,manifest.CompletedFamilies,"cross_sectional");
    verifyTrue(test_case,isequaln(loaded,results));
    verifyTrue(test_case,isfile(fullfile(directory,'cross_sectional.mat')));
    result.Beta(241,4) = 0;
    save(fullfile(directory,'cross_sectional.mat'),'result');
    verifyError(test_case,@()read_test_execution(test_case.TestData.Root,directory),'SystemicRisk:InvalidCrossSectionalResult');

end

function test_cross_sectional_invalid_dataset(test_case)

    configuration = install_cross_sectional_dataset(test_case,false);
    dataset = test_case.TestData.Dataset;
    missing = rmfield(dataset,{'Liabilities','Assets','Equity'});
    verifyError(test_case,@()run_cross_sectional(missing,configuration,[]),'SystemicRisk:InvalidCrossSectionalDataset');
    missing = rmfield(dataset,'Capitalizations');
    verifyError(test_case,@()run_cross_sectional(missing,configuration,[]),'SystemicRisk:InvalidCrossSectionalDataset');
    dataset = load_test_dataset();
    dataset.DefaultDates(4) = dataset.Dates(61);
    dataset.StateVariableNames = "State" + string(1:58);
    dataset.StateVariables = repmat(dataset.StateVariables(:,1),1,58);
    dataset = load_variant(test_case,dataset);
    verifyError(test_case,@()run_cross_sectional(dataset,configuration,[]),'SystemicRisk:InvalidCrossSectionalDataset');
    dataset = test_case.TestData.Dataset;
    dataset.Capitalizations(1,1) = 0;
    dataset = load_variant(test_case,dataset);
    verifyError(test_case,@()run_cross_sectional(dataset,configuration,[]),'SystemicRisk:InvalidCrossSectionalDataset');

end

function test_cross_sectional_multi_family_execution(test_case)

    install_cross_sectional_dataset(test_case,false);
    raw = test_case.TestData.Raw;
    raw.measures.connectedness.enabled = true;
    raw.measures.connectedness.window_length = 21;
    configuration = write_configuration(test_case,raw);
    [results,directory] = execute(test_case,configuration);
    assertEqual(test_case,fieldnames(results),{'Connectedness';'CrossSectional';'Comparison'});
    verifyEqual(test_case,results.Connectedness.ExecutionSerial,results.CrossSectional.ExecutionSerial);
    expected = test_case.TestData.Dataset.Liabilities;
    verifyTrue(test_case,isequaln(results.CrossSectional.TargetLiabilities,expected));
    verifyTrue(test_case,isfolder(directory));
    verifyTrue(test_case,isfile(fullfile(directory,'execution.mat')));
    verifyEqual(test_case,string(fileparts(directory)),configuration.Execution.OutputDirectory);

    [manifest,~,~,loaded] = read_test_execution(test_case.TestData.Root,directory);
    verifyEqual(test_case,manifest.Status,"completed");
    verifyTrue(test_case,isequaln(loaded,results));

end

function test_cross_entropy_orthant_dimensions(test_case)

    pods = [0.07; 0.12; 0.20];
    g = dec2bin(0:7,3) - '0';
    p = prod(g .* pods.' + (1 - g) .* (1 - pods.'),2);
    [jpod,fsi,pce,dide,si,sv,cojpods] = cross_entropy_metrics(pods,g,p);
    verifyEqual(test_case,jpod,prod(pods),'AbsTol',1e-12);
    verifyEqual(test_case,fsi,sum(pods) / (1 - p(1)),'AbsTol',1e-12);
    verifyEqual(test_case,pce,sum(p(sum(g,2) >= 2)) / (1 - p(1)),'AbsTol',1e-12);
    verifyEqual(test_case,diag(dide),ones(3,1));
    verifySize(test_case,dide,[3 3]);
    verifyEqual(test_case,numel(si),3);
    verifyEqual(test_case,numel(sv),3);
    verifyEqual(test_case,cojpods,(jpod ./ pods).','AbsTol',1e-12);

end

function test_cross_entropy_execution_round_trip(test_case)

    configuration = install_cross_entropy_dataset(test_case,'firms','exponential','normal');
    before = rng();
    [results,directory] = execute(test_case,configuration);
    verifyEqual(test_case,rng(),before);
    assertEqual(test_case,fieldnames(results),{'CrossEntropy'});
    result = results.CrossEntropy;
    verifyEqual(test_case,result.PortfolioMembership,{repmat(1:4,252,1)});
    verifyEqual(test_case,result.ObservationIndices,extract_rolling_windows((1:252).',21));
    verifySize(test_case,result.JPoD,[252 1]);
    verifySize(test_case,result.DiDe,[252 1]);
    verifyTrue(test_case,isequaln(result.AverageDiDe,sum(cat(3,result.DiDe{:}),3) ./ 252));
    verifySize(test_case,result.SI,[252 4]);
    verifySize(test_case,result.SV,[252 4]);
    verifyTrue(test_case,any(isfinite(result.JPoD)));
    verifyTrue(test_case,all(isnan(result.CoJPoDs(241:end,4))));

    for i = 241:252
        verifyTrue(test_case,all(isnan(result.DiDe{i}(4,:))));
        verifyTrue(test_case,all(isnan(result.DiDe{i}(:,4))));
    end

    [manifest,~,~,loaded] = read_test_execution(test_case.TestData.Root,directory);
    verifyEqual(test_case,manifest.CompletedFamilies,"cross_entropy");
    verifyTrue(test_case,isequaln(loaded,results));
    verifyTrue(test_case,isfile(fullfile(directory,'cross_entropy.mat')));
    result.PortfolioMembership{1}(1,1) = 2;
    save(fullfile(directory,'cross_entropy.mat'),'result');
    verifyError(test_case,@()read_test_execution(test_case.TestData.Root,directory),'SystemicRisk:InvalidCrossEntropyResult');

end

function test_cross_entropy_grouped_execution(test_case)

    configuration = install_cross_entropy_dataset(test_case,'groups','equal','normal');
    dataset = test_case.TestData.Dataset;
    dataset.Groups = struct('Names',["Group A";"Group B";"Group C"],'ShortNames',["GA";"GB";"GC"],'Membership',[1 2 3 2]);
    dataset = load_variant(test_case,dataset);
    [result,stopped] = run_cross_entropy(dataset,configuration,[]);
    verifyFalse(test_case,stopped);
    verifySize(test_case,result.SI,[252 3]);
    verifyEqual(test_case,result.PortfolioMembership,{repmat(1:3,252,1)});
    verifyTrue(test_case,any(isfinite(result.JPoD)));

    % Independently construct the same three groups in canonical membership order.
    grouped = minimal_test_dataset();
    grouped.FirmNames = ["GA","GB","GC"];
    grouped.Returns = [dataset.Returns(:,1) mean(dataset.Returns(:,[2 4]),2,'omitnan') dataset.Returns(:,3)];
    grouped.CDS = [dataset.CDS(:,1) mean(dataset.CDS(:,[2 4]),2,'omitnan') dataset.CDS(:,3)];
    grouped.DefaultDates = NaT(1,3);
    grouped = load_variant(test_case,grouped);
    configuration.Measures.CrossEntropy.EntityType = "firms";
    [expected,stopped] = run_cross_entropy(grouped,configuration,[]);
    verifyFalse(test_case,stopped);
    verifyTrue(test_case,isequaln(result,expected));

end

function test_cross_entropy_reduced_portfolios(test_case)

    configuration = install_cross_entropy_dataset(test_case,'firms','equal','normal');
    dataset = minimal_test_dataset();
    dataset.FirmNames = "Firm" + string(1:11);
    dataset.Returns = zeros(252,11);
    dataset.CDS = repmat((1:11) .* 0.001,252,1);
    dataset.DefaultDates = NaT(1,11);
    dataset.Capitalizations = repmat(11:-1:1,252,1);
    dataset.Liabilities = repmat(1:11,252,1);
    dataset.Currency = "USD";
    dataset = load_variant(test_case,dataset);
    [result,stopped] = run_cross_entropy(dataset,configuration,[]);
    verifyFalse(test_case,stopped);
    verifySize(test_case,result.PortfolioMembership,[4 1]);
    verifyEqual(test_case,result.PortfolioMembership{1},repmat([11 10 9 3 2 1],252,1));
    verifyEqual(test_case,result.PortfolioMembership{3},repmat([1 2 3 9 10 11],252,1));
    verifyEqual(test_case,result.PortfolioMembership{4},result.PortfolioMembership{1});
    verifySize(test_case,result.SV,[252 6]);
    verifyTrue(test_case,all(isnan(result.JPoD)));

    % At the permitted default concentration, eligible rankings exclude defaults.
    dataset.DefaultDates(1:3) = dataset.Dates(241);
    dataset = load_variant(test_case,dataset);
    [result,stopped] = run_cross_entropy(dataset,configuration,[]);
    verifyFalse(test_case,stopped);
    verifyEqual(test_case,result.PortfolioMembership{1}(241:end,:),repmat([11 10 9 6 5 4],12,1));
    verifyTrue(test_case,all(isnan(result.JPoD)));

    % No optional ranking criteria: keep the two mandatory portfolio rows.
    dataset = rmfield(dataset,{'Capitalizations','Liabilities'});
    [result,stopped] = run_cross_entropy(dataset,configuration,[]);
    verifyFalse(test_case,stopped);
    verifySize(test_case,result.PortfolioMembership,[2 1]);

    % Six groups may become unavailable while the firm-level distress cap holds.
    dataset = minimal_test_dataset();
    dataset.FirmNames = "Firm" + string(1:24);
    dataset.Returns = zeros(252,24);
    dataset.CDS = repmat((1:24) .* 0.001,252,1);
    dataset.DefaultDates = NaT(1,24);
    dataset.DefaultDates(1:6) = dataset.Dates(241);
    dataset.Groups = struct('Names',"Group" + string((1:11).'), ...
        'ShortNames',"G" + string((1:11).'),'Membership',[1:6 repmat(7:11,1,3) 7:9]);
    dataset = load_variant(test_case,dataset);
    configuration.Measures.CrossEntropy.EntityType = "groups";
    [result,stopped] = run_cross_entropy(dataset,configuration,[]);
    verifyFalse(test_case,stopped);
    verifyTrue(test_case,all(isfinite(result.PortfolioMembership{1}(1:240,:)),'all'));
    verifyTrue(test_case,all(isnan(result.PortfolioMembership{1}(241:end,:)),'all'));
    verifyTrue(test_case,all(isnan(result.JPoD)));

end

function test_cross_entropy_invalid_dataset(test_case)

    configuration = install_cross_entropy_dataset(test_case,'groups','equal','normal');
    dataset = test_case.TestData.Dataset;
    verifyError(test_case,@()run_cross_entropy(rmfield(dataset,'CDS'),configuration,[]),'SystemicRisk:InvalidCrossEntropyDataset');
    verifyError(test_case,@()run_cross_entropy(rmfield(dataset,'Groups'),configuration,[]),'SystemicRisk:InvalidCrossEntropyDataset');
    dataset.CDS(:,1) = 2 .* configuration.Measures.CrossEntropy.RecoveryRate;
    verifyError(test_case,@()run_cross_entropy(dataset,configuration,[]),'SystemicRisk:InvalidCrossEntropyDataset');
    dataset = test_case.TestData.Dataset;
    configuration.Measures.CrossEntropy.WindowLength = size(dataset.Returns,1);
    verifyError(test_case,@()run_cross_entropy(dataset,configuration,[]),'SystemicRisk:InvalidCrossEntropyDataset');

end

function test_cross_entropy_multi_family_execution(test_case)

    install_cross_entropy_dataset(test_case,'firms','equal','normal');
    raw = test_case.TestData.Raw;
    raw.measures.connectedness.enabled = true;
    raw.measures.connectedness.window_length = 21;
    configuration = write_configuration(test_case,raw);
    [results,directory] = execute(test_case,configuration);
    assertEqual(test_case,fieldnames(results),{'Connectedness';'CrossEntropy';'Comparison'});
    verifyEqual(test_case,results.Connectedness.ExecutionSerial,results.CrossEntropy.ExecutionSerial);
    verifyTrue(test_case,isfolder(directory));
    verifyTrue(test_case,isfile(fullfile(directory,'execution.mat')));
    verifyEqual(test_case,string(fileparts(directory)),configuration.Execution.OutputDirectory);

    [manifest,~,~,loaded] = read_test_execution(test_case.TestData.Root,directory);
    verifyEqual(test_case,manifest.Status,"completed");
    verifyTrue(test_case,isequaln(loaded,results));

end

function test_default_execution_round_trip(test_case)

    configuration = install_default_dataset(test_case);
    before = rng();
    [results,directory] = execute(test_case,configuration);
    verifyEqual(test_case,rng(),before);
    assertEqual(test_case,fieldnames(results),{'Default'});
    result = results.Default;
    verifySize(test_case,result.D2D,[252 4]);
    verifySize(test_case,result.D2C,[252 4]);
    verifySize(test_case,result.SCCACL,[252 4]);
    verifySize(test_case,result.DIP,[252 1]);
    verifySize(test_case,result.RankingConcordance,[4 4]);
    verifySize(test_case,result.RankingStability,[1 4]);
    verifyEqual(test_case,result.FirmObservationIndices{4},(1:240).');
    verifyEqual(test_case,result.SCCAObservationIndices{4},(1:238).');
    verifyTrue(test_case,all(isnan(result.D2D(241:end,4))));
    verifyTrue(test_case,all(isnan(result.SCCAEL(239:end,4))));
    verifyTrue(test_case,all(isfinite(result.D2D(1:240,4))));
    verifyEqual(test_case,result.SCCAQuantiles,0.99);
    verifyEqual(test_case,result.ObservationIndices,extract_rolling_windows((1:252).',21));
    verifyTrue(test_case,any(isfinite(result.DIP)));
    verifyTrue(test_case,any(isfinite(result.SCCAJES)));

    [manifest,~,~,loaded] = read_test_execution(test_case.TestData.Root,directory);
    verifyEqual(test_case,manifest.CompletedFamilies,"default");
    verifyTrue(test_case,isequaln(loaded,results));
    verifyTrue(test_case,isfile(fullfile(directory,'default.mat')));
    result.SCCAObservationIndices{4} = (1:240).';
    save(fullfile(directory,'default.mat'),'result');
    verifyError(test_case,@()read_test_execution(test_case.TestData.Root,directory),'SystemicRisk:InvalidDefaultResult');

end

function test_default_invalid_dataset(test_case)

    configuration = install_default_dataset(test_case);
    dataset = test_case.TestData.Dataset;
    verifyError(test_case,@()run_default(rmfield(dataset,'RiskFreeRate'),configuration,[]),'SystemicRisk:InvalidDefaultDataset');
    verifyError(test_case,@()run_default(rmfield(dataset,'CDS'),configuration,[]),'SystemicRisk:InvalidDefaultDataset');
    configuration.Measures.Default.SystematicFactors = 5;
    verifyError(test_case,@()run_default(dataset,configuration,[]),'SystemicRisk:InvalidDefaultDataset');
    configuration.Measures.Default.SystematicFactors = 2;
    configuration.Measures.Default.LongShortLiabilitiesRatio = {2,3};
    verifyError(test_case,@()run_default(dataset,configuration,[]),'SystemicRisk:InvalidDefaultDataset');
    configuration.Measures.Default.LongShortLiabilitiesRatio = 3;
    configuration.Measures.Default.WindowLength = 252;
    verifyError(test_case,@()run_default(dataset,configuration,[]),'SystemicRisk:InvalidDefaultDataset');

end

function test_default_persisted_execution(test_case)

    install_default_dataset(test_case);
    raw = test_case.TestData.Raw;
    raw.measures.default.minimum_uniqueness = 0.01;
    raw.measures.connectedness.enabled = true;
    raw.measures.connectedness.window_length = 21;
    configuration = write_configuration(test_case,raw);
    [results,directory] = execute(test_case,configuration);
    assertEqual(test_case,fieldnames(results),{'Connectedness';'Default';'Comparison'});
    verifyEqual(test_case,results.Connectedness.ExecutionSerial,results.Default.ExecutionSerial);
    verifyEqual(test_case,results.Default.ST,repmat(0.25,1,4));
    verifyTrue(test_case,isfolder(directory));
    verifyTrue(test_case,isfile(fullfile(directory,'execution.mat')));
    verifyEqual(test_case,string(fileparts(directory)),configuration.Execution.OutputDirectory);

    [manifest,~,~,loaded] = read_test_execution(test_case.TestData.Root,directory);
    verifyEqual(test_case,manifest.Status,"completed");
    verifyTrue(test_case,isequaln(loaded,results));

end

function test_dip_minimum_uniqueness(test_case)

    configuration = install_default_dataset(test_case);
    settings = configuration.Measures.Default;
    dataset = test_case.TestData.Dataset;
    windows = extract_rolling_windows(dataset.Returns,settings.WindowLength);
    inputs = {windows{1},dataset.CDS(1,:),dataset.Liabilities(1,:),settings.SystematicFactors,settings.LossGivenDefault,settings.ImportanceSamplingThreshold,settings.SimulationSamples,settings.SimulationIterations};

    previous_stream = RandStream.getGlobalStream();
    cleanup_stream = onCleanup(@()RandStream.setGlobalStream(previous_stream));

    % The first window previously produced negative estimated uniqueness.
    stream = RandStream('Threefry','Seed',configuration.Execution.RandomSeed);
    stream.Substream = 1;
    RandStream.setGlobalStream(stream);
    implicit = distress_insurance_premium(inputs{:});
    verifyTrue(test_case,isreal(implicit) && isfinite(implicit) && implicit >= 0);

    stream = RandStream('Threefry','Seed',configuration.Execution.RandomSeed);
    stream.Substream = 1;
    RandStream.setGlobalStream(stream);
    explicit = distress_insurance_premium(inputs{:},settings.MinimumUniqueness);
    verifyEqual(test_case,explicit,implicit);

    stream = RandStream('Threefry','Seed',configuration.Execution.RandomSeed);
    stream.Substream = 1;
    RandStream.setGlobalStream(stream);
    alternative = distress_insurance_premium(inputs{:},0.01);
    verifyTrue(test_case,isreal(alternative) && isfinite(alternative) && alternative >= 0);
    clear cleanup_stream;

end

function [results,directory] = execute_expected_diagnostic(test_case,configuration,message)

    % Capture deliberate failure and cancellation diagnostics only in these tests.
    [diagnostics,results,directory] = evalc('execute_with_plots(test_case,configuration)');
    verifyTrue(test_case,contains(diagnostics,message),diagnostics);

end

function [results,directory] = execute(test_case,configuration)

    % Numerical tests exercise the real runner without rendering or saving FIGs.
    original_path = path();
    cleanup = onCleanup(@()restore_plot_path(original_path));
    addpath(test_case.TestData.PlotStubPath,'-begin');
    clear safe_plot;
    assertEqual(test_case,string(which('safe_plot')),fullfile(test_case.TestData.PlotStubPath,'safe_plot.m'));
    [results,directory] = execute_measures(configuration,test_case.TestData.Dataset,test_case.TestData.Root,test_case.TestData.Path);

    % A numerical test must not silently accept an unexpected analysis failure.
    contents = load(fullfile(directory,'execution.mat'),'execution');
    verifyTrue(test_case,contents.execution.DatasetAnalyzed);
    verifyEqual(test_case,contents.execution.AnalyzedFamilies,contents.execution.CompletedFamilies);

end

function [results,directory] = execute_with_plots(test_case,configuration)

    assertEqual(test_case,string(which('safe_plot')),fullfile(test_case.TestData.PlottingPath,'safe_plot.m'));
    [results,directory] = execute_measures(configuration,test_case.TestData.Dataset,test_case.TestData.Root,test_case.TestData.Path);

end

function restore_plot_path(original_path)

    path(original_path);
    clear safe_plot;

end

function configuration = write_configuration(test_case,raw)

    file_id = fopen(test_case.TestData.Path,'wb');
    assert(file_id ~= -1);
    cleanup = onCleanup(@()fclose(file_id));
    fwrite(file_id,unicode2native(jsonencode(raw),'UTF-8'),'uint8');
    clear cleanup;
    configuration = load_configuration(test_case.TestData.Root,test_case.TestData.Path);

end

function bytes = read_bytes(path)

    file_id = fopen(path,'rb');
    assert(file_id ~= -1);
    cleanup = onCleanup(@()fclose(file_id));
    bytes = fread(file_id,Inf,'*uint8');

end

function verify_archived_dataset(test_case,directory)

    path = fullfile(directory,'dataset.mat');
    contents = load(path,'dataset');
    verifyTrue(test_case,isequaln(contents.dataset,test_case.TestData.Dataset));
    verifyTrue(test_case,isequaln(load_dataset(path,true),test_case.TestData.Dataset));
    verifyEqual(test_case,read_bytes(fullfile(test_case.TestData.Root,'source.mat')),test_case.TestData.SourceBytes);

end

function dataset = working_test_dataset()

    dataset = load_test_dataset();
    dataset.DefaultDates(4) = dataset.Dates(241);

end

function dataset = minimal_test_dataset()

    source = load_test_dataset();
    dataset = struct();
    fields = {'SchemaVersion','Dates','FirmNames','Returns','DefaultDates','IndexName','IndexReturns'};

    for i = 1:numel(fields)
        field = fields{i};
        dataset.(field) = source.(field);
    end

end

function dataset = select_state_variables(dataset,include,indices)

    if (include)
        dataset.StateVariableNames = dataset.StateVariableNames(indices);
        dataset.StateVariables = dataset.StateVariables(:,indices);
    else
        dataset = rmfield(dataset,{'StateVariableNames','StateVariables'});
    end

end

function install_dataset(test_case,configuration,dataset)

    save(configuration.Execution.Dataset,'dataset');
    test_case.TestData.Dataset = load_dataset(configuration.Execution.Dataset);
    test_case.TestData.SourceBytes = read_bytes(configuration.Execution.Dataset);

end

function dataset = load_variant(test_case,dataset)

    path = fullfile(test_case.TestData.Root,'variant.mat');
    save(path,'dataset');
    dataset = load_dataset(path);

end

function [configuration,result] = install_component_fixture(test_case,stopped)

    root = test_case.TestData.Root;
    raw = test_case.TestData.Raw;
    raw.measures.component.window_length = 21;
    test_case.TestData.Raw = raw;
    configuration = write_configuration(test_case,raw);
    dataset = test_case.TestData.Dataset;
    [t,n] = size(dataset.Returns);

    result = struct();
    result.TailProbability = 1 - configuration.Measures.Component.CATFINConfidenceLevel;
    result.AbsorptionRatio = zeros(t,1);
    result.CATFIN = zeros(t,1);
    result.CorrelationSurprise = zeros(t,1);
    result.TurbulenceIndex = zeros(t,1);
    result.CATFINReturns = zeros(t,1);
    result.CATFINVaRs = zeros(t,4);
    result.CATFINFirstCoefficients = [1 0 0 0];
    result.CATFINFirstExplained = 100;
    result.CATFINPCAIndices = 1:4;
    result.PCAObservationIndices = extract_rolling_windows((1:t).',21);
    result.PCAFirmIndices = cellfun(@(indices)find(all(isfinite(dataset.Returns(indices,:)),1)),result.PCAObservationIndices,'UniformOutput',false);
    result.PCACoefficients = cellfun(@(firms)eye(numel(firms)),result.PCAFirmIndices,'UniformOutput',false);
    result.PCAExplained = cellfun(@(firms)[100;zeros(numel(firms)-1,1)],result.PCAFirmIndices,'UniformOutput',false);
    result.PCAScores = cellfun(@(indices,firms)zeros(numel(indices),numel(firms)),result.PCAObservationIndices,result.PCAFirmIndices,'UniformOutput',false);
    result.PCACoefficientsOverall = eye(n);
    result.PCAExplainedOverall = [100;zeros(n-1,1)];
    result.PCAScoresOverall = zeros(t,n);

    stub_directory = fullfile(root,'stub');
    mkdir(stub_directory);
    save(fullfile(stub_directory,'fixture.mat'),'result','stopped');
    stub_path = fullfile(stub_directory,'run_component.m');
    file_id = fopen(stub_path,'wt');
    assert(file_id ~= -1);
    cleanup = onCleanup(@()fclose(file_id));
    fprintf(file_id,'function [result,stopped] = run_component(~,~,~)\n    data = load(fullfile(fileparts(mfilename(''fullpath'')),''fixture.mat''));\n    result = data.result;\n    stopped = data.stopped;\nend\n');
    clear cleanup;
    test_case.applyFixture(matlab.unittest.fixtures.PathFixture(stub_directory));
    clear run_component;
    test_case.addTeardown(@()clear_runner());
    assertEqual(test_case,string(which('run_component')),stub_path);

end

function configuration = install_connectedness_dataset(test_case,component)

    raw = test_case.TestData.Raw;
    raw.measures.component.enabled = component;
    raw.measures.connectedness.enabled = true;
    raw.measures.connectedness.window_length = 21;
    test_case.TestData.Raw = raw;
    configuration = write_configuration(test_case,raw);

end

function configuration = install_spillover_dataset(test_case,component)

    raw = test_case.TestData.Raw;
    raw.measures.component.enabled = component;
    raw.measures.connectedness.enabled = component;
    raw.measures.connectedness.window_length = 21;
    raw.measures.spillover.enabled = true;
    raw.measures.spillover.window_length = 21;
    raw.measures.spillover.window_step = 10;
    raw.measures.spillover.var_lags = 1;
    test_case.TestData.Raw = raw;
    configuration = write_configuration(test_case,raw);

end

function configuration = install_tail_dependence_dataset(test_case,state_variables)

    raw = test_case.TestData.Raw;
    raw.measures.component.enabled = false;
    raw.measures.tail_dependence.enabled = true;
    raw.measures.tail_dependence.window_length = 21;
    raw.measures.tail_dependence.frm_max_steps = 50;
    test_case.TestData.Raw = raw;
    configuration = write_configuration(test_case,raw);

    dataset = working_test_dataset();
    dataset = select_state_variables(dataset,state_variables,9);
    install_dataset(test_case,configuration,dataset);

end

function configuration = install_cross_quantilogram_dataset(test_case,state_variables,method)

    raw = test_case.TestData.Raw;
    raw.measures.component.enabled = false;
    raw.measures.cross_quantilogram.enabled = true;
    raw.measures.cross_quantilogram.max_lag = 10;
    raw.measures.cross_quantilogram.confidence_method = char(method);
    raw.measures.cross_quantilogram.bootstrap_iterations = 10;
    raw.measures.cross_quantilogram.min_subsample_fraction = 0;
    test_case.TestData.Raw = raw;
    configuration = write_configuration(test_case,raw);

    dataset = working_test_dataset();
    dataset = select_state_variables(dataset,state_variables,9);
    install_dataset(test_case,configuration,dataset);

end

function configuration = install_regime_switching_dataset(test_case,states)

    raw = test_case.TestData.Raw;
    raw.measures.component.enabled = false;
    raw.measures.regime_switching.enabled = true;
    raw.measures.regime_switching.two_states = states(1);
    raw.measures.regime_switching.three_states = states(2);
    raw.measures.regime_switching.four_states = states(3);
    test_case.TestData.Raw = raw;
    configuration = write_configuration(test_case,raw);

end

function configuration = install_bubbles_detection_dataset(test_case)

    raw = test_case.TestData.Raw;
    raw.measures.component.enabled = false;
    raw.measures.bubbles_detection.enabled = true;
    raw.measures.bubbles_detection.cv_method = 'wild_bootstrap';
    raw.measures.bubbles_detection.max_lag = 0;
    raw.measures.bubbles_detection.lag_selection = 'fixed';
    raw.measures.bubbles_detection.min_bubble_duration = 3;
    test_case.TestData.Raw = raw;
    configuration = write_configuration(test_case,raw);

end

function configuration = install_liquidity_dataset(test_case,state_variables,mem)

    raw = test_case.TestData.Raw;
    raw.measures.component.enabled = false;
    raw.measures.liquidity.enabled = true;
    raw.measures.liquidity.long_window_length = 90;
    raw.measures.liquidity.medium_window_length = 21;
    raw.measures.liquidity.short_window_length = 5;
    raw.measures.liquidity.mem_type = mem;
    raw.measures.liquidity.roll_sweeps = 500;
    test_case.TestData.Raw = raw;
    configuration = write_configuration(test_case,raw);

    dataset = working_test_dataset();
    dataset = select_state_variables(dataset,state_variables,9);
    install_dataset(test_case,configuration,dataset);

end

function configuration = install_cross_sectional_dataset(test_case,state_variables)

    raw = test_case.TestData.Raw;
    raw.measures.component.enabled = false;
    raw.measures.cross_sectional.enabled = true;
    raw.measures.cross_sectional.confidence_level = 0.95;
    raw.measures.cross_sectional.liability_roll_months = 3;
    test_case.TestData.Raw = raw;
    configuration = write_configuration(test_case,raw);

    dataset = working_test_dataset();
    dataset = select_state_variables(dataset,state_variables,[7 9]);

    if (~state_variables)
        dataset = rmfield(dataset,'SeparateAccounts');
    end

    install_dataset(test_case,configuration,dataset);

end

function configuration = install_cross_entropy_dataset(test_case,entity_type,weighting,distribution)

    raw = test_case.TestData.Raw;
    raw.measures.component.enabled = false;
    raw.measures.cross_entropy.enabled = true;
    raw.measures.cross_entropy.window_length = 21;
    raw.measures.cross_entropy.entity_type = entity_type;
    raw.measures.cross_entropy.probability_weighting = weighting;
    raw.measures.cross_entropy.distribution = distribution;
    test_case.TestData.Raw = raw;
    configuration = write_configuration(test_case,raw);

end

function configuration = install_default_dataset(test_case)

    raw = test_case.TestData.Raw;
    raw.measures.component.enabled = false;
    raw.measures.default.enabled = true;
    raw.measures.default.window_length = 21;
    raw.measures.default.option_pricing_model = 'black_scholes_merton';
    raw.measures.default.long_short_liabilities_ratio = 3;
    raw.measures.default.systematic_factors = 2;
    raw.measures.default.simulation_samples = 50;
    raw.measures.default.simulation_iterations = 5;
    raw.measures.default.scca_confidence_level = 0.99;
    test_case.TestData.Raw = raw;
    configuration = write_configuration(test_case,raw);

    dataset = working_test_dataset();
    dataset.InsolvencyDates(4) = dataset.Dates(239);
    install_dataset(test_case,configuration,dataset);

end

function clear_runner()

    clear run_component;

end

function clear_connectedness_runner()

    clear run_connectedness;

end

function [execution,dataset,configuration,results,result_directory] = read_test_execution(project_root,result_directory)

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

function install_analysis_fixtures(test_case)

    % Reuse immutable analyzer stubs for the entire test suite.
    fixture = test_case.applyFixture(matlab.unittest.fixtures.TemporaryFolderFixture());
    directory = string(fixture.Folder);
    families = get_measure_families();
    names = ["analyze_dataset" "analyze_" + [families.Identifier] + "_result" "analyze_comparison_result"];

    for i = 1:numel(names)
        identifier = erase(erase(names(i),"analyze_"),"_result");
        body = "    plotter(@(id)draw_analysis_fixture(id,'" + identifier + "_fixture'));";
        write_analysis_fixture(directory,names(i),body);
    end

    test_case.applyFixture(matlab.unittest.fixtures.PathFixture(directory));
    rehash();
    clear_analysis_fixtures(names);
    test_case.addTeardown(@()clear_analysis_fixtures(names));

end

function install_analysis_override(test_case,name,body)

    % Only lifecycle tests needing special behavior create an override.
    directory = fullfile(test_case.TestData.Root,'analysis_stubs');
    mkdir(directory);
    write_analysis_fixture(directory,name,body);
    test_case.applyFixture(matlab.unittest.fixtures.PathFixture(directory));
    rehash();
    clear_analysis_fixtures(name);
    test_case.addTeardown(@()clear_analysis_fixtures(name));
    assertEqual(test_case,string(which(char(name))),fullfile(directory,name + ".m"));

end

function write_analysis_fixture(directory,name,body)

    path = fullfile(directory,name + ".m");
    file_id = fopen(path,'wt');
    assert(file_id ~= -1);
    cleanup = onCleanup(@()fclose(file_id));

    if (name == "analyze_dataset")
        fprintf(file_id,'function %s(~,~,plotter)\n',name);
    else
        fprintf(file_id,'function %s(~,~,~,~,plotter)\n',name);
    end

    for i = 1:numel(body)
        fprintf(file_id,'%s\n',body(i));
    end

    fprintf(file_id,'end\n');

end

function clear_analysis_fixtures(names)

    for i = 1:numel(names)
        clear(char(names(i)));
    end

end
