function tests = test_comparison_workflow()

    tests = functiontests(localfunctions);

end

function setupOnce(test_case)

    root = string(fileparts(fileparts(fileparts(mfilename('fullpath')))));
    paths = {fullfile(root,'Core','Metrics'),fullfile(root,'Core','Models'), ...
        fullfile(root,'Core','Utilities'),fullfile(root,'Functions','Measures'), ...
        fullfile(root,'Functions','Plotting'),fullfile(root,'Functions','Utilities'), ...
        fullfile(root,'Functions','Validation')};

    for i = 1:numel(paths)
        test_case.applyFixture(matlab.unittest.fixtures.PathFixture(paths{i}));
    end

    test_case.TestData.Root = root;

end

function test_all_methods_and_unsmoothed_inputs(test_case)

    [dataset,configuration,results] = comparison_fixture(test_case);
    before = rng();
    [result,stopped] = run_comparison(dataset,configuration,[],results);
    verifyFalse(test_case,stopped);
    verifyEqual(test_case,rng(),before);
    verifyEqual(test_case,result.ScoreMethods,["GC","LM","PPS","PD"]);
    verifyEqual(test_case,result.MeasureLabels,["CO-AR","CO-CATFIN","CO-CS","CO-TI","SP-SI"]);
    verifyEqual(test_case,unique(result.MeasureFamilies,'stable'),["component","spillover"]);
    indices = (configuration.Comparison.Cutoff:numel(dataset.Dates)).';
    raw = [results.Component.AbsorptionRatio results.Component.CATFIN results.Component.CorrelationSurprise ...
        results.Component.TurbulenceIndex results.Spillover.SpilloverIndex];
    raw = raw(indices,:);
    expected = (raw - mean(raw,1)) ./ std(raw,0,1);
    verifyEqual(test_case,result.StandardizedMeasures,expected,'AbsTol',1e-12);
    [dcor,rmss] = similarity_statistics(expected(:,[1 5]));
    verifyEqual(test_case,result.DistanceCorrelation(1,5),dcor,'AbsTol',1e-12);
    verifyEqual(test_case,result.RMSSimilarity(1,5),rmss,'AbsTol',1e-12);
    [h0,stat,cv,lag_r,lag_u] = granger_causality(expected(:,1),expected(:,5),configuration.Comparison.GrangerSignificance,1,'AIC');
    verifyEqual(test_case,result.GCData{1,5},struct('H0',h0,'Stat',stat,'CV',cv,'LagR',lag_r,'LagU',lag_u));
    [m1,m2,lag] = price_discovery(expected(:,[1 5]),'GG',1,'AIC');
    verifyEqual(test_case,result.PDData{1,5},struct('M1',m1,'M2',m2,'Lag',lag));
    verifyEqual(test_case,result.OverallScores,round((result.GCScores + result.LMScores + result.PPSScores + result.PDScores) ./ 4,2));

    configuration.Analysis.SmoothingWindow = 1;
    [alternative,stopped] = run_comparison(dataset,configuration,[],results);
    verifyFalse(test_case,stopped);
    verifyTrue(test_case,isequaln(result,alternative));

    result = add_metadata(result,results.Component);
    validate_comparison_result(result,dataset,configuration.Comparison,results);
    result.MeasureLabels(1) = "invalid";
    verifyError(test_case,@()validate_comparison_result(result,dataset,configuration.Comparison,results),'SystemicRisk:InvalidComparisonResult');

end

function test_missing_crises_and_constant_indicators(test_case)

    [dataset,configuration,results] = comparison_fixture(test_case);
    dataset = rmfield(dataset,'Crises');
    results.Component.AbsorptionRatio(:) = 0;
    [result,stopped] = run_comparison(dataset,configuration,[],results);
    verifyFalse(test_case,stopped);
    verifyEqual(test_case,result.ScoreMethods,["GC","PD"]);
    verifyEqual(test_case,result.StandardizedMeasures(:,1),zeros(numel(result.ObservationIndices),1));
    verifyTrue(test_case,isnan(result.GCData{1,2}.Stat));
    verifyTrue(test_case,isnan(result.PDData{1,2}.M1));
    verifyFalse(test_case,isfield(result,'LMData'));
    verifyFalse(test_case,isfield(result,'PPSData'));

end

function test_invalid_comparison_inputs(test_case)

    [dataset,configuration,results] = comparison_fixture(test_case);
    verifyError(test_case,@()run_comparison(dataset,configuration,[],rmfield(results,'Spillover')),'SystemicRisk:InvalidComparisonData');
    configuration.Measures.Spillover.WindowLength = 42;
    verifyError(test_case,@()run_comparison(dataset,configuration,[],results),'SystemicRisk:InconsistentComparisonConfiguration');
    configuration.Measures.Spillover.WindowLength = configuration.Measures.Component.WindowLength;
    results.Spillover.SpilloverIndex(end) = NaN;
    verifyError(test_case,@()run_comparison(dataset,configuration,[],results),'SystemicRisk:InvalidComparisonData');

end

function test_plot_persistence(test_case)

    [dataset,configuration,results] = comparison_fixture(test_case);
    [result,stopped] = run_comparison(dataset,configuration,[],results);
    verifyFalse(test_case,stopped);
    fixture = test_case.applyFixture(matlab.unittest.fixtures.TemporaryFolderFixture());
    directory = string(fixture.Folder);
    plot_index = 0;
    original_visibility = get(groot(),'DefaultFigureVisible');
    cleanup = onCleanup(@()set(groot(),'DefaultFigureVisible',original_visibility));
    set(groot(),'DefaultFigureVisible','off');
    analyze_comparison_result(result,dataset,configuration.Comparison,configuration.Analysis.SmoothingWindow,@save_plot);
    verifyEqual(test_case,plot_index,8);
    entries = dir(fullfile(directory,'*.fig'));
    expected = {'comparison_measures.fig','comparison_distance_correlation.fig', ...
        'comparison_rms_similarity.fig','comparison_granger_causality.fig', ...
        'comparison_logistic_model.fig','comparison_predictive_power_score_model.fig', ...
        'comparison_price_discovery.fig','comparison_overall_scores.fig'};
    verifyEqual(test_case,sort({entries.name}),sort(expected));

    original_path = path();
    original_directory = pwd();
    cleanup_path = onCleanup(@()path(original_path));
    cleanup_directory = onCleanup(@()cd(original_directory));
    clear analyze_comparison_result sequential_plot;
    cd(directory);
    reset_test_path();
    assertEmpty(test_case,which('analyze_comparison_result'));

    f = openfig(fullfile(directory,'comparison_measures.fig'),'new','invisible');
    cleanup_fig = onCleanup(@()delete(f));
    tabs = findall(f,'Type','uitabgroup');
    assertEqual(test_case,numel(tabs),1);
    verifyEqual(test_case,numel(tabs.Children),numel(result.MeasureLabels));
    verifyEmpty(test_case,get(tabs,'SelectionChangedFcn'));
    verifyFalse(test_case,isappdata(f,'Function'));
    clear cleanup_fig;

    files = expected(4:8);
    types = {'scatter','bar','bar','scatter','bar'};
    labels = {{'Comparison','F','CV','Restricted Lag','Unrestricted Lag'}, ...
        {'MFR2'}, {'PPS'}, {'Comparison','M1','M2','Lag'}, cellstr(result.ScoreMethods)};

    for i = 1:numel(files)
        f = openfig(fullfile(directory,files{i}),'new','invisible');
        cleanup_fig = onCleanup(@()delete(f));
        target = findall(f,'Type',types{i});
        assertEqual(test_case,numel(target),1);
        rows = target.DataTipTemplate.DataTipRows;
        verifyEqual(test_case,string({rows.Label}),reshape(string(labels{i}),1,[]));

        for j = 1:numel(rows)
            verifyFalse(test_case,isa(rows(j).Value,'function_handle'));
            verifyEqual(test_case,numel(rows(j).Value),numel(target.XData));
        end

        clear cleanup_fig;
    end

    function save_plot(handle)

        plot_index = plot_index + 1;
        [saved,failed] = safe_plot(handle,directory);
        verifyEqual(test_case,saved,1);
        verifyEqual(test_case,failed,0);

    end

end

function [dataset,configuration,results] = comparison_fixture(test_case)

    root = test_case.TestData.Root;
    configuration = load_configuration(root,fullfile(root,'Tests','Integration','Fixtures','configuration.json'));
    configuration.Execution.Mode = "serial";
    configuration.Execution.ShowProgress = false;
    configuration.Comparison.Cutoff = 11;
    configuration.Comparison.MaxLag = 1;
    configuration.Measures.Component.WindowLength = 21;
    configuration.Measures.Spillover.WindowLength = 21;
    t = 160;
    dataset = struct();
    dataset.Dates = datetime(2020,1,1) + days((0:t-1).');
    dataset.Crises = struct('Type',"ranges",'Names',"Fixture",'StartDates',dataset.Dates(40),'EndDates',dataset.Dates(80));
    stream = RandStream('mt19937ar','Seed',22);
    data = randn(stream,t,5);
    data(:,5) = data(:,5) + 0.4 .* data(:,1);
    results = struct();
    results.Component = struct('AbsorptionRatio',data(:,1),'CATFIN',data(:,2),'CorrelationSurprise',data(:,3),'TurbulenceIndex',data(:,4));
    results.Spillover = struct('SpilloverIndex',data(:,5));
    results.CrossQuantilogram = struct();
    results.Component = add_metadata(results.Component,struct('Family',"component",'ExecutionSerial',string(repmat('0',1,32)), ...
        'ExecutionDate',datetime(2020,1,1,'TimeZone','UTC'),'ResultDate',datetime(2020,1,1,'TimeZone','UTC')));
    results.Component.Family = "component";
    results.Spillover = add_metadata(results.Spillover,results.Component);
    results.Spillover.Family = "spillover";

end

function result = add_metadata(result,source)

    result.SchemaVersion = 1;
    result.Family = "comparison";
    result.ExecutionSerial = source.ExecutionSerial;
    result.ExecutionDate = source.ExecutionDate;
    result.ResultDate = source.ResultDate;

end

function reset_test_path()

    restoredefaultpath();
    rehash();

end
