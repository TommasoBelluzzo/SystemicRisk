function tests = test_comparison()

    tests = functiontests(localfunctions);

end

function setupOnce(test_case)

    root = string(fileparts(fileparts(mfilename('fullpath'))));
    test_case.applyFixture(matlab.unittest.fixtures.PathFixture(fullfile(root,'Tests','Fixtures')));
    setup_execution_suite(test_case,root);

    configuration = load_configuration(root,fullfile(root,'Tests','Fixtures','configuration.json'));
    configuration.Execution.Mode = string(test_case.TestData.ReferenceConfiguration.execution.mode);
    configuration.Execution.ShowProgress = false;
    configuration.Comparison.Cutoff = 11;
    configuration.Comparison.MaxLag = 1;
    configuration.Measures.Component.WindowLength = 21;
    configuration.Measures.Component.Enabled = true;
    configuration.Measures.CrossSectional.Enabled = true;
    t = 160;
    dataset = struct();
    dataset.Dates = datetime(2020,1,1) + days((0:t-1).');
    dataset.Crises = struct('Type',"ranges",'Names',"Fixture",'StartDates',dataset.Dates(40),'EndDates',dataset.Dates(80));
    stream = RandStream('mt19937ar','Seed',22);
    data = randn(stream,t,10);
    data(:,5) = data(:,5) + 0.4 .* data(:,1);
    results = struct();
    results.Component = struct('AbsorptionRatio',data(:,1),'CATFIN',data(:,2),'CorrelationSurprise',data(:,3),'TurbulenceIndex',data(:,4));
    results.CrossSectional = struct('AverageCAViaR',data(:,5),'AverageCoVaR',data(:,6), ...
        'AverageDeltaCoVaR',data(:,7),'AverageMES',data(:,8),'AverageSES',data(:,9),'AverageSRISK',data(:,10));
    results.Component = add_metadata(results.Component,struct('Family',"component",'ExecutionSerial',string(repmat('0',1,32)), ...
        'ExecutionDate',datetime(2020,1,1,'TimeZone','UTC'),'ResultDate',datetime(2020,1,1,'TimeZone','UTC')));
    results.Component.Family = "component";
    results.CrossSectional = add_metadata(results.CrossSectional,results.Component);
    results.CrossSectional.Family = "cross_sectional";
    test_case.TestData.ReferenceDataset = dataset;
    test_case.TestData.CanonicalConfiguration = configuration;
    test_case.TestData.ReferenceResults = results;

end

function result = add_metadata(result,source)

    result.SchemaVersion = 1;
    result.Family = "comparison";
    result.ExecutionSerial = source.ExecutionSerial;
    result.ExecutionDate = source.ExecutionDate;
    result.ResultDate = source.ResultDate;

end

function test_all_methods_and_unsmoothed_inputs(test_case)

    dataset = test_case.TestData.ReferenceDataset;
    configuration = test_case.TestData.CanonicalConfiguration;
    results = test_case.TestData.ReferenceResults;

    [result,stopped] = run_comparison(dataset,configuration,test_case.TestData.Pool,results);

    assertFalse(test_case,stopped);
    verifyEqual(test_case,result.ScoreMethods,["GC","LM","PPS","PD"]);
    verifyEqual(test_case,result.MeasureLabels,["CO-AR","CO-CATFIN","CO-CS","CO-TI","CS-CAViaR","CS-CoVaR","CS-DCoVaR","CS-MES","CS-SES","CS-SRISK"]);
    verifyEqual(test_case,unique(result.MeasureFamilies,'stable'),["component","cross_sectional"]);

    indices = (configuration.Comparison.Cutoff:numel(dataset.Dates)).';
    raw = [results.Component.AbsorptionRatio results.Component.CATFIN results.Component.CorrelationSurprise ...
        results.Component.TurbulenceIndex results.CrossSectional.AverageCAViaR results.CrossSectional.AverageCoVaR ...
        results.CrossSectional.AverageDeltaCoVaR results.CrossSectional.AverageMES results.CrossSectional.AverageSES results.CrossSectional.AverageSRISK];
    raw = raw(indices,:);
    expected = (raw - mean(raw,1)) ./ std(raw,0,1);

    verifyEqual(test_case,result.StandardizedMeasures,expected,AbsTol=1e-12);

    [dcor,rmss] = similarity_statistics(expected(:,[1 5]));

    verifyEqual(test_case,result.DistanceCorrelation(1,5),dcor,AbsTol=1e-12);
    verifyEqual(test_case,result.RMSSimilarity(1,5),rmss,AbsTol=1e-12);

    [h0,stat,cv,lag_r,lag_u] = granger_causality(expected(:,1),expected(:,5),configuration.Comparison.GrangerSignificance,1,'AIC');

    verifyEqual(test_case,result.GCData{1,5},struct('H0',h0,'Stat',stat,'CV',cv,'LagR',lag_r,'LagU',lag_u));

    [m1,m2,lag] = price_discovery(expected(:,[1 5]),'GG',1,'AIC');

    verifyEqual(test_case,result.PDData{1,5},struct('M1',m1,'M2',m2,'Lag',lag));

    verifyEqual(test_case,result.OverallScores,round((result.GCScores + result.LMScores + result.PPSScores + result.PDScores) ./ 4,2));

    configuration.Analysis.SmoothingWindow = 1;

    [alternative,stopped] = run_comparison(dataset,configuration,test_case.TestData.Pool,results);

    assertFalse(test_case,stopped);
    verifyTrue(test_case,isequaln(result,alternative));

    result = add_metadata(result,results.Component);
    validate_comparison_result(result,dataset,configuration.Comparison,results);
    result.MeasureLabels(1) = "invalid";

    assertError(test_case,@()validate_comparison_result(result,dataset,configuration.Comparison,results),"SystemicRisk:InvalidComparisonResult");

end

function test_cross_quantilogram_indices(test_case)

    dataset = test_case.TestData.ReferenceDataset;
    configuration = test_case.TestData.CanonicalConfiguration;
    results = rmfield(test_case.TestData.ReferenceResults,'CrossSectional');
    configuration.Measures.CrossQuantilogram.Enabled = true;
    configuration.Measures.CrossQuantilogram.WindowLength = configuration.Measures.Component.WindowLength;
    configuration.Measures.CrossQuantilogram.MaxLag = 10;
    configuration.Comparison.Cutoff = configuration.Measures.CrossQuantilogram.WindowLength;
    configuration.Comparison.LogisticWeight = 0;
    configuration.Comparison.PredictivePowerWeight = 0;
    configuration.Comparison.PriceDiscoveryWeight = 0;
    x = (1:numel(dataset.Dates)).';
    values = [abs(sin(x / 7)) abs(cos(x / 11))];
    values(1:configuration.Comparison.Cutoff-1,:) = NaN;
    results.CrossQuantilogram = add_metadata(struct('CQI',values(:,1),'PCQI',values(:,2)),results.Component);
    results.CrossQuantilogram.Family = "cross_quantilogram";

    [result,stopped] = run_comparison(dataset,configuration,test_case.TestData.Pool,results);

    assertFalse(test_case,stopped);
    verifyEqual(test_case,result.MeasureLabels(end-1:end),["CQ-CQI","CQ-PCQI"]);
    verifyEqual(test_case,result.MeasureFamilies(end-1:end),["cross_quantilogram","cross_quantilogram"]);
    retained = values(configuration.Comparison.Cutoff:end,:);
    expected = (retained - mean(retained,1)) ./ std(retained,0,1);
    verifyEqual(test_case,result.StandardizedMeasures(:,end-1:end),expected,AbsTol=1e-12);

    result = add_metadata(result,results.Component);
    validate_comparison_result(result,dataset,configuration.Comparison,results);

    configuration.Measures.CrossQuantilogram.WindowLength = 42;
    verifyError(test_case,@()run_comparison(dataset,configuration,test_case.TestData.Pool,results),"SystemicRisk:InconsistentComparisonConfiguration");
    configuration.Measures.CrossQuantilogram.WindowLength = configuration.Measures.Component.WindowLength;
    configuration.Comparison.Cutoff = configuration.Comparison.Cutoff - 1;
    verifyError(test_case,@()run_comparison(dataset,configuration,test_case.TestData.Pool,results),"SystemicRisk:InvalidComparisonData");

end

function test_indicator_mappings(test_case)

    % Explicit inputs to the comparison mapping contract; no family runner is replaced.
    dataset = test_case.TestData.ReferenceDataset;
    results = test_case.TestData.ReferenceResults;
    source = results.Component;
    x = (1:numel(dataset.Dates)).';
    dataset.Groups = struct('Names',["Group A";"Group B"]);
    results.Connectedness = add_metadata(struct('DCI',x+1,'ConnectionsInOut',x+2,'ConnectionsInOutOther',x+3),source);
    results.Connectedness.Family = "connectedness";
    results.Spillover = add_metadata(struct('SpilloverIndex',x+4),source);
    results.Spillover.Family = "spillover";
    results.TailDependence = add_metadata(struct('AverageChi',x+5,'AsymptoticDependenceRate',x+6,'FinancialRiskMeter',x+7),source);
    results.TailDependence.Family = "tail_dependence";
    results.RegimeSwitching = add_metadata(struct('StateCounts',[2 4],'AverageProbabilities',[x+8 x+9],'JointProbabilities',[x+10 x+11]),source);
    results.RegimeSwitching.Family = "regime_switching";
    results.BubblesDetection = add_metadata(struct('MBSADF',x+12,'ABSADF',x+13,'DBSADF',x+14),source);
    results.BubblesDetection.Family = "bubbles_detection";
    results.Liquidity = add_metadata(struct('AverageHHLR',x+15,'AverageILLIQ',x+16,'AverageILLIQC',x+17, ...
        'AverageRIS',x+18,'AverageTR',x+19,'AverageVR',x+20),source);
    results.Liquidity.Family = "liquidity";
    results.CrossEntropy = add_metadata(struct('JPoD',x+21,'FSI',x+22,'PCE',x+23),source);
    results.CrossEntropy.Family = "cross_entropy";
    results.Default = add_metadata(struct('AverageD2D',x+24,'AverageD2C',x+25,'PortfolioD2D',x+26, ...
        'PortfolioD2C',x+27,'DIP',x+28,'SCCAJES',x+29),source);
    results.Default.Family = "default";

    results.CrossQuantilogram = add_metadata(struct('CQI',x+30,'PCQI',x+31),source);
    results.CrossQuantilogram.Family = "cross_quantilogram";

    [data,labels,families] = collect_comparison_data(results,dataset);
    reference = [source.AbsorptionRatio source.CATFIN source.CorrelationSurprise source.TurbulenceIndex ...
        results.CrossSectional.AverageCAViaR results.CrossSectional.AverageCoVaR results.CrossSectional.AverageDeltaCoVaR ...
        results.CrossSectional.AverageMES results.CrossSectional.AverageSES results.CrossSectional.AverageSRISK];
    expected_labels = ["CO-AR","CO-CATFIN","CO-CS","CO-TI","CN-DCI","CN-CIO","CN-CIOO","SP-SI", ...
        "TD-ACHI","TD-ADR","TD-FRM","CQ-CQI","CQ-PCQI","RS2-AP","RS4-AP","RS2-JP","RS4-JP", ...
        "BD-MBSADF","BD-ABSADF","BD-DBSADF", ...
        "LI-HHLR","LI-ILLIQ","LI-ILLIQC","LI-RIS","LI-TR","LI-VR", ...
        "CS-CAViaR","CS-CoVaR","CS-DCoVaR","CS-MES","CS-SES","CS-SRISK", ...
        "CE-JPoD","CE-FSI","CE-PCE","DE-AD2D","DE-AD2C","DE-PD2D","DE-PD2C","DE-DIP","DE-SCCAJES"];
    expected_families = [repmat("component",1,4),repmat("connectedness",1,3),"spillover", ...
        repmat("tail_dependence",1,3),repmat("cross_quantilogram",1,2),repmat("regime_switching",1,4),repmat("bubbles_detection",1,3), ...
        repmat("liquidity",1,6),repmat("cross_sectional",1,6),repmat("cross_entropy",1,3),repmat("default",1,6)];
    expected = [reference(:,1:4) x+(1:7) x+(30:31) x+(8:20) reference(:,5:10) x+(21:29)];

    verifyEqual(test_case,labels,expected_labels);
    verifyEqual(test_case,families,expected_families);
    verifyEqual(test_case,data,expected);

    dataset = rmfield(dataset,'Groups');
    results.Liquidity = rmfield(results.Liquidity,'AverageILLIQC');
    results.CrossQuantilogram = rmfield(results.CrossQuantilogram,'PCQI');

    [data,labels,families] = collect_comparison_data(results,dataset);
    keep = ~ismember(expected_labels,["CN-CIOO","LI-ILLIQC","CQ-PCQI"]);

    verifyEqual(test_case,labels,expected_labels(keep));
    verifyEqual(test_case,families,expected_families(keep));
    verifyEqual(test_case,data,expected(:,keep));

end

function test_invalid_comparison_inputs(test_case)

    dataset = test_case.TestData.ReferenceDataset;
    configuration = test_case.TestData.CanonicalConfiguration;
    results = test_case.TestData.ReferenceResults;

    verifyError(test_case,@()run_comparison(dataset,configuration,test_case.TestData.Pool,rmfield(results,'CrossSectional')),"SystemicRisk:InvalidComparisonData");
    % A third eligible rolling-window family exposes the compatibility contract.
    alternative = results;
    alternative.Spillover = add_metadata(struct('SpilloverIndex',results.CrossSectional.AverageCAViaR),results.Component);
    alternative.Spillover.Family = "spillover";
    configuration.Measures.Spillover.Enabled = true;
    configuration.Measures.Spillover.WindowLength = 42;

    verifyError(test_case,@()run_comparison(dataset,configuration,test_case.TestData.Pool,alternative),"SystemicRisk:InconsistentComparisonConfiguration");

    configuration.Measures.Spillover.Enabled = false;
    results.CrossSectional.AverageCAViaR(end) = NaN;

    verifyError(test_case,@()run_comparison(dataset,configuration,test_case.TestData.Pool,results),"SystemicRisk:InvalidComparisonData");

end

function test_logistic_constant_predictors(test_case)

    dataset = test_case.TestData.ReferenceDataset;
    configuration = test_case.TestData.CanonicalConfiguration;
    results = test_case.TestData.ReferenceResults;
    configuration.Comparison.GrangerWeight = 0;
    configuration.Comparison.PriceDiscoveryWeight = 0;
    configuration.Comparison.PredictivePowerWeight = 0;
    configuration.Comparison.LogisticWeight = 1;
    configuration.Execution.Mode = "serial";
    results.Component.AbsorptionRatio(:) = 3;
    indices = (configuration.Comparison.Cutoff:numel(dataset.Dates)).';
    [~,~,dummy] = get_comparison_methods(dataset,configuration.Comparison,indices);
    p = mean(dummy);
    ll0 = sum(dummy) * log(p) + sum(1 - dummy) * log(1 - p);

    configuration.Comparison.AdjustedMcFaddenR2 = false;
    [result,stopped] = run_comparison(dataset,configuration,[],results);

    assertFalse(test_case,stopped);
    verifyEqual(test_case,result.LMData(1),0);

    configuration.Comparison.AdjustedMcFaddenR2 = true;
    [result,stopped] = run_comparison(dataset,configuration,[],results);

    assertFalse(test_case,stopped);
    verifyEqual(test_case,result.LMData(1),1 / ll0,AbsTol=1e-10);

end

function test_logistic_separation(test_case)

    dataset = test_case.TestData.ReferenceDataset;
    configuration = test_case.TestData.CanonicalConfiguration;
    results = test_case.TestData.ReferenceResults;
    configuration.Execution.Mode = "serial";
    configuration.Comparison.GrangerWeight = 0;
    configuration.Comparison.PriceDiscoveryWeight = 0;
    configuration.Comparison.PredictivePowerWeight = 0;
    configuration.Comparison.LogisticWeight = 1;
    configuration.Comparison.AdjustedMcFaddenR2 = false;
    t = numel(dataset.Dates);
    crisis = dataset.Dates >= dataset.Crises.StartDates & dataset.Dates <= dataset.Crises.EndDates;
    results.Component.AbsorptionRatio = double(crisis);
    x = double(crisis);
    x(find(crisis,1)) = 0.5;
    x(find(~crisis,1,'last')) = 0.5;
    results.Component.CATFIN = x;
    indices = (configuration.Comparison.Cutoff:t).';
    p = mean(crisis(indices));
    ll0 = sum(crisis(indices)) * log(p) + sum(~crisis(indices)) * log(1 - p);

    [result,stopped] = run_comparison(dataset,configuration,[],results);

    assertFalse(test_case,stopped);
    verifyEqual(test_case,result.LMData(1),1,AbsTol=1e-5);
    verifyEqual(test_case,result.LMData(2),1 - (-2 * log(2) / ll0),AbsTol=1e-5);

end

function test_missing_crises_and_constant_indicators(test_case)

    dataset = test_case.TestData.ReferenceDataset;
    configuration = test_case.TestData.CanonicalConfiguration;
    results = test_case.TestData.ReferenceResults;
    dataset = rmfield(dataset,'Crises');
    results.Component.AbsorptionRatio(:) = 0;

    [result,stopped] = run_comparison(dataset,configuration,test_case.TestData.Pool,results);

    assertFalse(test_case,stopped);
    verifyEqual(test_case,result.ScoreMethods,["GC","PD"]);
    verifyEqual(test_case,result.StandardizedMeasures(:,1),zeros(numel(result.ObservationIndices),1));
    verifyTrue(test_case,isnan(result.GCData{1,2}.Stat));
    verifyTrue(test_case,isnan(result.PDData{1,2}.M1));
    verifyFalse(test_case,isfield(result,'LMData'));
    verifyFalse(test_case,isfield(result,'PPSData'));

end

function test_plot_persistence(test_case)

    dataset = test_case.TestData.ReferenceDataset;
    configuration = test_case.TestData.CanonicalConfiguration;
    results = test_case.TestData.ReferenceResults;

    [result,stopped] = run_comparison(dataset,configuration,test_case.TestData.Pool,results);

    assertFalse(test_case,stopped);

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

    dates = dataset.Dates(result.ObservationIndices);

    for i = 1:numel(result.MeasureLabels)
        page = findall(tabs,'Type','uitab','Title',char(result.MeasureLabels(i)));
        assertEqual(test_case,numel(page),1);

        ax = findall(page,'Type','axes','Tag','SystemicRiskSequenceAxes1');
        assertEqual(test_case,numel(ax),1);
        verifyClass(test_case,ax.XAxis,'matlab.graphics.axis.decorator.DatetimeRuler');
        verifyEqual(test_case,ax.XLim(:),dates([1 end]));

        series = findobj(ax,'Type','line');
        assertEqual(test_case,numel(series),1);
        verifyEqual(test_case,series.XData(:),dates(:));
        verifyNotEmpty(test_case,findobj(ax,'Type','area'));

        tabs.SelectedTab = page;
        drawnow();
        verifyEqual(test_case,tabs.SelectedTab,page);
    end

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

function test_predictive_power_common_partition(test_case)

    dataset = test_case.TestData.ReferenceDataset;
    configuration = test_case.TestData.CanonicalConfiguration;
    results = test_case.TestData.ReferenceResults;
    configuration.Execution.Mode = "serial";
    configuration.Comparison.GrangerWeight = 0;
    configuration.Comparison.LogisticWeight = 0;
    configuration.Comparison.PriceDiscoveryWeight = 0;
    configuration.Comparison.PredictivePowerWeight = 1;
    crisis = dataset.Dates >= dataset.Crises.StartDates & dataset.Dates <= dataset.Crises.EndDates;
    x = double(crisis);
    x(45:50) = 0;
    x(90:95) = 1;
    results.Component.AbsorptionRatio = x;
    results.Component.CATFIN = x;
    indices = (configuration.Comparison.Cutoff:numel(dataset.Dates)).';
    [~,~,dummy] = get_comparison_methods(dataset,configuration.Comparison,indices);
    state = rng();

    [result,stopped] = run_comparison(dataset,configuration,[],results);

    assertFalse(test_case,stopped);
    verifyEqual(test_case,rng(),state);
    verifyGreaterThan(test_case,result.PPSData(1),0);
    verifyLessThan(test_case,result.PPSData(1),1);
    verifyEqual(test_case,result.PPSData(1),result.PPSData(2));

    cleanup_rng = initialize_random_stream('Threefry',configuration.Execution.RandomSeed,1); %#ok<NASGU>
    sample = randperm(numel(indices));
    partition = cvpartition(numel(sample),'KFold',configuration.Comparison.PredictivePowerFolds);
    target = dummy(sample);
    p = mean(target);
    cvm = fitrtree(result.StandardizedMeasures(sample,1),target,'CVPartition',partition);
    loss = kfoldLoss(cvm,'Mode','average','LossFun','mse');

    verifyEqual(test_case,result.PPSData(1),max(0,1 - loss / (p * (1 - p))),AbsTol=1e-12);

end

function test_predictive_power_reproducibility(test_case)

    dataset = test_case.TestData.ReferenceDataset;
    configuration = test_case.TestData.CanonicalConfiguration;
    results = test_case.TestData.ReferenceResults;
    configuration.Comparison.GrangerWeight = 0;
    configuration.Comparison.LogisticWeight = 0;
    configuration.Comparison.PriceDiscoveryWeight = 0;
    configuration.Comparison.PredictivePowerWeight = 1;
    pool = test_case.TestData.Pool;

    [first,stopped] = run_comparison(dataset,configuration,pool,results);

    assertFalse(test_case,stopped);

    [second,stopped] = run_comparison(dataset,configuration,pool,results);

    assertFalse(test_case,stopped);
    assertEqual(test_case,first.ScoreMethods,"PPS");
    assertTrue(test_case,any(isfinite(first.PPSData)));
    verifyTrue(test_case,isequaln(first.PPSData,second.PPSData));
    verifyTrue(test_case,isequaln(first.PPSScores,second.PPSScores));

end
