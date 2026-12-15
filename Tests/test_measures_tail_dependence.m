function tests = test_measures_tail_dependence()

    tests = functiontests(localfunctions);

end

function setupOnce(test_case)

    root = string(fileparts(fileparts(mfilename('fullpath'))));
    test_case.applyFixture(matlab.unittest.fixtures.PathFixture(fullfile(root,'Tests','Fixtures')));
    setup_execution_suite(test_case,root);

    dataset = load_test_dataset(false);
    test_case.TestData.ReferenceFullDataset = dataset;
    dataset.DefaultDates(4) = dataset.Dates(241);

    raw = test_case.TestData.ReferenceConfiguration;
    raw.measures.component.enabled = false;
    raw.measures.tail_dependence.enabled = true;
    raw.measures.tail_dependence.window_length = 21;
    raw.measures.tail_dependence.frm_max_steps = 50;
    dataset = select_state_variables(dataset,false,9);

    test_case.TestData.ReferenceRawDataset = dataset;
    test_case.TestData.ReferenceConfiguration = raw;

    % Canonical reference inputs are read-only; execution cases own separate archives.
    fixture = test_case.applyFixture(matlab.unittest.fixtures.TemporaryFolderFixture(WithSuffix="_reference"));
    directory = string(fixture.Folder);
    test_case.TestData.CanonicalDataset = persist_test_dataset(fullfile(directory,'source.mat'),dataset);
    test_case.TestData.CanonicalConfiguration = write_configuration(directory,raw);

end

function test_custom_parameters(test_case)

    configuration = test_case.TestData.CanonicalConfiguration;
    dataset = test_case.TestData.CanonicalDataset;
    settings = configuration.Measures.TailDependence;
    bw = settings.WindowLength;
    fraction = 0.20;

    verifyEqual(test_case,expand_rolling_window(size(dataset.Returns,1),bw,fraction),63);

    [upper,upper_bar] = asymptotic_tail_dependence(dataset.Returns,'U',bw,settings.TailFraction,settings.InitialSamplePenalty,fraction);
    [lower,lower_bar] = asymptotic_tail_dependence(-dataset.Returns,'L',bw,settings.TailFraction,settings.InitialSamplePenalty,fraction);

    verifyEqual(test_case,isnan(upper),isnan(lower));
    verifyEqual(test_case,isnan(upper_bar),isnan(lower_bar));

    indices = isfinite(upper) & isfinite(lower);

    assertTrue(test_case,any(indices,'all'));
    verifyEqual(test_case,upper(indices),lower(indices),AbsTol=1e-10);

    indices = isfinite(upper_bar) & isfinite(lower_bar);

    assertTrue(test_case,any(indices,'all'));
    verifyEqual(test_case,upper_bar(indices),lower_bar(indices),AbsTol=1e-10);

end

function test_distress_alignment(test_case)

    dataset = test_case.TestData.ReferenceFullDataset;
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

function test_execution_round_trip(test_case)

    setup_execution_case(test_case,test_case.TestData.ReferenceConfiguration,test_case.TestData.ReferenceRawDataset);
    configuration = test_case.TestData.Configuration;
    dataset = test_case.TestData.Dataset;
    settings = configuration.Measures.TailDependence;

    [results,directory] = execute(test_case,configuration);

    assertTrue(test_case,isfield(results,'TailDependence'));
    result = results.TailDependence;
    verifyEqual(test_case,result.EffectiveTailWindowLength,84);

    returns = dataset.Returns;

    [chi,~] = asymptotic_tail_dependence(returns,'L',settings.WindowLength,settings.TailFraction,settings.InitialSamplePenalty,settings.MinWindowFraction);
    [achi,adr] = chi_metrics(chi);

    verifyTrue(test_case,isequaln(result.AverageChi,achi));
    verifyTrue(test_case,isequaln(result.AsymptoticDependenceRate,adr));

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

    assertSize(test_case,result.FRMLambdas,[252 4]);
    assertTrue(test_case,any(isfinite(expected),'all'));
    verifyTrue(test_case,isequaln(result.FRMLambdas,expected));
    verifyTrue(test_case,isequaln(result.FinancialRiskMeter,mean(expected,2,'omitnan')));

    verifyTrue(test_case,all(isnan(result.FRMLambdas(241:end,4))));

    assertTrue(test_case,isfile(fullfile(directory,'tail_dependence.mat')));
    contents = load(fullfile(directory,'tail_dependence.mat'),'result');
    verifyTrue(test_case,isequaln(contents.result,result));

    original_result = result;
    result.FRMLambdas(end,4) = 0;

    verifyError(test_case,@()validate_tail_dependence_result(result,test_case.TestData.Dataset,configuration.Measures.TailDependence),"SystemicRisk:InvalidTailDependenceResult");

    result = original_result;
    result.EffectiveTailWindowLength = 21;

    verifyError(test_case,@()validate_tail_dependence_result(result,test_case.TestData.Dataset,configuration.Measures.TailDependence),"SystemicRisk:InvalidTailDependenceResult");

end

function test_invalid_dataset(test_case)

    fixture = test_case.applyFixture(matlab.unittest.fixtures.TemporaryFolderFixture());
    directory = string(fixture.Folder);
    configuration = test_case.TestData.CanonicalConfiguration;
    dataset = test_case.TestData.ReferenceFullDataset;
    dataset.DefaultDates(4) = dataset.Dates(61);

    dataset = persist_test_dataset(fullfile(directory,'variant.mat'),dataset);

    verify_preflight_rejection(test_case,preflight_tail_dependence(dataset,configuration.Measures.TailDependence),"SystemicRisk:InvalidTailDependenceDataset");

    dataset = test_case.TestData.ReferenceFullDataset;
    dataset.DefaultDates(4) = dataset.Dates(101);

    dataset = persist_test_dataset(fullfile(directory,'variant.mat'),dataset);
    configuration.Measures.TailDependence.WindowLength = 100;

    verify_preflight_rejection(test_case,preflight_tail_dependence(dataset,configuration.Measures.TailDependence),"SystemicRisk:InvalidTailDependenceDataset");

    dataset = test_case.TestData.CanonicalDataset;
    configuration.Measures.TailDependence.WindowLength = 126;

    verify_preflight_rejection(test_case,preflight_tail_dependence(dataset,configuration.Measures.TailDependence),"SystemicRisk:InvalidTailDependenceDataset");

    configuration = test_case.TestData.CanonicalConfiguration;
    invalid = test_case.TestData.CanonicalDataset;
    invalid.Returns(1:200,1) = NaN;

    decision = preflight_tail_dependence(invalid,configuration.Measures.TailDependence);

    verify_preflight_rejection(test_case,decision,"SystemicRisk:InvalidTailDependenceDataset");
    verifyTrue(test_case,contains(decision.Message,"70% missing observations"));

end

function test_reproducibility(test_case)

    fixture = test_case.applyFixture(matlab.unittest.fixtures.TemporaryFolderFixture());
    directory = string(fixture.Folder);
    configuration = test_case.TestData.CanonicalConfiguration;
    dataset = test_case.TestData.ReferenceFullDataset;
    dataset.DefaultDates(4) = dataset.Dates(241);
    dataset = select_state_variables(dataset,true,9);

    dataset = persist_test_dataset(fullfile(directory,'variant.mat'),dataset);
    decision = preflight_tail_dependence(dataset,configuration.Measures.TailDependence);

    assertTrue(test_case,decision.Eligible,decision.Message);

    [first,stopped] = run_tail_dependence(dataset,configuration,test_case.TestData.Pool);

    assertFalse(test_case,stopped);

    [second,stopped] = run_tail_dependence(dataset,configuration,test_case.TestData.Pool);

    assertFalse(test_case,stopped);
    assertTrue(test_case,any(isfinite(first.FRMLambdas),'all'));
    assertTrue(test_case,any(isfinite(first.FinancialRiskMeter)));
    verifyTrue(test_case,isequaln(first.FRMLambdas,second.FRMLambdas));
    verifyTrue(test_case,isequaln(first.FinancialRiskMeter,second.FinancialRiskMeter));

end

function test_valid_dataset(test_case)

    configuration = test_case.TestData.CanonicalConfiguration;

    decision = preflight_tail_dependence(test_case.TestData.CanonicalDataset,configuration.Measures.TailDependence);

    assertTrue(test_case,decision.Eligible,decision.Message);
    verifyEqual(test_case,decision.Identifier,"");
    verifyEqual(test_case,decision.Message,"");

end
