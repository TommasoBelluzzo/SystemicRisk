function tests = test_measures_default()

    tests = functiontests(localfunctions);

end

function setupOnce(test_case)

    root = string(fileparts(fileparts(mfilename('fullpath'))));
    test_case.applyFixture(matlab.unittest.fixtures.PathFixture(fullfile(root,'Tests','Fixtures')));
    setup_execution_suite(test_case,root);

    dataset = load_test_dataset(false);
    dataset.DefaultDates(4) = dataset.Dates(241);

    raw = test_case.TestData.ReferenceConfiguration;
    raw.measures.component.enabled = false;
    raw.measures.default.enabled = true;
    raw.measures.default.window_length = 21;
    raw.measures.default.option_pricing_model = 'black_scholes_merton';
    raw.measures.default.long_short_liabilities_ratio = 3;
    raw.measures.default.systematic_factors = 2;
    raw.measures.default.simulation_samples = 50;
    raw.measures.default.simulation_iterations = 5;
    raw.measures.default.scca_confidence_level = 0.99;
    dataset.InsolvencyDates(4) = dataset.Dates(239);

    test_case.TestData.ReferenceRawDataset = dataset;
    test_case.TestData.ReferenceConfiguration = raw;

    % Canonical reference inputs are read-only; execution cases own separate archives.
    fixture = test_case.applyFixture(matlab.unittest.fixtures.TemporaryFolderFixture(WithSuffix="_reference"));
    directory = string(fixture.Folder);
    test_case.TestData.CanonicalDataset = persist_test_dataset(fullfile(directory,'source.mat'),dataset);
    test_case.TestData.CanonicalConfiguration = write_configuration(directory,raw);

end

function test_dip_lgd_samples(test_case)

    configuration = test_case.TestData.CanonicalConfiguration;
    settings = configuration.Measures.Default;
    dataset = test_case.TestData.CanonicalDataset;

    windows = extract_rolling_windows(dataset.Returns,settings.WindowLength);
    inputs = {windows{1},dataset.CDS(1,:),dataset.Liabilities(1,:),settings.SystematicFactors,settings.LossGivenDefault,settings.ImportanceSamplingThreshold,settings.SimulationSamples,settings.SimulationIterations,settings.MinU};

    previous_stream = RandStream.getGlobalStream();
    cleanup_stream = onCleanup(@()RandStream.setGlobalStream(previous_stream));

    stream = RandStream('Threefry','Seed',configuration.Execution.RandomSeed);
    stream.Substream = 1;
    RandStream.setGlobalStream(stream);

    implicit = distress_insurance_premium(inputs{:});
    implicit_state = stream.State;

    stream = RandStream('Threefry','Seed',configuration.Execution.RandomSeed);
    stream.Substream = 1;
    RandStream.setGlobalStream(stream);

    explicit = distress_insurance_premium(inputs{:},settings.LGDSamples);
    explicit_state = stream.State;

    stream = RandStream('Threefry','Seed',configuration.Execution.RandomSeed);
    stream.Substream = 1;
    RandStream.setGlobalStream(stream);

    alternative = distress_insurance_premium(inputs{:},500);
    alternative_state = stream.State;

    stream = RandStream('Threefry','Seed',configuration.Execution.RandomSeed);
    stream.Substream = 1;
    RandStream.setGlobalStream(stream);

    repeated = distress_insurance_premium(inputs{:},500);
    repeated_state = stream.State;
    clear cleanup_stream;

    verifyEqual(test_case,settings.LGDSamples,1000);
    assertTrue(test_case,isreal(implicit) && isfinite(implicit) && implicit >= 0);
    verifyEqual(test_case,explicit,implicit);
    verifyEqual(test_case,explicit_state,implicit_state);
    assertTrue(test_case,isreal(alternative) && isfinite(alternative) && alternative >= 0);
    verifyEqual(test_case,repeated,alternative);
    verifyEqual(test_case,repeated_state,alternative_state);

end

function test_dip_minu(test_case)

    configuration = test_case.TestData.CanonicalConfiguration;
    settings = configuration.Measures.Default;
    dataset = test_case.TestData.CanonicalDataset;

    windows = extract_rolling_windows(dataset.Returns,settings.WindowLength);
    inputs = {windows{1},dataset.CDS(1,:),dataset.Liabilities(1,:),settings.SystematicFactors,settings.LossGivenDefault,settings.ImportanceSamplingThreshold,settings.SimulationSamples,settings.SimulationIterations};

    previous_stream = RandStream.getGlobalStream();
    cleanup_stream = onCleanup(@()RandStream.setGlobalStream(previous_stream));

    % The first window previously produced negative estimated uniqueness.
    stream = RandStream('Threefry','Seed',configuration.Execution.RandomSeed);
    stream.Substream = 1;
    RandStream.setGlobalStream(stream);

    implicit = distress_insurance_premium(inputs{:});

    assertTrue(test_case,isreal(implicit) && isfinite(implicit) && implicit >= 0);

    stream = RandStream('Threefry','Seed',configuration.Execution.RandomSeed);
    stream.Substream = 1;
    RandStream.setGlobalStream(stream);

    explicit = distress_insurance_premium(inputs{:},settings.MinU);

    verifyEqual(test_case,explicit,implicit);

    stream = RandStream('Threefry','Seed',configuration.Execution.RandomSeed);
    stream.Substream = 1;
    RandStream.setGlobalStream(stream);

    alternative = distress_insurance_premium(inputs{:},0.01);

    verifyTrue(test_case,isreal(alternative) && isfinite(alternative) && alternative >= 0);
    clear cleanup_stream;

end

function test_execution_round_trip(test_case)

    raw = test_case.TestData.ReferenceConfiguration;
    raw.measures.default.lgd_samples = 500;
    setup_execution_case(test_case,raw,test_case.TestData.ReferenceRawDataset);
    configuration = test_case.TestData.Configuration;

    [results,directory] = execute(test_case,configuration);

    assertTrue(test_case,isfield(results,'Default'));
    result = results.Default;
    assertSize(test_case,result.D2D,[252 4]);
    assertSize(test_case,result.D2C,[252 4]);
    assertSize(test_case,result.SCCACL,[252 4]);
    assertSize(test_case,result.DIP,[252 1]);

    verifySize(test_case,result.RankingConcordance,[4 4]);
    verifySize(test_case,result.RankingStability,[1 4]);

    [rc,rs] = kendall_rankings({-result.D2D,-result.D2C,result.SCCAEL,result.SCCACL});
    verifyTrue(test_case,isequaln(result.RankingConcordance,rc));
    verifyTrue(test_case,isequaln(result.RankingStability,rs));

    verifyEqual(test_case,result.FirmObservationIndices{4},(1:240).');
    verifyEqual(test_case,result.SCCAObservationIndices{4},(1:238).');
    verifyTrue(test_case,all(isnan(result.D2D(241:end,4))));
    assertSize(test_case,result.SCCAEL,[252 4]);
    verifyTrue(test_case,all(isnan(result.SCCAEL(239:end,4))));
    verifyTrue(test_case,all(isfinite(result.D2D(1:240,4))));

    verifyEqual(test_case,result.SCCAQuantiles,0.99);
    verifyEqual(test_case,result.ObservationIndices,extract_rolling_windows((1:252).',21));

    verifyTrue(test_case,any(isfinite(result.DIP)));
    verifyTrue(test_case,any(isfinite(result.SCCAJES)));

    assertTrue(test_case,isfile(fullfile(directory,'default.mat')));
    contents = load(fullfile(directory,'default.mat'),'result');
    verifyTrue(test_case,isequaln(contents.result,result));

    result.SCCAObservationIndices{4} = (1:240).';

    assertError(test_case,@()validate_default_result(result,test_case.TestData.Dataset,configuration.Measures.Default),"SystemicRisk:InvalidDefaultResult");

end

function test_invalid_dataset(test_case)

    configuration = test_case.TestData.CanonicalConfiguration;
    dataset = test_case.TestData.CanonicalDataset;

    verify_preflight_rejection(test_case,preflight_default(rmfield(dataset,'RiskFreeRate'),configuration.Measures.Default),"SystemicRisk:InvalidDefaultDataset");
    verify_preflight_rejection(test_case,preflight_default(rmfield(dataset,'CDS'),configuration.Measures.Default),"SystemicRisk:InvalidDefaultDataset");

    configuration.Measures.Default.SystematicFactors = 5;

    verify_preflight_rejection(test_case,preflight_default(dataset,configuration.Measures.Default),"SystemicRisk:InvalidDefaultDataset");

    configuration.Measures.Default.SystematicFactors = 2;
    configuration.Measures.Default.LongShortLiabilitiesRatio = {2,3};

    verify_preflight_rejection(test_case,preflight_default(dataset,configuration.Measures.Default),"SystemicRisk:InvalidDefaultDataset");

    configuration.Measures.Default.LongShortLiabilitiesRatio = 3;
    configuration.Measures.Default.WindowLength = 252;

    verify_preflight_rejection(test_case,preflight_default(dataset,configuration.Measures.Default),"SystemicRisk:InvalidDefaultDataset");

    % Isolate the rolling-window factor limit from the number-of-firms limit.
    settings = test_case.TestData.CanonicalConfiguration.Measures.Default;
    n = settings.WindowLength;
    wide = struct('Returns',repmat(dataset.Returns(:,1),1,n), ...
        'Capitalizations',repmat(dataset.Capitalizations(:,1),1,n), ...
        'CDS',repmat(dataset.CDS(:,1),1,n), ...
        'Liabilities',repmat(dataset.Liabilities(:,1),1,n), ...
        'RiskFreeRate',dataset.RiskFreeRate);
    settings.SystematicFactors = n - 1;

    decision = preflight_default(wide,settings);

    assertTrue(test_case,decision.Eligible,decision.Message);

    settings.SystematicFactors = n;

    verify_preflight_rejection(test_case,preflight_default(wide,settings),"SystemicRisk:InvalidDefaultDataset");

    settings = test_case.TestData.CanonicalConfiguration.Measures.Default;

    verify_preflight_rejection(test_case,preflight_default(rmfield(dataset,'Capitalizations'),settings),"SystemicRisk:InvalidDefaultDataset");
    verify_preflight_rejection(test_case,preflight_default(rmfield(dataset,'Liabilities'),settings),"SystemicRisk:InvalidDefaultDataset");
    verify_preflight_rejection(test_case,preflight_default(struct('Returns',zeros(252,3)),struct()),"SystemicRisk:InvalidDefaultDataset");

end

function test_reproducibility(test_case)

    configuration = test_case.TestData.CanonicalConfiguration;
    settings = configuration.Measures.Default;
    dataset = test_case.TestData.CanonicalDataset;

    windows = extract_rolling_windows(dataset.Returns,settings.WindowLength);
    inputs = {windows{1},dataset.CDS(1,:),dataset.Liabilities(1,:),settings.SystematicFactors,settings.LossGivenDefault,settings.ImportanceSamplingThreshold,settings.SimulationSamples,settings.SimulationIterations};

    previous_stream = RandStream.getGlobalStream();
    cleanup_stream = onCleanup(@()RandStream.setGlobalStream(previous_stream));

    stream = RandStream('Threefry','Seed',configuration.Execution.RandomSeed);
    stream.Substream = 1;
    RandStream.setGlobalStream(stream);

    first = distress_insurance_premium(inputs{:},settings.MinU);

    stream = RandStream('Threefry','Seed',configuration.Execution.RandomSeed);
    stream.Substream = 1;
    RandStream.setGlobalStream(stream);

    second = distress_insurance_premium(inputs{:},settings.MinU);
    clear cleanup_stream;

    assertTrue(test_case,isreal(first) && isfinite(first) && first >= 0);
    verifyEqual(test_case,second,first);

end

function test_runner_minu(test_case)

    configuration = test_case.TestData.CanonicalConfiguration;
    configuration.Measures.Default.MinU = 0.01;
    dataset = test_case.TestData.CanonicalDataset;

    decision = preflight_default(dataset,configuration.Measures.Default);

    assertTrue(test_case,decision.Eligible,decision.Message);

    [result,stopped] = run_default(dataset,configuration,test_case.TestData.Pool);

    assertFalse(test_case,stopped);
    verifyEqual(test_case,result.ST,repmat(0.25,1,4));

end

function test_valid_dataset(test_case)

    configuration = test_case.TestData.CanonicalConfiguration;

    decision = preflight_default(test_case.TestData.CanonicalDataset,configuration.Measures.Default);

    assertTrue(test_case,decision.Eligible,decision.Message);
    verifyEqual(test_case,decision.Identifier,"");
    verifyEqual(test_case,decision.Message,"");

end
