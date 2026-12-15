function tests = test_measures_cross_quantilogram()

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
    raw.measures.cross_quantilogram.enabled = true;
    raw.measures.cross_quantilogram.max_lag = 10;
    raw.measures.cross_quantilogram.confidence_method = 'stationary_bootstrap';
    raw.measures.cross_quantilogram.bootstrap_iterations = 10;
    raw.measures.cross_quantilogram.min_subsample_fraction = 0;
    dataset = select_state_variables(dataset,false,9);

    test_case.TestData.ReferenceConfiguration = raw;

    % Canonical reference inputs are read-only; execution cases own separate archives.
    fixture = test_case.applyFixture(matlab.unittest.fixtures.TemporaryFolderFixture(WithSuffix="_reference"));
    directory = string(fixture.Folder);
    test_case.TestData.CanonicalDataset = persist_test_dataset(fullfile(directory,'source.mat'),dataset);
    test_case.TestData.CanonicalConfiguration = write_configuration(directory,raw);

end

function q = reference_quantile(data,a)

    t = size(data,1);
    q = interp1(1:t,sort(data,1),1 + ((t - 1) * a),'linear');

end

function test_execution_round_trip(test_case)

    dataset = test_case.TestData.ReferenceFullDataset;
    dataset.DefaultDates(4) = dataset.Dates(241);
    dataset = select_state_variables(dataset,true,9);
    setup_execution_case(test_case,test_case.TestData.ReferenceConfiguration,dataset);
    configuration = test_case.TestData.Configuration;
    dataset = test_case.TestData.Dataset;
    settings = configuration.Measures.CrossQuantilogram;

    [results,directory] = execute(test_case,configuration);

    assertTrue(test_case,isfield(results,'CrossQuantilogram'));
    result = results.CrossQuantilogram;
    verifyEqual(test_case,result.ObservationIndices,{(1:252).';(1:252).';(1:252).';(1:240).'});

    assertSize(test_case,result.CQFullFrom,[10 4 3]);
    assertSize(test_case,result.CQFullTo,[10 4 3]);

    assertSize(test_case,result.CQPartialFrom,[10 4 3]);
    assertSize(test_case,result.CQPartialTo,[10 4 3]);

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

    assertTrue(test_case,isfile(fullfile(directory,'cross_quantilogram.mat')));
    contents = load(fullfile(directory,'cross_quantilogram.mat'),'result');
    verifyTrue(test_case,isequaln(contents.result,result));

    result.ObservationIndices{4}(end) = 241;

    assertError(test_case,@()validate_cross_quantilogram_result(result,test_case.TestData.Dataset,configuration.Measures.CrossQuantilogram),"SystemicRisk:InvalidCrossQuantilogramResult");

end

function test_invalid_dataset(test_case)

    fixture = test_case.applyFixture(matlab.unittest.fixtures.TemporaryFolderFixture());
    directory = string(fixture.Folder);
    configuration = test_case.TestData.CanonicalConfiguration;
    dataset = test_case.TestData.ReferenceFullDataset;
    dataset.DefaultDates(4) = dataset.Dates(61);

    dataset = persist_test_dataset(fullfile(directory,'variant.mat'),dataset);
    configuration.Measures.CrossQuantilogram.MaxLag = 60;

    verify_preflight_rejection(test_case,preflight_cross_quantilogram(dataset,configuration.Measures.CrossQuantilogram),"SystemicRisk:InvalidCrossQuantilogramDataset");

    configuration.Measures.CrossQuantilogram.MaxLag = 51;

    verify_preflight_rejection(test_case,preflight_cross_quantilogram(dataset,configuration.Measures.CrossQuantilogram),"SystemicRisk:InvalidCrossQuantilogramDataset");

end

function test_partial_identification(test_case)

    x = (0:256).';
    data = [mod(17 * x,257) mod(29 * x,257) mod(43 * x,257)];
    a = 0.0625;
    q = reference_quantile(data,a);
    d = ([data(2:end,1) data(1:end-1,2:3)] <= q) - a;
    residuals = d(:,1:2) - (d(:,3) * (d(:,3) \ d(:,1:2)));
    expected = (residuals(:,1).' * residuals(:,2)) / (norm(residuals(:,1)) * norm(residuals(:,2)));

    cleanup_stream = initialize_random_stream('Threefry',22,1); %#ok<NASGU>
    [sb,~] = cross_quantilograms_sb(data,a,1,0.05,10);
    [sn,ci] = cross_quantilograms_sn(data,a,1,0.05,0.30);

    verifyEqual(test_case,sb,expected,AbsTol=1e-12);
    verifyEqual(test_case,sn,expected,AbsTol=1e-12);
    verifyTrue(test_case,all(isfinite(ci)));

    [sn,ci] = cross_quantilograms_sn(data,a,1,0.05,0);

    verifyEqual(test_case,sn,expected,AbsTol=1e-12);
    verifyTrue(test_case,all(isnan(ci)));

    data(:,3) = data(:,2);
    [sb,ci_sb] = cross_quantilograms_sb(data,a,1,0.05,10);
    [sn,ci_sn] = cross_quantilograms_sn(data,a,1,0.05,0.30);

    verifyTrue(test_case,isnan(sb));
    verifyTrue(test_case,isnan(sn));
    verifyTrue(test_case,all(isnan(ci_sb)));
    verifyTrue(test_case,all(isnan(ci_sn)));

end

function test_reproducibility(test_case)

    configuration = test_case.TestData.CanonicalConfiguration;
    dataset = test_case.TestData.CanonicalDataset;

    decision = preflight_cross_quantilogram(dataset,configuration.Measures.CrossQuantilogram);

    assertTrue(test_case,decision.Eligible,decision.Message);

    [first,stopped] = run_cross_quantilogram(dataset,configuration,test_case.TestData.Pool);

    assertFalse(test_case,stopped);

    [second,stopped] = run_cross_quantilogram(dataset,configuration,test_case.TestData.Pool);

    assertFalse(test_case,stopped);
    assertSize(test_case,first.CQFullFrom,[10 4 3]);
    assertSize(test_case,first.CQFullTo,[10 4 3]);
    assertTrue(test_case,any(isfinite(first.CQFullFrom),'all'));
    assertTrue(test_case,any(isfinite(first.CQFullTo),'all'));
    assertTrue(test_case,any(isfinite(first.CQFullFrom(:,:,2:3)),'all'));
    assertTrue(test_case,any(isfinite(first.CQFullTo(:,:,2:3)),'all'));

    verifyTrue(test_case,isequaln(first.CQFullFrom,second.CQFullFrom));
    verifyTrue(test_case,isequaln(first.CQFullTo,second.CQFullTo));

end

function test_self_normalization(test_case)

    fixture = test_case.applyFixture(matlab.unittest.fixtures.TemporaryFolderFixture());
    directory = string(fixture.Folder);
    configuration = test_case.TestData.CanonicalConfiguration;
    configuration.Measures.CrossQuantilogram.ConfidenceMethod = "self_normalization";
    dataset = test_case.TestData.ReferenceFullDataset;
    dataset.DefaultDates(4) = dataset.Dates(241);
    dataset = select_state_variables(dataset,true,9);

    dataset = persist_test_dataset(fullfile(directory,'variant.mat'),dataset);
    settings = configuration.Measures.CrossQuantilogram;

    decision = preflight_cross_quantilogram(dataset,configuration.Measures.CrossQuantilogram);

    assertTrue(test_case,decision.Eligible,decision.Message);

    [result,stopped] = run_cross_quantilogram(dataset,configuration,test_case.TestData.Pool);

    assertFalse(test_case,stopped);

    assertSize(test_case,result.CQPartialFrom,[10 4 3]);

    [cq,ci] = cross_quantilograms_sn([dataset.Returns(:,1) dataset.IndexReturns dataset.StateVariables],settings.Quantile,10,settings.SignificanceLevelSN,0);

    verifyTrue(test_case,isequaln(reshape(result.CQPartialFrom(10,1,:),1,3),[cq ci]));
    verifyTrue(test_case,isfinite(cq));
    verifySize(test_case,result.CQPartialTo,[10 4 3]);

end

function test_self_normalization_zero(test_case)

    t = 257;
    a = 0.0625;
    y = zeros(t,1);
    y([1 17:31]) = 2:17;
    y(end) = 1;
    y(y == 0) = 18:t;
    data = [(1:t).' y];

    [cq,ci] = cross_quantilograms_sn(data,a,1,0.05,0.10);

    verifyEqual(test_case,cq,0);
    verifyTrue(test_case,all(isfinite(ci)));
    verifyGreaterThan(test_case,ci(2),0);
    verifyEqual(test_case,ci(1),-ci(2));

end

function test_stationary_bootstrap_blocks(test_case)

    t = 101;
    len = t - 1;
    a = 0.0625;
    cis = 0.05;
    cib = 100;
    x = (1:t).';
    data = [x -x];
    d = [data(2:end,1) data(1:end-1,2)];

    % Linear series have equal lagged autocovariances and unit autocorrelations.
    m = ceil(sqrt(len)) + 5;
    lags = abs((-m:m).');
    weights = min(1,2 * (1 - lags / m));
    block_length = min(ceil(min(3 * sqrt(len),len / 3)),len^(1/3) * (sum(weights .* lags) / sum(weights))^(2/3));
    g = 1 / block_length;

    q = reference_quantile(data,a);
    hits = (d <= q) - a;
    expected = (hits(:,1).' * hits(:,2)) / (norm(hits(:,1)) * norm(hits(:,2)));

    stream = RandStream('Threefry','Seed',22);
    stream.Substream = 1;
    cq_sb = zeros(cib,1);

    for i = 1:cib
        indices = zeros(len,1);
        indices(1) = ceil(len * rand(stream));
        restart = rand(stream,len,1) < g;
        indices(restart) = ceil(len .* rand(stream,nnz(restart),1));
        starts = [1; find(restart(2:end)) + 1; len + 1];

        for j = 1:numel(starts)-1
            block = starts(j):starts(j+1)-1;
            indices(block) = mod(indices(block(1)) - 1 + (0:numel(block)-1).',len) + 1;
        end

        sample = d(indices,:);
        hits = (sample <= reference_quantile(sample,a)) - a;
        cq_sb(i) = (hits(:,1).' * hits(:,2)) / (norm(hits(:,1)) * norm(hits(:,2)));
    end

    centered = cq_sb - expected;
    expected_ci = [min(0,reference_quantile(centered,cis / 2)) max(0,reference_quantile(centered,1 - cis / 2))];

    cleanup_stream = initialize_random_stream('Threefry',22,1); %#ok<NASGU>
    [cq,ci] = cross_quantilograms_sb(data,a,1,cis,cib);

    verifyEqual(test_case,cq,expected,AbsTol=1e-12);
    verifyEqual(test_case,ci,expected_ci,AbsTol=1e-12);

end

function test_valid_dataset(test_case)

    configuration = test_case.TestData.CanonicalConfiguration;

    decision = preflight_cross_quantilogram(test_case.TestData.CanonicalDataset,configuration.Measures.CrossQuantilogram);

    assertTrue(test_case,decision.Eligible,decision.Message);
    verifyEqual(test_case,decision.Identifier,"");
    verifyEqual(test_case,decision.Message,"");

end

function test_without_state_variables(test_case)

    configuration = test_case.TestData.CanonicalConfiguration;
    dataset = test_case.TestData.CanonicalDataset;

    decision = preflight_cross_quantilogram(dataset,configuration.Measures.CrossQuantilogram);

    assertTrue(test_case,decision.Eligible,decision.Message);

    [result,stopped] = run_cross_quantilogram(dataset,configuration,test_case.TestData.Pool);

    assertFalse(test_case,stopped);
    assertTrue(test_case,any(isfinite(result.CQFullFrom),'all'));
    assertTrue(test_case,any(isfinite(result.CQFullTo),'all'));

    verifyFalse(test_case,isfield(result,'CQPartialFrom'));
    verifyFalse(test_case,isfield(result,'CQPartialTo'));

end
