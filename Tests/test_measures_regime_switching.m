function tests = test_measures_regime_switching()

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
    raw.measures.regime_switching.enabled = true;
    raw.measures.regime_switching.two_states = true;
    raw.measures.regime_switching.three_states = true;
    raw.measures.regime_switching.four_states = true;

    test_case.TestData.ReferenceRawDataset = dataset;
    test_case.TestData.ReferenceConfiguration = raw;

    % Canonical reference inputs are read-only; execution cases own separate archives.
    fixture = test_case.applyFixture(matlab.unittest.fixtures.TemporaryFolderFixture(WithSuffix="_reference"));
    directory = string(fixture.Folder);
    test_case.TestData.CanonicalDataset = persist_test_dataset(fullfile(directory,'source.mat'),dataset);
    test_case.TestData.CanonicalConfiguration = write_configuration(directory,raw);

end

function exception = capture_invalid_regime_switching(test_case,dep,indep_s,indep_ns)

    exception = [];

    try
        regime_switching(dep,indep_s,indep_ns,2,true,[],[],[]);
    catch caught
        exception = caught;
    end

    assertClass(test_case,exception,'MException');
    verifyNotEmpty(test_case,exception.stack);

end

function test_execution_round_trip(test_case)

    setup_execution_case(test_case,test_case.TestData.ReferenceConfiguration,test_case.TestData.ReferenceRawDataset);
    configuration = test_case.TestData.Configuration;

    [results,directory] = execute(test_case,configuration);

    assertTrue(test_case,isfield(results,'RegimeSwitching'));
    result = results.RegimeSwitching;
    assertEqual(test_case,result.StateCounts,[2 3 4]);
    verifyEqual(test_case,result.ObservationIndices,{(1:252).';(1:252).';(1:252).';(1:240).'});

    verifySize(test_case,result.AverageProbabilities,[252 3]);
    verifySize(test_case,result.JointProbabilities,[252 3]);

    assertSize(test_case,result.MeanParams,[3 4]);
    assertSize(test_case,result.VarianceParams,[3 4]);
    assertSize(test_case,result.TransitionMatrices,[3 4]);
    assertSize(test_case,result.Durations,[3 4]);
    assertSize(test_case,result.ConditionalMeans,[3 4]);
    assertSize(test_case,result.ConditionalVariances,[3 4]);
    assertSize(test_case,result.SmoothedProbabilities,[3 4]);

    for j = 1:3
        k = result.StateCounts(j);
        high = NaN(252,4);

        for i = 1:4
            verifySize(test_case,result.MeanParams{j,i},[1 k]);
            verifySize(test_case,result.VarianceParams{j,i},[1 k]);
            verifySize(test_case,result.TransitionMatrices{j,i},[k k]);
            assertSize(test_case,result.SmoothedProbabilities{j,i},[252 k]);
            verifySize(test_case,result.Durations{j,i},[1 k]);
            assertSize(test_case,result.ConditionalMeans{j,i},[252 1]);
            assertSize(test_case,result.ConditionalVariances{j,i},[252 1]);

            mu = result.MeanParams{j,i};
            s2 = result.VarianceParams{j,i};
            expected_cs2 = mean(s2 + (mu - mean(mu)).^2);
            verifyEqual(test_case,result.ConditionalVariances{j,i}(1),expected_cs2,AbsTol=1e-12);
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

    assertTrue(test_case,isfile(fullfile(directory,'regime_switching.mat')));
    contents = load(fullfile(directory,'regime_switching.mat'),'result');
    verifyTrue(test_case,isequaln(contents.result,result));

    result.ConditionalMeans{1,4}(241) = 0;

    assertError(test_case,@()validate_regime_switching_result(result,test_case.TestData.Dataset,configuration.Measures.RegimeSwitching),"SystemicRisk:InvalidRegimeSwitchingResult");

end

function test_invalid_dataset(test_case)

    fixture = test_case.applyFixture(matlab.unittest.fixtures.TemporaryFolderFixture());
    directory = string(fixture.Folder);
    configuration = test_case.TestData.CanonicalConfiguration;
    configuration.Measures.RegimeSwitching.ThreeStates = false;
    configuration.Measures.RegimeSwitching.FourStates = false;
    dataset = test_case.TestData.CanonicalDataset;
    dataset.Returns(:,1) = 0;

    dataset = persist_test_dataset(fullfile(directory,'variant.mat'),dataset);

    verify_preflight_rejection(test_case,preflight_regime_switching(dataset,configuration.Measures.RegimeSwitching),"SystemicRisk:InvalidRegimeSwitchingDataset");

end

function test_nonconsecutive_states(test_case)

    raw = test_case.TestData.ReferenceConfiguration;
    raw.measures.regime_switching.three_states = false;
    setup_execution_case(test_case,raw,test_case.TestData.ReferenceRawDataset);
    configuration = test_case.TestData.Configuration;

    [results,~] = execute(test_case,configuration);

    assertTrue(test_case,isfield(results,'RegimeSwitching'));
    result = results.RegimeSwitching;
    assertEqual(test_case,result.StateCounts,[2 4]);
    assertSize(test_case,result.TransitionMatrices,[2 4]);
    verifySize(test_case,result.TransitionMatrices{2,1},[4 4]);

    verifySize(test_case,result.AverageProbabilities,[252 2]);

    result.StateCounts = [2 3];

    assertError(test_case,@()validate_regime_switching_result(result,test_case.TestData.Dataset,configuration.Measures.RegimeSwitching),"SystemicRisk:InvalidRegimeSwitchingResult");

end

function test_rejects_non_switching_unit_column(test_case)

    exception = capture_invalid_regime_switching(test_case,(1:80).',[],ones(80,1));

    verifyTrue(test_case,contains(exception.message,'one-valued vectors'));

end

function test_rejects_non_switching_zero_column(test_case)

    exception = capture_invalid_regime_switching(test_case,(1:80).',[],zeros(80,1));

    verifyTrue(test_case,contains(exception.message,'zero-valued'));

end

function test_rejects_switching_intercept_in_any_column(test_case)

    values = (1:80).';

    exception = capture_invalid_regime_switching(test_case,values,[values ones(80,1)],[]);

    verifyTrue(test_case,contains(exception.message,'exclude the intercept'));

end

function test_valid_dataset(test_case)

    configuration = test_case.TestData.CanonicalConfiguration;

    decision = preflight_regime_switching(test_case.TestData.CanonicalDataset,configuration.Measures.RegimeSwitching);

    assertTrue(test_case,decision.Eligible,decision.Message);
    verifyEqual(test_case,decision.Identifier,"");
    verifyEqual(test_case,decision.Message,"");

end
