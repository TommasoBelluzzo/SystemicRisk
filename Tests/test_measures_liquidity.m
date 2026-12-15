function tests = test_measures_liquidity()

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
    raw.measures.liquidity.enabled = true;
    raw.measures.liquidity.long_window_length = 90;
    raw.measures.liquidity.medium_window_length = 21;
    raw.measures.liquidity.short_window_length = 5;
    raw.measures.liquidity.mem_type = 'baseline';
    raw.measures.liquidity.roll_sweeps = 500;
    dataset = select_state_variables(dataset,false,9);

    test_case.TestData.ReferenceRawDataset = dataset;
    test_case.TestData.ReferenceConfiguration = raw;

    % Canonical reference inputs are read-only; execution cases own separate archives.
    fixture = test_case.applyFixture(matlab.unittest.fixtures.TemporaryFolderFixture(WithSuffix="_reference"));
    directory = string(fixture.Folder);
    test_case.TestData.CanonicalDataset = persist_test_dataset(fullfile(directory,'source.mat'),dataset);
    test_case.TestData.CanonicalConfiguration = write_configuration(directory,raw);

    dataset = test_case.TestData.ReferenceFullDataset;
    dataset.DefaultDates(4) = dataset.Dates(241);
    dataset = select_state_variables(dataset,true,9);
    test_case.TestData.CanonicalStateDataset = persist_test_dataset(fullfile(directory,'state_dataset.mat'),dataset);

end

function test_asymmetric_mem(test_case)

    configuration = test_case.TestData.CanonicalConfiguration;
    configuration.Measures.Liquidity.MEMType = "asymmetric";
    dataset = test_case.TestData.CanonicalStateDataset;

    decision = preflight_liquidity(dataset,configuration.Measures.Liquidity);

    assertTrue(test_case,decision.Eligible,decision.Message);

    [result,stopped] = run_liquidity(dataset,configuration,test_case.TestData.Pool);

    assertFalse(test_case,stopped);
    assertSize(test_case,result.ILLIQC,[252 4]);
    assertTrue(test_case,any(isfinite(result.ILLIQC),'all'));
    verifySize(test_case,result.AverageILLIQC,[252 1]);
    verifyTrue(test_case,all(isnan(result.ILLIQC(241:end,4))));

    caps = dataset.Capitalizations;
    weights = max(0,caps ./ sum(caps,2,'omitnan'));
    expected = sum(result.ILLIQC .* weights,2,'omitnan');
    expected = (expected - min(expected)) ./ (max(expected) - min(expected));

    verifyTrue(test_case,isequaln(result.AverageILLIQC,expected));

end

function test_asymmetric_power_mem(test_case)

    configuration = test_case.TestData.CanonicalConfiguration;
    configuration.Measures.Liquidity.MEMType = "asymmetric_power";
    dataset = test_case.TestData.CanonicalStateDataset;

    [result,stopped] = run_liquidity(dataset,configuration,test_case.TestData.Pool);

    assertFalse(test_case,stopped);
    verifyFalse(test_case,isfield(result,'ILLIQKnots'));
    verifySize(test_case,result.ILLIQ,[252 4]);
    verifySize(test_case,result.ILLIQC,[252 4]);

end

function test_execution_round_trip(test_case)

    setup_execution_case(test_case,test_case.TestData.ReferenceConfiguration,test_case.TestData.ReferenceRawDataset);
    configuration = test_case.TestData.Configuration;

    [results,directory] = execute(test_case,configuration);

    assertTrue(test_case,isfield(results,'Liquidity'));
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
        assertSize(test_case,values,[252 4]);
        verifyTrue(test_case,all(isnan(values(241:end,4))));
        expected = sum(values .* weights,2,'omitnan');

        if (ismember(field,{'HHLR','ILLIQ','TR'}))
            expected = (expected - min(expected)) ./ (max(expected) - min(expected));
        end

        verifyTrue(test_case,isequaln(result.(['Average' field]),expected));
    end

    verifyTrue(test_case,all(isfinite(result.RIS(1:240,:)),'all'));
    verifyGreaterThan(test_case,min(result.RIS(1:240,:),[],'all'),0);

    assertTrue(test_case,isfile(fullfile(directory,'liquidity.mat')));
    contents = load(fullfile(directory,'liquidity.mat'),'result');
    verifyTrue(test_case,isequaln(contents.result,result));

    result.RIS(241,4) = 0;

    assertError(test_case,@()validate_liquidity_result(result,test_case.TestData.Dataset,configuration.Measures.Liquidity),"SystemicRisk:InvalidLiquidityResult");

end

function test_invalid_dataset(test_case)

    fixture = test_case.applyFixture(matlab.unittest.fixtures.TemporaryFolderFixture());
    directory = string(fixture.Folder);
    configuration = test_case.TestData.CanonicalConfiguration;
    dataset = test_case.TestData.CanonicalDataset;
    fields = {'Prices','Volumes','Capitalizations'};

    for i = 1:numel(fields)
        invalid = rmfield(dataset,fields{i});
        verify_preflight_rejection(test_case,preflight_liquidity(invalid,configuration.Measures.Liquidity),"SystemicRisk:InvalidLiquidityDataset");
    end

    invalid = test_case.TestData.ReferenceFullDataset;
    invalid.DefaultDates(4) = invalid.Dates(91);

    invalid = persist_test_dataset(fullfile(directory,'variant.mat'),invalid);

    verify_preflight_rejection(test_case,preflight_liquidity(invalid,configuration.Measures.Liquidity),"SystemicRisk:InvalidLiquidityDataset");

    invalid = dataset;
    invalid.Volumes(:,1) = 0;

    invalid = persist_test_dataset(fullfile(directory,'variant.mat'),invalid);

    verify_preflight_rejection(test_case,preflight_liquidity(invalid,configuration.Measures.Liquidity),"SystemicRisk:InvalidLiquidityDataset");

    invalid = dataset;
    invalid.Volumes(:) = 0;

    decision = preflight_liquidity(invalid,configuration.Measures.Liquidity);

    verify_preflight_rejection(test_case,decision,"SystemicRisk:InvalidLiquidityDataset");
    verifyTrue(test_case,contains(decision.Message,"ILLIQ magnitude"));

    settings = configuration.Measures.Liquidity;
    settings.MEMType = "spline";
    settings.MEMQ = 120;

    decision = preflight_liquidity(dataset,settings);

    verify_preflight_rejection(test_case,decision,"SystemicRisk:InvalidLiquidityDataset");
    verifyTrue(test_case,contains(decision.Message,"MEM dimension"));

end

function test_reproducibility(test_case)

    configuration = test_case.TestData.CanonicalConfiguration;
    configuration.Measures.Liquidity.MEMType = "asymmetric";
    dataset = test_case.TestData.CanonicalStateDataset;

    decision = preflight_liquidity(dataset,configuration.Measures.Liquidity);

    assertTrue(test_case,decision.Eligible,decision.Message);

    [first,stopped] = run_liquidity(dataset,configuration,test_case.TestData.Pool);

    assertFalse(test_case,stopped);

    [second,stopped] = run_liquidity(dataset,configuration,test_case.TestData.Pool);

    assertFalse(test_case,stopped);
    assertTrue(test_case,any(isfinite(first.ILLIQC),'all'));
    assertTrue(test_case,any(isfinite(first.RIS),'all'));
    verifyTrue(test_case,isequaln(first,second));

end

function test_spline_mem(test_case)

    configuration = test_case.TestData.CanonicalConfiguration;
    configuration.Measures.Liquidity.MEMType = "spline";
    dataset = test_case.TestData.CanonicalStateDataset;

    [result,stopped] = run_liquidity(dataset,configuration,test_case.TestData.Pool);

    assertFalse(test_case,stopped);
    verifySize(test_case,result.ILLIQKnots,[1 4]);
    verifySize(test_case,result.ILLIQCKnots,[1 4]);
    verifyTrue(test_case,all(ismember(result.ILLIQKnots,2:15)));
    verifyTrue(test_case,all(ismember(result.ILLIQCKnots,2:15)));
    verifySize(test_case,result.ILLIQC,[252 4]);

end

function test_valid_dataset(test_case)

    configuration = test_case.TestData.CanonicalConfiguration;

    decision = preflight_liquidity(test_case.TestData.CanonicalDataset,configuration.Measures.Liquidity);

    assertTrue(test_case,decision.Eligible,decision.Message);
    verifyEqual(test_case,decision.Identifier,"");
    verifyEqual(test_case,decision.Message,"");

end
