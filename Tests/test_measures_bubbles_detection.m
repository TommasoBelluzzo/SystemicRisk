function tests = test_measures_bubbles_detection()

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
    raw.measures.bubbles_detection.enabled = true;
    raw.measures.bubbles_detection.cv_method = 'wild_bootstrap';
    raw.measures.bubbles_detection.max_lag = 0;
    raw.measures.bubbles_detection.lag_selection = 'fixed';
    raw.measures.bubbles_detection.min_bubble_duration = 10;

    test_case.TestData.ReferenceRawDataset = dataset;
    test_case.TestData.ReferenceConfiguration = raw;

    % Canonical reference inputs are read-only; execution cases own separate archives.
    fixture = test_case.applyFixture(matlab.unittest.fixtures.TemporaryFolderFixture(WithSuffix="_reference"));
    directory = string(fixture.Folder);
    test_case.TestData.CanonicalDataset = persist_test_dataset(fullfile(directory,'source.mat'),dataset);
    test_case.TestData.CanonicalConfiguration = write_configuration(directory,raw);

end

function test_execution_round_trip(test_case)

    setup_execution_case(test_case,test_case.TestData.ReferenceConfiguration,test_case.TestData.ReferenceRawDataset);
    configuration = test_case.TestData.Configuration;

    [results,directory] = execute(test_case,configuration);

    assertTrue(test_case,isfield(results,'BubblesDetection'));
    result = results.BubblesDetection;
    verifyEqual(test_case,result.ObservationIndices,{(1:252).';(1:252).';(1:252).';(1:240).'});

    assertSize(test_case,result.BSADFS,[252 4]);
    assertTrue(test_case,any(isfinite(result.BSADFS),'all'));
    assertSize(test_case,result.CVS,[252 4]);
    assertTrue(test_case,any(isfinite(result.CVS),'all'));
    verifyTrue(test_case,all(isnan(result.BSADFS(1:30,:)),'all'));
    verifyTrue(test_case,all(isnan(result.CVS(1:30,:)),'all'));
    verifyTrue(test_case,all(isfinite(result.BSADFS(31,:))));
    verifyTrue(test_case,all(isfinite(result.CVS(31,:))));
    verifyTrue(test_case,all(isnan(result.BSADFS(241:end,4))));
    verifyTrue(test_case,all(isnan(result.CVS(241:end,4))));

    assertSize(test_case,result.Breakdowns,[1 4]);
    assertSize(test_case,result.BUB,[252 4]);
    assertSize(test_case,result.NBUB,[252 4]);
    assertSize(test_case,result.BOM,[252 4]);
    assertSize(test_case,result.COL,[252 4]);
    assertSize(test_case,result.BMPH,[252 4]);
    assertSize(test_case,result.BRPH,[252 4]);

    fields = {'BUB','NBUB','BOM','COL','BMPH','BRPH'};

    for j = 1:numel(fields)
        values = result.(fields{j});
        verifyTrue(test_case,all(isnan(values(1:30,:)),'all'));
        verifyTrue(test_case,all(ismember(values(31:240,:),[0 1]),'all'));
    end

    for j = 1:numel(result.Breakdowns)
        verifyTrue(test_case,all(result.Breakdowns{j}(:,1) >= 31));
    end

    verifyTrue(test_case,all(isnan(result.BUB(241:end,4))));
    verifyTrue(test_case,all(isnan(result.NBUB(241:end,4))));
    verifyTrue(test_case,all(isnan(result.BOM(241:end,4))));
    verifyTrue(test_case,all(isnan(result.COL(241:end,4))));
    verifyTrue(test_case,all(isnan(result.BMPH(241:end,4))));
    verifyTrue(test_case,all(isnan(result.BRPH(241:end,4))));

    assertSize(test_case,result.MBSADF,[252 1]);
    assertSize(test_case,result.ABSADF,[252 1]);
    assertSize(test_case,result.DBSADF,[252 1]);
    verifyTrue(test_case,all(isnan([result.MBSADF(1:30) result.ABSADF(1:30) result.DBSADF(1:30)]),'all'));

    expected = NaN(252,3);

    for i = 1:252
        eligible = isfinite(result.BSADFS(i,:));

        if (any(eligible))
            positive = max(0,result.BSADFS(i,eligible));
            expected(i,:) = [mean(positive) mean(positive .* result.BMPH(i,eligible)) mean(positive .* result.BRPH(i,eligible))];
        end
    end

    verifyEqual(test_case,[result.MBSADF result.ABSADF result.DBSADF],expected,AbsTol=1e-12);

    assertTrue(test_case,isfile(fullfile(directory,'bubbles_detection.mat')));
    contents = load(fullfile(directory,'bubbles_detection.mat'),'result');
    verifyTrue(test_case,isequaln(contents.result,result));

    original_result = result;
    result.BUB(241,4) = 0;

    assertError(test_case,@()validate_bubbles_detection_result(result,test_case.TestData.Dataset,configuration.Measures.BubblesDetection),"SystemicRisk:InvalidBubblesDetectionResult");

    for j = 1:numel(fields)
        invalid = original_result;
        invalid.(fields{j})(30,1) = 0;
        assertError(test_case,@()validate_bubbles_detection_result(invalid,test_case.TestData.Dataset,configuration.Measures.BubblesDetection),"SystemicRisk:InvalidBubblesDetectionResult");
    end

    % Verify a coherent breakdown before rejecting inconsistent turning points.
    result = original_result;
    indices = result.ObservationIndices{1}(31:end);
    result.BUB(indices,1) = 0;
    result.NBUB(indices,1) = 0;
    result.BOM(indices,1) = 0;
    result.COL(indices,1) = 0;
    result.BMPH(indices,1) = 0;
    result.BRPH(indices,1) = 0;
    result.BUB(40:49,1) = 1;
    result.BMPH(40:43,1) = 1;
    result.BRPH(44:49,1) = 1;
    result.NBUB(70:79,1) = 1;
    result.BRPH(70:74,1) = 1;
    result.BMPH(75:79,1) = 1;
    result.BOM(100:109,1) = 1;
    result.BMPH(100:109,1) = 1;
    result.COL(130:139,1) = 1;
    result.BRPH(130:139,1) = 1;
    result.Breakdowns{1} = [40 43 49 1; 70 74 79 2; 100 NaN 109 3; 130 NaN 139 4; 160 NaN 169 0];

    dataset = rmfield(test_case.TestData.Dataset,'Capitalizations');
    [result.MBSADF,result.ABSADF,result.DBSADF] = bsadf_indicators(result.BSADFS,result.BMPH,result.BRPH);

    validate_bubbles_detection_result(result,dataset,configuration.Measures.BubblesDetection);

    invalid = result;
    invalid.Breakdowns{1}(1,1) = 30;
    assertError(test_case,@()validate_bubbles_detection_result(invalid,dataset,configuration.Measures.BubblesDetection),"SystemicRisk:InvalidBubblesDetectionResult");

    invalid = result;
    invalid.MBSADF(100) = -1;
    assertError(test_case,@()validate_bubbles_detection_result(invalid,dataset,configuration.Measures.BubblesDetection),"SystemicRisk:InvalidBubblesDetectionResult");

    invalid = result;
    invalid.ABSADF(100) = result.MBSADF(100) + 1;
    assertError(test_case,@()validate_bubbles_detection_result(invalid,dataset,configuration.Measures.BubblesDetection),"SystemicRisk:InvalidBubblesDetectionResult");

    invalid = result;
    invalid.DBSADF(100) = Inf;
    assertError(test_case,@()validate_bubbles_detection_result(invalid,dataset,configuration.Measures.BubblesDetection),"SystemicRisk:InvalidBubblesDetectionResult");

    invalid = result;
    invalid.MBSADF(1) = 0;
    assertError(test_case,@()validate_bubbles_detection_result(invalid,dataset,configuration.Measures.BubblesDetection),"SystemicRisk:InvalidBubblesDetectionResult");

    invalid = result;
    invalid.MBSADF(100) = result.MBSADF(100) + 1;
    assertError(test_case,@()validate_bubbles_detection_result(invalid,dataset,configuration.Measures.BubblesDetection),"SystemicRisk:InvalidBubblesDetectionResult");

    invalid = result;
    invalid.BMPH(100,1) = 0;
    assertError(test_case,@()validate_bubbles_detection_result(invalid,dataset,configuration.Measures.BubblesDetection),"SystemicRisk:InvalidBubblesDetectionResult");

    invalid = result;
    invalid.BMPH(70,1) = 1;
    invalid.BRPH(70,1) = 0;
    assertError(test_case,@()validate_bubbles_detection_result(invalid,dataset,configuration.Measures.BubblesDetection),"SystemicRisk:InvalidBubblesDetectionResult");

    result.Breakdowns{1}(1,2) = 49;

    assertError(test_case,@()validate_bubbles_detection_result(result,dataset,configuration.Measures.BubblesDetection),"SystemicRisk:InvalidBubblesDetectionResult");

end

function test_bsadf_indicators(test_case)

    bsadfs = [NaN NaN NaN; -2 0 -1; 6 2 -4; 4 NaN 2; Inf -Inf 3; 1 2 3];
    bmph = [NaN NaN NaN; 1 0 0; 1 0 0; 0 NaN 1; 1 0 0; 0 0 0];
    brph = [NaN NaN NaN; 0 1 0; 0 1 1; 1 NaN 0; 0 1 1; 0 0 0];

    [mbsadf,absadf,dbsadf] = bsadf_indicators(bsadfs,bmph,brph);

    expected = [NaN NaN NaN; 0 0 0; 8/3 2 2/3; 3 1 2; 3 0 3; 2 0 0];
    verifyTrue(test_case,isequaln([mbsadf absadf dbsadf],expected));

end

function test_episode_parameters(test_case)

    p = test_case.TestData.CanonicalDataset.Prices(:,1);
    previous_stream = RandStream.getGlobalStream();
    cleanup_stream = onCleanup(@()RandStream.setGlobalStream(previous_stream));
    seed = test_case.TestData.CanonicalConfiguration.Execution.RandomSeed;

    RandStream.setGlobalStream(RandStream('Threefry','Seed',seed));
    [bsadfs,cvs,detection,breakdown] = psy_detection(p,'WB',0.95,0,'FIX',NaN,2000,20);

    RandStream.setGlobalStream(RandStream('Threefry','Seed',seed));
    [bsadfs_explicit,cvs_explicit,detection_explicit,breakdown_explicit] = psy_detection(p,'WB',0.95,0,'FIX',10,2000,20,10);

    verifyTrue(test_case,isequaln(bsadfs,bsadfs_explicit));
    verifyTrue(test_case,isequaln(cvs,cvs_explicit));
    verifyEqual(test_case,detection,detection_explicit);
    verifyEqual(test_case,breakdown,breakdown_explicit);

    RandStream.setGlobalStream(RandStream('Threefry','Seed',seed));
    [bsadfs_gap,cvs_gap,detection_gap,breakdown_gap] = psy_detection(p,'WB',0.95,0,'FIX',10,2000,20,5);

    verifyTrue(test_case,isequaln(bsadfs,bsadfs_gap));
    verifyTrue(test_case,isequaln(cvs,cvs_gap));
    verifyTrue(test_case,all(~detection_gap(:,1) | detection(:,1)));
    verifyTrue(test_case,isempty(breakdown_gap) || all(breakdown_gap(:,4) >= 10));

    edges = diff([false; bsadfs > cvs; false]);
    starts = find(edges == 1);
    ends = find(edges == -1) - 1;
    retained = (ends - starts + 1 >= 10);
    starts = starts(retained);
    ends = ends(retained);

    for gap = [5 10]
        if (gap == 5)
            observed = breakdown_gap;
        else
            observed = breakdown;
        end

        if (isempty(starts))
            verifyEmpty(test_case,observed);
        else
            splits = find(starts(2:end) - ends(1:end-1) - 1 > gap);
            expected = [starts([1; splits+1]) ends([splits; numel(ends)])];
            observed = reshape(observed,[],6);
            verifyEqual(test_case,observed(:,[1 3]),expected);
        end
    end

    clear cleanup_stream;

end

function test_finite_sample_critical_values(test_case)

    configuration = test_case.TestData.CanonicalConfiguration;
    settings = configuration.Measures.BubblesDetection;
    dataset = test_case.TestData.CanonicalDataset;

    % Finite-sample critical values use 2000 simulations of the full PSY test.
    % Exercise the standalone estimator on a short slice of the fixture.
    previous_stream = RandStream.getGlobalStream();
    cleanup_stream = onCleanup(@()RandStream.setGlobalStream(previous_stream));

    for i = 1:size(dataset.Prices,2)
        stream = RandStream('Threefry','Seed',configuration.Execution.RandomSeed);
        stream.Substream = i;
        RandStream.setGlobalStream(stream);

        [bsadfs,cvs,~,~] = psy_detection(dataset.Prices(1:32,i),'FS',settings.CVQuantile,settings.MaxLag,'FIX',NaN);

        verifySize(test_case,bsadfs,[32 1]);
        verifySize(test_case,cvs,[32 1]);
        verifyTrue(test_case,all(isnan(bsadfs(1:30))));
        verifyTrue(test_case,all(isnan(cvs(1:30))));
        verifyTrue(test_case,all(isfinite(bsadfs(31:end))));
        verifyTrue(test_case,all(isfinite(cvs(31:end))));
    end
    clear cleanup_stream;

end

function test_invalid_dataset(test_case)

    fixture = test_case.applyFixture(matlab.unittest.fixtures.TemporaryFolderFixture());
    directory = string(fixture.Folder);
    configuration = test_case.TestData.CanonicalConfiguration;
    dataset = rmfield(test_case.TestData.CanonicalDataset,'Prices');

    verify_preflight_rejection(test_case,preflight_bubbles_detection(dataset,configuration.Measures.BubblesDetection),"SystemicRisk:InvalidBubblesDetectionDataset");

    dataset = test_case.TestData.CanonicalDataset;
    dataset.Prices(:,1) = 100;

    dataset = persist_test_dataset(fullfile(directory,'variant.mat'),dataset);

    verify_preflight_rejection(test_case,preflight_bubbles_detection(dataset,configuration.Measures.BubblesDetection),"SystemicRisk:InvalidBubblesDetectionDataset");

    configuration = test_case.TestData.CanonicalConfiguration;
    configuration.Measures.BubblesDetection.MinBubbleDuration = 51;

    verify_preflight_rejection(test_case,preflight_bubbles_detection(test_case.TestData.CanonicalDataset,configuration.Measures.BubblesDetection),"SystemicRisk:InvalidBubblesDetectionDataset");

end

function test_prefix_invariance(test_case)

    p = test_case.TestData.CanonicalDataset.Prices(1:48,1);
    seed = test_case.TestData.CanonicalConfiguration.Execution.RandomSeed;
    cleanup_rng = initialize_random_stream('Threefry',seed,1); %#ok<NASGU>

    [short,~,~,~] = psy_detection(p(1:40),'WB',0.95,0,'FIX',NaN,2000,20);
    [long,~,~,~] = psy_detection(p,'WB',0.95,0,'FIX',NaN,2000,20);

    verifyTrue(test_case,all(isnan(short(1:30))));
    verifyTrue(test_case,all(isnan(long(1:30))));
    verifyTrue(test_case,all(isfinite(short(31:end))));
    verifyEqual(test_case,short(31:end),long(31:40),AbsTol=1e-12);

end

function test_reproducibility(test_case)

    dataset = test_case.TestData.CanonicalDataset;
    configuration = test_case.TestData.CanonicalConfiguration;
    pool = test_case.TestData.Pool;

    decision = preflight_bubbles_detection(dataset,configuration.Measures.BubblesDetection);

    assertTrue(test_case,decision.Eligible,decision.Message);

    [first,stopped] = run_bubbles_detection(dataset,configuration,pool);

    assertFalse(test_case,stopped);

    [second,stopped] = run_bubbles_detection(rmfield(dataset,'Capitalizations'),configuration,pool);

    assertFalse(test_case,stopped);
    assertTrue(test_case,any(isfinite(first.BSADFS),'all'));
    assertTrue(test_case,any(isfinite(first.CVS),'all'));
    verifyTrue(test_case,isequaln(first,second));

end

function test_valid_dataset(test_case)

    configuration = test_case.TestData.CanonicalConfiguration;

    decision = preflight_bubbles_detection(test_case.TestData.CanonicalDataset,configuration.Measures.BubblesDetection);

    assertTrue(test_case,decision.Eligible,decision.Message);
    dataset = rmfield(test_case.TestData.CanonicalDataset,'Capitalizations');
    decision = preflight_bubbles_detection(dataset,configuration.Measures.BubblesDetection);

    assertTrue(test_case,decision.Eligible,decision.Message);
    verifyEqual(test_case,decision.Identifier,"");
    verifyEqual(test_case,decision.Message,"");

end
