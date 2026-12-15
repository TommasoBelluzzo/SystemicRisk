function tests = test_measures_spillover()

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
    raw.measures.spillover.enabled = true;
    raw.measures.spillover.window_length = 21;
    raw.measures.spillover.var_lags = 1;

    test_case.TestData.ReferenceRawDataset = dataset;
    test_case.TestData.ReferenceConfiguration = raw;

    % Canonical reference inputs are read-only; execution cases own separate archives.
    fixture = test_case.applyFixture(matlab.unittest.fixtures.TemporaryFolderFixture(WithSuffix="_reference"));
    directory = string(fixture.Folder);
    test_case.TestData.CanonicalDataset = persist_test_dataset(fullfile(directory,'source.mat'),dataset);
    test_case.TestData.CanonicalConfiguration = write_configuration(directory,raw);

end

function test_active_portfolio(test_case)

    stream = RandStream('mt19937ar','Seed',22);
    data = randn(stream,100,4);
    data(:,3) = 0;
    data(end,4) = NaN;

    for type = 'GO'
        vd = variance_decomposition(data,type,2,4);
        expected = variance_decomposition(data(:,1:2),type,2,4);

        verifyEqual(test_case,vd(1:2,1:2),expected,AbsTol=1e-10);
        verifyTrue(test_case,all(isnan(vd(3:4,:)),'all') && all(isnan(vd(:,3:4)),'all'));
        [sf,st,sn,si] = spillover_metrics(vd);
        [expected_sf,expected_st,expected_sn,expected_si] = spillover_metrics(expected);
        verifyEqual(test_case,[sf;st;sn],[expected_sf NaN NaN;expected_st NaN NaN;expected_sn NaN NaN],AbsTol=1e-10);
        verifyEqual(test_case,si,expected_si,AbsTol=1e-10);
    end

end

function test_execution_round_trip(test_case)

    setup_execution_case(test_case,test_case.TestData.ReferenceConfiguration,test_case.TestData.ReferenceRawDataset);
    configuration = test_case.TestData.Configuration;
    dataset = test_case.TestData.Dataset;
    settings = configuration.Measures.Spillover;

    [results,directory] = execute(test_case,configuration);

    assertTrue(test_case,isfield(results,'Spillover'));
    result = results.Spillover;

    verifyFalse(test_case,isfield(result,'WindowsIndices'));
    assertSize(test_case,result.VarianceDecompositions,[252 1]);

    windows = extract_rolling_windows((1:252).',settings.WindowLength);

    verifyEqual(test_case,result.ObservationIndices,windows(:));

    returns = dataset.Returns;
    windows = extract_rolling_windows(returns,settings.WindowLength);

    for i = 1:252
        vd = variance_decomposition(windows{i},'G',settings.VARLags,settings.ForecastHorizon);
        verifyEqual(test_case,result.VarianceDecompositions{i},vd,AbsTol=1e-10);
    end

    for i = 1:252
        [sf,st,sn,si] = spillover_metrics(result.VarianceDecompositions{i});

        vd = result.VarianceDecompositions{i};
        if (i >= 241)
            verifyTrue(test_case,all(isnan(vd(4,:))) && all(isnan(vd(:,4))));
        else
            verifyTrue(test_case,all(isfinite(vd),'all'));
        end
        verifyTrue(test_case,isequaln(result.SpilloversFrom(i,:),sf));
        verifyTrue(test_case,isequaln(result.SpilloversTo(i,:),st));
        verifyTrue(test_case,isequaln(result.SpilloversNet(i,:),sn));
        verifyEqual(test_case,result.SpilloverIndex(i),si);
    end

    assertTrue(test_case,isfile(fullfile(directory,'spillover.mat')));
    contents = load(fullfile(directory,'spillover.mat'),'result');
    verifyTrue(test_case,isequaln(contents.result,result));

    original_result = result;
    result.ObservationIndices(end) = [];

    verifyError(test_case,@()validate_spillover_result(result,test_case.TestData.Dataset,configuration.Measures.Spillover),"SystemicRisk:InvalidSpilloverResult");

    result = original_result;
    result.SpilloversFrom(end,4) = 0;

    verifyError(test_case,@()validate_spillover_result(result,test_case.TestData.Dataset,configuration.Measures.Spillover),"SystemicRisk:InvalidSpilloverResult");

    result = original_result;
    result.VarianceDecompositions{end}(4,4) = 1;

    verifyError(test_case,@()validate_spillover_result(result,test_case.TestData.Dataset,configuration.Measures.Spillover),"SystemicRisk:InvalidSpilloverResult");

end

function test_fevd_reference(test_case)

    stream = RandStream('mt19937ar','Seed',22);
    t = 120;
    n = 3;
    data = randn(stream,t,n);

    for i = 4:t
        data(i,:) = data(i,:) + (data(i-1,:) * [0.3 0.2 0; 0 0.1 0.2; 0.1 0 0.2]) + ...
            (data(i-2,:) * [0 0.1 0; 0.2 0 0; 0 0 0.1]);
    end

    for lags = 1:3
        x = ones(t-lags,1+lags*n);
        y = data(lags+1:end,:);

        for i = 1:lags
            x(:,2+(i-1)*n:1+i*n) = data(lags+1-i:end-i,:);
        end

        b = x \ y;
        residuals = y - (x * b);
        c = cov(residuals);
        factors = {c ./ sqrt(diag(c)).',chol(c,'lower')};
        types = 'GO';

        for h = [1 2 3 4 10]
            ma = cell(h,1);
            ma{1} = eye(n);

            % Independent moving-average recursion, without a companion matrix.
            for i = 2:h
                ma{i} = zeros(n);

                for j = 1:min(lags,i-1)
                    a = b(2+(j-1)*n:1+j*n,:).';
                    ma{i} = ma{i} + (a * ma{i-j});
                end
            end

            for i = 1:numel(types)
                expected = zeros(n);

                for j = 1:h
                    expected = expected + (ma{j} * factors{i}).^2;
                end

                expected = expected ./ sum(expected,2);
                actual = variance_decomposition(data,types(i),lags,h);

                verifyEqual(test_case,actual,expected,AbsTol=1e-8);
            end
        end
    end

end

function test_invalid_dataset(test_case)

    fixture = test_case.applyFixture(matlab.unittest.fixtures.TemporaryFolderFixture());
    directory = string(fixture.Folder);
    configuration = test_case.TestData.CanonicalConfiguration;
    dataset = test_case.TestData.ReferenceFullDataset;
    fields = {'SchemaVersion','Dates','FirmNames','Returns','DefaultDates','IndexName','IndexReturns'};
    dataset = orderfields(rmfield(dataset,setdiff(fieldnames(dataset),fields)),fields);
    dataset.FirmNames = dataset.FirmNames([1 2 4]);
    dataset.Returns = dataset.Returns(:,[1 2 4]);
    dataset.DefaultDates = [NaT(1,2) dataset.Dates(220)];

    dataset = persist_test_dataset(fullfile(directory,'variant.mat'),dataset);

    verify_preflight_rejection(test_case,preflight_spillover(dataset,configuration.Measures.Spillover),"SystemicRisk:InvalidSpilloverDataset");

    dataset = test_case.TestData.CanonicalDataset;
    configuration.Measures.Spillover.WindowLength = 252;

    verify_preflight_rejection(test_case,preflight_spillover(dataset,configuration.Measures.Spillover),"SystemicRisk:InvalidSpilloverDataset");

end

function test_ledoit_wolf_reference(test_case)

    r = repmat((-2:2).',1,2);

    [c,alpha] = ledoit_wolf(r);

    verifyEqual(test_case,alpha,0.28,AbsTol=1e-12);
    verifyEqual(test_case,c,[2.5 1.8; 1.8 2.5],AbsTol=1e-12);

end

function test_membership_changes(test_case)

    configuration = test_case.TestData.CanonicalConfiguration;
    configuration.Execution.Mode = "serial";
    configuration.Execution.ShowProgress = false;
    configuration.Measures.Spillover.WindowLength = 21;
    configuration.Measures.Spillover.FEVDType = "generalized";
    settings = configuration.Measures.Spillover;
    stream = RandStream('mt19937ar','Seed',22);
    dataset = struct('Returns',randn(stream,100,4),'Dates',datetime(2000,1,1) + days((0:99).'),'DefaultDates',NaT(1,4));
    dataset.Returns(45,4) = NaN;

    [result,stopped] = run_spillover(dataset,configuration,[]);

    assertFalse(test_case,stopped);
    assertSize(test_case,result.VarianceDecompositions,[100 1]);
    windows = extract_rolling_windows(dataset.Returns,settings.WindowLength);

    for i = 1:100
        expected = variance_decomposition(windows{i},'G',settings.VARLags,settings.ForecastHorizon);
        verifyEqual(test_case,result.VarianceDecompositions{i},expected,AbsTol=1e-10);
    end

    verifyTrue(test_case,all(isnan(result.VarianceDecompositions{45}(4,:))));
    verifyTrue(test_case,all(isfinite(result.VarianceDecompositions{46}),'all'));

end

function test_missing_lag_blocks(test_case)

    stream = RandStream('mt19937ar','Seed',22);
    data = randn(stream,100,3);
    data(30,2) = NaN;
    % For VAR(2), omit responses at 30 and the following two lag blocks.
    indices = setdiff(3:100,30:32);
    x = [ones(numel(indices),1) data(indices-1,:) data(indices-2,:)];
    y = data(indices,:);
    residuals = y - x * (x \ y);
    c = cov(residuals);
    factor = c ./ sqrt(diag(c)).';
    expected = factor.^2 ./ sum(factor.^2,2);

    actual = variance_decomposition(data,'G',2,1);

    verifyEqual(test_case,actual,expected,AbsTol=1e-10);

end

function test_orthogonal_fevd(test_case)

    configuration = test_case.TestData.CanonicalConfiguration;
    configuration.Measures.Spillover.FEVDType = "orthogonal";
    settings = configuration.Measures.Spillover;
    dataset = test_case.TestData.CanonicalDataset;

    decision = preflight_spillover(dataset,configuration.Measures.Spillover);

    assertTrue(test_case,decision.Eligible,decision.Message);

    [result,stopped] = run_spillover(dataset,configuration,test_case.TestData.Pool);

    assertFalse(test_case,stopped);
    assertSize(test_case,result.VarianceDecompositions,[252 1]);

    windows = extract_rolling_windows(dataset.Returns,settings.WindowLength);
    expected = variance_decomposition(windows{1},'O',settings.VARLags,settings.ForecastHorizon);

    assertTrue(test_case,all(isfinite(expected),'all'));
    verifyEqual(test_case,result.VarianceDecompositions{1},expected,AbsTol=1e-10);

    for i = 2:252
        expected = variance_decomposition(windows{i},'O',settings.VARLags,settings.ForecastHorizon);
        verifyEqual(test_case,result.VarianceDecompositions{i},expected,AbsTol=1e-10);
    end

end

function test_regularized_reference(test_case)

    % Underidentified VAR(2), with exactly duplicated innovation series.
    % References: independent Ridge normal equations, GCV, and
    % scikit-learn Ledoit-Wolf (sample normalization) for orthogonal FEVD.
    data = [0 2 -1 3; 1 1 2 0; -1 3 0 -2; 2 0 1 1; 3 -1 0 2; -2 2 1 -1; 1 -3 2 0; 0 1 -2 2; 2 -1 3 -1];
    data = [data data(:,1)];
    expected_g = [ ...
        0.335844576722064 0.179018009420864 0.0423066061595894 0.106986230975418 0.335844576722064; ...
        0.213742180435868 0.380201265060729 0.0590759254898294 0.133238448577706 0.213742180435868; ...
        0.158457244503273 0.154083924276846 0.440490137961647 0.088511448754961 0.158457244503273; ...
        0.156353488709680 0.171755719305506 0.0615339390033125 0.454003364271823 0.156353488709680; ...
        0.335844576722064 0.179018009420864 0.0423066061595894 0.106986230975418 0.335844576722064];
    expected_o = [ ...
        0.976037203609514 0.00629074352076152 0.00919217320312635 0.00678335111714891 0.00169652854944909; ...
        0.336997365540541 0.651345530124768 0.00460052971929226 0.00241204491449603 0.00464452970090351; ...
        0.157686557528533 0.0476446501790894 0.785508258809156 0.00183173398206474 0.00732879950115619; ...
        0.177280050268299 0.0690132454081993 0.133282177200020 0.618427275382977 0.00199725174050485; ...
        0.559667652282247 0.0327416811157623 0.0100752652940938 0.0131610619725859 0.384354339335311];

    actual_g = variance_decomposition(data,'G',2,4);
    actual_o = variance_decomposition(data,'O',2,4);

    verifyEqual(test_case,actual_g,expected_g,AbsTol=1e-10);
    verifyEqual(test_case,actual_o,expected_o,AbsTol=1e-10);
    verifyEqual(test_case,variance_decomposition(data * 1e-5,'G',2,4),expected_g,AbsTol=1e-10);
    verifyEqual(test_case,variance_decomposition(data * 1e-5,'O',2,4),expected_o,AbsTol=1e-10);

end

function test_rng_independence(test_case)

    stream = RandStream('mt19937ar','Seed',22);
    returns = randn(stream,12,6);

    previous_stream = RandStream.getGlobalStream();
    cleanup_stream = onCleanup(@()RandStream.setGlobalStream(previous_stream));
    RandStream.setGlobalStream(RandStream('Threefry','Seed',22));
    stream = RandStream.getGlobalStream();
    before = stream.State;
    first = variance_decomposition(returns,'G',2,4);
    verifyEqual(test_case,stream.State,before);

    RandStream.setGlobalStream(RandStream('Threefry','Seed',23));
    stream = RandStream.getGlobalStream();
    before = stream.State;
    second = variance_decomposition(returns,'G',2,4);
    verifyEqual(test_case,stream.State,before);

    assertTrue(test_case,all(isfinite(first),'all'));
    verifyEqual(test_case,second,first,AbsTol=1e-10);

end

function test_valid_dataset(test_case)

    configuration = test_case.TestData.CanonicalConfiguration;

    decision = preflight_spillover(test_case.TestData.CanonicalDataset,configuration.Measures.Spillover);

    assertTrue(test_case,decision.Eligible,decision.Message);
    verifyEqual(test_case,decision.Identifier,"");
    verifyEqual(test_case,decision.Message,"");

end
