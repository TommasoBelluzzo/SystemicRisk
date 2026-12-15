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
    raw.measures.cross_quantilogram.window_length = 126;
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

    w = settings.WindowLength;

    for name = {'CQI','PCQI'}
        index = result.(name{1});
        from = result.([name{1} 'From']);
        to = result.([name{1} 'To']);
        assertSize(test_case,index,[252 1]);
        assertSize(test_case,from,[252 4]);
        assertSize(test_case,to,[252 4]);
        verifyTrue(test_case,all(isnan(index(1:w-1))));
        verifyTrue(test_case,all(isnan(from(241:end,4))));
        verifyTrue(test_case,all(isnan(to(241:end,4))));
        valid = isfinite(index);
        assertTrue(test_case,any(valid));
        verifyEqual(test_case,index(valid),mean(from(valid,:),2,'omitnan'),AbsTol=1e-12);
        verifyEqual(test_case,index(valid),mean(to(valid,:),2,'omitnan'),AbsTol=1e-12);
    end

    [cqi,from,to] = cross_quantilogram_index(dataset.Returns(1:w,:),settings.Quantile,settings.MaxLag);
    verifyEqual(test_case,result.CQI(w),cqi,AbsTol=1e-12);
    verifyEqual(test_case,result.CQIFrom(w,:),from,AbsTol=1e-12);
    verifyEqual(test_case,result.CQITo(w,:),to,AbsTol=1e-12);

    [pcqi,from,to] = cross_quantilogram_index(dataset.Returns(1:w,:),settings.Quantile,settings.MaxLag,dataset.StateVariables(1:w,:));
    verifyEqual(test_case,result.PCQI(w),pcqi,AbsTol=1e-12);
    verifyEqual(test_case,result.PCQIFrom(w,:),from,AbsTol=1e-12);
    verifyEqual(test_case,result.PCQITo(w,:),to,AbsTol=1e-12);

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

function test_index_directionality(test_case)

    x = mod(17 * (0:99).',100);
    y = [x(end); x(1:end-1)];
    data = [x y];
    a = 0.10;
    q = reference_quantile(data,a);
    hits = (data <= q) - a;
    later = hits(2:end,:);
    earlier = hits(1:end-1,:);
    rho = (later.' * earlier) ./ (vecnorm(later).' * vecnorm(earlier));
    rho(rho < 0) = 0;
    rho(1:3:end) = 0;

    [cqi,from,to] = cross_quantilogram_index(data,a,1);

    verifyEqual(test_case,cqi,sum(rho,'all') / 2,AbsTol=1e-12);
    verifyEqual(test_case,from,sum(rho,2).',AbsTol=1e-12);
    verifyEqual(test_case,to,sum(rho,1),AbsTol=1e-12);
    verifyEqual(test_case,to(1),1,AbsTol=1e-12);
    verifyEqual(test_case,from(2),1,AbsTol=1e-12);

    z = mod(29 * (0:99).',100);
    [pcqi,from,to] = cross_quantilogram_index(data,a,1,z);
    q = reference_quantile([data z],a);
    hits = ([data z] <= q) - a;
    residuals = hits(2:end,1:2) - hits(1:end-1,3) * (hits(1:end-1,3) \ hits(2:end,1:2));
    lagged = hits(1:end-1,1:2) - hits(1:end-1,3) * (hits(1:end-1,3) \ hits(1:end-1,1:2));
    rho = (residuals.' * lagged) ./ (vecnorm(residuals).' * vecnorm(lagged));
    rho(rho < 0) = 0;
    rho(1:3:end) = 0;
    verifyEqual(test_case,pcqi,sum(rho,'all') / 2,AbsTol=1e-12);
    verifyEqual(test_case,from,sum(rho,2).',AbsTol=1e-12);
    verifyEqual(test_case,to,sum(rho,1),AbsTol=1e-12);

    [undefined,~,~] = cross_quantilogram_index(data,a,1,x);
    verifyTrue(test_case,isnan(undefined));

    [zero,from,to] = cross_quantilogram_index([(1:100).' -(1:100).'],a,1);
    verifyEqual(test_case,zero,0);
    verifyEqual(test_case,from,[0 0]);
    verifyEqual(test_case,to,[0 0]);

    [undefined,~,~] = cross_quantilogram_index([x ones(100,1)],a,1);
    verifyTrue(test_case,isnan(undefined));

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

function test_plot_persistence(test_case)

    configuration = test_case.TestData.CanonicalConfiguration;
    dataset = test_case.TestData.CanonicalDataset;
    dataset.StateVariableNames = test_case.TestData.ReferenceFullDataset.StateVariableNames(9);
    dataset.StateVariables = test_case.TestData.ReferenceFullDataset.StateVariables(:,9);
    settings = configuration.Measures.CrossQuantilogram;

    [result,stopped] = run_cross_quantilogram(dataset,configuration,test_case.TestData.Pool);

    assertFalse(test_case,stopped);
    fixture = test_case.applyFixture(matlab.unittest.fixtures.TemporaryFolderFixture());
    directory = string(fixture.Folder);
    original_visibility = get(groot(),'DefaultFigureVisible');
    cleanup = onCleanup(@()set(groot(),'DefaultFigureVisible',original_visibility)); %#ok<NASGU>
    set(groot(),'DefaultFigureVisible','off');

    analyze_cross_quantilogram_result(result,dataset,settings,1,@save_plot);

    entries = dir(fullfile(directory,'*.fig'));
    expected = {'cross_quantilogram_full.fig','cross_quantilogram_full_panel.fig', ...
        'cross_quantilogram_partial.fig','cross_quantilogram_partial_panel.fig'};
    verifyEqual(test_case,sort({entries.name}),sort(expected));

    for names = {'CQI','PCQI'}
        name = names{1};

        if (strcmp(name,'CQI'))
            target = 'full';
        else
            target = 'partial';
        end

        f = openfig(fullfile(directory,['cross_quantilogram_' target '_panel.fig']),'new','invisible');
        cleanup_fig = onCleanup(@()delete(f));
        axes_list = findall(f,'Type','axes');
        index_axis = axes_list(arrayfun(@(ax)strcmp(ax.Title.String,name),axes_list));
        assertEqual(test_case,numel(index_axis),1);
        series = findobj(index_axis,'Type','line');
        assertEqual(test_case,numel(series),1);
        verifyEqual(test_case,series.XData(:),dataset.Dates);
        verifyTrue(test_case,isequaln(series.YData(:),result.(name)));
        verifyEqual(test_case,index_axis.YLim,[0 1]);
        clear cleanup_fig;
    end

    function save_plot(handle)

        [saved,failed] = safe_plot(handle,directory);
        verifyEqual(test_case,saved,1);
        verifyEqual(test_case,failed,0);

    end

end

function test_prefix_invariance(test_case)

    configuration = test_case.TestData.CanonicalConfiguration;
    dataset = test_case.TestData.CanonicalDataset;
    dataset.StateVariableNames = test_case.TestData.ReferenceFullDataset.StateVariableNames(9);
    dataset.StateVariables = test_case.TestData.ReferenceFullDataset.StateVariables(:,9);

    [first,stopped] = run_cross_quantilogram(dataset,configuration,test_case.TestData.Pool);

    assertFalse(test_case,stopped);
    cutoff = 200;
    dataset.Returns(cutoff+1:end,:) = -dataset.Returns(cutoff+1:end,:);
    dataset.IndexReturns(cutoff+1:end) = -dataset.IndexReturns(cutoff+1:end);
    dataset.StateVariables(cutoff+1:end,:) = -dataset.StateVariables(cutoff+1:end,:);

    [second,stopped] = run_cross_quantilogram(dataset,configuration,test_case.TestData.Pool);

    assertFalse(test_case,stopped);
    fields = {'CQI','CQIFrom','CQITo','PCQI','PCQIFrom','PCQITo'};

    for i = 1:numel(fields)
        a = first.(fields{i});
        b = second.(fields{i});
        verifyTrue(test_case,isequaln(a(1:cutoff,:),b(1:cutoff,:)),fields{i});
    end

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
    verifyFalse(test_case,isfield(result,'PCQI'));
    verifyFalse(test_case,isfield(result,'PCQIFrom'));
    verifyFalse(test_case,isfield(result,'PCQITo'));
    verifySize(test_case,result.CQI,[252 1]);
    verifyTrue(test_case,any(isfinite(result.CQI)));

end
