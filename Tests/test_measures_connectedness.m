function tests = test_measures_connectedness()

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
    raw.measures.connectedness.enabled = true;
    raw.measures.connectedness.window_length = 21;
    raw.measures.connectedness.dci_simulation_iterations = 100;

    test_case.TestData.ReferenceRawDataset = dataset;
    test_case.TestData.ReferenceConfiguration = raw;

    % Canonical reference inputs are read-only; execution cases own separate archives.
    fixture = test_case.applyFixture(matlab.unittest.fixtures.TemporaryFolderFixture(WithSuffix="_reference"));
    directory = string(fixture.Folder);
    test_case.TestData.CanonicalDataset = persist_test_dataset(fullfile(directory,'source.mat'),dataset);
    test_case.TestData.CanonicalConfiguration = write_configuration(directory,raw);

end

function test_betweenness_long_path(test_case)

    n = 253;
    am = diag(ones(n-1,1),1);
    seq = 1:n;
    expected = ((seq - 1) .* (n - seq)) ./ ((n - 1) * (n - 2));

    bc = network_centralities(am);

    verifyEqual(test_case,bc,expected,AbsTol=1e-12);

end

function test_betweenness_small_network(test_case)

    bc_single = network_centralities(0);
    bc_pair = network_centralities([0 1;1 0]);

    verifyEqual(test_case,bc_single,0);
    verifyEqual(test_case,bc_pair,zeros(1,2));

end

function test_centralities_directed(test_case)

    am = [0 1 1 0;0 0 1 1;0 1 0 1;0 0 0 0];
    katz = [56/45 11/9 11/9 1];

    [bc,cc,dc,~,kc,clc,deg,deg_in,deg_out] = network_centralities(am);

    verifyEqual(test_case,bc,[0 1/12 1/12 0],AbsTol=1e-12);
    verifyEqual(test_case,cc,[3/4 2/3 2/3 0],AbsTol=1e-12);
    verifyEqual(test_case,dc,[2 4 4 2] / 6,AbsTol=1e-12);
    verifyEqual(test_case,kc,katz / norm(katz),AbsTol=1e-12);
    verifyEqual(test_case,clc,[1 0.5 0.5 0]);
    verifyEqual(test_case,deg,[2 4 4 2]);
    verifyEqual(test_case,deg_in,[0 2 2 2]);
    verifyEqual(test_case,deg_out,[2 2 2 0]);

end

function test_centralities_symmetric(test_case)

    am = [0 1 1 1;1 0 0 0;1 0 0 0;1 0 0 0];

    [bc,cc,dc,~,~,clc,deg,deg_in,deg_out] = network_centralities(am);

    verifyEqual(test_case,bc,[1 0 0 0],AbsTol=1e-12);
    verifyEqual(test_case,cc,[1 3/5 3/5 3/5],AbsTol=1e-12);
    verifyEqual(test_case,dc,[1 1/3 1/3 1/3],AbsTol=1e-12);
    verifyEqual(test_case,clc,zeros(1,4));
    verifyEqual(test_case,deg,[6 2 2 2]);
    verifyEqual(test_case,deg_in,[3 1 1 1]);
    verifyEqual(test_case,deg_out,[3 1 1 1]);

end

function test_empty_aggregate_network(test_case)

    configuration = test_case.TestData.CanonicalConfiguration;
    dataset = test_case.TestData.CanonicalDataset;
    [t,n] = size(dataset.Returns);
    dataset.Returns = zeros(t,n);

    [result,stopped] = run_connectedness(dataset,configuration,test_case.TestData.Pool);

    assertFalse(test_case,stopped);
    verifyTrue(test_case,all(cellfun(@isempty,result.AdjacencyMatrices(1:4))));
    verifyTrue(test_case,all(cellfun(@(am)isequal(am,zeros(n)),result.AdjacencyMatrices(5:end))));
    verifyEqual(test_case,result.DCIThreshold,0);
    verifyEqual(test_case,result.AverageAdjacencyMatrix,zeros(n));
    verifyEqual(test_case,result.AverageBetweennessCentralities,zeros(1,n));
    verifyEqual(test_case,result.AverageClosenessCentralities,zeros(1,n));
    verifyEqual(test_case,result.AverageDegreeCentralities,zeros(1,n));
    verifyEqual(test_case,result.AverageKatzCentralities,ones(1,n) / sqrt(n),AbsTol=1e-12);
    verifyEqual(test_case,result.AverageClusteringCoefficients,zeros(1,n));
    verifyEqual(test_case,result.AverageDegrees,zeros(1,n));
    verifyEqual(test_case,result.AverageDegreesIn,zeros(1,n));
    verifyEqual(test_case,result.AverageDegreesOut,zeros(1,n));

end

function test_execution_round_trip(test_case)

    setup_execution_case(test_case,test_case.TestData.ReferenceConfiguration,test_case.TestData.ReferenceRawDataset);
    configuration = test_case.TestData.Configuration;
    dataset = test_case.TestData.Dataset;

    [results,directory] = execute(test_case,configuration);

    assertTrue(test_case,isfield(results,'Connectedness'));

    result = results.Connectedness;
    settings = configuration.Measures.Connectedness;
    returns = dataset.Returns;

    windows = extract_rolling_windows(returns,settings.WindowLength);
    cross_group = dataset.Groups.Membership(:) ~= dataset.Groups.Membership;

    assertSize(test_case,result.AdjacencyMatrices,[252 1]);
    assertSize(test_case,result.DCI,[252 1]);
    assertSize(test_case,result.DCIThreshold,[1 1]);
    verifyTrue(test_case,all(isfinite(result.DCIThreshold) & result.DCIThreshold >= 0 & result.DCIThreshold <= 1));
    assertSize(test_case,result.ConnectionsInOut,[252 1]);
    assertSize(test_case,result.ConnectionsInOutOther,[252 1]);

    available = ~cellfun(@isempty,windows);
    verifyEqual(test_case,find(available,1,'first'),5);
    verifyTrue(test_case,all(cellfun(@isempty,result.AdjacencyMatrices(~available))));
    verifyTrue(test_case,all(isnan([result.DCI(~available) result.ConnectionsInOut(~available) result.ConnectionsInOutOther(~available)]),'all'));

    detail = {'BetweennessCentralities','ClosenessCentralities','DegreeCentralities', ...
        'EigenvectorCentralities','KatzCentralities','ClusteringCoefficients','Degrees','DegreesIn','DegreesOut'};

    for i = 1:numel(detail)
        verifyTrue(test_case,all(isnan(result.(detail{i})(~available,:)),'all'));
    end

    for i = find(available).'
        am = causal_adjacency(windows{i},settings.GrangerSignificance,settings.RobustPValues,settings.HacBandwidth);

        verifyEqual(test_case,result.AdjacencyMatrices{i},am);
        verifyEqual(test_case,result.DCI(i),sum(am(:)) / 12);
        verifyEqual(test_case,result.ConnectionsInOut(i),sum(am(:)) / 3);
        verifyEqual(test_case,result.ConnectionsInOutOther(i),sum(am(cross_group)) / 4);
    end

    bw = settings.WindowLength;
    dci_sim = zeros(settings.DCISimulationIterations,1);

    for i = 1:numel(dci_sim)
        stream = RandStream('Threefry','Seed',configuration.Execution.RandomSeed);
        stream.Substream = i;
        order = randperm(stream,bw);
        k = randi(stream,size(returns,1) - bw + 1);
        r_sim = returns(k + order - 1,:);
        am = causal_adjacency(r_sim,settings.GrangerSignificance,settings.RobustPValues,settings.HacBandwidth);
        dci_sim(i) = sum(am(:)) / 12;
    end

    verifyEqual(test_case,result.DCIThreshold,quantile(dci_sim,settings.DCIConfidenceLevel));

    frequencies = mean(cat(3,result.AdjacencyMatrices{available}),3);
    expected = double((frequencies > 0) & (frequencies >= mean(mean(frequencies))));

    verifyEqual(test_case,result.AverageAdjacencyMatrix,expected);
    verifyEqual(test_case,diag(result.AverageAdjacencyMatrix),zeros(4,1));
    verifyEqual(test_case,result.ObservationIndices,extract_rolling_windows((1:252).',settings.WindowLength));

    assertTrue(test_case,isfile(fullfile(directory,'connectedness.mat')));
    contents = load(fullfile(directory,'connectedness.mat'),'result');
    verifyTrue(test_case,isequaln(contents.result,result));

    invalid_result = result;
    invalid_result.DCIThreshold = repmat(result.DCIThreshold,[252 1]);
    assertError(test_case,@()validate_connectedness_result(invalid_result,test_case.TestData.Dataset,configuration.Measures.Connectedness),"SystemicRisk:InvalidConnectednessResult");

    invalid_result = result;
    invalid_result.DCIThreshold = NaN;
    assertError(test_case,@()validate_connectedness_result(invalid_result,test_case.TestData.Dataset,configuration.Measures.Connectedness),"SystemicRisk:InvalidConnectednessResult");

    invalid_result = result;
    invalid_result.AverageAdjacencyMatrix(1,1) = 1;
    assertError(test_case,@()validate_connectedness_result(invalid_result,test_case.TestData.Dataset,configuration.Measures.Connectedness),"SystemicRisk:InvalidConnectednessResult");

    invalid_result = result;
    invalid_result.DCI(1) = 0;
    assertError(test_case,@()validate_connectedness_result(invalid_result,test_case.TestData.Dataset,configuration.Measures.Connectedness),"SystemicRisk:InvalidConnectednessResult");

    invalid_result = result;
    invalid_result.Degrees(1,:) = 0;
    assertError(test_case,@()validate_connectedness_result(invalid_result,test_case.TestData.Dataset,configuration.Measures.Connectedness),"SystemicRisk:InvalidConnectednessResult");

    invalid_result = result;
    invalid_result.AdjacencyMatrices{1} = zeros(4);
    assertError(test_case,@()validate_connectedness_result(invalid_result,test_case.TestData.Dataset,configuration.Measures.Connectedness),"SystemicRisk:InvalidConnectednessResult");

    invalid_result = result;
    invalid_result.AdjacencyMatrices{5} = [];
    assertError(test_case,@()validate_connectedness_result(invalid_result,test_case.TestData.Dataset,configuration.Measures.Connectedness),"SystemicRisk:InvalidConnectednessResult");

    result.AdjacencyMatrices{5} = zeros(2);

    assertError(test_case,@()validate_connectedness_result(result,test_case.TestData.Dataset,configuration.Measures.Connectedness),"SystemicRisk:InvalidConnectednessResult");

end

function test_group_availability(test_case)

    configuration = test_case.TestData.CanonicalConfiguration;
    dataset = test_case.TestData.CanonicalDataset;
    dataset = rmfield(dataset,'Groups');

    [result,stopped] = run_connectedness(dataset,configuration,test_case.TestData.Pool);

    assertFalse(test_case,stopped);
    verifyTrue(test_case,all(isnan(result.ConnectionsInOutOther)));

    dataset.Groups = struct('Names',"Group A",'ShortNames',"GA",'Membership',[1 1 1 1]);

    [result_single,stopped] = run_connectedness(dataset,configuration,test_case.TestData.Pool);

    assertFalse(test_case,stopped);
    verifyTrue(test_case,all(isnan(result_single.ConnectionsInOutOther(1:4))));
    verifyEqual(test_case,result_single.ConnectionsInOutOther(5:end),zeros(248,1));
    verifyEqual(test_case,result_single.AdjacencyMatrices,result.AdjacencyMatrices);
    verifyEqual(test_case,result_single.DCIThreshold,result.DCIThreshold);

end

function test_group_delimiter(test_case)

    am = [0 1 1 0;0 0 0 1;0 1 0 1;0 0 0 0];

    [dci,cio,cioo] = connectedness_metrics(am,2);

    verifyEqual(test_case,dci,5 / 12);
    verifyEqual(test_case,cio,5 / 3);
    verifyEqual(test_case,cioo,3 / 4);

end

function test_invalid_dataset(test_case)

    dataset = struct('Returns',zeros(20,3));
    settings = struct('WindowLength',21);

    decision = preflight_connectedness(dataset,settings);

    verify_preflight_rejection(test_case,decision,"SystemicRisk:InvalidConnectednessDataset");

end

function test_katz_attenuation(test_case)

    for n = [11 12]
        am = blkdiag(ones(n) - eye(n),0);
        expected = [10 * ones(1,n) 1];

        [~,~,~,~,kc] = network_centralities(am);

        verifyEqual(test_case,kc,expected / norm(expected),AbsTol=1e-12);
    end

end

function test_valid_dataset(test_case)

    dataset = struct('Returns',zeros(252,3));
    settings = struct('WindowLength',21);

    decision = preflight_connectedness(dataset,settings);

    verifyTrue(test_case,decision.Eligible);
    verifyEqual(test_case,decision.Identifier,"");
    verifyEqual(test_case,decision.Message,"");

    configuration = test_case.TestData.CanonicalConfiguration;

    decision = preflight_connectedness(test_case.TestData.CanonicalDataset,configuration.Measures.Connectedness);

    assertTrue(test_case,decision.Eligible,decision.Message);
    verifyEqual(test_case,decision.Identifier,"");
    verifyEqual(test_case,decision.Message,"");

end
