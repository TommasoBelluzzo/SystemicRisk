% Executes connectedness measures using the given dataset and configuration.
%
% [INPUT]
% dataset = A structure representing the dataset.
% configuration = A structure representing the configuration.
% pool = The process-based parallel pool, or [] in serial mode.
%
% [OUTPUT]
% result = A structure representing the result.
% stopped = A boolean indicating whether execution was cancelled.

function [result,stopped] = run_connectedness(dataset,configuration,pool)

    arguments
        dataset
        configuration
        pool
    end

    settings = configuration.Measures.Connectedness;
    execution = configuration.Execution;
    [ds,task_arguments] = prepare_execution(dataset,settings);

    result = [];
    [bar,cleanup_bar] = open_family_progress(execution.ShowProgress,'Calculating connectedness measures (step 1 of 2)...'); %#ok<ASGLU>
    r = dataset.Returns;
    calibration_arguments = cell(settings.DCISimulationIterations,1);

    for i = 1:numel(calibration_arguments)
        calibration_arguments{i} = {r,settings.WindowLength,settings.GrangerSignificance,settings.RobustPValues,settings.HacBandwidth,execution.RandomSeed,i};
    end

    [calibration_results,stopped] = execute_family_tasks(@compute_calibration_task,calibration_arguments,execution.Mode,pool,bar,[0 0.1]);

    if (stopped)
        return;
    end

    dci_threshold = quantile(cell2mat(calibration_results),settings.DCIConfidenceLevel);
    stopped = update_family_progress(bar,0.5,'Calculating connectedness measures (step 2 of 2)...');

    if (stopped)
        return;
    end

    [task_results,stopped] = execute_family_tasks(@compute_task,task_arguments,execution.Mode,pool,bar,[0.1 1]);

    if (stopped)
        return;
    end

    stopped = update_family_progress(bar,1,'Finalizing connectedness measures...');

    if (stopped)
        return;
    end

    assembled = finalize(ds,task_results,dci_threshold);
    stopped = update_family_progress(bar);

    if (stopped)
        return;
    end

    result = assembled;

end

function [ds,task_arguments] = prepare_execution(dataset,settings)

    [t,n] = size(dataset.Returns);


    returns = dataset.Returns;
    windows = extract_rolling_windows(returns,settings.WindowLength);
    observation_indices = extract_rolling_windows((1:t).',settings.WindowLength);

    order = 1:n;
    gd = [];
    single_group = false;

    if (isfield(dataset,'Groups'))
        membership = dataset.Groups.Membership;
        [~,order] = sort(membership);
        g = numel(dataset.Groups.Names);
        gd = cumsum(accumarray(membership(:),1,[g 1]));
        gd(end) = [];
        single_group = g == 1;
    end

    ds = struct();
    ds.T = t;
    ds.N = n;
    ds.ObservationIndices = observation_indices;
    indices = find(~cellfun(@isempty,observation_indices));
    task_arguments = cell(numel(indices),1);

    for i = 1:numel(indices)
        task_arguments{i} = {windows{indices(i)},settings.GrangerSignificance,settings.RobustPValues,settings.HacBandwidth,order,gd,single_group};
    end

end

%% PROCESS

function dci = compute_calibration_task(r,bw,sst,rp,hac_bw,seed,index)

    cleanup_rng = initialize_random_stream('Threefry',seed,index); %#ok<NASGU>

    t = size(r,1);
    order = randperm(bw);
    k = randi(t - bw + 1);

    r_sim = r(k:k+bw-1,:);
    r_sim = r_sim(order,:);
    am = causal_adjacency(r_sim,sst,rp,hac_bw);
    dci = connectedness_metrics(am);

end

function window_results = compute_task(r,sst,rp,hac_bw,order,gd,single_group)

    am = causal_adjacency(r,sst,rp,hac_bw);

    if (isempty(gd))
        [dci,cio,cioo] = connectedness_metrics(am);
    else
        [dci,cio,cioo] = connectedness_metrics(am(order,order),gd);
    end

    if (single_group)
        cioo = 0;
    end

    [bc,cc,dc,ec,kc,clc,deg,deg_in,deg_out] = network_centralities(am);

    window_results = struct();
    window_results.AdjacencyMatrix = am;

    window_results.DCI = dci;
    window_results.ConnectionsInOut = cio;
    window_results.ConnectionsInOutOther = cioo;

    window_results.BetweennessCentralities = bc;
    window_results.ClosenessCentralities = cc;
    window_results.DegreeCentralities = dc;
    window_results.EigenvectorCentralities = ec;
    window_results.KatzCentralities = kc;
    window_results.ClusteringCoefficients = clc;
    window_results.Degrees = deg;
    window_results.DegreesIn = deg_in;
    window_results.DegreesOut = deg_out;

end

function result = finalize(ds,results,dci_threshold)

    t = ds.T;
    n = ds.N;

    result = struct();
    result.DCI = NaN(t,1);
    result.DCIThreshold = dci_threshold;
    result.ConnectionsInOut = NaN(t,1);
    result.ConnectionsInOutOther = NaN(t,1);
    result.AdjacencyMatrices = cell(t,1);
    result.BetweennessCentralities = NaN(t,n);
    result.ClosenessCentralities = NaN(t,n);
    result.DegreeCentralities = NaN(t,n);
    result.EigenvectorCentralities = NaN(t,n);
    result.KatzCentralities = NaN(t,n);
    result.ClusteringCoefficients = NaN(t,n);
    result.Degrees = NaN(t,n);
    result.DegreesIn = NaN(t,n);
    result.DegreesOut = NaN(t,n);

    indices = find(~cellfun(@isempty,ds.ObservationIndices));

    for j = 1:numel(indices)
        i = indices(j);
        window = results{j};
        result.DCI(i) = window.DCI;
        result.ConnectionsInOut(i) = window.ConnectionsInOut;
        result.ConnectionsInOutOther(i) = window.ConnectionsInOutOther;
        result.AdjacencyMatrices{i} = window.AdjacencyMatrix;
        result.BetweennessCentralities(i,:) = window.BetweennessCentralities;
        result.ClosenessCentralities(i,:) = window.ClosenessCentralities;
        result.DegreeCentralities(i,:) = window.DegreeCentralities;
        result.EigenvectorCentralities(i,:) = window.EigenvectorCentralities;
        result.KatzCentralities(i,:) = window.KatzCentralities;
        result.ClusteringCoefficients(i,:) = window.ClusteringCoefficients;
        result.Degrees(i,:) = window.Degrees;
        result.DegreesIn(i,:) = window.DegreesIn;
        result.DegreesOut(i,:) = window.DegreesOut;
    end

    am = sum(cat(3,result.AdjacencyMatrices{indices}),3) ./ numel(indices);
    am_threshold = mean(mean(am));
    am = double((am > 0) & (am >= am_threshold));
    result.AverageAdjacencyMatrix = am;

    [bc,cc,dc,ec,kc,clc,deg,deg_in,deg_out] = network_centralities(am);
    result.AverageBetweennessCentralities = bc;
    result.AverageClosenessCentralities = cc;
    result.AverageDegreeCentralities = dc;
    result.AverageEigenvectorCentralities = ec;
    result.AverageKatzCentralities = kc;
    result.AverageClusteringCoefficients = clc;
    result.AverageDegrees = deg;
    result.AverageDegreesIn = deg_in;
    result.AverageDegreesOut = deg_out;

    result.ObservationIndices = ds.ObservationIndices;

end
