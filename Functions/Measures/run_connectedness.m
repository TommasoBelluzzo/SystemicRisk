% Executes Connectedness Measures using the canonical dataset and configuration.
%
% [INPUT]
% dataset = A canonical dataset returned by load_dataset.
% configuration = A canonical configuration returned by load_configuration.
% pool = The process-based parallel pool, or [] in serial mode.
%
% [OUTPUT]
% result = A structure containing intermediate and final Connectedness calculations.
% stopped = A boolean indicating whether execution was cancelled.
%
% [NOTES]
% The legacy rolling windows, estimators and aggregate network are retained.
% Group permutations are confined to the local working data.
% All firm-indexed outputs retain the canonical dataset order.
% A single supplied group has no intergroup connections; absent groups yield NaN.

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
    [bar,cleanup_bar] = open_family_progress(execution.ShowProgress,'Calculating connectedness measures...'); %#ok<ASGLU>
    [task_results,stopped] = execute_family_tasks(@compute_task,task_arguments,execution.Mode,pool,bar,[0 1]);

    if (stopped)
        return;
    end

    stopped = update_family_progress(bar,1,'Finalizing connectedness measures...');

    if (stopped)
        return;
    end

    assembled = finalize(ds,task_results);
    stopped = update_family_progress(bar);

    if (stopped)
        return;
    end

    result = assembled;

end

function [ds,task_arguments] = prepare_execution(dataset,settings)

    [t,n] = size(dataset.Returns);

    if (t <= settings.WindowLength)
        error('SystemicRisk:InvalidConnectednessDataset','The legacy Connectedness runner requires more observations than its rolling window length.');
    end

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
    task_arguments = cell(t,1);

    for i = 1:t
        task_arguments{i} = {windows{i},settings.GrangerSignificance,settings.RobustPValues,order,gd,single_group};
    end

end

%% PROCESS

function window_results = compute_task(r,sst,rp,order,gd,single_group)

    window_results = struct();

    am = causal_adjacency(r,sst,rp);
    window_results.AdjacencyMatrix = am;

    % The legacy metric expects contiguous group delimiters. Only its input
    % is permuted; network matrices and centralities stay in firm order.
    if (isempty(gd))
        [dci,cio,cioo] = connectedness_metrics(am);
    else
        [dci,cio,cioo] = connectedness_metrics(am(order,order),gd);
    end

    if (single_group)
        cioo = 0;
    end

    window_results.DCI = dci;
    window_results.ConnectionsInOut = cio;
    window_results.ConnectionsInOutOther = cioo;

    [bc,cc,dc,ec,kc,clc,deg,deg_in,deg_out] = network_centralities(am);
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

function result = finalize(ds,results)

    t = ds.T;
    n = ds.N;

    result = struct();
    result.DCI = NaN(t,1);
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

    for i = 1:t
        window = results{i};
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

    am = sum(cat(3,result.AdjacencyMatrices{:}),3) ./ numel(result.AdjacencyMatrices);
    am_threshold = mean(mean(am));
    am(am < am_threshold) = 0;
    am(am >= am_threshold) = 1;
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
