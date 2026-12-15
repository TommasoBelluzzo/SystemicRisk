% Executes spillover measures using the given dataset and configuration.
%
% [INPUT]
% dataset = A structure representing the dataset.
% configuration = A structure representing the configuration.
% pool = The process-based parallel pool, or [] in serial mode.
%
% [OUTPUT]
% result = A structure representing the execution output.
% stopped = A boolean indicating whether execution was cancelled.

function [result,stopped] = run_spillover(dataset,configuration,pool)

    arguments
        dataset
        configuration
        pool
    end

    settings = configuration.Measures.Spillover;
    execution = configuration.Execution;
    [ds,task_arguments] = prepare_execution(dataset,settings);

    result = [];
    [bar,cleanup_bar] = open_family_progress(execution.ShowProgress,'Calculating spillover measures...'); %#ok<ASGLU>
    [task_results,stopped] = execute_family_tasks(@variance_decomposition,task_arguments,execution.Mode,pool,bar,[0 1]);

    if (stopped)
        return;
    end

    stopped = update_family_progress(bar,1,'Finalizing spillover measures...');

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
    windows = extract_rolling_windows(dataset.Returns,settings.WindowLength);
    observation_indices = extract_rolling_windows((1:t).',settings.WindowLength);

    fevd = 'G';

    if (settings.FEVDType == "orthogonal")
        fevd = 'O';
    end

    ds = struct();
    ds.T = t;
    ds.N = n;
    ds.ObservationIndices = observation_indices(:);
    task_arguments = cell(t,1);

    for i = 1:t
        task_arguments{i} = {windows{i},fevd,settings.VARLags,settings.ForecastHorizon};
    end

end

%% PROCESS

function result = finalize(ds,results)

    t = ds.T;
    n = ds.N;

    result = struct();
    result.SpilloverIndex = NaN(t,1);
    result.SpilloversFrom = NaN(t,n);
    result.SpilloversTo = NaN(t,n);
    result.SpilloversNet = NaN(t,n);
    result.VarianceDecompositions = results(:);

    for i = 1:t
        [sf,st,sn,si] = spillover_metrics(result.VarianceDecompositions{i});
        result.SpilloversFrom(i,:) = sf;
        result.SpilloversTo(i,:) = st;
        result.SpilloversNet(i,:) = sn;
        result.SpilloverIndex(i) = si;
    end

    result.ObservationIndices = ds.ObservationIndices;

end
