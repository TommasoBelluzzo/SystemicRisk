% Executes Spillover Measures using the canonical dataset and configuration.
%
% [INPUT]
% dataset = A canonical dataset returned by load_dataset.
% configuration = A canonical configuration returned by load_configuration.
% pool = The process-based parallel pool, or [] in serial mode.
%
% [OUTPUT]
% result = A structure containing intermediate and final Spillover calculations.
% stopped = A boolean indicating whether execution was cancelled.
%
% [NOTES]
% The legacy rolling windows, variance decomposition and spline interpolation
% are retained.
% The result contains only family-specific outputs; execution metadata is assigned centrally.

function [result,stopped] = run_spillover(dataset,configuration,pool)

    arguments
        dataset
        configuration
        pool
    end

    settings = configuration.Measures.Spillover;
    execution = configuration.Execution;
    [ds,task_arguments] = prepare_execution(dataset,settings,execution);

    result = [];
    [bar,cleanup_bar] = open_family_progress(execution.ShowProgress,'Calculating spillover measures...'); %#ok<ASGLU>
    [task_results,stopped] = execute_family_tasks(@compute_task,task_arguments,execution.Mode,pool,bar,[0 1]);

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

function [ds,task_arguments] = prepare_execution(dataset,settings,execution)

    [t,n] = size(dataset.Returns);

    if (t <= settings.WindowLength)
        error('SystemicRisk:InvalidSpilloverDataset','The legacy Spillover runner requires more observations than its rolling window length.');
    end

    offsets = get_distress_offsets(dataset.Dates,dataset.DefaultDates);
    returns = dataset.Returns;
    indices = unique([1:settings.WindowStep:t t]);
    windows = extract_rolling_windows(returns,settings.WindowLength);
    observation_indices = extract_rolling_windows((1:t).',settings.WindowLength);
    windows = windows(indices);
    observation_indices = observation_indices(indices);

    fevd = 'G';

    if (settings.FEVDType == "orthogonal")
        fevd = 'O';
    end

    ds = struct();
    ds.T = t;
    ds.N = n;
    ds.DatesNum = datenum(dataset.Dates); %#ok<DATNM>
    ds.Defaults = offsets;
    ds.WindowsIndices = indices;
    ds.ObservationIndices = observation_indices(:);
    task_arguments = cell(numel(indices),1);

    for i = 1:numel(indices)
        window = windows{i};

        if (sum(isnan(window),'all') / numel(window) > 0.25)
            error('SystemicRisk:InvalidSpilloverDataset','Spillover window %d exceeds the legacy variance decomposition limit of 25%% missing observations.',indices(i));
        end

        task_arguments{i} = {window,fevd,settings.VARLags,settings.ForecastHorizon,execution.RandomSeed,indices(i)};
    end

end

%% PROCESS

function window_results = compute_task(r,fevd,lags,h,seed,window_index)

    % Independent per-window substreams make random perturbations independent
    % of worker scheduling and preserve the calling worker's stream.
    previous_stream = RandStream.getGlobalStream();
    cleanup_stream = onCleanup(@()RandStream.setGlobalStream(previous_stream));
    stream = RandStream('Threefry','Seed',seed);
    stream.Substream = window_index;
    RandStream.setGlobalStream(stream);

    window_results = struct();

    vd = variance_decomposition(r,fevd,lags,h);
    window_results.VarianceDecomposition = vd;

    [sf,st,sn,si] = spillover_metrics(vd);
    window_results.SpilloversFrom = sf;
    window_results.SpilloversTo = st;
    window_results.SpilloversNet = sn;
    window_results.SI = si;

end

function result = finalize(ds,results)

    t = ds.T;
    n = ds.N;
    window_indices = ds.WindowsIndices;

    result = struct();
    result.SpilloverIndex = NaN(t,1);
    result.SpilloversFrom = NaN(t,n);
    result.SpilloversTo = NaN(t,n);
    result.SpilloversNet = NaN(t,n);
    result.VarianceDecompositions = cell(t,1);

    for i = 1:numel(results)
        window = results{i};
        index = window_indices(i);

        result.VarianceDecompositions{index} = window.VarianceDecomposition;

        result.SpilloversFrom(index,:) = window.SpilloversFrom;
        result.SpilloversTo(index,:) = window.SpilloversTo;
        result.SpilloversNet(index,:) = window.SpilloversNet;

        result.SpilloverIndex(index) = window.SI;
    end

    if (numel(window_indices) < t)
        x = ds.DatesNum;

        nan_indices = ~ismember((1:t).',window_indices);
        step_indices = find(nan_indices);
        step_indices_len = numel(step_indices);

        vd = result.VarianceDecompositions;
        vd(cellfun(@isempty,vd)) = {NaN(n,n)};

        for i = 1:n
            for j = 1:n
                vd_ij = cellfun(@(vdf)vdf(i,j),vd);
                vd_ij(nan_indices) = spline(x(~nan_indices),vd_ij(~nan_indices),x(nan_indices));

                for k = 1:step_indices_len
                    step_index = step_indices(k);

                    vd_k = vd{step_index};
                    vd_k(i,j) = vd_ij(step_index);
                    vd{step_index} = vd_k;
                end
            end
        end

        for i = 1:step_indices_len
            step_index = step_indices(i);

            vd_i = vd{step_index};
            vd_i = bsxfun(@rdivide,vd_i,sum(vd_i,2));
            result.VarianceDecompositions{step_index} = vd_i;

            [sf,st,sn,si] = spillover_metrics(vd_i);
            result.SpilloversFrom(step_index,:) = sf;
            result.SpilloversTo(step_index,:) = st;
            result.SpilloversNet(step_index,:) = sn;
            result.SpilloverIndex(step_index) = si;
        end
    end

    result.SpilloversFrom = distress_data(result.SpilloversFrom,ds.Defaults);
    result.SpilloversTo = distress_data(result.SpilloversTo,ds.Defaults);
    result.SpilloversNet = distress_data(result.SpilloversNet,ds.Defaults);

    result.WindowsIndices = ds.WindowsIndices;
    result.ObservationIndices = ds.ObservationIndices;

end
