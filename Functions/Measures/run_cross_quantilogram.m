% Executes cross-quantilogram measures using the given dataset and configuration.
%
% [INPUT]
% dataset = A structure representing the dataset.
% configuration = A structure representing the configuration.
% pool = The process-based parallel pool, or [] in serial mode.
%
% [OUTPUT]
% result = A structure representing the execution output.
% stopped = A boolean indicating whether execution was cancelled.

function [result,stopped] = run_cross_quantilogram(dataset,configuration,pool)

    arguments
        dataset
        configuration
        pool
    end

    settings = configuration.Measures.CrossQuantilogram;
    execution = configuration.Execution;
    [ds,task_arguments] = prepare_execution(dataset,settings,execution);

    result = [];
    [bar,cleanup_bar] = open_family_progress(execution.ShowProgress,'Calculating cross-quantilogram measures...'); %#ok<ASGLU>
    [task_results,stopped] = execute_family_tasks(@compute_task,task_arguments,execution.Mode,pool,bar,[0 0.5]);

    if (stopped)
        return;
    end

    stopped = update_family_progress(bar,0.5,'Calculating cross-quantilogram indices...');

    if (stopped)
        return;
    end

    index_arguments = prepare_index_tasks(dataset,settings,ds);
    [index_results,stopped] = execute_family_tasks(@compute_index_task,index_arguments,execution.Mode,pool,bar,[0.5 1]);

    if (stopped)
        return;
    end

    stopped = update_family_progress(bar,1,'Finalizing cross-quantilogram measures...');

    if (stopped)
        return;
    end

    assembled = finalize(ds,task_results,index_results,settings.WindowLength);
    stopped = update_family_progress(bar);

    if (stopped)
        return;
    end

    result = assembled;

end

function [ds,task_arguments] = prepare_execution(dataset,settings,execution)

    [t,n] = size(dataset.Returns);
    lags = settings.MaxLag;

    if (settings.ConfidenceMethod == "stationary_bootstrap")
        cim = 'SB';
        cis = settings.SignificanceLevelSB;
        cip = settings.BootstrapIterations;
    else
        cim = 'SN';
        cis = settings.SignificanceLevelSN;
        cip = settings.MinSubsampleFraction;
    end

    offsets = get_distress_offsets(dataset.Dates,dataset.DefaultDates);
    sample_lengths = repmat(t,1,n);
    present = ~isnan(offsets);
    sample_lengths(present) = offsets(present) - 1;

    ds = struct();
    ds.T = t;
    ds.N = n;
    ds.Lags = lags;
    ds.SampleLengths = sample_lengths;
    ds.PI = isfield(dataset,'StateVariables');
    ds.ObservationIndices = cell(n,1);
    task_arguments = cell(n,1);

    for i = 1:n
        indices = (1:sample_lengths(i)).';
        r = dataset.Returns(indices,i);
        idx = dataset.IndexReturns(indices);
        sv = [];

        if (ds.PI)
            sv = dataset.StateVariables(indices,:);
        end

        ds.ObservationIndices{i} = indices;
        task_arguments{i} = {idx,r,sv,settings.Quantile,lags,cim,cis,cip,execution.RandomSeed,i};
    end

end

function task_arguments = prepare_index_tasks(dataset,settings,ds)

    w = settings.WindowLength;
    task_arguments = cell(ds.T - w + 1,1);

    for j = w:ds.T
        indices = (j-w+1):j;
        active = find(ds.SampleLengths >= j);
        r = dataset.Returns(indices,active);
        sv = [];

        if (ds.PI)
            sv = dataset.StateVariables(indices,:);
        end

        task_arguments{j-w+1} = {r,sv,active,settings.Quantile,ds.Lags};
    end

end

%% PROCESS

function task = compute_index_task(r,sv,active,a,lags)

    task = struct();
    task.Active = active;
    [task.CQI,task.CQIFrom,task.CQITo] = cross_quantilogram_index(r,a,lags);

    if (~isempty(sv))
        [task.PCQI,task.PCQIFrom,task.PCQITo] = cross_quantilogram_index(r,a,lags,sv);
    end

end

function window_results = compute_task(idx,r,sv,a,lags,cim,cis,cip,seed,firm_index)

    cleanup_rng = initialize_random_stream('Threefry',seed,firm_index); %#ok<NASGU>

    window_results = struct();

    from = [r idx];
    to = [idx r];
    cq_full = zeros(lags,2,3);

    if (strcmp(cim,'SB'))
        for k = 1:lags
            [cq,ci] = cross_quantilograms_sb(from,a,k,cis,cip);
            cq_full(k,1,:) = [cq ci];

            [cq,ci] = cross_quantilograms_sb(to,a,k,cis,cip);
            cq_full(k,2,:) = [cq ci];
        end
    else
        for k = 1:lags
            [cq,ci] = cross_quantilograms_sn(from,a,k,cis,cip);
            cq_full(k,1,:) = [cq ci];

            [cq,ci] = cross_quantilograms_sn(to,a,k,cis,cip);
            cq_full(k,2,:) = [cq ci];
        end
    end

    window_results.CQFull = cq_full;

    if (~isempty(sv))
        from = [r idx sv];
        to = [idx r sv];
        cq_partial = zeros(lags,2,3);

        if (strcmp(cim,'SB'))
            for k = 1:lags
                [cq,ci] = cross_quantilograms_sb(from,a,k,cis,cip);
                cq_partial(k,1,:) = [cq ci];

                [cq,ci] = cross_quantilograms_sb(to,a,k,cis,cip);
                cq_partial(k,2,:) = [cq ci];
            end
        else
            for k = 1:lags
                [cq,ci] = cross_quantilograms_sn(from,a,k,cis,cip);
                cq_partial(k,1,:) = [cq ci];

                [cq,ci] = cross_quantilograms_sn(to,a,k,cis,cip);
                cq_partial(k,2,:) = [cq ci];
            end
        end

        window_results.CQPartial = cq_partial;
    end

end

function result = finalize(ds,results,index_results,w)

    result = struct();
    result.CQFullFrom = NaN(ds.Lags,ds.N,3);
    result.CQFullTo = NaN(ds.Lags,ds.N,3);

    if (ds.PI)
        result.CQPartialFrom = NaN(ds.Lags,ds.N,3);
        result.CQPartialTo = NaN(ds.Lags,ds.N,3);
    end

    for i = 1:ds.N
        task = results{i};
        result.CQFullFrom(:,i,:) = task.CQFull(:,1,:);
        result.CQFullTo(:,i,:) = task.CQFull(:,2,:);

        if (ds.PI)
            result.CQPartialFrom(:,i,:) = task.CQPartial(:,1,:);
            result.CQPartialTo(:,i,:) = task.CQPartial(:,2,:);
        end
    end

    result.CQI = NaN(ds.T,1);
    result.CQIFrom = NaN(ds.T,ds.N);
    result.CQITo = NaN(ds.T,ds.N);

    if (ds.PI)
        result.PCQI = NaN(ds.T,1);
        result.PCQIFrom = NaN(ds.T,ds.N);
        result.PCQITo = NaN(ds.T,ds.N);
    end

    for j = w:ds.T
        task = index_results{j-w+1};

        if (numel(task.Active) < 2)
            continue;
        end

        result.CQI(j) = task.CQI;
        result.CQIFrom(j,task.Active) = task.CQIFrom;
        result.CQITo(j,task.Active) = task.CQITo;

        if (ds.PI)
            result.PCQI(j) = task.PCQI;
            result.PCQIFrom(j,task.Active) = task.PCQIFrom;
            result.PCQITo(j,task.Active) = task.PCQITo;
        end
    end

    result.ObservationIndices = ds.ObservationIndices;

end
