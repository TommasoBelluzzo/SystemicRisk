% Executes Cross Quantilogram Measures using the canonical dataset and configuration.
%
% [INPUT]
% dataset = A canonical dataset returned by load_dataset.
% configuration = A canonical configuration returned by load_configuration.
% pool = The process-based parallel pool, or [] in serial mode.
%
% [OUTPUT]
% result = A structure containing final Cross Quantilogram calculations.
% stopped = A boolean indicating whether execution was cancelled.
%
% [NOTES]
% Each firm uses its complete pre-default sample and the benchmark series.
% The third dimension contains the estimate, lower bound and upper bound.
% Execution metadata is assigned centrally.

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
    [task_results,stopped] = execute_family_tasks(@compute_task,task_arguments,execution.Mode,pool,bar,[0 1]);

    if (stopped)
        return;
    end

    stopped = update_family_progress(bar,1,'Finalizing cross-quantilogram measures...');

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
    ds.N = n;
    ds.Lags = lags;
    ds.PI = isfield(dataset,'StateVariables');
    ds.ObservationIndices = cell(n,1);
    task_arguments = cell(n,1);

    for i = 1:n
        len = sample_lengths(i) - lags;

        if (len < 2)
            error('SystemicRisk:InvalidCrossQuantilogramDataset','Firm %d has insufficient pre-default observations for the maximum lag.',i);
        end

        if (strcmp(cim,'SB'))
            m_max = ceil(sqrt(len)) + max(sqrt(log10(len)),5);

            if (len - m_max < 2)
                error('SystemicRisk:InvalidCrossQuantilogramDataset','Firm %d has insufficient lag-adjusted observations for stationary bootstrap block-length estimation.',i);
            end
        end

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

%% PROCESS

function window_results = compute_task(idx,r,sv,a,lags,cim,cis,cip,seed,firm_index)

    previous_stream = RandStream.getGlobalStream();
    cleanup_stream = onCleanup(@()RandStream.setGlobalStream(previous_stream));
    stream = RandStream('Threefry','Seed',seed);
    stream.Substream = firm_index;
    RandStream.setGlobalStream(stream);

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

function result = finalize(ds,results)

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

    result.ObservationIndices = ds.ObservationIndices;

end
