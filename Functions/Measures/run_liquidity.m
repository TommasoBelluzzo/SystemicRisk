% Executes liquidity measures using the given dataset and configuration.
%
% [INPUT]
% dataset = A structure representing the dataset.
% configuration = A structure representing the configuration.
% pool = The process-based parallel pool, or [] in serial mode.
%
% [OUTPUT]
% result = A structure representing the execution output.
% stopped = A boolean indicating whether execution was cancelled.

function [result,stopped] = run_liquidity(dataset,configuration,pool)

    arguments
        dataset
        configuration
        pool
    end

    settings = configuration.Measures.Liquidity;
    execution = configuration.Execution;
    [ds,task_arguments] = prepare_execution(dataset,settings,execution);

    result = [];
    [bar,cleanup_bar] = open_family_progress(execution.ShowProgress,'Calculating liquidity measures...'); %#ok<ASGLU>
    [task_results,stopped] = execute_family_tasks(@compute_task,task_arguments,execution.Mode,pool,bar,[0 1]);

    if (stopped)
        return;
    end

    stopped = update_family_progress(bar,1,'Finalizing liquidity measures...');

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

    bwl = settings.LongWindowLength;
    bwm = settings.MediumWindowLength;
    bws = settings.ShortWindowLength;

    switch (settings.MEMType)
        case "baseline"
            mem = 'B';
        case "asymmetric"
            mem = 'A';
        case "asymmetric_power"
            mem = 'P';
        case "spline"
            mem = 'S';
    end

    offsets = get_distress_offsets(dataset.Dates,dataset.DefaultDates);
    sample_lengths = repmat(t,1,n);
    present = ~isnan(offsets);
    sample_lengths(present) = offsets(present) - 1;

    p = dataset.Prices;
    r = dataset.Returns;
    v = dataset.Volumes;
    cp = dataset.Capitalizations;
    sv = [];

    if (isfield(dataset,'StateVariables'))
        sv = dataset.StateVariables;
    end

    mag_r = floor(round((log(abs(r(:))) ./ log(10)),15));
    mag_r(~isfinite(mag_r)) = [];
    mag_r = round(abs(mean(mag_r)),0);
    mag_v = floor(round((log(abs(v(:))) ./ log(10)),15));
    mag_v(~isfinite(mag_v)) = [];
    mag_v = round(mean(mag_v),0);
    mag = 10^(mag_r + mag_v);

    ds = struct();
    ds.T = t;
    ds.N = n;
    ds.CI = ~isempty(sv);
    ds.MEM = mem;
    ds.Capitalizations = cp;
    ds.ObservationIndices = cell(n,1);
    task_arguments = cell(n,1);

    for i = 1:n
        len = sample_lengths(i);

        indices = (1:len).';
        p_i = p(indices,i);
        r_i = r(indices,i);
        v_i = v(indices,i);
        cp_i = cp(indices,i);

        sv_i = [];

        if (ds.CI)
            sv_i = sv(indices,:);
        end

        ds.ObservationIndices{i} = indices;
        task_arguments{i} = {p_i,r_i,v_i,cp_i,sv_i,bwl,bwm,bws,mem,mag,settings.MEMQ,settings.MEMP,settings.RollSweeps,settings.RollInitialInnovationVariance,execution.RandomSeed,i};
    end

end

%% PROCESS

function task = compute_task(p,r,v,cp,sv,bwl,bwm,bws,mem,mag,mem_q,mem_p,w,s2,seed,firm_index)

    cleanup_rng = initialize_random_stream('Threefry',seed,firm_index); %#ok<NASGU>

    [illiq,illiqc,knots] = illiq_indicator(r,v,sv,bwm,mem,mag,mem_q,mem_p);
    ris = roll_implicit_spread(p,bwl,w,s2);
    [hhlr,tr,vr] = liquidity_metrics(p,r,v,cp,bwl,bwm,bws);

    task = struct();
    task.HHLR = hhlr;
    task.ILLIQ = illiq;
    task.ILLIQC = illiqc;
    task.Knots = knots;
    task.RIS = ris;
    task.TR = tr;
    task.VR = vr;

end

function result = finalize(ds,results)

    t = ds.T;
    n = ds.N;

    result = struct();
    result.HHLR = NaN(t,n);
    result.ILLIQ = NaN(t,n);

    if (strcmp(ds.MEM,'S'))
        result.ILLIQKnots = NaN(1,n);
    end

    if (ds.CI)
        result.ILLIQC = NaN(t,n);

        if (strcmp(ds.MEM,'S'))
            result.ILLIQCKnots = NaN(1,n);
        end
    end

    result.RIS = NaN(t,n);
    result.TR = NaN(t,n);
    result.VR = NaN(t,n);

    for i = 1:n
        indices = ds.ObservationIndices{i};
        task = results{i};
        result.HHLR(indices,i) = task.HHLR;
        result.ILLIQ(indices,i) = task.ILLIQ;
        result.RIS(indices,i) = task.RIS;
        result.TR(indices,i) = task.TR;
        result.VR(indices,i) = task.VR;

        if (strcmp(ds.MEM,'S'))
            result.ILLIQKnots(i) = task.Knots(1);
        end

        if (ds.CI)
            result.ILLIQC(indices,i) = task.ILLIQC;

            if (strcmp(ds.MEM,'S'))
                result.ILLIQCKnots(i) = task.Knots(2);
            end
        end
    end

    weights = max(0,ds.Capitalizations ./ repmat(sum(ds.Capitalizations,2,'omitnan'),1,n));

    result.AverageHHLR = normalize_average(sum(result.HHLR .* weights,2,'omitnan'));
    result.AverageILLIQ = normalize_average(sum(result.ILLIQ .* weights,2,'omitnan'));

    if (ds.CI)
        result.AverageILLIQC = normalize_average(sum(result.ILLIQC .* weights,2,'omitnan'));
    end

    result.AverageRIS = sum(result.RIS .* weights,2,'omitnan');
    result.AverageTR = normalize_average(sum(result.TR .* weights,2,'omitnan'));
    result.AverageVR = sum(result.VR .* weights,2,'omitnan');
    result.ObservationIndices = ds.ObservationIndices;

end

function value = normalize_average(value)

    value = (value - min(value)) ./ (max(value) - min(value));

end
