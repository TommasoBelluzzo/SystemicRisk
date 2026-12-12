% Executes bubbles detection measures using the given dataset and configuration.
%
% [INPUT]
% dataset = A structure representing the dataset.
% configuration = A structure representing the configuration.
% pool = The process-based parallel pool, or [] in serial mode.
%
% [OUTPUT]
% result = A structure representing the execution output.
% stopped = A boolean indicating whether execution was cancelled.

function [result,stopped] = run_bubbles_detection(dataset,configuration,pool)

    arguments
        dataset
        configuration
        pool
    end

    settings = configuration.Measures.BubblesDetection;
    execution = configuration.Execution;
    [ds,task_arguments] = prepare_execution(dataset,settings,execution);

    result = [];
    [bar,cleanup_bar] = open_family_progress(execution.ShowProgress,'Calculating bubbles detection measures...'); %#ok<ASGLU>
    [task_results,stopped] = execute_family_tasks(@compute_task,task_arguments,execution.Mode,pool,bar,[0 1]);

    if (stopped)
        return;
    end

    stopped = update_family_progress(bar,1,'Finalizing bubbles detection measures...');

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


    if (settings.CVMethod == "finite_sample")
        cvm = 'FS';
    else
        cvm = 'WB';
    end

    if (settings.LagSelection == "fixed")
        lag_sel = 'FIX';
    else
        lag_sel = upper(char(settings.LagSelection));
    end

    mbd = settings.MinBubbleDuration;

    if (isstring(mbd))
        mbd = NaN;
    end

    offsets = get_distress_offsets(dataset.Dates,dataset.DefaultDates);
    sample_lengths = repmat(t,1,n);
    present = ~isnan(offsets);
    sample_lengths(present) = offsets(present) - 1;

    ds = struct();
    ds.T = t;
    ds.N = n;
    ds.ObservationIndices = cell(n,1);
    task_arguments = cell(n,1);

    for i = 1:n
        len = sample_lengths(i);


        indices = (1:len).';
        p = dataset.Prices(indices,i);


        ds.ObservationIndices{i} = indices;
        task_arguments{i} = {p,cvm,settings.CVQuantile,settings.MaxLag,lag_sel,mbd,settings.IterationsFS,settings.IterationsWB,settings.MaxBubbleGap,execution.RandomSeed,i};
    end

end

%% PROCESS

function task = compute_task(p,cvm,cvq,lag_max,lag_sel,mbd,iterations_fs,iterations_wb,mbg,seed,firm_index)

    cleanup_rng = initialize_random_stream('Threefry',seed,firm_index); %#ok<NASGU>

    [bsadfs,cvs,~,raw_breakdown] = psy_detection(p,cvm,cvq,lag_max,lag_sel,mbd,iterations_fs,iterations_wb,mbg);

    w = max(31,2 * lag_max + 4);
    raw_breakdown = reshape(raw_breakdown,[],6);
    raw_breakdown = raw_breakdown(raw_breakdown(:,1) >= w,:);
    [detection,breakdown] = psy_classification(p,raw_breakdown(:,[1 3]));
    detection = double(detection);
    detection(1:w-1,:) = NaN;

    task = struct();
    task.BSADFS = bsadfs;
    task.CVS = cvs;
    task.Detection = detection;
    task.Breakdowns = breakdown;

end

function result = finalize(ds,results)

    t = ds.T;
    n = ds.N;

    result = struct();
    result.BSADFS = NaN(t,n);
    result.CVS = NaN(t,n);
    result.BUB = NaN(t,n);
    result.NBUB = NaN(t,n);
    result.BOM = NaN(t,n);
    result.COL = NaN(t,n);
    result.BMPH = NaN(t,n);
    result.BRPH = NaN(t,n);
    result.Breakdowns = cell(1,n);

    for i = 1:n
        indices = ds.ObservationIndices{i};
        task = results{i};
        result.BSADFS(indices,i) = task.BSADFS;
        result.CVS(indices,i) = task.CVS;
        result.BUB(indices,i) = task.Detection(:,1);
        result.BMPH(indices,i) = task.Detection(:,2);
        result.BRPH(indices,i) = task.Detection(:,3);
        result.NBUB(indices,i) = task.Detection(:,4);
        result.BOM(indices,i) = task.Detection(:,5);
        result.COL(indices,i) = task.Detection(:,6);
        result.Breakdowns{i} = task.Breakdowns;
    end

    [result.MBSADF,result.ABSADF,result.DBSADF] = bsadf_indicators(result.BSADFS,result.BMPH,result.BRPH);
    result.ObservationIndices = ds.ObservationIndices;

end
