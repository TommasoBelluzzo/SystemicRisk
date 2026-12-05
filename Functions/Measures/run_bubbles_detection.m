% Executes Bubbles Detection Measures using the canonical dataset and configuration.
%
% [INPUT]
% dataset = A canonical dataset returned by load_dataset.
% configuration = A canonical configuration returned by load_configuration.
% pool = The process-based parallel pool, or [] in serial mode.
%
% [OUTPUT]
% result = A structure containing intermediate and final Bubbles Detection calculations.
% stopped = A boolean indicating whether execution was cancelled.
%
% [NOTES]
% Each firm uses its pre-default price sample and an indexed random substream.
% Execution metadata is assigned centrally.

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

    if (~isfield(dataset,'Prices') || ~isfield(dataset,'Capitalizations'))
        error('SystemicRisk:InvalidBubblesDetectionDataset','Bubbles Detection requires prices and capitalizations.');
    end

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
    ds.Capitalizations = dataset.Capitalizations;
    ds.ObservationIndices = cell(n,1);
    task_arguments = cell(n,1);

    for i = 1:n
        len = sample_lengths(i);
        w = floor((0.01 + (1.8 / sqrt(max(len,1)))) * len);

        if (w <= 2 * settings.MaxLag + 3 || (~isnan(mbd) && mbd > ceil(0.2 * len)))
            error('SystemicRisk:InvalidBubblesDetectionDataset','Firm %d has insufficient pre-default observations for the configured ADF lag or bubble duration.',i);
        end

        indices = (1:len).';
        p = dataset.Prices(indices,i);

        if (all(p == p(1)))
            error('SystemicRisk:InvalidBubblesDetectionDataset','Firm %d requires nonconstant pre-default prices.',i);
        end

        ds.ObservationIndices{i} = indices;
        task_arguments{i} = {p,cvm,settings.CVQuantile,settings.MaxLag,lag_sel,mbd,execution.RandomSeed,i};
    end

end

%% PROCESS

function task = compute_task(p,cvm,cvq,lag_max,lag_sel,mbd,seed,firm_index)

    previous_stream = RandStream.getGlobalStream();
    cleanup_stream = onCleanup(@()RandStream.setGlobalStream(previous_stream));
    stream = RandStream('Threefry','Seed',seed);
    stream.Substream = firm_index;
    RandStream.setGlobalStream(stream);

    [bsadfs,cvs,detection,breakdown] = psy_bubbles_detection(p,cvm,cvq,lag_max,lag_sel,mbd);

    task = struct();
    task.BSADFS = bsadfs;
    task.CVS = cvs;
    task.Detection = detection;
    task.Breakdowns = reshape(breakdown,[],6);

end

function result = finalize(ds,results)

    t = ds.T;
    n = ds.N;

    result = struct();
    result.BSADFS = NaN(t,n);
    result.CVS = NaN(t,n);
    result.BUB = NaN(t,n);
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
        result.Breakdowns{i} = task.Breakdowns;
    end

    result.BubbleCapitalization = sum(result.BUB .* ds.Capitalizations,2,'omitnan');
    result.BubbleCapitalizationFraction = result.BubbleCapitalization ./ sum(ds.Capitalizations,2,'omitnan');
    result.ObservationIndices = ds.ObservationIndices;

end
