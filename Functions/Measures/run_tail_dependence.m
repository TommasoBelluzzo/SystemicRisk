% Executes Tail Dependence Measures using the canonical dataset and configuration.
%
% [INPUT]
% dataset = A canonical dataset returned by load_dataset.
% configuration = A canonical configuration returned by load_configuration.
% pool = The process-based parallel pool, or [] in serial mode.
%
% [OUTPUT]
% result = A structure containing final Tail Dependence calculations.
% stopped = A boolean indicating whether execution was cancelled.
%
% [NOTES]
% Pairwise asymptotic dependence and firm-level FRM tasks use the shared executor.
% The legacy lower-tail estimator, effective bandwidth expansion and FRM aggregation
% are retained.
% Execution metadata is assigned centrally.

function [result,stopped] = run_tail_dependence(dataset,configuration,pool)

    arguments
        dataset
        configuration
        pool
    end

    settings = configuration.Measures.TailDependence;
    execution = configuration.Execution;
    [ds,pair_arguments,frm_arguments] = prepare_execution(dataset,settings,execution);

    result = [];
    [bar,cleanup_bar] = open_family_progress(execution.ShowProgress,'Calculating tail dependence measures (step 1 of 2)...'); %#ok<ASGLU>
    [pair_results,stopped] = execute_family_tasks(@compute_pair_task,pair_arguments,execution.Mode,pool,bar,[0 0.1]);

    if (stopped)
        return;
    end

    [achi,adr] = finalize_dependence(ds,pair_results);
    clear pair_results pair_arguments;
    stopped = update_family_progress(bar,0.1,'Calculating tail dependence measures (step 2 of 2)...');

    if (stopped)
        return;
    end

    [frm_results,stopped] = execute_family_tasks(@compute_frm_task,frm_arguments,execution.Mode,pool,bar,[0.1 1]);

    if (stopped)
        return;
    end

    stopped = update_family_progress(bar,1,'Finalizing tail dependence measures...');

    if (stopped)
        return;
    end

    assembled = finalize(ds,achi,adr,frm_results);
    stopped = update_family_progress(bar);

    if (stopped)
        return;
    end

    result = assembled;

end

function [ds,pair_arguments,frm_arguments] = prepare_execution(dataset,settings,execution)

    [t,n] = size(dataset.Returns);
    bw = settings.WindowLength;

    % The legacy dependence estimator expands the bandwidth by at least two.
    % Its rolling-window loop requires the expanded bandwidth to be below T.
    if (t <= 2 * bw)
        error('SystemicRisk:InvalidTailDependenceDataset','The legacy Tail Dependence runner requires more than twice the configured window length in observations.');
    end

    offsets = get_distress_offsets(dataset.Dates,dataset.DefaultDates);
    returns = dataset.Returns;

    if (any(sum(isnan(returns),1) > round(t * 0.70,0)))
        error('SystemicRisk:InvalidTailDependenceDataset','Tail Dependence requires no more than 70%% missing observations in each return series.');
    end

    sample_lengths = repmat(t,1,n);
    present = ~isnan(offsets);
    sample_lengths(present) = offsets(present) - 1;

    if (any(sample_lengths <= bw))
        error('SystemicRisk:InvalidTailDependenceDataset','Each firm must have more pre-default observations than the configured FRM window length.');
    end

    vars = returns;

    if (isfield(dataset,'StateVariables'))
        vars = [vars dataset.StateVariables];
    end

    pairs = nchoosek(1:n,2);
    pair_arguments = cell(size(pairs,1),1);

    for i = 1:size(pairs,1)
        pair_arguments{i} = {returns(:,pairs(i,:)),bw,settings.TailFraction,settings.InitialSamplePenalty};
    end

    frm_arguments = cell(n,1);

    for i = 1:n
        offset = sample_lengths(i);
        y = vars(1:offset,i);
        x = vars(1:offset,[1:i-1 i+1:end]);

        frm_arguments{i} = {t,y,x,bw,settings.FRMQuantile,settings.FRMMaxSteps,execution.RandomSeed,i};
    end

    ds = struct();
    ds.T = t;
    ds.N = n;
    ds.Pairs = pairs;
    % Equivalent to the legacy bandwidth expansion for T > 2 * BW.
    ds.EffectiveTailWindowLength = bw * max(2,ceil((0.3 * t) / bw));

end

%% PROCESS

function values = compute_pair_task(returns,bw,f,pt)

    chi = asymptotic_tail_dependence(returns,'L',bw,f,pt);
    values = reshape(chi(1,2,:),[],1);

end

function [achi,adr] = finalize_dependence(ds,results)

    chi = repmat(eye(ds.N),1,1,ds.T);

    for k = 1:size(ds.Pairs,1)
        i = ds.Pairs(k,1);
        j = ds.Pairs(k,2);
        values = reshape(results{k},1,1,[]);
        chi(i,j,:) = values;
        chi(j,i,:) = values;
    end

    [achi,adr] = chi_metrics(chi);

end

function window_results = compute_frm_task(t,y,x,bw,a,ms,seed,firm_index)

    % Independent per-firm substreams preserve scheduling-independent perturbations.
    previous_stream = RandStream.getGlobalStream();
    cleanup_stream = onCleanup(@()RandStream.setGlobalStream(previous_stream));
    stream = RandStream('Threefry','Seed',seed);
    stream.Substream = firm_index;
    RandStream.setGlobalStream(stream);

    windows_y = extract_rolling_windows(y,bw);
    windows_x = extract_rolling_windows(x,bw);

    lambda = NaN(t,1);

    for i = 1:numel(y)
        y_i = windows_y{i};

        x_i = windows_x{i};
        x_i(isnan(x_i)) = 0;

        [~,lambda_t] = lasso_quantile_regression(y_i,x_i,a,ms);
        lambda(i) = abs(lambda_t);
    end

    window_results = struct();
    window_results.Lambda = lambda;

end

function result = finalize(ds,achi,adr,results)

    result = struct();
    result.AverageChi = achi;
    result.AsymptoticDependenceRate = adr;
    result.FRMLambdas = NaN(ds.T,ds.N);

    for i = 1:ds.N
        task = results{i};
        result.FRMLambdas(:,i) = task.Lambda;
    end

    result.FinancialRiskMeter = mean(result.FRMLambdas,2,'omitnan');
    result.EffectiveTailWindowLength = ds.EffectiveTailWindowLength;

end
