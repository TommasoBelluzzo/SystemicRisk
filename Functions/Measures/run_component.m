% Executes component measures using the given dataset and configuration.
%
% [INPUT]
% dataset = A structure representing the dataset.
% configuration = A structure representing the configuration.
% pool = The process-based parallel pool, or [] in serial mode.
%
% [OUTPUT]
% result = A structure representing the execution output.
% stopped = A boolean indicating whether execution was cancelled.

function [result,stopped] = run_component(dataset,configuration,pool)

    arguments
        dataset
        configuration
        pool
    end

    settings = configuration.Measures.Component;
    execution = configuration.Execution;
    [ds,task_arguments] = prepare_execution(dataset,settings,execution);

    result = [];
    [bar,cleanup_bar] = open_family_progress(execution.ShowProgress,'Calculating component measures...'); %#ok<ASGLU>
    [task_results,stopped] = execute_family_tasks(@compute_task,task_arguments,execution.Mode,pool,bar,[0 1]);

    if (stopped)
        return;
    end

    stopped = update_family_progress(bar,1,'Finalizing component measures...');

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

    ds = prepare_dataset(dataset,settings);
    ds = initialize(ds,settings.WindowLength,settings.CATFINConfidenceLevel,...
        settings.CATFINDecayFactor,settings.CATFINGPDThreshold,settings.AbsorptionFraction);

    t = ds.T;
    windows_rf = extract_rolling_windows(ds.Returns,ds.BW);
    windows_rp = extract_rolling_windows(ds.CATFINReturns,ds.BW);

    ds.PCAObservationIndices = extract_rolling_windows((1:t).',ds.BW);
    ds.PCAFirmIndices = cell(t,1);
    task_arguments = cell(t,1);

    for i = 1:t
        if (~isempty(windows_rf{i}))
            ds.PCAFirmIndices{i} = find(~any(isnan(windows_rf{i}),1));
        end

        task_arguments{i} = {windows_rf{i},windows_rp{i},ds.A,ds.G,ds.U,ds.F,execution.RandomSeed,i};
    end

end

function ds = prepare_dataset(dataset,~)

    [t,n] = size(dataset.Returns);


    ds = dataset;
    ds.N = n;
    ds.T = t;
    ds.ElapsedDays = days(dataset.Dates - dataset.Dates(1));

end

%% PROCESS

function ds = initialize(ds,bw,k,g,u,f)

    n = ds.N;
    t = ds.T;

    r = ds.Returns;
    rw = 1 ./ (repmat(n,t,1) - sum(isnan(r),2));
    rp = sum(r .* repmat(rw,1,n),2,'omitnan');

    ds.A = 1 - k;
    ds.BW = bw;
    ds.G = g;
    ds.U = u;
    ds.F = f;

    ds.CATFINReturns = rp;

    ds.CATFINVaRs = NaN(t,4);
    ds.CATFINFirstCoefficients = NaN(1,4);
    ds.CATFINFirstExplained = NaN;

    ds.Indicators = NaN(t,4);

    ds.PCACoefficients = cell(t,1);
    ds.PCAExplained = cell(t,1);
    ds.PCAScores = cell(t,1);

    ds.PCACoefficientsOverall = NaN(n,n);
    ds.PCAExplainedOverall = NaN(n,1);
    ds.PCAScoresOverall = NaN(t,n);

end

function window_results = compute_task(rf,rp,a,g,u,f,seed,window_index)

    window_results = [];

    if (isempty(rf))
        return;
    end

    cleanup_rng = initialize_random_stream('Threefry',seed,window_index); %#ok<NASGU>

    window_results = struct();

    window_results.CATFINVaRs = NaN(1,4);

    if (numel(rp) <= window_index)
        [var_np,var_gpd,var_gev,var_sged] = catfin(rp,a,g,u);
        window_results.CATFINVaRs = -1 .* [var_np var_gpd var_gev var_sged];
    end

    [ar,cs,ti] = component_metrics(rf,f);
    window_results.AbsorptionRatio = ar;
    window_results.CorrelationSurprise = cs;
    window_results.TurbulenceIndex = ti;

    [coefficients,scores,explained] = pca_shorthand(rf,true);
    window_results.PCACoefficients = coefficients;
    window_results.PCAExplained = explained;
    window_results.PCAScores = scores;

end

function result = finalize(ds,results)

    t = ds.T;

    for i = 1:t
        result = results{i};

        if (isempty(result))
            continue;
        end

        ds.CATFINVaRs(i,:) = result.CATFINVaRs;

        ds.Indicators(i,[1 3 4]) = [result.AbsorptionRatio result.CorrelationSurprise result.TurbulenceIndex];

        ds.PCACoefficients{i} = result.PCACoefficients;
        ds.PCAExplained{i} = result.PCAExplained;
        ds.PCAScores{i} = result.PCAScores;
    end

    % Retain the SGED reconstruction policy only where CATFIN windows are available.
    available = isfinite(ds.CATFINVaRs(:,1));
    ds.CATFINVaRs(available,4) = sanitize_data(ds.CATFINVaRs(available,4),ds.ElapsedDays(available),[],[]);

    % Do not discard a tail estimator merely because its expanding windows are incomplete.
    indices = find(any(isfinite(ds.CATFINVaRs),1));
    complete = all(isfinite(ds.CATFINVaRs(:,indices)),2);

    if (numel(indices) < 2 || nnz(complete) < 2)
        error('SystemicRisk:InvalidComponentResult','Insufficient complete CATFIN estimates for principal component analysis.');
    end

    [coefficients,scores,explained] = pca_shorthand(ds.CATFINVaRs(complete,indices),true);
    ds.CATFINFirstCoefficients = coefficients(:,1).';
    ds.CATFINFirstExplained = explained(1);

    ds.Indicators(:,1) = sanitize_data(ds.Indicators(:,1),ds.ElapsedDays,[],[0 1]);
    ds.Indicators(complete,2) = scores(:,1);

    r = ds.Returns;
    nan_indices = isnan(r);
    r_m = repmat(mean(r,1,'omitnan'),size(r,1),1);
    r(nan_indices) = r_m(nan_indices);

    [coefficients,scores,explained] = pca_shorthand(r,true);
    ds.PCACoefficientsOverall = coefficients;
    ds.PCAExplainedOverall = explained;
    ds.PCAScoresOverall = scores;

    result = struct();
    result.TailProbability = ds.A;
    result.AbsorptionRatio = ds.Indicators(:,1);
    result.CATFIN = ds.Indicators(:,2);
    result.CorrelationSurprise = ds.Indicators(:,3);
    result.TurbulenceIndex = ds.Indicators(:,4);
    result.CATFINReturns = ds.CATFINReturns;
    result.CATFINVaRs = ds.CATFINVaRs;
    result.CATFINFirstCoefficients = ds.CATFINFirstCoefficients;
    result.CATFINFirstExplained = ds.CATFINFirstExplained;
    result.CATFINPCAIndices = indices;
    result.PCACoefficients = ds.PCACoefficients;
    result.PCAExplained = ds.PCAExplained;
    result.PCAScores = ds.PCAScores;
    result.PCAObservationIndices = ds.PCAObservationIndices;
    result.PCAFirmIndices = ds.PCAFirmIndices;
    result.PCACoefficientsOverall = ds.PCACoefficientsOverall;
    result.PCAExplainedOverall = ds.PCAExplainedOverall;
    result.PCAScoresOverall = ds.PCAScoresOverall;


end
