% Executes Component Measures using the canonical dataset and configuration.
%
% [INPUT]
% dataset = A canonical dataset returned by load_dataset.
% configuration = A canonical configuration returned by load_configuration.
% pool = The process-based parallel pool, or [] in serial mode.
%
% [OUTPUT]
% result = A structure containing intermediate and final Component calculations.
% stopped = A boolean indicating whether execution was cancelled.
%
% [NOTES]
% The legacy Component calculations and plotting logic are retained during framework migration.
% Derived legacy fields are confined to the local working copy.
% The result contains only family-specific outputs; execution metadata is assigned centrally.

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

    % The existing runner accesses three principal components per window.
    % CATFIN's existing GPD estimator also requires more than round(1/U) observations.
    for i = 1:t
        if (sum(all(isfinite(windows_rf{i}),1)) < 3 || numel(windows_rp{i}) <= round(1 / ds.U))
            error('SystemicRisk:InvalidComponentDataset','Component window %d has insufficient complete firm series or observations for the legacy estimators.',i);
        end
    end

    ds.PCAObservationIndices = extract_rolling_windows((1:t).',ds.BW);
    ds.PCAFirmIndices = cellfun(@(window)find(~any(isnan(window),1)),windows_rf,'UniformOutput',false);
    task_arguments = cell(t,1);

    for i = 1:t
        task_arguments{i} = {windows_rf{i},windows_rp{i},ds.A,ds.G,ds.U,ds.F,execution.RandomSeed,i};
    end

end

function ds = prepare_dataset(dataset,settings)

    [t,n] = size(dataset.Returns);

    if (t <= settings.WindowLength)
        error('SystemicRisk:InvalidComponentDataset','The legacy Component runner requires more observations than its rolling window length.');
    end

    ds = dataset;
    ds.N = n;
    ds.T = t;
    ds.DatesNum = datenum(dataset.Dates); %#ok<DATNM>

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

    % Independent per-window substreams make random perturbations independent
    % of worker scheduling and preserve the calling worker's stream.
    previous_stream = RandStream.getGlobalStream();
    cleanup_stream = onCleanup(@()RandStream.setGlobalStream(previous_stream));
    stream = RandStream('Threefry','Seed',seed);
    stream.Substream = window_index;
    RandStream.setGlobalStream(stream);

    window_results = struct();

    [var_np,var_gpd,var_gev,var_sged] = catfin(rp,a,g,u);
    window_results.CATFINVaRs = -1 .* [var_np var_gpd var_gev var_sged];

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

        ds.CATFINVaRs(i,:) = result.CATFINVaRs;

        ds.Indicators(i,[1 3 4]) = [result.AbsorptionRatio result.CorrelationSurprise result.TurbulenceIndex];

        ds.PCACoefficients{i} = result.PCACoefficients;
        ds.PCAExplained{i} = result.PCAExplained;
        ds.PCAScores{i} = result.PCAScores;
    end

    ds.CATFINVaRs(:,4) = sanitize_data(ds.CATFINVaRs(:,4),ds.DatesNum,[],[]);

    [coefficients,scores,explained] = pca_shorthand(ds.CATFINVaRs,false);
    ds.CATFINFirstCoefficients = coefficients(:,1).';
    ds.CATFINFirstExplained = explained(1);

    ds.Indicators(:,1) = sanitize_data(ds.Indicators(:,1),ds.DatesNum,[],[0 1]);
    ds.Indicators(:,2) = scores(:,1);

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
    result.CATFINPCAIndices = find(~any(isnan(ds.CATFINVaRs),1));
    result.PCACoefficients = ds.PCACoefficients;
    result.PCAExplained = ds.PCAExplained;
    result.PCAScores = ds.PCAScores;
    result.PCAObservationIndices = ds.PCAObservationIndices;
    result.PCAFirmIndices = ds.PCAFirmIndices;
    result.PCACoefficientsOverall = ds.PCACoefficientsOverall;
    result.PCAExplainedOverall = ds.PCAExplainedOverall;
    result.PCAScoresOverall = ds.PCAScoresOverall;


end
