% Executes Cross Entropy Measures using the canonical dataset and configuration.
%
% [INPUT]
% dataset = A canonical dataset returned by load_dataset.
% configuration = A canonical configuration returned by load_configuration.
% pool = The process-based parallel pool, or [] in serial mode.
%
% [OUTPUT]
% result = A structure containing intermediate and final Cross Entropy calculations.
% stopped = A boolean indicating whether execution was cancelled.
%
% [NOTES]
% The legacy portfolio ranking, probability weighting and rolling windows are retained.
% Reduced portfolios contain six ranked components, not fixed entity identities.
% Execution metadata is assigned centrally.

function [result,stopped] = run_cross_entropy(dataset,configuration,pool)

    arguments
        dataset
        configuration
        pool
    end

    settings = configuration.Measures.CrossEntropy;
    execution = configuration.Execution;
    [ds,task_arguments] = prepare_execution(dataset,settings);

    result = [];
    [bar,cleanup_bar] = open_family_progress(execution.ShowProgress,'Calculating cross-entropy measures...'); %#ok<ASGLU>
    [task_results,stopped] = execute_family_tasks(@compute_task,task_arguments,execution.Mode,pool,bar,[0 1]);

    if (stopped)
        return;
    end

    stopped = update_family_progress(bar,1,'Finalizing cross-entropy measures...');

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
    bw = settings.WindowLength;

    if (~isfield(dataset,'CDS') || t <= bw)
        error('SystemicRisk:InvalidCrossEntropyDataset','Cross Entropy requires CDS spreads and more observations than its rolling window length.');
    end

    r = dataset.Returns;
    cds = dataset.CDS;
    cp = [];
    lb = [];

    if (isfield(dataset,'Capitalizations'))
        cp = dataset.Capitalizations;
    end

    if (isfield(dataset,'Liabilities'))
        lb = dataset.Liabilities;
    end

    if (settings.EntityType == "groups")
        if (~isfield(dataset,'Groups') || numel(dataset.Groups.Names) < 2)
            error('SystemicRisk:InvalidCrossEntropyDataset','Grouped Cross Entropy requires at least two defined groups.');
        end

        membership = dataset.Groups.Membership;
        r = aggregate_groups(r,membership,false);
        cds = aggregate_groups(cds,membership,false);
        cp = aggregate_groups(cp,membership,true);
        lb = aggregate_groups(lb,membership,true);
        n = numel(dataset.Groups.Names);
    end

    % Preserve the legacy CDS-to-PoD transformation. Out-of-domain probabilities
    % are not silently clipped; endpoint probabilities are handled per window.
    pods = cds ./ settings.RecoveryRate;

    if (any(pods(~isnan(pods)) < 0 | pods(~isnan(pods)) > 1 | ~isfinite(pods(~isnan(pods)))))
        error('SystemicRisk:InvalidCrossEntropyDataset','The legacy CDS/recovery-rate transformation must produce probabilities in [0,1].');
    end

    observation_indices = extract_rolling_windows((1:t).',bw);

    if (n <= 10)
        portfolios = {repmat(1:n,t,1)};
        nc = n;
    else
        nc = 6;
        rankings = cell(2,1);
        rankings{1} = cds;
        rw = extract_rolling_windows(r,bw);
        rankings{2} = NaN(t,n);

        for i = 1:t
            rankings{2}(i,:) = var(rw{i},0,1);
        end

        if (~isempty(cp))
            rankings{end+1,1} = cp;
        end

        if (~isempty(lb))
            rankings{end+1,1} = lb;
        end

        portfolios = cell(numel(rankings),1);

        for j = 1:numel(rankings)
            portfolios{j} = rank_portfolio(rankings{j},nc);
        end
    end

    pw = 'W';
    md = 'N';

    if (settings.ProbabilityWeighting == "equal")
        pw = 'A';
    end

    if (settings.Distribution == "student_t")
        md = 'T';
    end

    task_arguments = cell(t,numel(portfolios));

    for j = 1:numel(portfolios)
        indices = portfolios{j};
        portfolio_r = NaN(t,nc);
        portfolio_pods = NaN(t,nc);

        for i = 1:t
            if (all(isfinite(indices(i,:))))
                portfolio_r(i,:) = r(i,indices(i,:));
                portfolio_pods(i,:) = pods(i,indices(i,:));
            end
        end

        for i = 1:t
            rows = observation_indices{i};
            task_arguments{i,j} = {portfolio_r(rows,:),portfolio_pods(rows,:),pw,md};
        end
    end

    ds = struct();
    ds.T = t;
    ds.NC = nc;
    ds.PortfolioMembership = portfolios;
    ds.ObservationIndices = observation_indices(:);

end

%% PROCESS

function values = aggregate_groups(data,membership,sum_values)

    values = [];

    if (isempty(data))
        return;
    end

    values = NaN(size(data,1),max(membership));

    for i = 1:size(values,2)
        members = data(:,membership == i);

        if (sum_values)
            values(:,i) = sum(members,2,'omitnan');
            values(all(isnan(members),2),i) = NaN;
        else
            values(:,i) = mean(members,2,'omitnan');
        end
    end

end

function portfolio = rank_portfolio(values,nc)

    portfolio = NaN(size(values,1),nc);
    nch = nc / 2;

    for i = 1:size(values,1)
        [ranked,indices] = sort(values(i,:),'ascend');
        indices(~isfinite(ranked)) = [];

        if (numel(indices) >= nc)
            portfolio(i,:) = [fliplr(indices(end-nch+1:end)) fliplr(indices(1:nch))];
        end
    end

end

function task = compute_task(r,pods,pw,md)

    n = size(r,2);
    task = struct('JPoD',NaN,'FSI',NaN,'PCE',NaN,'DiDe',NaN(n),'SI',NaN(1,n),'SV',NaN(1,n),'CoJPoDs',NaN(1,n));
    active = all(isfinite(r) & isfinite(pods),1) & std(r,0,1) > 0;

    if (strcmp(pw,'A'))
        probabilities = mean(pods,1);
    else
        t = size(pods,1);
        w = fliplr(((1 - 0.98) / (1 - 0.98^t)) .* (0.98 .^ (0:1:t-1))).';
        probabilities = sum(pods .* w,1);
    end

    % CIMDO needs at least two nondegenerate series and interior probabilities.
    active = active & probabilities > 0 & probabilities < 1;

    if (nnz(active) < 2)
        return;
    end

    active_returns = r(:,active);

    if (rank(active_returns - mean(active_returns,1)) < nnz(active))
        return;
    end

    [g,p] = cimdo(active_returns,probabilities(active).',md);

    if (any(~isfinite(p)))
        return;
    end

    % Compute on the active universe, then map results to the original slots.
    [jpod,fsi,pce,dide,si,sv,cojpods] = cross_entropy_metrics(probabilities(active).',g,p);
    task.JPoD = jpod;
    task.FSI = fsi;
    task.PCE = pce;
    task.DiDe(active,active) = dide;
    task.SI(active) = si(:).';
    task.SV(active) = sv(:).';
    task.CoJPoDs(active) = cojpods(:).';

end

function result = finalize(ds,results)

    t = ds.T;
    nc = ds.NC;
    result = struct();
    result.JPoD = mean(cellfun(@(x)x.JPoD,results),2,'omitnan');
    result.FSI = mean(cellfun(@(x)x.FSI,results),2,'omitnan');
    result.PCE = mean(cellfun(@(x)x.PCE,results),2,'omitnan');
    result.DiDe = cell(t,1);
    result.SI = NaN(t,nc);
    result.SV = NaN(t,nc);
    result.CoJPoDs = NaN(t,nc);

    for i = 1:t
        tasks = results(i,:);
        dide = cellfun(@(x)x.DiDe,tasks,'UniformOutput',false);
        si = cellfun(@(x)x.SI,tasks,'UniformOutput',false);
        sv = cellfun(@(x)x.SV,tasks,'UniformOutput',false);
        cojpods = cellfun(@(x)x.CoJPoDs,tasks,'UniformOutput',false);

        result.DiDe{i} = mean(cat(3,dide{:}),3);
        result.SI(i,:) = mean(cat(3,si{:}),3);
        result.SV(i,:) = mean(cat(3,sv{:}),3);
        result.CoJPoDs(i,:) = mean(cat(3,cojpods{:}),3);
    end

    % Preserve the legacy missing-value policy for matrix aggregates.
    result.AverageDiDe = sum(cat(3,result.DiDe{:}),3) ./ numel(result.DiDe);
    result.SI = normalize_series(result.SI);
    result.SV = normalize_series(result.SV);
    result.PortfolioMembership = ds.PortfolioMembership;
    result.ObservationIndices = ds.ObservationIndices;

end

function data = normalize_series(data)

    minimum = min(data(:),[],'omitnan');
    maximum = max(data(:),[],'omitnan');
    data = (data - minimum) ./ (maximum - minimum);

end
