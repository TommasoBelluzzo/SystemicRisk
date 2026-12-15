% Executes cross-entropy measures using the given dataset and configuration.
%
% [INPUT]
% dataset = A structure representing the dataset.
% configuration = A structure representing the configuration.
% pool = The process-based parallel pool, or [] in serial mode.
%
% [OUTPUT]
% result = A structure representing the execution output.
% stopped = A boolean indicating whether execution was cancelled.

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

    r = dataset.Returns;
    cds = dataset.CDS;

    if (isfield(dataset,'Capitalizations'))
        cp = dataset.Capitalizations;
    else
        cp = [];
    end

    if (isfield(dataset,'Liabilities'))
        lb = dataset.Liabilities;
    else
        lb = [];
    end

    if (settings.EntityType == "groups")
        membership = dataset.Groups.Membership;
        r = aggregate_groups(r,membership,false);
        cds = aggregate_groups(cds,membership,false);
        cp = aggregate_groups(cp,membership,true);
        lb = aggregate_groups(lb,membership,true);
        n = numel(dataset.Groups.Names);
    end

    pods = cds ./ settings.RecoveryRate;

    observation_indices = extract_rolling_windows((1:t).',settings.WindowLength);
    available = ~cellfun(@isempty,observation_indices);
    indices = find(available);
    pods_ref = NaN(settings.WindowLength,n);

    for i = indices(indices <= settings.WindowLength).'
        pods_ref(i,:) = mean(pods(observation_indices{i},:),1);
    end

    if (n <= settings.FullLimit)
        portfolios = {repmat(1:n,t,1)};
        nc = n;
    else
        nc = settings.ReducedSize;
        rankings = cell(2,1);
        rankings{1} = cds;
        rw = extract_rolling_windows(r,settings.WindowLength);
        rankings{2} = NaN(t,n);

        for i = indices.'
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

    task_arguments = cell(numel(indices),numel(portfolios));
    unavailable = {NaN(1,nc),NaN(1,nc),NaN(1,nc),pw,md,settings.DecayFactor};
    task_arguments(:) = {unavailable};

    for j = 1:numel(portfolios)
        membership = portfolios{j};
        membership(~available,:) = NaN;
        portfolios{j} = membership;

        for k = 1:numel(indices)
            i = indices(k);

            if (all(isfinite(membership(i,:))))
                rows = observation_indices{i};
                members = membership(i,:);
                task_arguments{k,j} = {r(rows,members),pods_ref(min(i,settings.WindowLength),members),pods(rows,members),pw,md,settings.DecayFactor};
            end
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

function task = compute_task(r,pods_ref,pods,pw,md,decay_factor)

    n = size(r,2);
    task = struct('JPoD',NaN,'FSI',NaN,'PCE',NaN,'DiDe',NaN(n),'SI',NaN(1,n),'SV',NaN(1,n),'CoJPoDs',NaN(1,n));
    active = pods_ref > 0 & pods_ref < 1 & all(isfinite(r) & isfinite(pods),1) & std(r,0,1) > 0;

    if (strcmp(pw,'A'))
        probabilities = mean(pods,1);
    else
        t = size(pods,1);
        w = fliplr(((1 - decay_factor) / (1 - decay_factor^t)) .* (decay_factor .^ (0:1:t-1))).';
        probabilities = sum(pods .* w,1);
    end

    active = active & probabilities > 0 & probabilities < 1;

    if (nnz(active) < 2)
        return;
    end

    active_returns = r(:,active);

    if (rank(active_returns - mean(active_returns,1)) < nnz(active))
        return;
    end

    [g,p] = cimdo(active_returns,pods_ref(active).',probabilities(active).',md);

    if (any(~isfinite(p)))
        return;
    end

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
    result.JPoD = NaN(t,1);
    result.FSI = NaN(t,1);
    result.PCE = NaN(t,1);
    result.DiDe = cell(t,1);
    result.SI = NaN(t,nc);
    result.SV = NaN(t,nc);
    result.CoJPoDs = NaN(t,nc);

    indices = find(~cellfun(@isempty,ds.ObservationIndices));
    result.JPoD(indices) = mean(cellfun(@(x)x.JPoD,results),2,'omitnan');
    result.FSI(indices) = mean(cellfun(@(x)x.FSI,results),2,'omitnan');
    result.PCE(indices) = mean(cellfun(@(x)x.PCE,results),2,'omitnan');

    for j = 1:numel(indices)
        i = indices(j);
        tasks = results(j,:);
        dide = cellfun(@(x)x.DiDe,tasks,'UniformOutput',false);
        si = cellfun(@(x)x.SI,tasks,'UniformOutput',false);
        sv = cellfun(@(x)x.SV,tasks,'UniformOutput',false);
        cojpods = cellfun(@(x)x.CoJPoDs,tasks,'UniformOutput',false);

        result.DiDe{i} = mean(cat(3,dide{:}),3,'omitnan');
        result.SI(i,:) = mean(cat(3,si{:}),3,'omitnan');
        result.SV(i,:) = mean(cat(3,sv{:}),3,'omitnan');
        result.CoJPoDs(i,:) = mean(cat(3,cojpods{:}),3,'omitnan');
    end

    result.AverageDiDe = mean(cat(3,result.DiDe{indices}),3,'omitnan');
    result.SI = normalize_series(result.SI);
    result.SV = normalize_series(result.SV);
    result.PortfolioMembership = {};

    if (numel(ds.PortfolioMembership) > 1)
        result.PortfolioMembership = ds.PortfolioMembership;
    end

    result.ObservationIndices = ds.ObservationIndices;

end

function data = normalize_series(data)

    % Preserve the common retrospective scale across dates and portfolio components.
    minimum = min(data(:),[],'omitnan');
    maximum = max(data(:),[],'omitnan');
    data = (data - minimum) ./ (maximum - minimum);

end
