% Executes cross-sectional measures using the given dataset and configuration.
%
% [INPUT]
% dataset = A structure representing the dataset.
% configuration = A structure representing the configuration.
% pool = The process-based parallel pool, or [] in serial mode.
%
% [OUTPUT]
% result = A structure representing the execution output.
% stopped = A boolean indicating whether execution was cancelled.

function [result,stopped] = run_cross_sectional(dataset,configuration,pool)

    arguments
        dataset
        configuration
        pool
    end

    settings = configuration.Measures.CrossSectional;
    execution = configuration.Execution;
    [ds,task_arguments] = prepare_execution(dataset,settings);

    result = [];
    [bar,cleanup_bar] = open_family_progress(execution.ShowProgress,'Calculating cross-sectional measures...'); %#ok<ASGLU>
    [task_results,stopped] = execute_family_tasks(@compute_task,task_arguments,execution.Mode,pool,bar,[0 1]);

    if (stopped)
        return;
    end

    stopped = update_family_progress(bar,1,'Finalizing cross-sectional measures...');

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


    dates = dataset.Dates;
    offsets = get_distress_offsets(dataset.Dates,dataset.DefaultDates);
    lb = dataset.Liabilities;
    lbr = forward_roll_data(lb,dates,settings.LiabilityRollMonths);

    if (isfield(dataset,'SeparateAccounts'))
        sa = dataset.SeparateAccounts;
        lb = lb - ((1 - settings.SeparateAccountsFraction) .* sa);
        sar = forward_roll_data(sa,dates,settings.LiabilityRollMonths);
        lbr = lbr - ((1 - settings.SeparateAccountsFraction) .* sar);
    end

    sample_lengths = repmat(t,1,n);
    present = ~isnan(offsets);
    sample_lengths(present) = offsets(present) - 1;

    for i = find(present(:)).'
        lbr(offsets(i):end,i) = NaN;
    end

    sv = [];

    if (isfield(dataset,'StateVariables'))
        sv = dataset.StateVariables;
    end

    ds = struct();
    ds.T = t;
    ds.N = n;
    ds.TargetLiabilities = lb;
    ds.TargetLiabilitiesRolled = lbr;
    ds.Capitalizations = dataset.Capitalizations;
    ds.ObservationIndices = cell(n,1);
    task_arguments = cell(n,1);
    a = round(1 - settings.ConfidenceLevel,15);

    for i = 1:n
        len = sample_lengths(i);


        indices = (1:len).';
        r_i = [dataset.IndexReturns(indices) dataset.Returns(indices,i)];
        cp_i = dataset.Capitalizations(indices,i);
        lb_i = lb(indices,i);
        lbr_i = lbr(indices,i);
        sv_i = [];

        if (~isempty(sv))
            sv_i = sv(indices,:);
        end




        ds.ObservationIndices{i} = indices;
        task_arguments{i} = {r_i,cp_i,lb_i,lbr_i,sv_i,a,settings.MarketDecline,settings.CapitalAdequacyRatio,settings.DCCQ,settings.DCCP,settings.ARCHQ,settings.GARCHP,settings.CAViaRShock};
    end

end

%% PROCESS

function task = compute_task(r,cp,lb,lbr,sv,a,d,car,dcc_q,dcc_p,arch_q,garch_p,caviar_shock)

    [beta,var,es,covar,dcovar,mes,ses,srisk] = cross_sectional_metrics(r,cp,lb,lbr,sv,a,d,car,dcc_q,dcc_p,arch_q,garch_p);
    [caviar,~,ir_fm,ir_mf] = bivariate_caviar(r,a,caviar_shock);

    task = struct();
    task.Beta = beta;
    task.VaR = var;
    task.ES = es;
    task.CAViaR = caviar;
    task.CoVaR = covar;
    task.DeltaCoVaR = dcovar;
    task.MES = mes;
    task.SES = ses;
    task.SRISK = srisk;
    task.CAViaRIRFM = ir_fm;
    task.CAViaRIRMF = ir_mf;

end

function result = finalize(ds,results)

    t = ds.T;
    n = ds.N;
    measures = {'Beta','VaR','ES','CAViaR','CoVaR','DeltaCoVaR','MES','SES','SRISK'};
    result = struct();
    result.TargetLiabilities = ds.TargetLiabilities;
    result.TargetLiabilitiesRolled = ds.TargetLiabilitiesRolled;
    result.CAViaRIRFM = cell(n,1);
    result.CAViaRIRMF = cell(n,1);

    for j = 1:numel(measures)
        result.(measures{j}) = NaN(t,n);
    end

    for i = 1:n
        indices = ds.ObservationIndices{i};
        task = results{i};

        for j = 1:numel(measures)
            field = measures{j};
            result.(field)(indices,i) = task.(field);
        end

        result.CAViaRIRFM{i} = task.CAViaRIRFM;
        result.CAViaRIRMF{i} = task.CAViaRIRMF;
    end

    values = cell(numel(measures),1);

    for j = 1:numel(measures)
        field = measures{j};
        values{j} = result.(field);
        weights = ds.Capitalizations;
        weights(~isfinite(weights) | weights <= 0 | ~isfinite(values{j})) = 0;
        total = sum(weights,2);
        weights = weights ./ repmat(total,1,n);
        average = sum(values{j} .* weights,2,'omitnan');
        average(total == 0) = NaN;
        result.(['Average' field]) = average;
    end

    [rc,rs] = kendall_rankings(values);
    result.RankingConcordance = rc;
    result.RankingStability = rs;
    result.ObservationIndices = ds.ObservationIndices;

end
