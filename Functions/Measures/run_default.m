% Executes Default Measures using the canonical dataset and configuration.
%
% [INPUT]
% dataset = A canonical dataset returned by load_dataset.
% configuration = A canonical configuration returned by load_configuration.
% pool = The process-based parallel pool, or [] in serial mode.
%
% [OUTPUT]
% result = A structure containing intermediate and final Default calculations.
% stopped = A boolean indicating whether execution was cancelled.
%
% [NOTES]
% Firm-level calculations precede the dependent systemic rolling-window stage.
% Execution metadata is assigned centrally.

function [result,stopped] = run_default(dataset,configuration,pool)

    arguments
        dataset
        configuration
        pool
    end

    settings = configuration.Measures.Default;
    execution = configuration.Execution;
    [ds,task_arguments] = prepare_execution(dataset,settings);

    result = [];
    [bar,cleanup_bar] = open_family_progress(execution.ShowProgress,'Calculating default measures (step 1 of 2)...'); %#ok<ASGLU>
    [task_results,stopped] = execute_family_tasks(@compute_firm_task,task_arguments,execution.Mode,pool,bar,[0 0.1]);

    if (stopped)
        return;
    end

    stopped = update_family_progress(bar,0.1,'Finalizing default measures (step 1 of 2)...');

    if (stopped)
        return;
    end

    assembled = finalize_firms(ds,task_results);
    stopped = update_family_progress(bar,0.1,'Calculating default measures (step 2 of 2)...');

    if (stopped)
        return;
    end

    task_arguments = prepare_systemic_tasks(ds,assembled,settings,execution.RandomSeed);
    [task_results,stopped] = execute_family_tasks(@compute_systemic_task,task_arguments,execution.Mode,pool,bar,[0.1 1]);

    if (stopped)
        return;
    end

    stopped = update_family_progress(bar,1,'Finalizing default measures...');

    if (stopped)
        return;
    end

    assembled = finalize(ds,assembled,task_results);
    stopped = update_family_progress(bar);

    if (stopped)
        return;
    end

    result = assembled;

end

function [ds,task_arguments] = prepare_execution(dataset,settings)

    [t,n] = size(dataset.Returns);

    if (~all(isfield(dataset,{'Capitalizations','CDS','Liabilities','RiskFreeRate'})))
        error('SystemicRisk:InvalidDefaultDataset','Default requires capitalizations, CDS spreads, liabilities and risk-free rates.');
    end

    if (t <= settings.WindowLength)
        error('SystemicRisk:InvalidDefaultDataset','Default requires more observations than its rolling window length.');
    end

    lst = settings.LongShortLiabilitiesRatio;

    if (iscell(lst))
        lst = cell2mat(lst);
    end

    if (isscalar(lst))
        lst = repmat(lst,1,n);
    end

    if (numel(lst) ~= n || settings.SystematicFactors > n)
        error('SystemicRisk:InvalidDefaultDataset','The liabilities ratio must be scalar or contain one value per firm, and the number of factors must not exceed the number of firms.');
    end

    ds = struct();
    ds.T = t;
    ds.N = n;
    ds.BW = settings.WindowLength;
    ds.CAR = settings.CapitalAdequacyRatio;
    ds.OP = 'BSM';

    if (settings.OptionPricingModel == "gram_charlier")
        ds.OP = 'GC';
    end

    ds.ST = 1 ./ (1 + lst);
    ds.DT = max(0.5,0.7 - (0.3 .* (1 ./ lst)));
    ds.DatesNum = datenum(dataset.Dates); %#ok<DATNM>
    ds.RiskFreeRate = max(0,dataset.RiskFreeRate);
    ds.Capitalizations = dataset.Capitalizations;
    ds.Liabilities = dataset.Liabilities;
    ds.CDS = dataset.CDS;
    ds.Returns = dataset.Returns;
    ds.Defaults = get_distress_offsets(dataset.Dates,dataset.DefaultDates);
    ds.Insolvencies = NaN(1,n);

    if (isfield(dataset,'InsolvencyDates'))
        ds.Insolvencies = get_distress_offsets(dataset.Dates,dataset.InsolvencyDates);
    end

    default_lengths = repmat(t,1,n);
    insolvency_lengths = repmat(t,1,n);
    present = ~isnan(ds.Defaults);
    default_lengths(present) = ds.Defaults(present) - 1;
    present = ~isnan(ds.Insolvencies);
    insolvency_lengths(present) = ds.Insolvencies(present) - 1;
    scca_lengths = min(default_lengths,insolvency_lengths);
    ds.FirmObservationIndices = cell(n,1);
    ds.SCCAObservationIndices = cell(n,1);
    ds.ObservationIndices = extract_rolling_windows((1:t).',ds.BW);
    q = [(0.900:0.025:0.975) 0.99];
    ds.SCCAQuantiles = q(q >= settings.SCCAConfidenceLevel);
    task_arguments = cell(n,1);

    for i = 1:n
        len = default_lengths(i);
        len_scca = scca_lengths(i);

        firm_data = [ds.Capitalizations(:,i) ds.CDS(:,i) ds.Liabilities(:,i)];

        ds.FirmObservationIndices{i} = (1:len).';
        ds.SCCAObservationIndices{i} = (1:len_scca).';
        task_arguments{i} = {firm_data,[len len_scca],ds.RiskFreeRate,ds.ST(i),ds.DT(i),ds.CAR,ds.OP};
    end

end

%% PROCESS

function window_results = compute_firm_task(firm_data,offsets,r,st,dt,car,op)

    offset1 = offsets(1);
    cp_o = max(1e-6,firm_data(1:offset1,1));
    lb_o = max(1e-6,firm_data(1:offset1,3));
    db_o = (lb_o .* st) + (dt .* (lb_o .* (1 - st)));
    r_o = r(1:offset1);

    [va,vap] = kmv_structural(cp_o,db_o,r_o,1,op);
    [d2d,d2c] = default_metrics(va,vap(1),db_o,r_o,1,car);

    offset2 = offsets(2);
    cp_o = max(1e-6,firm_data(1:offset2,1));
    lb_o = max(1e-6,firm_data(1:offset2,3));
    db_o = (lb_o .* st) + (dt .* (lb_o .* (1 - st)));
    r_o = r(1:offset2);
    cds_o = firm_data(1:offset2,2);

    [va,vap] = kmv_structural(cp_o,db_o,r_o,1,op);
    [el,cl,a] = contingent_claims_analysis(va,vap,cds_o,db_o,r_o,1);

    window_results = struct();
    window_results.Offset1 = offset1;
    window_results.Offset2 = offset2;
    window_results.D2D = d2d;
    window_results.D2C = d2c;
    window_results.SCCAAlphas = a;
    window_results.SCCAEL = el;
    window_results.SCCACL = cl;

end

function result = finalize_firms(ds,results)

    t = ds.T;
    n = ds.N;
    result = struct();
    result.ST = ds.ST;
    result.DT = ds.DT;
    result.D2D = NaN(t,n);
    result.D2C = NaN(t,n);
    result.SCCAAlphas = NaN(t,n);
    result.SCCAEL = NaN(t,n);
    result.SCCACL = NaN(t,n);

    for i = 1:n
        task = results{i};
        result.D2D(1:task.Offset1,i) = task.D2D;
        result.D2C(1:task.Offset1,i) = task.D2C;
        result.SCCAAlphas(1:task.Offset2,i) = task.SCCAAlphas;
        result.SCCAEL(1:task.Offset2,i) = task.SCCAEL;
        result.SCCACL(1:task.Offset2,i) = task.SCCACL;
    end

    cp = ds.Capitalizations;
    total = sum(cp,2,'omitnan');
    weights = cp ./ total;
    result.AverageD2D = sum(result.D2D .* weights,2,'omitnan');
    result.AverageD2C = sum(result.D2C .* weights,2,'omitnan');
    result.AverageD2D(total == 0) = NaN;
    result.AverageD2C(total == 0) = NaN;

    % Preserve the legacy aggregate balance sheet for portfolio KMV.
    cp = max(1e-6,sum(cp,2,'omitnan'));
    lb = ds.Liabilities;
    lbs = lb .* ds.ST;
    lbl = ds.DT .* (lb .* (1 - ds.ST));
    db = max(1e-6,sum(lbs + lbl,2,'omitnan'));
    r = ds.RiskFreeRate;
    [va,vap] = kmv_structural(cp,db,r,1,ds.OP);
    [result.PortfolioD2D,result.PortfolioD2C] = default_metrics(va,vap(1),db,r,1,ds.CAR);
    [result.RankingConcordance,result.RankingStability] = kendall_rankings({result.D2D,result.D2C,result.SCCAEL,result.SCCACL});

end

function task_arguments = prepare_systemic_tasks(ds,result,settings,seed)

    r = distress_data(ds.Returns,ds.Insolvencies);
    cds = distress_data(ds.CDS,ds.Insolvencies);
    lb = distress_data(ds.Liabilities,ds.Insolvencies);
    cl = result.SCCACL;
    cl(isnan(cl)) = 0;
    task_arguments = cell(ds.T,1);

    for i = 1:ds.T
        indices = ds.ObservationIndices{i};
        task_arguments{i} = {r(indices,:),cds(i,:),lb(i,:),settings.SystematicFactors,settings.LossGivenDefault,settings.ImportanceSamplingThreshold,settings.SimulationSamples,settings.SimulationIterations,settings.MinimumUniqueness,cl(indices,:),settings.SCCAConfidenceLevel,numel(ds.SCCAQuantiles),seed,i};
    end

end

function task = compute_systemic_task(r,cds,lb,f,lgd,l,c,it,minimum_uniqueness,cl,k,nq,seed,window_index)

    previous_stream = RandStream.getGlobalStream();
    cleanup_stream = onCleanup(@()RandStream.setGlobalStream(previous_stream));
    stream = RandStream('Threefry','Seed',seed);
    stream.Substream = window_index;
    RandStream.setGlobalStream(stream);

    task = struct();
    task.DIP = NaN;
    task.SCCAJVaRs = NaN(1,nq);
    task.SCCAJES = NaN;

    % Pass only eligible firms to DIP, since its input parser rejects NaN CDS
    % and liabilities before its internal missing-entity filter runs.
    active = all(isfinite(r),1) & (std(r,0,1) > 0) & isfinite(cds) & isfinite(lb);

    if (nnz(active) >= 2 && sum(lb(active)) > 0)
        task.DIP = distress_insurance_premium(r(:,active),cds(active),lb(active),f,lgd,l,c,it,minimum_uniqueness);
    end

    % An identically zero loss series has no tail risk and cannot be fitted
    % by the legacy GEV routine. Preserve zero loss when all columns are zero.
    cl = cl(:,any(cl ~= 0,1));

    if (isempty(cl))
        task.SCCAJVaRs = zeros(1,nq);
        task.SCCAJES = 0;
    elseif (all(isfinite(cl),'all') && all(std(cl,0,1) > 0))
        [task.SCCAJVaRs,task.SCCAJES] = mgev_joint_risk_metrics(cl,k);
    end

end

function result = finalize(ds,result,results)

    t = ds.T;
    result.DIP = NaN(t,1);
    result.SCCAJES = NaN(t,1);
    result.SCCAJVaRs = NaN(t,numel(ds.SCCAQuantiles));

    for i = 1:t
        task = results{i};
        result.DIP(i) = task.DIP;
        result.SCCAJES(i) = task.SCCAJES;
        result.SCCAJVaRs(i,:) = task.SCCAJVaRs;
    end

    w = max(round(nthroot(ds.BW,1.81),0),5);
    result.DIP = sanitize_data(result.DIP,ds.DatesNum,w,[]);
    result.SCCAQuantiles = ds.SCCAQuantiles;
    result.FirmObservationIndices = ds.FirmObservationIndices;
    result.SCCAObservationIndices = ds.SCCAObservationIndices;
    result.ObservationIndices = ds.ObservationIndices(:);

end
