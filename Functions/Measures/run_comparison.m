% Executes Comparison Measures over the completed eligible measure families.
%
% [INPUT]
% dataset = The canonical dataset used for execution.
% configuration = The canonical execution configuration.
% pool = The process-based parallel pool, or [] in serial mode.
% results = The completed canonical measure family results.
%
% [OUTPUT]
% result = A structure containing comparison calculations and observation mappings.
% stopped = A boolean indicating whether execution was cancelled.
%
% [NOTES]
% Comparison uses finalized, unsmoothed measures and legacy standardization.
% Pairwise diagnostics use upper-triangle orientation and are mirrored for browsing.
% Constant indicators have undefined directional diagnostics and no pairwise wins.
% Execution metadata is assigned centrally.

function [result,stopped] = run_comparison(dataset,configuration,pool,results)

    arguments
        dataset
        configuration
        pool
        results
    end

    settings = configuration.Comparison;
    execution = configuration.Execution;
    [data,labels,families] = collect_comparison_data(results,dataset);

    if (numel(unique(families)) < 2)
        error('SystemicRisk:InvalidComparisonData','At least two completed eligible measure families are required.');
    end

    validate_equivalence(configuration.Measures,families,{
        'Component' 'component' 'WindowLength'
        'Connectedness' 'connectedness' 'WindowLength'
        'CrossEntropy' 'cross_entropy' 'WindowLength'
        'Default' 'default' 'WindowLength'
        'Liquidity' 'liquidity' 'LongWindowLength'
        'Spillover' 'spillover' 'WindowLength'
        'TailDependence' 'tail_dependence' 'WindowLength'
    },'primary rolling window length');
    validate_equivalence(configuration.Measures,families,{
        'CrossSectional' 'cross_sectional' 'CapitalAdequacyRatio'
        'Default' 'default' 'CapitalAdequacyRatio'
    },'capital adequacy ratio');

    indices = (settings.Cutoff:size(data,1)).';
    t = numel(indices);
    n = size(data,2);

    if (t < 100)
        error('SystemicRisk:InvalidComparisonDataset','At least 100 observations must remain after the comparison cutoff.');
    end

    data = data(indices,:);
    invalid = any(~isfinite(data),1);

    if (any(invalid))
        error('SystemicRisk:InvalidComparisonData','Nonfinite retained comparison indicators: %s.',strjoin(labels(invalid),', '));
    end

    deviations = std(data,0,1);
    data = data - mean(data,1);
    nonconstant = deviations > 0;
    data(:,nonconstant) = data(:,nonconstant) ./ deviations(nonconstant);
    data(:,~nonconstant) = 0;

    if (any(~isfinite(deviations)) || any(~isfinite(data),'all'))
        error('SystemicRisk:InvalidComparisonData','Comparison standardization produced nonfinite values.');
    end

    [methods,weights,dummy] = get_comparison_methods(dataset,settings,indices);
    lag_max = settings.MaxLag;
    lag_sel = char(upper(settings.LagSelection));

    if (any(ismember(methods,["GC","PD"])) && (4 * lag_max + 2 >= t))
        error('SystemicRisk:InvalidComparisonDataset','The maximum lag is too high for the retained comparison observations.');
    end

    result = [];
    [bar,cleanup_bar] = open_family_progress(execution.ShowProgress,'Calculating comparison measures...'); %#ok<ASGLU>
    pairs = nchoosek(1:n,2);
    stages = numel(methods) + 1;
    task_arguments = cell(size(pairs,1),1);

    for i = 1:size(pairs,1)
        task_arguments{i} = {data(:,pairs(i,:))};
    end

    [tasks,stopped] = execute_family_tasks(@compute_similarity,task_arguments,execution.Mode,pool,bar,[0 1/stages]);

    if (stopped)
        return;
    end

    assembled = struct();
    assembled.MeasureLabels = labels;
    assembled.MeasureFamilies = families;
    assembled.ObservationIndices = indices;
    assembled.StandardizedMeasures = data;
    assembled.ScoreMethods = methods;
    assembled.DistanceCorrelation = eye(n);
    assembled.RMSSimilarity = eye(n);

    for i = 1:size(pairs,1)
        a = pairs(i,1);
        b = pairs(i,2);
        values = tasks{i};
        assembled.DistanceCorrelation(a,b) = values(1);
        assembled.DistanceCorrelation(b,a) = values(1);
        assembled.RMSSimilarity(a,b) = values(2);
        assembled.RMSSimilarity(b,a) = values(2);
    end

    for stage = 1:numel(methods)
        method = methods(stage);
        stopped = update_family_progress(bar,stage/stages,sprintf('Calculating comparison measures (%s)...',method));

        if (stopped)
            return;
        end

        switch method
            case "GC"
                for i = 1:size(pairs,1)
                    task_arguments{i} = {data(:,pairs(i,:)),settings.GrangerSignificance,lag_max,lag_sel};
                end
                task_function = @compute_granger;
            case "LM"
                task_arguments = cell(n,1);
                for i = 1:n
                    task_arguments{i} = {data(:,i),dummy,settings.AdjustedMcFaddenR2};
                end
                task_function = @compute_logistic;
            case "PPS"
                task_arguments = cell(n,1);
                for i = 1:n
                    task_arguments{i} = {data(:,i),dummy,settings.PredictivePowerFolds,execution.RandomSeed,i};
                end
                task_function = @compute_predictive_power;
            case "PD"
                pdt = 'GG';
                if (settings.PriceDiscoveryMetric == "hasbrouck")
                    pdt = 'H';
                end
                task_arguments = cell(size(pairs,1),1);
                for i = 1:size(pairs,1)
                    task_arguments{i} = {data(:,pairs(i,:)),pdt,lag_max,lag_sel};
                end
                task_function = @compute_price_discovery;
        end

        [tasks,stopped] = execute_family_tasks(task_function,task_arguments,execution.Mode,pool,bar,[stage/stages (stage + 1)/stages]);

        if (stopped)
            return;
        end

        if (ismember(method,["GC","PD"]))
            [values,scores] = finalize_pairs(tasks,pairs,n,method);
        else
            values = cell2mat(tasks).';
            scores = rank_values(values);
        end

        assembled.(method + "Data") = values;
        assembled.(method + "Scores") = scores;
    end

    if (numel(methods) > 1)
        scores = zeros(1,n);

        for i = 1:numel(methods)
            scores = scores + assembled.(methods(i) + "Scores") .* weights(i);
        end

        assembled.OverallScores = round(scores ./ sum(weights),2);
    end

    stopped = update_family_progress(bar,1,'Finalizing comparison measures...');

    if (~stopped)
        result = assembled;
    end

end

function validate_equivalence(measures,families,fields,description)

    reference = [];
    reference_name = '';

    for i = 1:size(fields,1)
        if (~ismember(string(fields{i,2}),families))
            continue;
        end

        value = measures.(fields{i,1}).(fields{i,3});

        if (isempty(reference))
            reference = value;
            reference_name = fields{i,1};
        elseif (value ~= reference)
            error('SystemicRisk:InconsistentComparisonConfiguration','%s must match between %s and %s.',description,reference_name,fields{i,1});
        end
    end

end

function values = compute_similarity(data)

    [dcor,rmss] = similarity_statistics(data);
    values = [dcor rmss];

end

function result = compute_granger(data,significance,lag_max,lag_sel)

    if (any(std(data,0,1) == 0))
        result = struct('H0',true,'Stat',NaN,'CV',NaN,'LagR',NaN,'LagU',NaN);
        return;
    end

    [h0,stat,cv,lag_r,lag_u] = granger_causality(data(:,1),data(:,2),significance,lag_max,lag_sel);
    result = struct('H0',h0,'Stat',stat,'CV',cv,'LagR',lag_r,'LagU',lag_u);

end

function value = compute_logistic(x,y,adjusted)

    mdl = fitglm(x,y,'Distribution','binomial','Link','logit');
    ll = mdl.LogLikelihood;
    mdl0 = fitglm(x,y,'constant','Distribution','binomial','Link','logit');
    ll0 = mdl0.LogLikelihood;

    if (adjusted)
        value = 1 - ((ll - height(mdl.Coefficients)) / ll0);
    else
        value = 1 - (ll / ll0);
    end

end

function value = compute_predictive_power(x,y,folds,seed,index)

    original_stream = RandStream.getGlobalStream();
    cleanup_rng = onCleanup(@()RandStream.setGlobalStream(original_stream));
    stream = RandStream('Threefry','Seed',seed);
    stream.Substream = index;
    RandStream.setGlobalStream(stream);

    ts = [x y];

    if (size(ts,1) > 5000)
        ts = datasample(ts,5000,'Replace',false);
    end

    ts = ts(randperm(size(ts,1)),:);
    weight = 1 / size(ts,1);
    feature = ts(:,1);
    target = ts(:,2);
    baseline_loss = sum(weight .* (target - median(target)).^2);

    if (baseline_loss == 0)
        value = NaN;
        return;
    end

    cvm = fitrtree(feature,target,'CrossVal','on','KFold',folds);
    loss = abs(kfoldLoss(cvm,'Mode','average','LossFun','mse'));

    if (loss > baseline_loss)
        value = 0;
    else
        value = 1 - (loss / baseline_loss);
    end

end

function result = compute_price_discovery(data,type,lag_max,lag_sel)

    if (any(std(data,0,1) == 0))
        result = struct('M1',NaN,'M2',NaN,'Lag',NaN);
        return;
    end

    [m1,m2,lag] = price_discovery(data,type,lag_max,lag_sel);
    result = struct('M1',m1,'M2',m2,'Lag',lag);

end

function [data,scores] = finalize_pairs(tasks,pairs,n,method)

    data = cell(n,n);
    scores = zeros(1,n);

    for k = 1:size(pairs,1)
        i = pairs(k,1);
        j = pairs(k,2);
        value = tasks{k};
        data{i,j} = value;
        data{j,i} = value;

        if (method == "GC")
            if (~value.H0)
                scores(i) = scores(i) - 1;
                scores(j) = scores(j) + 1;
            end
        elseif (value.M1 > 0.5)
            scores(i) = scores(i) + 1;
            scores(j) = scores(j) - 1;
        elseif (value.M2 > 0.5)
            scores(i) = scores(i) - 1;
            scores(j) = scores(j) + 1;
        end
    end

    scores = normalize_scores(scores);

end

function scores = rank_values(values)

    n = numel(values);
    scores = zeros(1,n);

    for i = 1:n
        a = values(i);

        for j = i+1:n
            b = values(j);
            tol = 1e4 * eps(min(abs([a b])));

            if (a > (b + tol))
                scores(i) = scores(i) + 1;
                scores(j) = scores(j) - 1;
            elseif (b > (a + tol))
                scores(i) = scores(i) - 1;
                scores(j) = scores(j) + 1;
            end
        end
    end

    scores = normalize_scores(scores);

end

function scores = normalize_scores(scores)

    if (max(scores) > min(scores))
        scores = round(((scores - min(scores)) ./ (max(scores) - min(scores))) .* 100,2);
    end

end
