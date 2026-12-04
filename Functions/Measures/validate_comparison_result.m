% Validates the structural contract of a persisted Comparison result.
%
% [INPUT]
% result = A scalar Comparison result structure.
% dataset = The corresponding canonical dataset.
% settings = The corresponding Comparison configuration section.
% results = The completed measure family results from the same execution.

function validate_comparison_result(result,dataset,settings,results)

    common = {'SchemaVersion','Family','ExecutionSerial','ExecutionDate','ResultDate'};
    fields = [common {'MeasureLabels','MeasureFamilies','ObservationIndices','StandardizedMeasures', ...
        'ScoreMethods','DistanceCorrelation','RMSSimilarity'}];
    [~,labels,families] = collect_comparison_data(results,dataset);
    indices = (settings.Cutoff:numel(dataset.Dates)).';
    [methods,~] = get_comparison_methods(dataset,settings,indices);
    n = numel(labels);
    t = numel(indices);

    for i = 1:numel(methods)
        fields = [fields {char(methods(i) + "Data"),char(methods(i) + "Scores")}]; %#ok<AGROW>
    end

    if (numel(methods) > 1)
        fields = [fields {'OverallScores'}];
    end

    require(isstruct(result) && isscalar(result) && all(isfield(result,fields)) && numel(fieldnames(result)) == numel(fields),'Unexpected or missing Comparison result fields');
    require(isequal(result.SchemaVersion,1) && isequal(result.Family,"comparison"),'Result metadata');
    registry = get_measure_families();

    for i = 1:numel(registry)
        family = registry(i);

        if (ismember(family.Identifier,families))
            source = results.(family.Name);
            require(isequal(result.ExecutionSerial,source.ExecutionSerial) && isequal(result.ExecutionDate,source.ExecutionDate) && ...
                isdatetime(result.ResultDate) && isscalar(result.ResultDate) && ~isnat(result.ResultDate) && result.ResultDate >= source.ResultDate,'Execution identity');
        end
    end
    require(numel(unique(families)) >= 2 && isequal(result.MeasureLabels,labels) && isequal(result.MeasureFamilies,families),'Measure mappings');
    require(t >= 100 && isequal(result.ObservationIndices,indices),'ObservationIndices');
    require(isequal(result.ScoreMethods,methods),'ScoreMethods');
    require(is_numeric(result.StandardizedMeasures,[t n]) && all(isfinite(result.StandardizedMeasures(:))),'StandardizedMeasures');
    require(is_similarity(result.DistanceCorrelation,n),'DistanceCorrelation');
    require(is_similarity(result.RMSSimilarity,n),'RMSSimilarity');

    for i = 1:numel(methods)
        method = methods(i);
        values = result.(method + "Data");
        scores = result.(method + "Scores");
        require(is_score(scores,n),method + "Scores");

        if (ismember(method,["GC","PD"]))
            require(iscell(values) && isequal(size(values),[n n]) && isequaln(values,values.'),method + "Data");

            for j = 1:n
                require(isempty(values{j,j}),method + "Data diagonal");

                for k = j+1:n
                    value = values{j,k};
                    require(isstruct(value) && isscalar(value),method + "Data entry");

                    if (method == "GC")
                        names = {'H0','Stat','CV','LagR','LagU'};
                        require(all(isfield(value,names)) && numel(fieldnames(value)) == numel(names),method + "Data fields");
                        require(islogical(value.H0) && isscalar(value.H0),method + "Data H0");
                        require(is_numeric(value.Stat,[1 1]) && is_numeric(value.CV,[1 1]),method + "Data statistic");
                        require(is_lag(value.LagR,settings.MaxLag) && is_lag(value.LagU,settings.MaxLag),method + "Data lags");
                    else
                        names = {'M1','M2','Lag'};
                        require(all(isfield(value,names)) && numel(fieldnames(value)) == numel(names),method + "Data fields");
                        require(is_numeric(value.M1,[1 1]) && is_numeric(value.M2,[1 1]) && ...
                            all(isnan([value.M1 value.M2]) | ([value.M1 value.M2] >= 0 & [value.M1 value.M2] <= 1)),method + "Data shares");
                        require(is_lag(value.Lag,settings.MaxLag),method + "Data lag");
                    end
                end
            end
        else
            require(is_numeric(values,[1 n]) && ~any(isinf(values)),method + "Data");

            if (method == "PPS")
                require(all(isnan(values) | (values >= 0 & values <= 1)),method + "Data range");
            end
        end
    end

    if (numel(methods) > 1)
        require(is_score(result.OverallScores,n),'OverallScores');
    end

end

function valid = is_numeric(value,expected_size)

    valid = isa(value,'double') && isreal(value) && ~issparse(value) && isequal(size(value),expected_size);

end

function valid = is_similarity(value,n)

    valid = is_numeric(value,[n n]) && isequaln(value,value.') && all(diag(value) == 1) && ...
        all(isnan(value(:)) | (value(:) >= 0 & value(:) <= 1 + 1e-8));

end

function valid = is_score(value,n)

    valid = is_numeric(value,[1 n]) && all(isfinite(value) & value >= 0 & value <= 100);

end

function valid = is_lag(value,maximum)

    valid = is_numeric(value,[1 1]) && (isnan(value) || (value == fix(value) && value >= 1 && value <= maximum));

end

function require(valid,message)

    if (~valid)
        error('SystemicRisk:InvalidComparisonResult','Invalid Comparison result: %s.',message);
    end

end
