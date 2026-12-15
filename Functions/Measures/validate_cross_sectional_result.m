% Validates the structural contract of a Cross Sectional result.
%
% [INPUT]
% result = A scalar Cross Sectional result structure.
% dataset = The corresponding canonical dataset.
% settings = The corresponding canonical Cross Sectional configuration section.

function validate_cross_sectional_result(result,dataset,~)

    common = {'SchemaVersion','Family','ExecutionSerial','ExecutionDate','ResultDate'};
    measures = {'Beta','VaR','ES','CAViaR','CoVaR','DeltaCoVaR','MES','SES','SRISK'};
    averages = strcat('Average',measures);
    fields = [common measures averages {'TargetLiabilities','TargetLiabilitiesRolled','CAViaRIRFM','CAViaRIRMF','RankingConcordance','RankingStability','ObservationIndices'}];
    require(isstruct(result) && isscalar(result) && all(isfield(result,fields)) && numel(fieldnames(result)) == numel(fields),'Unexpected or missing result fields');
    require(all(isfield(dataset,{'Capitalizations','Liabilities'})),'Missing capitalizations or liabilities');

    [t,n] = size(dataset.Returns);
    require(iscell(result.ObservationIndices) && isequal(size(result.ObservationIndices),[n 1]),'ObservationIndices');
    require(iscell(result.CAViaRIRFM) && isequal(size(result.CAViaRIRFM),[n 1]),'CAViaRIRFM');
    require(iscell(result.CAViaRIRMF) && isequal(size(result.CAViaRIRMF),[n 1]),'CAViaRIRMF');

    offsets = get_distress_offsets(dataset.Dates,dataset.DefaultDates);
    sample_lengths = repmat(t,1,n);
    present = ~isnan(offsets);
    sample_lengths(present) = offsets(present) - 1;

    for i = 1:n
        require(isequal(result.ObservationIndices{i},(1:sample_lengths(i)).'),'ObservationIndices');
        require(is_numeric(result.CAViaRIRFM{i},[200 3]),'CAViaRIRFM');
        require(is_numeric(result.CAViaRIRMF{i},[200 3]),'CAViaRIRMF');
    end

    for j = 1:numel(measures)
        value = result.(measures{j});
        require(is_numeric(value,[t n]),measures{j});
        average = result.(averages{j});
        require(is_numeric(average,[t 1]),averages{j});
        available = any(isfinite(value) & isfinite(dataset.Capitalizations) & dataset.Capitalizations > 0,2);
        require(all(isnan(average(~available))) && all(isfinite(average(available))),averages{j});

        if (strcmp(measures{j},'SES') || (strcmp(measures{j},'CoVaR') && isfield(dataset,'StateVariables')))
            require(all(isnan(value(1,:))),measures{j});
        end

        for i = 1:n
            require(all(isnan(value(sample_lengths(i)+1:end,i))),measures{j});
        end
    end

    require(is_numeric(result.TargetLiabilities,[t n]),'TargetLiabilities');
    require(is_numeric(result.TargetLiabilitiesRolled,[t n]),'TargetLiabilitiesRolled');

    for i = 1:n
        require(all(isnan(result.TargetLiabilities(sample_lengths(i)+1:end,i))),'TargetLiabilities distress alignment');
        require(all(isnan(result.TargetLiabilitiesRolled(sample_lengths(i)+1:end,i))),'TargetLiabilitiesRolled distress alignment');
    end

    require(is_numeric(result.RankingConcordance,[9 9]),'RankingConcordance');
    require(is_numeric(result.RankingStability,[1 9]),'RankingStability');
    require(isequaln(result.RankingConcordance,result.RankingConcordance.'),'RankingConcordance symmetry');
    require(all(diag(result.RankingConcordance) == 1),'RankingConcordance diagonal');
    require(all(isnan(result.RankingConcordance) | (result.RankingConcordance >= 0 & result.RankingConcordance <= 1),'all'),'RankingConcordance outside [0,1]');
    require(all(isnan(result.RankingStability) | (result.RankingStability >= 0 & result.RankingStability <= 1)),'RankingStability outside [0,1]');

end

function valid = is_numeric(value,dimensions)

    valid = isa(value,'double') && isreal(value) && ~issparse(value) && isequal(size(value),dimensions);

end

function require(valid,message)

    if (~valid)
        error('SystemicRisk:InvalidCrossSectionalResult','Invalid Cross Sectional result: %s.',message);
    end

end
