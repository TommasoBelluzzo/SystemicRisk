% Validates the structural contract of a Component result.
%
% [INPUT]
% result = A scalar Component result structure.
% dataset = The corresponding canonical dataset.
% settings = The corresponding canonical Component configuration section.

function validate_component_result(result,dataset,settings)

    common = {'SchemaVersion','Family','ExecutionSerial','ExecutionDate','ResultDate'};
    series = {'AbsorptionRatio','CATFIN','CorrelationSurprise','TurbulenceIndex','CATFINReturns'};
    detail = {'TailProbability','CATFINVaRs','CATFINFirstCoefficients','CATFINFirstExplained', ...
        'CATFINPCAIndices','PCACoefficients','PCAExplained','PCAScores','PCAObservationIndices', ...
        'PCAFirmIndices','PCACoefficientsOverall','PCAExplainedOverall','PCAScoresOverall'};
    fields = [common series detail];

    require(isstruct(result) && isscalar(result) && all(isfield(result,fields)) && numel(fieldnames(result)) == numel(fields),'Unexpected or missing Component result fields.');

    [t,n] = size(dataset.Returns);
    require(isequal(result.TailProbability,1 - settings.CATFINConfidenceLevel),'Invalid effective CATFIN tail probability.');

    for i = 1:numel(series)
        require(is_numeric(result.(series{i}),[t 1]),series{i});
    end

    require(is_numeric(result.CATFINVaRs,[t 4]),'CATFINVaRs');
    indices = result.CATFINPCAIndices;
    require(isequal(indices,find(any(isfinite(result.CATFINVaRs),1))) && numel(indices) >= 2,'CATFINPCAIndices');
    complete = all(isfinite(result.CATFINVaRs(:,indices)),2);
    require(nnz(complete) >= 2 && all(isfinite(result.CATFIN(complete))) && all(isnan(result.CATFIN(~complete))),'CATFIN');
    require(is_numeric(result.CATFINFirstCoefficients,[1 numel(indices)]),'CATFINFirstCoefficients');
    require(is_numeric(result.CATFINFirstExplained,[1 1]),'CATFINFirstExplained');
    require(is_numeric(result.PCACoefficientsOverall,[n n]),'PCACoefficientsOverall');
    require(is_numeric(result.PCAExplainedOverall,[n 1]),'PCAExplainedOverall');
    require(is_numeric(result.PCAScoresOverall,[t n]),'PCAScoresOverall');

    cell_fields = {'PCACoefficients','PCAExplained','PCAScores','PCAObservationIndices','PCAFirmIndices'};

    for i = 1:numel(cell_fields)
        value = result.(cell_fields{i});
        require(iscell(value) && isequal(size(value),[t 1]),cell_fields{i});
    end

    require(isequal(result.PCAObservationIndices,extract_rolling_windows((1:t).',settings.WindowLength)),'PCAObservationIndices');

    for i = 1:t
        firms = result.PCAFirmIndices{i};
        observations = result.PCAObservationIndices{i};

        if (isempty(observations))
            for j = 1:numel(cell_fields)
                require(isempty(result.(cell_fields{j}){i}),cell_fields{j});
            end

            for j = 1:4
                require(isnan(result.(series{j})(i)),series{j});
            end

            require(all(isnan(result.CATFINVaRs(i,:))),'CATFINVaRs');
            continue;
        end

        m = numel(firms);
        require(is_numeric(firms,[1 m]) && m >= 3 && all(isfinite(firms)) && all(firms == fix(firms)) && all(firms >= 1 & firms <= n) && all(diff(firms) > 0),'PCAFirmIndices');
        require(is_numeric(result.PCACoefficients{i},[m m]),'PCACoefficients');
        require(is_numeric(result.PCAExplained{i},[m 1]),'PCAExplained');
        require(is_numeric(result.PCAScores{i},[numel(observations) m]),'PCAScores');
    end

end

function valid = is_numeric(value,expected_size)

    valid = isa(value,'double') && isreal(value) && ~issparse(value) && isequal(size(value),expected_size);

end

function require(valid,message)

    if (~valid)
        error('SystemicRisk:InvalidComponentResult','Invalid Component result: %s.',message);
    end

end
