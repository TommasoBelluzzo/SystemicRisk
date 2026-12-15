% Validates the structural contract of a Default result.
%
% [INPUT]
% result = A scalar Default result structure.
% dataset = The corresponding canonical dataset.
% settings = The corresponding canonical Default configuration section.
%
% [NOTES]
% Firm distances and contingent claims have separate distress boundaries.
% Unavailable estimates are represented by NaN.

function validate_default_result(result,dataset,settings)

    common = {'SchemaVersion','Family','ExecutionSerial','ExecutionDate','ResultDate'};
    distances = {'D2D','D2C'};
    scca = {'SCCAAlphas','SCCAEL','SCCACL'};
    indicators = {'AverageD2D','AverageD2C','PortfolioD2D','PortfolioD2C','DIP','SCCAJES'};
    fields = [common distances scca indicators {'ST','DT','RankingConcordance','RankingStability','SCCAJVaRs','SCCAQuantiles','FirmObservationIndices','SCCAObservationIndices','ObservationIndices'}];
    require(isstruct(result) && isscalar(result) && all(isfield(result,fields)) && numel(fieldnames(result)) == numel(fields),'Unexpected or missing result fields');

    [t,n] = size(dataset.Returns);
    require(t > settings.WindowLength && all(isfield(dataset,{'Capitalizations','CDS','Liabilities','RiskFreeRate'})),'Dataset dimensions or required inputs');

    lst = settings.LongShortLiabilitiesRatio;

    if (iscell(lst))
        lst = cell2mat(lst);
    end

    if (isscalar(lst))
        lst = repmat(lst,1,n);
    end

    require(numel(lst) == n,'Liabilities ratio');
    require(isequal(result.ST,1 ./ (1 + lst)),'ST');
    require(isequal(result.DT,max(0.5,0.7 - (0.3 .* (1 ./ lst)))),'DT');

    default_offsets = get_distress_offsets(dataset.Dates,dataset.DefaultDates);
    insolvency_offsets = NaN(1,n);

    if (isfield(dataset,'InsolvencyDates'))
        insolvency_offsets = get_distress_offsets(dataset.Dates,dataset.InsolvencyDates);
    end

    default_lengths = repmat(t,1,n);
    insolvency_lengths = repmat(t,1,n);
    present = ~isnan(default_offsets);
    default_lengths(present) = default_offsets(present) - 1;
    present = ~isnan(insolvency_offsets);
    insolvency_lengths(present) = insolvency_offsets(present) - 1;
    scca_lengths = min(default_lengths,insolvency_lengths);
    require(iscell(result.FirmObservationIndices) && isequal(size(result.FirmObservationIndices),[n 1]),'FirmObservationIndices');
    require(iscell(result.SCCAObservationIndices) && isequal(size(result.SCCAObservationIndices),[n 1]),'SCCAObservationIndices');

    for i = 1:numel(distances)
        require(is_numeric(result.(distances{i}),[t n]),distances{i});
    end

    for i = 1:numel(scca)
        require(is_numeric(result.(scca{i}),[t n]),scca{i});
    end

    for i = 1:n
        require(isequal(result.FirmObservationIndices{i},(1:default_lengths(i)).'),'FirmObservationIndices');
        require(isequal(result.SCCAObservationIndices{i},(1:scca_lengths(i)).'),'SCCAObservationIndices');

        for j = 1:numel(distances)
            value = result.(distances{j});
            require(all(isnan(value(default_lengths(i)+1:end,i))),[distances{j} ' distress alignment']);
        end

        for j = 1:numel(scca)
            value = result.(scca{j});
            require(all(isnan(value(scca_lengths(i)+1:end,i))),[scca{j} ' distress alignment']);
        end
    end

    indices = extract_rolling_windows((1:t).',settings.WindowLength);
    require(isequal(result.ObservationIndices,indices(:)),'ObservationIndices');
    require(all(isnan(result.DIP) | result.DIP >= 0),'Negative DIP');
    q = [(0.900:0.025:0.975) 0.99];
    q = q(q >= settings.SCCAConfidenceLevel);
    require(isequal(result.SCCAQuantiles,q),'SCCAQuantiles');
    require(is_numeric(result.SCCAJVaRs,[t numel(q)]),'SCCAJVaRs');

    for i = 1:numel(indicators)
        require(is_numeric(result.(indicators{i}),[t 1]),indicators{i});
    end

    require(is_numeric(result.RankingConcordance,[4 4]),'RankingConcordance');
    require(is_numeric(result.RankingStability,[1 4]),'RankingStability');
    require(isequaln(result.RankingConcordance,result.RankingConcordance.'),'RankingConcordance symmetry');
    require(all(diag(result.RankingConcordance) == 1),'RankingConcordance diagonal');
    require(all(isnan(result.RankingConcordance) | (result.RankingConcordance >= 0 & result.RankingConcordance <= 1),'all'),'RankingConcordance outside [0,1]');
    require(all(isnan(result.RankingStability) | (result.RankingStability >= 0 & result.RankingStability <= 1)),'RankingStability outside [0,1]');
    require(all(isnan(result.SCCAAlphas) | (result.SCCAAlphas >= 0 & result.SCCAAlphas <= 1),'all'),'SCCAAlphas outside [0,1]');
    losses = [result.SCCAEL result.SCCACL result.SCCAJVaRs result.SCCAJES];
    require(all(isnan(losses) | losses >= 0,'all'),'Negative contingent losses or joint risk');

end

function valid = is_numeric(value,expected_size)

    valid = isa(value,'double') && isreal(value) && ~issparse(value) && isequal(size(value),expected_size) && all(~isinf(value),'all');

end

function require(valid,message)

    if (~valid)
        error('SystemicRisk:InvalidDefaultResult','Invalid Default result: %s.',message);
    end

end
