% Validates the structural contract of a Cross Entropy result.
%
% [INPUT]
% result = A scalar Cross Entropy result structure.
% dataset = The corresponding canonical dataset.
% settings = The corresponding canonical Cross Entropy configuration section.
%
% [NOTES]
% Unavailable or nonconvergent estimates are represented by NaN.
% PortfolioMembership is empty for full portfolios and identifies ranked slots for reduced portfolios.

function validate_cross_entropy_result(result,dataset,settings)

    common = {'SchemaVersion','Family','ExecutionSerial','ExecutionDate','ResultDate'};
    indicators = {'JPoD','FSI','PCE'};
    measures = {'SI','SV','CoJPoDs'};
    fields = [common indicators measures {'DiDe','AverageDiDe','PortfolioMembership','ObservationIndices'}];
    require(isstruct(result) && isscalar(result) && all(isfield(result,fields)) && numel(fieldnames(result)) == numel(fields),'Unexpected or missing result fields');

    [t,n] = size(dataset.Returns);
    require(isfield(dataset,'CDS') && t > settings.WindowLength,'Dataset dimensions or required inputs');

    if (settings.EntityType == "groups")
        require(isfield(dataset,'Groups'),'Group definitions');
        n = numel(dataset.Groups.Names);
        require(n >= 2,'Group definitions');
    end

    nc = n;
    k = 0;

    if (n > settings.FullLimit)
        nc = settings.ReducedSize;
        k = 2 + isfield(dataset,'Capitalizations') + isfield(dataset,'Liabilities');
    end

    observation_indices = extract_rolling_windows((1:t).',settings.WindowLength);
    require(isequal(result.ObservationIndices,observation_indices(:)),'ObservationIndices');
    available = ~cellfun(@isempty,observation_indices);
    if (k == 0)
        require(isequal(result.PortfolioMembership,{}),'PortfolioMembership');
    else
        require(iscell(result.PortfolioMembership) && isequal(size(result.PortfolioMembership),[k 1]),'PortfolioMembership');
    end

    for j = 1:k
        membership = result.PortfolioMembership{j};
        require(is_numeric(membership,[t nc]),'PortfolioMembership');
        require(all(isnan(membership(~available,:)),'all'),'PortfolioMembership');

        for i = find(available).'
            indices = membership(i,:);
            valid = all(isfinite(indices)) && all(indices == floor(indices) & indices >= 1 & indices <= n) && numel(unique(indices)) == nc;
            require(valid || all(isnan(indices)),'PortfolioMembership');
        end
    end

    for i = 1:numel(indicators)
        value = result.(indicators{i});
        require(is_numeric(value,[t 1]),indicators{i});
        require(all(isnan(value(~available))),indicators{i});
    end

    for i = 1:numel(measures)
        value = result.(measures{i});
        require(is_numeric(value,[t nc]),measures{i});
        require(all(isnan(value(~available,:)),'all'),measures{i});
    end

    require(iscell(result.DiDe) && isequal(size(result.DiDe),[t 1]),'DiDe');

    for i = 1:t
        if (available(i))
            require(is_numeric(result.DiDe{i},[nc nc]),'DiDe');
            diagonal = diag(result.DiDe{i});
            require(all(diagonal == 1 | isnan(diagonal)),'DiDe diagonal');
        else
            require(isempty(result.DiDe{i}),'DiDe');
        end
    end

    require(is_numeric(result.AverageDiDe,[nc nc]),'AverageDiDe');
    diagonal = diag(result.AverageDiDe);
    require(all(diagonal == 1 | isnan(diagonal)),'AverageDiDe diagonal');

    values = [result.JPoD result.PCE result.SI result.SV];
    require(all(isnan(values) | (values >= 0 & values <= 1),'all'),'Probability or normalized measure outside [0,1]');
    require(all(isnan(result.FSI) | (result.FSI >= 1 & result.FSI <= nc)),'FSI');

end

function valid = is_numeric(value,expected_size)

    valid = isa(value,'double') && isreal(value) && ~issparse(value) && isequal(size(value),expected_size) && all(~isinf(value),'all');

end

function require(valid,message)

    if (~valid)
        error('SystemicRisk:InvalidCrossEntropyResult','Invalid Cross Entropy result: %s.',message);
    end

end
