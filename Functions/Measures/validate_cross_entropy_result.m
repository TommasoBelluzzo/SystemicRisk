% Validates the structural contract of a Cross Entropy result.
%
% [INPUT]
% result = A scalar Cross Entropy result structure.
% dataset = The corresponding canonical dataset.
% settings = The corresponding canonical Cross Entropy configuration section.
%
% [NOTES]
% Unavailable or nonconvergent estimates are represented by NaN.
% Reduced portfolios identify ranked slots at each observation.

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
    k = 1;

    if (n > settings.FullLimit)
        nc = settings.ReducedSize;
        k = 2 + isfield(dataset,'Capitalizations') + isfield(dataset,'Liabilities');
    end

    observation_indices = extract_rolling_windows((1:t).',settings.WindowLength);
    require(isequal(result.ObservationIndices,observation_indices(:)),'ObservationIndices');
    require(iscell(result.PortfolioMembership) && isequal(size(result.PortfolioMembership),[k 1]),'PortfolioMembership');

    for j = 1:k
        membership = result.PortfolioMembership{j};
        require(is_numeric(membership,[t nc]),'PortfolioMembership');

        if (n <= settings.FullLimit)
            require(isequal(membership,repmat(1:n,t,1)),'PortfolioMembership');
        else
            for i = 1:t
                indices = membership(i,:);
                valid = all(isfinite(indices)) && all(indices == floor(indices) & indices >= 1 & indices <= n) && numel(unique(indices)) == nc;
                require(valid || all(isnan(indices)),'PortfolioMembership');
            end
        end
    end

    for i = 1:numel(indicators)
        value = result.(indicators{i});
        require(is_numeric(value,[t 1]),indicators{i});
    end

    for i = 1:numel(measures)
        value = result.(measures{i});
        require(is_numeric(value,[t nc]),measures{i});
    end

    require(iscell(result.DiDe) && isequal(size(result.DiDe),[t 1]),'DiDe');

    for i = 1:t
        require(is_numeric(result.DiDe{i},[nc nc]),'DiDe');
        diagonal = diag(result.DiDe{i});
        require(all(diagonal == 1 | isnan(diagonal)),'DiDe diagonal');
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
