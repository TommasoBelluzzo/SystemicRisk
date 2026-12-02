% Validates the structural contract of a persisted Liquidity result.
%
% [INPUT]
% result = A scalar Liquidity result structure.
% dataset = The corresponding canonical dataset.
% settings = The corresponding canonical Liquidity configuration section.
%
% [NOTES]
% Validation checks stored quantities and sample alignment, not MEM
% optimizer convergence or the scientific validity of the legacy estimators.

function validate_liquidity_result(result,dataset,settings)

    common = {'SchemaVersion','Family','ExecutionSerial','ExecutionDate','ResultDate'};
    measures = {'HHLR','ILLIQ','RIS','TR','VR'};
    ci = isfield(dataset,'StateVariables') && ~isempty(dataset.StateVariables);
    spline = settings.MEMType == "spline";
    knots = {};

    if (ci)
        measures = [measures {'ILLIQC'}];
    end

    if (spline)
        knots = {'ILLIQKnots'};

        if (ci)
            knots = [knots {'ILLIQCKnots'}];
        end
    end

    averages = strcat('Average',measures);
    fields = [common measures averages knots {'ObservationIndices'}];
    require(isstruct(result) && isscalar(result) && all(isfield(result,fields)) && numel(fieldnames(result)) == numel(fields),'Unexpected or missing Liquidity result fields');
    require(all(isfield(dataset,{'Prices','Volumes','Capitalizations'})),'Missing prices, volumes or capitalizations');

    [t,n] = size(dataset.Returns);
    require(iscell(result.ObservationIndices) && isequal(size(result.ObservationIndices),[n 1]),'ObservationIndices');

    offsets = get_distress_offsets(dataset.Dates,dataset.DefaultDates);
    sample_lengths = repmat(t,1,n);
    present = ~isnan(offsets);
    sample_lengths(present) = offsets(present) - 1;
    require(all(sample_lengths > settings.LongWindowLength),'Insufficient pre-default sample');

    for j = 1:numel(measures)
        value = result.(measures{j});
        require(is_numeric(value,[t n]),measures{j});
        require(is_numeric(result.(averages{j}),[t 1]),averages{j});

        for i = 1:n
            require(all(isnan(value(sample_lengths(i)+1:end,i))),measures{j});
        end
    end

    for i = 1:n
        require(isequal(result.ObservationIndices{i},(1:sample_lengths(i)).'),'ObservationIndices');
    end

    for j = 1:numel(knots)
        value = result.(knots{j});
        require(is_numeric(value,[1 n]) && all(ismember(value,2:15)),knots{j});
    end

end

function valid = is_numeric(value,dimensions)

    valid = isa(value,'double') && isreal(value) && ~issparse(value) && isequal(size(value),dimensions);

end

function require(valid,message)

    if (~valid)
        error('SystemicRisk:InvalidLiquidityResult','Invalid Liquidity result: %s.',message);
    end

end
