% Validates the structural contract of a Cross Quantilogram result.
%
% [INPUT]
% result = A scalar Cross Quantilogram result structure.
% dataset = The corresponding canonical dataset.
% settings = The corresponding canonical Cross Quantilogram configuration section.

function validate_cross_quantilogram_result(result,dataset,settings)

    common = {'SchemaVersion','Family','ExecutionSerial','ExecutionDate','ResultDate'};
    detail = {'CQFullFrom','CQFullTo'};
    indices_fields = {'CQI'};

    if (isfield(dataset,'StateVariables'))
        detail = [detail {'CQPartialFrom','CQPartialTo'}];
        indices_fields = [indices_fields {'PCQI'}];
    end

    fields = [common detail indices_fields strcat(indices_fields,'From') strcat(indices_fields,'To') {'ObservationIndices'}];
    require(isstruct(result) && isscalar(result) && all(isfield(result,fields)) && numel(fieldnames(result)) == numel(fields),'Unexpected or missing Cross Quantilogram result fields.');

    [t,n] = size(dataset.Returns);
    lags = settings.MaxLag;
    offsets = get_distress_offsets(dataset.Dates,dataset.DefaultDates);
    sample_lengths = repmat(t,1,n);
    present = ~isnan(offsets);
    sample_lengths(present) = offsets(present) - 1;
    require(iscell(result.ObservationIndices) && isequal(size(result.ObservationIndices),[n 1]),'ObservationIndices');

    for i = 1:n
        len = sample_lengths(i) - lags;
        require(len >= 2,'Insufficient pre-default sample');

        if (settings.ConfidenceMethod == "stationary_bootstrap")
            m_max = ceil(sqrt(len)) + max(sqrt(log10(len)),5);
            require(len - m_max >= 2,'Insufficient stationary bootstrap sample');
        end

        indices = (1:sample_lengths(i)).';
        require(isequal(result.ObservationIndices{i},indices),'ObservationIndices');
    end

    for i = 1:numel(detail)
        value = result.(detail{i});
        require(isa(value,'double') && isreal(value) && ~issparse(value) && isequal(size(value),[lags n 3]) && ~any(isinf(value(:))),detail{i});
        lower = value(:,:,2);
        upper = value(:,:,3);
        require(all(isnan(lower(:)) | lower(:) <= 0) && all(isnan(upper(:)) | upper(:) >= 0),detail{i});
    end

    warmup = settings.WindowLength - 1;
    active = (1:t).' <= sample_lengths;
    unavailable = ~active;
    unavailable(1:warmup,:) = true;
    unavailable(sum(active,2) < 2,:) = true;

    for i = 1:numel(indices_fields)
        name = indices_fields{i};
        value = result.(name);
        require_index(value,[t 1],name);
        require(all(isnan(value(1:warmup))) && all(isnan(value(sum(active,2) < 2))),name);

        for suffix = {'From','To'}
            field = [name suffix{1}];
            direction = result.(field);
            require_index(direction,[t n],field);
            require(all(isnan(direction(unavailable))),field);
        end
    end

end

function require_index(value,dimensions,name)

    require(isa(value,'double') && isreal(value) && ~issparse(value) && isequal(size(value),dimensions) && ...
        all(isnan(value(:)) | (value(:) >= 0 & value(:) <= 1)),name);

end

function require(valid,message)

    if (~valid)
        error('SystemicRisk:InvalidCrossQuantilogramResult','Invalid Cross Quantilogram result: %s.',message);
    end

end
