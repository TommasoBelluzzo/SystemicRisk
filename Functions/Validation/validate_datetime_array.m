% Validates a non-empty matrix of unzoned daily datetime values.
%
% [INPUT]
% value = A non-empty datetime matrix.
% path = A text scalar identifying the value in diagnostics.
% expected_size = A 1-by-2 vector of positive integer dimensions.
% allow_nat = True if NaT values are permitted.
%
% [OUTPUT]
% value = The validated datetime matrix, with values and dimensions unchanged.
%
% [NOTES]
% Non-missing dates must be at midnight. Time zones, time-of-day values and
% disallowed NaT values are rejected, not corrected. Display format is not
% changed. The caller supplies valid constraint arguments and checks ordering,
% uniqueness, alignment and other entity-specific requirements.

function value = validate_datetime_array(value,path,expected_size,allow_nat)

    if (~isdatetime(value) || isempty(value) || ~ismatrix(value))
        invalid_value(path,'a non-empty datetime matrix is required');
    end

    if (~isequal(size(value),expected_size))
        invalid_value(path,sprintf('expected dimensions %d-by-%d',expected_size(1),expected_size(2)));
    end

    if (~isempty(value.TimeZone))
        invalid_value(path,'datetime values must be unzoned');
    end

    missing = isnat(value);

    if (~allow_nat && any(missing(:)))
        invalid_value(path,'NaT values are not permitted');
    end

    observed = value(~missing);
    observed = observed(:);

    if (~isempty(observed) && any(observed ~= dateshift(observed,'start','day')))
        invalid_value(path,'non-missing datetime values must be at midnight');
    end

end
