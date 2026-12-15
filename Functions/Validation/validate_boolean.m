% Validates a logical scalar.

function value = validate_boolean(value,label)

    if (~islogical(value) || ~isscalar(value))
        invalid_value(label,'a logical scalar is required');
    end

end