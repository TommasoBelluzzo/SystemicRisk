% Validates a text scalar and returns a MATLAB string scalar.

function value = validate_text(value,path)

    if (isstring(value) && isscalar(value) && ~ismissing(value))
        value = char(value);
    end

    if (~ischar(value) || ~isrow(value) || isempty(value) || ~strcmp(value,strtrim(value)) || any(value == char(0)))
        invalid_value(path,'a non-empty, trimmed string is required');
    end

    value = string(value);

end
