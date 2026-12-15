% Validates a text scalar against a set of allowed values.

function value = validate_enum(value,path,allowed)

    value = validate_text(value,path);

    if (~any(value == allowed))
        invalid_value(path,['expected one of: ' char(strjoin(allowed,', '))]);
    end

end
