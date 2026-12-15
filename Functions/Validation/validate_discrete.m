% Validates a double scalar against a discrete set.

function value = validate_discrete(value,path,allowed)

    value = validate_number(value,path,-Inf,Inf,false,false,false);

    if (~ismember(value,allowed))
        invalid_value(path,'the number is not in the allowed set');
    end

end