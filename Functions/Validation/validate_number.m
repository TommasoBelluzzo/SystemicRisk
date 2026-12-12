% Validates a finite double scalar against an interval and optional integrality constraint.

function value = validate_number(value,path,lower,upper,lower_closed,upper_closed,integer)

    if (~isa(value,'double') || ~isscalar(value) || issparse(value) || ~isreal(value) || ~isfinite(value))
        invalid_value(path,'a finite real double scalar is required');
    end

    value = validate_numeric_array(value,path,[1 1],lower,upper,lower_closed,upper_closed,integer,false);

end