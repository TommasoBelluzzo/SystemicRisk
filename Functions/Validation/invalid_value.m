% Raises an invalid value error for a named input.

function invalid_value(label,message)

    error('SystemicRisk:InvalidValue','Invalid value for "%s": %s.',label,message);

end