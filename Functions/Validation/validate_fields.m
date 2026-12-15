% Rejects missing required or unknown structure fields.
%
% [INPUT]
% value = A scalar structure.
% expected = A cell array of required field names.
% path = A text scalar identifying the value in diagnostics.
% optional = A cell array of permitted optional field names (default: {}).
%
% [NOTES]
% Names are case-sensitive. Optional fields, when present, are validated by
% the caller. No fields are inserted or removed.

function validate_fields(value,expected,path,optional)

    if (nargin < 4)
        optional = {};
    end

    if (~isstruct(value) || ~isscalar(value))
        invalid_value(path,'a scalar structure is required');
    end

    actual = fieldnames(value);
    missing = setdiff(expected,actual,'stable');
    unknown = setdiff(actual,[expected(:); optional(:)],'stable');

    if (~isempty(missing))
        error('SystemicRisk:MissingField','Missing field "%s.%s".',path,missing{1});
    end

    if (~isempty(unknown))
        error('SystemicRisk:UnknownField','Unknown field "%s.%s".',path,unknown{1});
    end

end
