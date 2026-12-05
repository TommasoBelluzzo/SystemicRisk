% Validates an array of compact, case-insensitively unique identifiers.
%
% [INPUT]
% value = A non-empty MATLAB string matrix.
% path = A text scalar identifying the value in diagnostics.
% expected_size = A 1-by-2 vector of positive integer dimensions.
%
% [OUTPUT]
% value = The validated identifiers, with values and dimensions unchanged.
%
% [NOTES]
% Identifiers contain 1 to 10 ASCII characters, start with an alphanumeric
% character and permit nonconsecutive underscores, hyphens and periods.

function value = validate_identifier_array(value,path,expected_size)

    value = validate_string_array(value,path,expected_size);
    pattern = '^(?!.*[_.-]{2})[A-Za-z0-9][A-Za-z0-9_.-]{0,15}$';
    matches = regexp(cellstr(value(:)),pattern,'once');

    if (any(cellfun('isempty',matches)))
        invalid_value(path,'identifiers must contain 1 to 10 ASCII letters, digits, underscores, hyphens or periods, start with a letter or digit and contain no consecutive separators');
    end

    if (numel(unique(lower(value(:)))) ~= numel(value))
        invalid_value(path,'identifiers must be unique (case-insensitive)');
    end

end
