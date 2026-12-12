% Validates a non-empty MATLAB string matrix with exact dimensions.
%
% [INPUT]
% value = A non-empty string matrix.
% path = A text scalar identifying the value in diagnostics.
% expected_size = A 1-by-2 vector of positive integer dimensions.
%
% [OUTPUT]
% value = The validated string matrix, with values and dimensions unchanged.
%
% [NOTES]
% Missing, empty, untrimmed and NUL-containing strings are invalid.
% Character arrays and cell arrays are not accepted. The caller supplies
% valid constraint arguments and checks identifier-specific requirements.

function value = validate_string_array(value,path,expected_size)

    if (~isstring(value) || isempty(value) || ~ismatrix(value))
        invalid_value(path,'a non-empty string matrix is required');
    end

    if (~isequal(size(value),expected_size))
        invalid_value(path,sprintf('expected dimensions %d-by-%d',expected_size(1),expected_size(2)));
    end

    if (any(ismissing(value(:))) || any(strlength(value(:)) == 0) || any(value(:) ~= strtrim(value(:))))
        invalid_value(path,'non-missing, non-empty, trimmed strings are required');
    end

    for i = 1:numel(value)
        if (any(char(value(i)) == char(0)))
            invalid_value(path,'strings must not contain NUL characters');
        end
    end

end
