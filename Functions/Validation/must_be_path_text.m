% Validates a non-empty, trimmed MATLAB string scalar representing a path.

function must_be_path_text(value)

    if (~isstring(value) || ~isscalar(value) || ismissing(value) || strlength(value) == 0 || value ~= strtrim(value) || any(char(value) == char(0)))
        error('SystemicRisk:InvalidPath','Paths must be non-empty, trimmed MATLAB string scalars.');
    end

end
