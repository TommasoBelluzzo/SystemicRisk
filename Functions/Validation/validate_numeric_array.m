% Validates a dense, real double matrix against dimensions and a numerical domain.
%
% [INPUT]
% value = A non-empty double matrix.
% path = A text scalar identifying the value in diagnostics.
% expected_size = A 1-by-2 vector of positive integer dimensions.
% lower = Lower bound (may be -Inf).
% upper = Upper bound (may be Inf).
% lower_closed = True if the lower bound is inclusive.
% upper_closed = True if the upper bound is inclusive.
% integer = True if non-missing values must be integers.
% allow_nan = True if NaN values are permitted.
%
% [OUTPUT]
% value = The validated double matrix, with values and dimensions unchanged.
%
% [NOTES]
% Infinities, sparse arrays, other numeric classes and complex values are
% invalid. Bounds and integrality apply only to non-missing observations.
% The caller supplies valid constraint arguments.

function value = validate_numeric_array(value,path,expected_size,lower,upper,lower_closed,upper_closed,integer,allow_nan)

    if (~isa(value,'double') || ~isreal(value) || issparse(value) || isempty(value) || ~ismatrix(value))
        invalid_value(path,'a non-empty dense real double matrix is required');
    end

    if (~isequal(size(value),expected_size))
        invalid_value(path,sprintf('expected dimensions %d-by-%d',expected_size(1),expected_size(2)));
    end

    if (any(isinf(value(:))) || (~allow_nan && any(isnan(value(:)))))
        invalid_value(path,'infinite or disallowed missing values are invalid');
    end

    observed = value(~isnan(value));
    observed = observed(:);

    if (integer && any(observed ~= fix(observed)))
        invalid_value(path,'an integer is required');
    end

    if (any(observed < lower) || (~lower_closed && any(observed == lower)) || any(observed > upper) || (~upper_closed && any(observed == upper)))
        left = '(';
        right = ')';

        if (lower_closed)
            left = '[';
        end

        if (upper_closed)
            right = ']';
        end

        invalid_value(path,sprintf('expected a value in %s%g, %g%s',left,lower,upper,right));
    end

end
