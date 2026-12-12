% [INPUT]
% data = A float t-by-n matrix containing the time series to be distressed.
% offsets = A vector of length n containing the distress begin offsets of each firm; offsets must be equal to NaN in absence of distress.
%
% [OUTPUT]
% ts = A float t-by-n matrix containing the original time series in which distressed observations are replaced with NaNs.

function data = distress_data(data,offsets)

    if (isempty(data))
        return;
    end

    for i = 1:numel(offsets)
        offset = offsets(i);

        if (isnan(offset))
            continue;
        end

        data(offset:end,i) = NaN;
    end

end