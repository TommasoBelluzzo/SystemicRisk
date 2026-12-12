% [INPUT]
% data = A float t-by-n matrix containing the time series to be smoothed.
% s = An odd integer [1,t] representing the span of the centered smoothing filter.
%
% [OUTPUT]
% data = A float t-by-n matrix containing the smoothed time series.
%
% [NOTES]
% Symmetric windows shrink at the endpoints. NaNs are omitted from averages
% and restored at their original positions; observations across gaps may contribute.

function data = smooth_data(data,s)

    if (s == 1)
        return;
    end

    f = ones(s,1) ./ s;

    for i = 1:size(data,2)
        data(:,i) = smoothing_function(data(:,i),s,f);
    end

end

function ys = smoothing_function(y,w,f)

    nan_indices = isnan(y);
    nan_found = any(nan_indices);

    if (~nan_found)
        n = numel(y);
        z = filter(f,1,y);

        ys_begin = cumsum(y(1:w-2));
        ys_begin = ys_begin(1:2:end) ./ (1:2:w-2).';

        ys_end = cumsum(y(n:-1:n-w+3));
        ys_end = ys_end(end:-2:1)./(w-2:-2:1)';

        ys = [ys_begin; z(w:end); ys_end];
    else
        z1 = y;
        z1(nan_indices) = 0;

        z2 = double(~nan_indices);

        ys = smoothing_function(z1,w,f) ./ smoothing_function(z2,w,f);
    end

    ys(nan_indices) = NaN;

end