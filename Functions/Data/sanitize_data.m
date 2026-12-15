% [INPUT]
% data = A float t-by-n matrix containing the time series to be sanitized.
% x = A vector of length t containing the numeric observation coordinates of the time series (if empty, observations are assumed to be linearly spaced between 1 and t).
% w = An integer [5,21] representing the length of the moving window used to detect outliers (if empty, no outliers replacement is performed).
% m = A vector of 2 floats (-Inf,Inf) containing minimum and maximum clamping values (if empty, no clamping is performed).
%
% [OUTPUT]
% data = A float t-by-n matrix containing the sanitized time series.
%
% [NOTES]
% Leading NaNs are preserved. Internal gaps are interpolated before terminal forward-filling.
% Callers must exclude structurally unavailable terminal observations when necessary.

function data = sanitize_data(data,x,w,m)

    [t,n] = size(data);

    if (isempty(x))
        x = 1:t;
    end

    if (~isempty(w))
        w = w - 1;
    end

    for i = 1:n
        y = data(:,i);

        first = find(~isnan(y),1,'first');

        if (isempty(first))
            continue;
        end

        y = y(first:end);
        x_i = x(first:end);
        nan_indices = isnan(y);

        if (any(nan_indices))
            y = fill_missing_values(y,x_i,nan_indices);
        end

        if (~isempty(w))
            y = replace_outliers(y,x_i,w);
        end

        if (~isempty(m))
            y = min(max(y,m(1)),m(2));
        end

        data(first:end,i) = y;
    end

end

function y = fill_missing_values(y,x,nan_indices)

    last = find(~nan_indices,1,'last');
    indices = find(nan_indices(1:last));

    if (~isempty(indices))
        available = find(~nan_indices);
        y(indices) = spline(x(available),y(available),x(indices));
    end

    y(last+1:end) = y(last);

end

function y = replace_outliers(y,x,w)

    f = 3 * (-1 / (sqrt(2) * erfcinv(1.5)));
    k = floor(w * 0.5);
    n = numel(y);
    bs = 1024;
    offsets = (0:w).';

    m_med = zeros(n,1);
    m_mad = zeros(n,1);

    for i = 1:min(k,n)
        x_i = y(1:min(n,k+i));
        m = median(x_i);

        m_med(i) = m;
        m_mad(i) = median(abs(x_i - m));
    end

    for i = k+1:bs:n-k-1
        indices = i:min(i+bs-1,n-k-1);
        x_i = y((indices - k) + offsets);
        m = median(x_i,1);

        m_med(indices) = m.';
        m_mad(indices) = median(abs(x_i - m),1).';
    end

    for i = max(k+1,n-k):n
        x_i = y(max(1,i-k):end);
        m = median(x_i);

        m_med(i) = m;
        m_mad(i) = median(abs(x_i - m));
    end

    b = m_mad .* f;
    lb = m_med - b;
    ub = m_med + b;

    is_outlier = (y > ub) | (y < lb);
    d = diff(is_outlier);

    if (is_outlier(1) == 1)
        z = find(d == -1,1,'first');
        y(1:z) = y(z+1);
        is_outlier(1:z) = 0;
    end

    if (is_outlier(end))
        z = find(d == 1,1,'last');
        y(z+1:end) = y(z);
        is_outlier(z+1:end) = 0;
    end

    if (any(is_outlier))
        y(is_outlier) = spline(x(~is_outlier),y(~is_outlier),x(is_outlier));
    end

end