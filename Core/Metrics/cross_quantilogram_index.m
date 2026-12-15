% [INPUT]
% returns = A finite w-by-n matrix of active-firm log returns (n >= 2).
% a = The common lower-tail quantile in (0,1).
% lags = The maximum positive lag, strictly smaller than w - 1.
% controls = A finite w-by-p matrix of conditioning variables, or [].
%
% [OUTPUT]
% cqi = The mean positive off-diagonal cross-quantilogram across firms and lags.
% from = A 1-by-n vector of mean positive incoming cross-quantilograms.
% to = A 1-by-n vector of mean positive outgoing cross-quantilograms.
%
% [NOTES]
% Rows receive and columns transmit. Controls are aligned with the lagged hits.
% Undefined coefficients propagate to the corresponding directional and aggregate
% means. The point estimates do not use significance filtering or inference.

function [cqi,from,to] = cross_quantilogram_index(returns,a,lags,controls)

    arguments
        returns
        a
        lags
        controls = []
    end

    [w,n] = size(returns);
    cqi = NaN;
    from = NaN(1,n);
    to = NaN(1,n);

    if (n < 2)
        return;
    end

    data = [returns controls];
    index = 1 + ((w - 1) * a);
    low = floor(index);
    high = ceil(index);
    h = index - low;
    sorted = sort(data,1);
    q = (h .* sorted(high,:)) + ((1 - h) .* sorted(low,:));
    hits = data <= q;
    valid = any(hits(:,1:n),1) & ~all(hits(:,1:n),1);
    hits = hits - a;
    weights = zeros(n);

    for k = 1:lags
        x = hits(k+1:w,1:n);
        y = hits(1:w-k,1:n);
        valid_x = valid;
        valid_y = valid;

        if (~isempty(controls))
            z = hits(1:w-k,n+1:end);
            xy = [x y];
            residuals = xy - (z * lsqminnorm(z,xy));
            rn = vecnorm(residuals);
            tol = max(w-k,2 + size(z,2)) .* eps(vecnorm(xy));
            valid_x = valid_x & rn(1:n) > tol(1:n);
            valid_y = valid_y & rn(n+1:end) > tol(n+1:end);
            x = residuals(:,1:n);
            y = residuals(:,n+1:end);
        end

        cq = (x.' * y) ./ (vecnorm(x).' * vecnorm(y));
        cq(~valid_x,:) = NaN;
        cq(:,~valid_y) = NaN;
        cq(cq < 0) = 0;
        cq(cq > 1) = 1;
        cq(1:n+1:end) = 0;
        weights = weights + cq;
    end

    from = sum(weights,2).' ./ ((n - 1) * lags);
    to = sum(weights,1) ./ ((n - 1) * lags);
    cqi = mean(from);

end
