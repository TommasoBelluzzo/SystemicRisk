% [INPUT]
% r = A finite float t-by-n matrix with at least two observations.
%
% [OUTPUT]
% c = A float n-by-n Ledoit-Wolf covariance matrix with sample normalization.
% alpha = A float [0,1] representing the shrinkage intensity.

function [c,alpha] = ledoit_wolf(r)

    [t,n] = size(r);
    x = r - mean(r,1);
    s = (x.' * x) / t;
    mu = trace(s) / n;

    target = mu * eye(n);
    delta = sum((s - target).^2,'all');
    
    beta = (mean(sum(x.^2,2).^2) - sum(s.^2,'all')) / t;

    if (delta > 0)
        alpha = min(max(beta / delta,0),1);
    else
        alpha = 0;
    end

    c = ((1 - alpha) .* s + alpha .* target) .* (t / (t - 1));

end