% [INPUT]
% r = A float t-by-n matrix (-Inf,Inf) representing the logarithmic returns.
% f = A float [0.2,0.8] representing the percentage of components to include in the computation of the Absorption Ratio (optional, default=0.2).
%
% [OUTPUT]
% ar = A float [0,1] representing the Absorption Ratio.
% cs = A float [0,Inf) representing the Correlation Surprise.
% ti = A float [0,Inf) representing the Turbulence Index.
%
% [NOTES]
% Absorption Ratio uses the sample covariance. Correlation Surprise and
% Turbulence Index use Ledoit-Wolf shrinkage only for non-positive-definite
% or ill-conditioned covariance matrices (rcond < 1e-10).
% Undefined measures are returned as NaN.

function [ar,cs,ti] = component_metrics(r,f)

    arguments
        r
        f = 0.2
    end

    r(:,any(isnan(r),1)) = [];
    fc = max(round(size(r,2) * f,0),1);

    ar = NaN;
    cs = NaN;
    ti = NaN;

    c = cov(r);
    total = trace(c);

    if (~isfinite(total) || total <= 0)
        return;
    end

    e = sort(eig(c),'descend');
    ar = sum(e(1:fc)) / total;

    [~,p] = chol(c);

    if (p ~= 0 || rcond(c) < 1e-10)
        c = ledoit_wolf(r);
        [~,p] = chol(c);

        if (p ~= 0 || rcond(c) < 1e-10)
            return;
        end
    end

    v = r(end,:) - mean(r(1:end-1,:),1);
    vt = v.';

    ti = (v / c) * vt;
    benchmark = sum(v.^2 ./ diag(c).');

    if (benchmark > 0)
        cs = ti / benchmark;
    end

end
