% [INPUT]
% va = A vector of floats [0,Inf) of length k representing the market value of assets.
% vas = A float (0,Inf) representing the annualized volatility of asset returns.
% db = A float or a vector of floats [0,Inf) of length k representing the default barrier.
% r = A float or a vector of floats (-Inf,Inf) of length k representing the annualized risk-free interest rate.
% t = A float or a vector of floats (0,Inf) of length k representing the time to maturity of default barrier.
% car = A float [0.03,0.20] representing the capital adequacy ratio used to calculate the Distance to Capital (optional, default=0.08).
%
% [OUTPUT]
% d2d = A column vector of floats (-Inf,Inf) of length k representing the Distance to Default.
% d2c = A column vector of floats (-Inf,Inf) of length k representing the Distance to Capital.

function [d2d,d2c] = default_metrics(va,vas,db,r,t,car)

    arguments
        va
        vas
        db
        r
        t
        car = 0.08
    end

    va = va(:);
    db = db(:);
    r = r(:);
    t = t(:);

    if (~isreal(vas) || ~isfinite(vas) || vas <= 0)
        error('SystemicRisk:DefaultMetricsEstimationFailed','Standardized default distances require positive finite asset volatility.');
    end

    rst = (r + (0.5 * vas^2)) .* t;
    st = vas .* sqrt(t);

    d1 = (log(va ./ db) + rst) ./ st;
    d2d = d1 - st;

    d1 = (log(va ./ ((1 / (1 - car)) .* db)) + rst) ./ st;
    d2c = d1 - st;

end