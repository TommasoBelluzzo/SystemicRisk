% [INPUT]
% va = A vector of floats [0,Inf) of length n representing the market values of assets.
% vap = Input argument representing the distributional parameters of assets whose type depends on the chosen option pricing model:
%   - for Black-Scholes-Merton, a float [0,Inf) representing the annualized volatility of assets;
%   - for Gram-Charlier, a row vector of floats (-Inf,Inf) of length 3 whose values represent respectively the annualized volatility, skewness and excess kurtosis of assets.
% cds = A vector of floats [0,Inf) of length n representing the annualized credit default swap spreads in decimals.
% db = A float or a vector of floats [0,Inf) of length n representing the default barrier.
% r = A float or a vector of floats (-Inf,Inf) of length n representing the annualized risk-free interest rate.
% t = A float or a vector of floats (0,Inf) of length n representing the time to maturity of default barrier.
%
% [OUTPUT]
% el = A column vector of floats [0,Inf) of length n representing the expected losses.
% cl = A column vector of floats [0,Inf) of length n representing the contingent liabilities.
% a = A column vector of floats [0,1] of length n representing the contingent alphas.

function [el,cl,a] = contingent_claims_analysis(va,vap,cds,db,r,t)

    va = va(:);
    cds = cds(:);
    db = db(:);
    r = r(:);
    t = t(:);

    n = numel(va);

    if (isscalar(cds))
        cds = repmat(cds,n,1);
    end

    if (isscalar(db))
        db = repmat(db,n,1);
    end

    if (isscalar(r))
        r = repmat(r,n,1);
    end

    if (isscalar(t))
        t = repmat(t,n,1);
    end

    s = vap(1);
    st = sqrt(t);
    sst = s .* st;

    dbd = db .* exp(-r .* t);

    rd = min(va,dbd);
    el = max(dbd - va,0);

    indices = va > 0 & dbd > 0 & sst > 0;

    d1 = zeros(n,1);
    d1(indices) = ((log(va(indices)) - log(dbd(indices))) ./ sst(indices)) + (sst(indices) / 2);
    d2 = d1 - sst;

    n1 = normcdf(-d1(indices));

    rd(indices) = (va(indices) .* n1) + (dbd(indices) .* normcdf(d2(indices)));
    el(indices) = (dbd(indices) .* normcdf(-d2(indices))) - (va(indices) .* n1);

    if (numel(vap) == 3)
        pdf = normpdf(d1);
        indices = indices & pdf > 0;

        z = d1(indices);
        v = sst(indices);
        g = vap(2) ./ st(indices);
        k = vap(3) ./ t(indices);

        t1 = (g / 6) .* ((2 .* v) - z);
        t2 = (k / 24) .* (1 - z.^2 + (3 .* z .* v) - (3 .* v.^2));

        correction = va(indices) .* pdf(indices) .* v .* (t1 - t2);

        rd(indices) = rd(indices) - correction;
        el(indices) = el(indices) + correction;
    end

    rd = min(max(rd,0),min(va,dbd));
    el = min(max(el,max(dbd - va,0)),dbd);

    indices = cds > 0 & el > 0;
    multiplier = max(0.5,(db(indices) ./ rd(indices)) - 1);
    cds_put_price = zeros(n,1);
    cds_put_price(indices) = -dbd(indices) .* expm1(-cds(indices) .* multiplier .* t(indices));

    cl = max(el - cds_put_price,0);

    indices = el > 0;
    a = zeros(n,1);
    a(indices) = cl(indices) ./ el(indices);

end