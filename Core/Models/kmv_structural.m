% [INPUT]
% eq = A vector of floats (0,Inf) of length k representing the market value of equity.
% db = A float or a vector of floats [0,Inf) of length k representing the default barrier.
% r = A float or a vector of floats (-Inf,Inf) of length k representing the annualized risk-free interest rate.
% t = A float or a vector of floats (0,Inf) of length k representing the time to maturity of default barrier.
% op = A string representing the option pricing model used by the Systemic CCA framework (optional, default='BSM'):
%   - 'BSM' for Black-Scholes-Merton;
%   - 'GC' for Gram-Charlier.
%
% [OUTPUT]
% va = A column vector of floats of length k representing the value of assets.
% vap = Output argument representing the distributional parameters of assets whose type depends on the chosen option pricing model:
%   - for Black-Scholes-Merton, a float [0,Inf) representing the annualized volatility of assets;
%   - for Gram-Charlier, a row vector of floats (-Inf,Inf) of length 3 whose values represent respectively the annualized volatility, skewness and excess kurtosis of assets.

function [va,vap] = kmv_structural(eq,db,r,t,op)

    arguments
        eq
        db
        r
        t
        op = 'BSM'
    end

    [eq,db,r,t] = prepare_input(eq,db,r,t);

    st = sqrt(t);
    dbd = db .* exp(-r .* t);
    sk = sqrt(numel(eq));

    va = eq + dbd;
    va_r = diff(log(va));
    va_s = sqrt(252) * std(va_r);

    count = 0;
    error_norm = Inf;
    tol = 1e-6;

    while ((count < 10000) && (error_norm > tol))
        va_old = va;
        sst = va_s .* st;
        indices = dbd > 0 & sst > 0;

        d1 = ((log(va_old(indices)) - log(dbd(indices))) ./ sst(indices)) + (sst(indices) / 2);
        d2 = d1 - sst(indices);

        va = eq + dbd;
        va(indices) = eq(indices) + ((va_old(indices) .* normcdf(-d1)) + (dbd(indices) .* normcdf(d2)));

        va_r = diff(log(va));
        va_s = sqrt(252) * std(va_r);

        count = count + 1;
        error_norm = norm((va - va_old) ./ va_old) / sk;
    end

    if (error_norm > tol)
        warning('SystemicRisk:KMVNonConvergence','KMV reached its iteration limit (relative asset change %.6g).',error_norm);
    end

    if (strcmp(op,'BSM'))
        vap = va_s;
    elseif (va_s == 0)
        vap = [0 0 0];
    else
        va_g = skewness(va_r,0) / sqrt(252);
        va_k = (kurtosis(va_r,0) - 3) / 252;

        vap = [va_s va_g va_k];
    end

end

function [eq,db,r,t] = prepare_input(eq,db,r,t)

    eq = eq(:);
    n = numel(eq);
    data = {db(:) r(:) t(:)};

    for i = 1:numel(data)
        if (numel(data{i}) == 1)
            data{i} = repmat(data{i},n,1);
        end
    end

    [db,r,t] = deal(data{:});

end