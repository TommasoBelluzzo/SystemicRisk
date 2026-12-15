% [INPUT]
% y = A vector of floats (-Inf,Inf) of length t representing the residuals.
% a = A float (0,1) representing the significance level (optional, default=0.05).
%
% [OUTPUT]
% h0 = A boolean representing the null hypothesis (residuals are normally distributed) rejection outcome.
% pval = A float [0,1] representing the test p-value.
% stat = A float (-Inf,Inf) representing the normalized test statistic.
%
% [NOTES]
% When residuals are leptokurtic, the Shapiro-Francia test is performed.
% When residuals are platykurtic, the Shapiro-Wilk test is performed.

function [h0,pval,stat] = shapiro_test(y,a)

    arguments
        y
        a = 0.05
    end

    y = y(:);
    y = sort(y);

    if (kurtosis(y) > 3)
        [pval,stat] = shapiro_francia(y);
    else
        [pval,stat] = shapiro_wilks(y);
    end

    h0  = (a >= pval);

end

function [pval,stat] = shapiro_francia(x)

    n = numel(x);

    x0 = x - mean(x);
    m = norminv(((1:n).' - 0.375) ./ (n + 0.25));
    w = (1 / sqrt(m.' * m)) .* m;
    k = (w.' * x)^2 / (x0.' * x0);

    nu = log(n);
    u1 = log(nu) - nu;
    u2 = log(nu) + (2 / nu);

    mu = -1.27250 + (1.05210 * u1);
    sigma = 1.03080 - (0.26758 * u2);

    stat = (log(1 - k) - mu) / sigma;
    pval = normcdf(stat,0,1,'upper');

end

function [pval,stat] = shapiro_wilks(x)

    n = numel(x);
    x0 = x - mean(x);
    
    m = norminv(((1:n).' - 0.375) ./ (n + 0.25));
    mm = m.' * m;

    c = (1 / sqrt(mm)) .* m;
    u = 1 / sqrt(n);

    pc_1 = [-2.7060560  4.434685 -2.071190 -0.147981 0.221157 c(n)];
    pc_2 = [-3.5826330  5.682633 -1.752461 -0.293762 0.042981 c(n - 1)];
    pc_3 = [-0.0006714  0.025054 -0.399780  0.544000];
    pc_4 = [-0.0020322  0.062767 -0.778570  1.382200];
    pc_5 = [ 0.0038915 -0.083751 -0.310820 -1.586100];
    pc_6 = [ 0.0030302 -0.082676 -0.480300];
    pc_7 = [ 0.459 -2.273];

    w = zeros(n,1);
    w(n) = polyval(pc_1,u);
    w(1) = -w(n);

    if (n >= 6)
        off = 3:n-3+1;

        w(n-1) = polyval(pc_2,u);
        w(2) = -w(n-1);

        phi = (mm - (2 * m(n)^2) - (2 * m(n-1)^2)) /  (1 - (2 * w(n)^2) - (2 * w(n-1)^2));
    else
        off = 2:n-2+1;

        if (n == 3)
            w(1) = 1 / sqrt(2);
            w(n) = -w(1);

            phi = 1;
        else
            phi = (mm - (2 * m(n)^2)) / (1 - (2 * w(n)^2));
        end
    end

    w(off) = m(off) ./ sqrt(phi);

    k = (w.' * x)^2 / (x0.' * x0);

    if (n == 3)
        mu = 0;
        sigma = 1;
        kn = 0;
    elseif ((n >= 4) && (n <= 11))
        mu = polyval(pc_3,n);
        sigma = exp(polyval(pc_4,n));    
        gamma = polyval(pc_7,n);
        kn = -log(gamma - log(1 - k));
    else
        ln = log(n);
        mu = polyval(pc_5,ln);
        sigma = exp(polyval(pc_6,ln));
        kn = log(1 - k);
    end

    stat = (kn - mu) / sigma;

    if (n == 3)
        pval = (6 / pi()) * (asin(sqrt(k)) - asin(sqrt(0.75)));
    else
        pval = 1 - normcdf(stat,0,1);
    end

end