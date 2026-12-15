% [INPUT]
% y = A vector of finite floats of length t >= 3 representing the residuals.
% a = A float (0,1) representing the significance level (optional, default=0.05).
%
% [OUTPUT]
% h0 = A boolean representing the null hypothesis (absence of ARCH effects) rejection outcome.
% pval = A float [0,1] representing the test p-value.
% stat = A non-negative float representing the test statistic.
%
% [NOTES]
% The test uses a fixed lag order of 1.
% The test statistic is asymptotically chi-square distributed with 1 degree of freedom.
% The test statistic is undefined when the squared residuals used as the regression response are constant.

function [h0,pval,stat] = arch_test(y,a)

    arguments
        y
        a = 0.05
    end

    y = y(:).^2;
    t = numel(y) - 1;

    x = [ones(t,1) y(1:end-1)];
    y = y(2:end);

    yh = x * (x \ y);

    yh = yh - mean(yh);
    y = y - mean(y);

    stat = t * ((yh.' * yh) / (y.' * y));
    pval = gammainc(stat / 2,0.5,'upper');

    h0 = (a >= pval);

end