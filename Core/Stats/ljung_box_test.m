% [INPUT]
% y = A vector of finite floats of length t >= 2 representing the residuals.
% a = A float (0,1) representing the significance level (optional, default=0.05).
%
% [OUTPUT]
% h0 = A boolean representing the null hypothesis (absence of autocorrelation) rejection outcome.
% pval = A float [0,1] representing the test p-value.
% stat = A non-negative float representing the test statistic.
%
% [NOTES]
% The test uses a lag order of min(20,t-1).
% The test statistic is asymptotically chi-square distributed with degrees of freedom equal to the lag order.
% The test statistic is undefined when the residuals are constant.

function [h0,pval,stat] = ljung_box_test(y,a)

    arguments
        y
        a = 0.05
    end

    y = y(:);
    t = numel(y);
    l = min(20,t - 1);

    y = y - mean(y);
    d = y.' * y;

    acf = zeros(l,1);

    for i = 1:l
        acf(i) = (y(1:t-i).' * y(i+1:t)) / d;
    end

    stat = t * (t + 2) * sum(acf.^2 ./ (t - (1:l).'));
    pval = gammainc(stat / 2,l / 2,'upper');

    h0 = (a >= pval);

end