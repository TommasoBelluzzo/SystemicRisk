% [INPUT]
% x = A vector of floats (-Inf,Inf) of length t representing the first variable.
% y = A vector of floats (-Inf,Inf) of length t representing the second variable.
% a = A float [0.01,0.10] representing the probability level of the F test critical value.
% lag_max = An integer [1,Inf) representing the maximum lag order to be evaluated for both restricted and unrestricted models (optional, default=10).
% lag_sel = A string representing the lag order selection criteria (optional, default='AIC'):
%   - 'AIC' for Akaike's Information Criterion;
%   - 'BIC' for Bayesian Information Criterion;
%   - 'FPE' for Final Prediction Error;
%   - 'HQIC' for Hannan-Quinn Information Criterion.
%
% [OUTPUT]
% h0 = A boolean indicating that the null hypothesis (the first variable is not Granger-caused by the second variable) is not rejected or the test is unavailable.
% stat = A float (-Inf,Inf) representing the F test statistic (NaN if unavailable).
% cv = A float (-Inf,Inf) representing the F test critical value (NaN if unavailable).
% lag_r = An integer [1,lag_max] representing the selected lag order of the restricted model (NaN if unavailable).
% lag_u = An integer [1,lag_max] representing the selected lag order of the unrestricted model (NaN if unavailable).

function [h0,stat,cv,lag_r,lag_u] = granger_causality(x,y,a,lag_max,lag_sel)

    arguments
        x
        y
        a
        lag_max = 10
        lag_sel = 'AIC'
    end

    x = x(:);
    y = y(:);

    tx = numel(x);
    ty = numel(y);
    t = min(tx,ty);

    h0 = true;
    stat = NaN;
    cv = NaN;
    lag_r = NaN;
    lag_u = NaN;

    if (t - lag_max <= 3)
        return;
    end

    % All lag candidates and both nested models use the same finite observations.
    indices = (lag_max+1:t).';
    y_star = x(indices);
    xb = x(indices - (1:lag_max));
    yb = y(indices - (1:lag_max));

    valid = isfinite(y_star) & all(isfinite(xb),2) & all(isfinite(yb),2);
    y_star = y_star(valid);
    xb = xb(valid,:);
    yb = yb(valid,:);
    k = numel(y_star);

    crit_r = Inf(lag_max,1);
    rss_r = NaN(lag_max,1);

    for i = 1:lag_max
        x_star = [ones(k,1) xb(:,1:i)];
        [crit_r(i),rss_r(i)] = evaluate_model(y_star,x_star,lag_sel);
    end

    [crit,lag_r] = min(crit_r);

    if (crit == Inf)
        lag_r = NaN;
        return;
    end

    crit_u = Inf(lag_max,1);
    rss_u = NaN(lag_max,1);
    x_restricted = [ones(k,1) xb(:,1:lag_r)];

    for i = 1:lag_max
        x_star = [x_restricted yb(:,1:i)];
        [crit_u(i),rss_u(i)] = evaluate_model(y_star,x_star,lag_sel);
    end

    [crit,lag_u] = min(crit_u);

    if (crit == Inf)
        lag_u = NaN;
        return;
    end

    df = k - (lag_r + lag_u + 1);
    f_num = max((rss_r(lag_r) - rss_u(lag_u)) / lag_u,0);
    f_den = rss_u(lag_u) / df;

    if (isfinite(f_num) && isfinite(f_den) && f_den > 0 && df > 0)
        stat = f_num / f_den;
        cv = finv(1 - a,lag_u,df);
        h0 = stat <= cv;
    end

end

function [crit,sse] = evaluate_model(y_star,x_star,lag_sel)

    [k,d] = size(x_star);
    crit = Inf;
    sse = NaN;

    if (k <= d || rank(x_star) < d)
        return;
    end

    if (rank([x_star y_star]) == d)
        % A numerically exact fit has no estimable residual variance.
        sse = 0;
        crit = -Inf;
        return;
    end

    e = y_star - (x_star * (x_star \ y_star));
    sse = e.' * e;

    if (~isfinite(sse) || sse <= 0)
        return;
    end

    switch (lag_sel)
        case 'AIC'
            crit = (k * log(sse / k)) + (2 * d);
        case 'BIC'
            crit = (k * log(sse / k)) + (log(k) * d);
        case 'FPE'
            crit = log(sse / k) + log((k + d) / (k - d));
        otherwise
            crit = (k * log(sse / k)) + (2 * log(log(k)) * d);
    end

end