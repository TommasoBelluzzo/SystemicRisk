% [INPUT]
% r = A vector of floats (-Inf,Inf) of length t representing the logarithmic returns.
% a = A float [0.01,0.10] representing the quantile used to calculate all the values-at-risk.
% g = A float [0.75,0.99] representing the weighting factor used to calculate the non-parametric value-at-risk (optional, default=0.98).
% u = A float [0.01,0.10] representing the target fraction of GPD tail observations (optional, default=0.05).
%
% [OUTPUT]
% var_np = A float (-Inf,0] representing the non-parametric value-at-risk.
% var_gpd = A float (-Inf,0] or NaN if the requested tail cannot be estimated from the available exceedances.
% var_gev = A float (-Inf,0] or NaN if block maxima or the extremal index cannot be estimated.
% var_sged = A float (-Inf,0] or NaN if the SGED estimation fails.

function [var_np,var_gpd,var_gev,var_sged] = catfin(r,a,g,u)

    arguments
        r
        a
        g = 0.98
        u = 0.05
    end

    persistent options_fsolve options_mle;

    if (isempty(options_fsolve))
        options_fsolve = optimset(optimset(@fsolve),'Diagnostics','off','Display','off');
        options_mle = statset('MaxIter',5000,'MaxFunEvals',10000);
    end

    r = r(:);
    t = numel(r);

    w = fliplr(((1 - g) / (1 - g^t)) .* (g .^ (0:1:t-1))).';
    h = sortrows([r w],1);
    csw = cumsum(h(:,2));
    cswa = find(csw >= a,1,'first');
    var_np = h(cswa(1),1);

    x_neg = -r;
    k = round(t * u,0);
    var_gpd = NaN;

    if (k >= 2 && k < t)
        x_neg_sorted = sort(x_neg);
        threshold = x_neg_sorted(t - k);
        excess = x_neg(x_neg > threshold) - threshold;
        zeta = numel(excess) / t;

        if (numel(excess) >= 2 && all(isfinite(excess)) && any(excess ~= excess(1)) && a <= zeta + eps())
            gpd_params = gpfit(excess);
            var_gpd = -gpinv(max(0,1 - (a / zeta)),gpd_params(1),gpd_params(2),threshold);
        end
    end

    k = max(round(nthroot(t,1.81),0),5);
    var_gev = NaN;

    if (k <= t)
        b = floor(t / k);
        block_maxima = find_block_maxima(x_neg,k,b);
        theta = find_extremal_index(x_neg,t,b);

        if (isfinite(theta) && theta > 0 && any(block_maxima ~= block_maxima(1)))
            % Constrain the finite-sample estimate to the extremal index domain.
            theta = min(theta,1);
            gev_params = gevfit(block_maxima);
            [xi,sigma,mu] = deal(gev_params(1),gev_params(2),gev_params(3));
            var_gev = -gevinv(exp(b * theta * log1p(-a)),xi,sigma,mu);
        end
    end

    try
        sged_params = mle(r,'PDF',@sgedpdf,'Start',[mean(r) std(r) 0 1],'LowerBound',[-Inf 0 -1 0],'UpperBound',[Inf Inf 1 Inf],'Options',options_mle);
        [mu,sigma,lambda,kappa] = deal(sged_params(1),sged_params(2),sged_params(3),sged_params(4));
        var_sged = fsolve(@(x)sgedcdf(x,mu,sigma,lambda,kappa)-a,0,options_fsolve);
    catch
        var_sged = NaN;
    end

    vars = [var_np var_gpd var_gev var_sged];
    vars(vars > 0) = 0;
    [var_np,var_gpd,var_gev,var_sged] = deal(vars(1),vars(2),vars(3),vars(4));

end

function block_maxima = find_block_maxima(x,k,b)

    block_maxima = zeros(k,1);
    i = 1;

    for j = 1:k
        block_maxima(j) = max(x(i:i+b-1));
        i = i + b;
    end

end

function theta = find_extremal_index(x,t,b)

    c = t - b + 1;

    [~,~,indices] = unique(x);
    counts = cumsum(accumarray(indices,1));

    ranks = counts(indices);
    ranks(isnan(x)) = 0;

    y = (1 / t) * movmax(ranks,[0 b-1],'Endpoints','discard');

    theta = ((1 / c) * sum(-b * log(y)))^-1;

end

function p = sgedcdf(x,mu,sigma,lambda,kappa)

    [t,n] = size(x);
    p = NaN(t,n);

    for i = 1:t
        for j = 1:n
            p(i) = integral(@(x)sgedpdf(x,mu,sigma,lambda,kappa),-Inf,x(i,j));
        end
    end

end

function y = sgedpdf(x,mu,sigma,lambda,kappa)

    g1 = gammaln(1 / kappa);
    g2 = gammaln(2 / kappa);
    g3 = gammaln(3 / kappa);

    a = exp(g2 - (0.5 * g1) - (0.5 * g3));
    s = sqrt(1 + (3 * lambda^2) - (4 * a^2 * lambda^2));

    theta = exp((0.5 * g1) - (0.5 * g3)) / s;
    delta = (2 * lambda * a) / s;

    c = exp(log(kappa) - (log(2 * sigma * theta) + g1));
    u = x - mu + (delta * sigma);

    y = c .* exp((-abs(u) .^ kappa) ./ ((1 + (sign(u) .* lambda)) .^ kappa) ./ theta^kappa ./ sigma^kappa);

end