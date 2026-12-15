% [INPUT]
% r = A float t-by-n matrix (-Inf,Inf) representing the logarithmic returns.
% cds = A vector of floats [0,Inf) of length n representing the annualized credit default swap spreads in decimals.
% lb = A vector of floats [0,Inf) of length n representing the liabilities.
% f = An integer [2,n], where n is the number of firms, representing the number of systematic risk factors (optional, default=2).
% lgd = A float (0,1] representing the mean loss given default, complement to recovery rate (optional, default=0.55).
% l = A float [0.05,0.20] representing the importance sampling threshold (optional, default=0.10).
% c = An integer [50,1000] representing the number of simulated samples (optional, default=100).
% it = An integer [5,100] representing the number of iterations to perform (optional, default=5).
% minu = A float [1e-6,1) representing the minimum idiosyncratic variance (optional, default=0.005).
% lgd_samples = An integer [500,10000] representing the maximum number of portfolio scenarios per LGD simulation batch (optional, default=1000).
%
% [OUTPUT]
% dip = A float [0,Inf) representing the Distress Insurance Premium.
%
% [NOTES]
% Default probabilities use a fixed one-year horizon and the constant-hazard approximation.
% Each portfolio scenario draws independent symmetric triangular LGDs centered on lgd.
% Default twisting uses mean loss weights; likelihood ratios use the same weights, not realized LGDs.
% The premium estimates expected portfolio losses in excess-threshold scenarios, not the excess over the threshold.

function dip = distress_insurance_premium(r,cds,lb,f,lgd,l,c,it,minu,lgd_samples)

    arguments
        r
        cds
        lb
        f = 2
        lgd = 0.55
        l = 0.10
        c = 100
        it = 5
        minu = 0.005
        lgd_samples = 1000
    end

    [n,indices,r,cds,lb,f] = prepare_input(r,cds,lb,f);

    [dt,dw,ead,ead_volume,lgd_low,lgd_high] = estimate_default_parameters(cds(indices),lb(indices),lgd);

    % Even the largest possible losses among firms that can default cannot exceed l.
    if (sum(ead(dt > -Inf)) * lgd_high <= l)
        dip = 0;
        return;
    end

    % Fixed LGD and deterministic default events need no Monte Carlo estimate.
    if (lgd_low == lgd_high && all(isinf(dt) | ead == 0))
        loss = sum(dw(dt == Inf));
        dip = loss * (loss > l) * ead_volume;
        return;
    end

    b = estimate_factor_loadings(r(:,indices),f,minu);
    uniqueness = (1 - sum(b.^2,2)).^0.5;
    lgd_var = (lgd_high - lgd_low)^2 / 24;

    bi = floor(c * 0.2);
    c2 = c^2;

    a = -Inf(it,1);

    for i = 1:it
        % A normal component keeps the proposal valid even when the auxiliary
        % tail approximation or mixture fit cannot support a useful proposal.
        fh = @(x)zpdf(x,dt,dw,ead,lgd_var,b,uniqueness,l);
        x0 = rand(1,f);
        mu = zeros(1,f);
        sigma = eye(f);
        weights = 1;

        if (isfinite(fh(x0)))
            mcmc_p = [];

            try
                mcmc_p = slicesample(x0,c,'LogPDF',fh,'Thin',3,'BurnIn',bi);
            catch exception
                warning('SystemicRisk:DIPProposalFallback','Using the standard normal proposal [%s]:\n%s', ...
                    exception.identifier,getReport(exception,'extended','hyperlinks','off'));
            end

            if (~isempty(mcmc_p))
                try
                    [mu,sigma,weights] = gmm_fit(mcmc_p,2);
                catch exception
                    if (~strcmp(exception.identifier,'SystemicRisk:DIPProposalFailed'))
                        rethrow(exception);
                    end

                    warning('SystemicRisk:DIPProposalFallback','Using the standard normal proposal [%s]:\n%s', ...
                        exception.identifier,getReport(exception,'extended','hyperlinks','off'));
                end
            end
        else
            warning('SystemicRisk:DIPProposalFallback','Auxiliary log-density is not finite at initialization; using the standard normal proposal.');
        end

        [z,log_g] = gmm_evaluate(mu,sigma,weights,c);
        log_lr_z = normal_logpdf(z) - log_g;

        x = (dt.' - (z * b.')) ./ uniqueness.';
        log_phi = normal_logcdf(x);
        log_q = normal_logcdf(-x);
        [log_phi_t,log_q_t] = exponential_twist(log_phi,log_q,dw,l);

        % Draw each scenario's recovery independently of defaults and factors.
        % The LGD law is unchanged by the proposal, so its likelihood ratio is 1.
        % Batching bounds temporary memory without changing the scenario count.
        log_sum = -Inf;

        for j = 1:lgd_samples:c2
            rows = j:min(j + lgd_samples - 1,c2);
            factors = ceil(rows(:) / c);
            k = numel(rows);

            lp = log_phi_t(factors,:);
            lq = log_q_t(factors,:);
            u = log(rand(k,n));
            defaults = u < lp;
            upper = lp > lq;
            defaults(upper) = u(upper) >= lq(upper);

            recovery_loss = randtri(lgd_low,lgd,lgd_high,[k n]);
            losses = sum((recovery_loss .* ead.') .* defaults,2);
            eligible = losses > l;

            if (~any(eligible))
                continue;
            end

            % Select the realized Bernoulli log probability, avoiding 0 * Inf.
            lp0 = log_phi(factors,:);
            lq0 = log_q(factors,:);
            log_lr_e = lq0 - lq;
            log_lr_e(defaults) = lp0(defaults) - lp(defaults);
            log_payoff = log(losses(eligible)) + log_lr_z(factors(eligible)) + sum(log_lr_e(eligible,:),2);

            if (any(isnan(log_payoff) | log_payoff == Inf))
                error('SystemicRisk:DIPEstimationFailed','Invalid importance-sampling log weights.');
            end

            log_sum = logsumexp([log_sum; log_payoff],1);
        end

        a(i) = log_sum - log(c2);
    end

    if (all(a == -Inf))
        warning('SystemicRisk:DIPNoWeightedExceedance','No positive weighted distress payoff was observed in the simulation; a zero estimate does not establish an impossible event.');
    end

    dip = exp(logsumexp(a,1) - log(it) + log(ead_volume));

    if (~isfinite(dip))
        error('SystemicRisk:DIPEstimationFailed','The estimated distress insurance premium is not finite.');
    end

end

function b = estimate_factor_loadings(r,f,minu)

    rho = corr(r);
    f0 = eye(size(rho,1)) * 0.2;

    count = 0;
    delta_norm = Inf;

    while ((count < 100) && (delta_norm > 0.01))
        [v,d] = eig(rho - f0,'vector');

        [~,sort_indices] = sort(d,'descend');
        sort_indices = sort_indices(1:f);

        d = diag(max(d(sort_indices),0));
        v = v(:,sort_indices);
        b = v * sqrt(d);

        % Bound communalities during estimation to preserve positive uniqueness.
        h = sum(b.^2,2);
        indices = h > (1 - minu);
        b(indices,:) = b(indices,:) .* sqrt((1 - minu) ./ h(indices));

        f1 = diag(1 - sum(b.^2,2));
        delta = f1 - f0;

        f0 = f1;

        count = count + 1;
        delta_norm = sqrt(mean(diag(delta).^2));
    end

    uniqueness = diag(f0);

    if (~isreal(b) || any(~isfinite(b),'all') || ~isfinite(delta_norm) || any(uniqueness <= 0 | uniqueness < minu - (8 * eps())))
        error('SystemicRisk:DIPEstimationFailed','Factor-loading estimation produced invalid loadings or uniqueness.');
    end

    if (delta_norm > 0.01)
        warning('SystemicRisk:DIPFactorNonConvergence','Factor-loading estimation reached its iteration limit; retaining valid loadings.');
    end

end

function [dt,dw,ead,ead_volume,lgd_low,lgd_high] = estimate_default_parameters(cds,liabilities,lgd)

    hazard = cds ./ lgd;
    dt = norminv(-expm1(-hazard)).';
    upper = hazard > log(2);
    dt(upper) = -norminv(exp(-hazard(upper)));

    ead_volume = sum(liabilities);
    ead = (liabilities / ead_volume).';
    dw = ead .* lgd;

    lgd_low = max(0,(2 * lgd) - 1);
    lgd_high = min(1,2 * lgd);

end

function [log_phi_t,log_q_t] = exponential_twist(log_phi,log_q,w,l)

    c = size(log_phi,1);
    log_phi_t = log_phi;
    log_q_t = log_q;

    for i = 1:c
        lp = log_phi(i,:).';
        lq = log_q(i,:).';

        if (sum(w .* exp(lp)) >= l || sum(w(isfinite(lp))) <= l)
            continue;
        end

        odds = lp - lq;
        fh = @(x)sum(w .* exp(-softplus(-(odds + (x .* w))))) - l;

        if (fh(0) >= 0)
            continue;
        end

        hi = 1;

        % The derivative equation is monotonic; if the mean-loss target
        % cannot be bracketed numerically, use the untilted Bernoulli proposal.
        for j = 1:64
            if (fh(hi) >= 0)
                break;
            end

            hi = hi * 2;
        end

        if (~isfinite(fh(hi)) || fh(hi) < 0)
            continue;
        end

        [theta,~,ef] = fzero(fh,[0 hi]);

        if (ef > 0 && isfinite(theta) && theta >= 0)
            tilted = odds + (theta .* w);
            log_phi_t(i,:) = -softplus(-tilted).';
            log_q_t(i,:) = -softplus(tilted).';
        end
    end

end

function [z,log_g] = gmm_evaluate(mu,sigma,weights,c)

    f = size(mu,2);

    % Defensive mixture: the standard normal component guarantees support
    % and bounds the factor likelihood ratio by 1 / 0.1.
    defensive = 0.1;
    indices = datasample(1:numel(weights),c,'Replace',true,'Weights',weights);
    standard = rand(c,1) < defensive;
    z = randn(c,f);

    for j = 1:numel(weights)
        selected = (indices(:) == j) & ~standard;

        if (any(selected))
            z(selected,:) = mu(j,:) + (z(selected,:) * chol(sigma(:,:,j),'upper'));
        end
    end

    log_g = logsumexp([log(defensive) + normal_logpdf(z) log1p(-defensive) + mixture_logpdf(z,mu,sigma,weights)],2);

end

function [mu,sigma,weights] = gmm_fit(x,gm)

    [c,s] = size(x);

    if (~isreal(x) || any(~isfinite(x),'all') || c == 0)
        error('SystemicRisk:DIPProposalFailed','Invalid MCMC sample for Gaussian mixture estimation.');
    end

    distinct = unique(x,'rows');
    gm = min(gm,size(distinct,1));
    m = distinct(randsample(size(distinct,1),gm),:);
    distances = zeros(c,gm);

    for j = 1:gm
        distances(:,j) = sum((x - m(j,:)).^2,2);
    end

    [~,indices] = min(distances,[],2);
    r = zeros(c,gm);
    r(sub2ind([c gm],(1:c).',indices)) = 1;

    llh_old = -Inf;
    mu = zeros(1,s);
    sigma = eye(s);
    weights = 1;

    for count = 1:10000
        % Remove only components with zero responsibility mass and normalize.
        r = r(:,sum(r,1) > 0);
        r = r ./ sum(r,2);

        if (any(~isfinite(r),'all'))
            error('SystemicRisk:DIPProposalFailed','Invalid Gaussian mixture responsibilities.');
        end

        rk = size(r,2);
        rs = sum(r,1).';
        rq = sqrt(r);

        mu_new = (r.' * x) ./ rs;
        sigma_new = zeros(s,s,rk);
        weights_new = rs ./ sum(rs);

        for j = 1:rk
            x0 = x - mu_new(j,:);
            o = x0 .* rq(:,j);
            sigma_new(:,:,j) = ((o.' * o) ./ rs(j)) + (eye(s) .* 1e-6);
        end

        [log_density,rho] = mixture_logpdf(x,mu_new,sigma_new,weights_new);
        llh = mean(log_density);

        if (~isfinite(llh))
            error('SystemicRisk:DIPProposalFailed','Nonfinite Gaussian mixture log-likelihood.');
        end

        tol = 1e-6 * max(1,abs(llh));
        decrease_tol = 1e-8 * max(1,abs(llh));

        if (llh < llh_old - decrease_tol)
            warning('SystemicRisk:DIPProposalFallback','Gaussian mixture likelihood decreased; retaining the previous valid proposal.');
            return;
        end

        mu = mu_new;
        sigma = sigma_new;
        weights = weights_new;

        if (abs(llh - llh_old) <= tol)
            return;
        end

        r = exp(rho - log_density);
        llh_old = llh;
    end

    warning('SystemicRisk:DIPProposalFallback','Gaussian mixture iteration limit reached; retaining the last valid proposal.');

end

function [log_density,rho] = mixture_logpdf(x,mu,sigma,weights)

    [c,s] = size(x);
    rk = numel(weights);
    rho = zeros(c,rk);

    for j = 1:rk
        [cu,p] = chol(sigma(:,:,j),'upper');

        if (p ~= 0)
            error('SystemicRisk:DIPProposalFailed','The Gaussian mixture covariance matrix is not positive definite.');
        end

        q = (x - mu(j,:)) / cu;
        nc = (s * log(2 * pi())) + (2 * sum(log(diag(cu))));
        rho(:,j) = log(weights(j)) - ((nc + sum(q.^2,2)) / 2);
    end

    log_density = logsumexp(rho,2);

end

function r = randtri(a,b,c,size)

    if (a == c)
        r = ones(size) .* a;
        return;
    end

    d = (b - a) / (c - a);

    p = rand(size);
    r = p;

    t = ((p >= 0) & (p <= d));
    r(t) = a + sqrt(p(t) * (b - a) * (c - a));

    t = ((p <= 1) & (p > d));
    r(t) = c - sqrt((1 - p(t)) * (c - b) * (c - a));

end

function p = zpdf(z,dt,dw,ead,lgd_var,b,uniqueness,l)

    x = (dt - (b * z.')) ./ uniqueness;
    p0 = exp(normal_logcdf(x));
    q0 = exp(normal_logcdf(-x));
    mu = sum(dw .* p0);
    sigma = sqrt(sum((ead.^2 .* lgd_var .* p0) + (dw.^2 .* p0 .* q0)));

    if (sigma == 0)
        if (mu > l)
            tail = 0;
        else
            tail = -Inf;
        end
    else
        tail = normal_logcdf((mu - l) / sigma);
    end

    p = tail + normal_logpdf(z);

end

function p = normal_logpdf(z)

    p = -0.5 * (size(z,2) * log(2 * pi()) + sum(z.^2,2));

end

function p = normal_logcdf(x)

    p = zeros(size(x));
    lower = x < 0;
    z = -x(lower) ./ sqrt(2);
    p(lower) = log(erfcx(z)) - z.^2 - log(2);
    p(~lower) = log1p(-0.5 * erfc(x(~lower) ./ sqrt(2)));

end

function y = softplus(x)

    y = max(x,0) + log1p(exp(-abs(x)));

end

function y = logsumexp(x,dim)

    m = max(x,[],dim);
    shift = m;
    shift(~isfinite(shift)) = 0;
    y = m + log(sum(exp(x - shift),dim));
    y(m == -Inf) = -Inf;

end

function [n,indices,r,cds,lb,f] = prepare_input(r,cds,lb,f)

    cds = cds(:).';
    lb = lb(:).';

    indices = all(isfinite(r),1) & (std(r,0,1) > 0) & isfinite(cds) & isfinite(lb);
    n = sum(indices);

    if (n < 2)
        error('Input data must contain at least 2 valid time series without NaN values.');
    end

    if (any(cds(indices) < 0) || any(lb(indices) < 0) || ~isfinite(sum(lb(indices))) || sum(lb(indices)) <= 0)
        error('SystemicRisk:DIPEstimationFailed','CDS spreads and liabilities must be nonnegative with positive finite total liabilities.');
    end

    f = min(f,n);

end