% [INPUT]
% r = A float t-by-n matrix (-Inf,Inf) representing the logarithmic returns.
% pods_ref = A vector of floats (0,1) of length n representing the historical reference probabilities of default.
% pods = A vector of floats (0,1) of length n representing the current probabilities of default.
% md = A string representing the multivariate distribution used by the model:
%   - 'N' for normal distribution;
%   - 'T' for Student's T distribution.
%
% [OUTPUT]
% g = A boolean 2^n-by-n matrix representing the posterior density orthants.
% p = A column vector of floats [0,1] of length 2^n representing the posterior density probabilities.

function [g,p] = cimdo(r,pods_ref,pods,md)

    persistent options_mvncdf options_mvtcdf options_objective;

    if (isempty(options_mvncdf))
        options_mvncdf = optimset(optimset(@fsolve),'Algorithm','trust-region-dogleg','Diagnostics','off','Display','off','Jacobian','on','TolFun',1e-8,'TolX',1e-8);
        options_mvtcdf = optimset(optimset(@fsolve),'Algorithm','trust-region-dogleg','Diagnostics','off','Display','off','Jacobian','off','TolFun',1e-8,'TolX',1e-8);
        options_objective = optimset(optimset(@fsolve),'Display','none','TolFun',1e-6,'TolX',1e-6);
    end

    pods_ref = pods_ref(:);
    pods = pods(:);

    n = size(r,2);
    k = 2^n;
    g = dec2bin(0:(2^n - 1),n) - '0';

    rn = (r - mean(r)) ./ std(r);
    c = cov(rn);

    q = NaN(k,1);

    if (strcmp(md,'N'))
        dts = -norminv(pods_ref);
        u = integration_points(n - 1);

        for i = 1:k
            g_i = g(i,:).';
            lb = min([(-Inf * ~g_i) dts],[],2);
            ub = max([(Inf * g_i) dts],[],2);

            q(i) = mvncdf_fast(c,lb,ub,options_mvncdf,u);
        end
    else
        params = mle(rn(:),'Distribution','tLocationScale');
        df = max(1.01,min(params(3),6));

        dts = -tinv(pods_ref,df);
        u = integration_points(n);

        for i = 1:k
            g_i = g(i,:).';
            lb = min([(-Inf * ~g_i) dts],[],2);
            ub = max([(Inf * g_i) dts],[],2);

            q(i) = mvtcdf_fast(c,df,lb,ub,options_mvtcdf,u);
        end
    end

    if (~isreal(q) || any(~isfinite(q) | q <= 0))
        p = NaN(k,1);
        return;
    end

    q = log(q) - log(sum(q));

    % Use the smaller marginal tail to preserve relative accuracy near zero and one.
    indices = pods > 0.5;
    g_constraints = g;
    g_constraints(:,indices) = 1 - g_constraints(:,indices);
    pods_constraints = min(pods,1 - pods);

    x0 = [-1; zeros(n,1)];
    [sol,f,ef] = fsolve(@(x)objective(x,pods_constraints,g_constraints,q),x0,options_objective);

    if (~valid_solution(sol,f,ef))
        p = NaN(k,1);
        return;
    end

    [~,p] = objective(sol,pods_constraints,g_constraints,q);
    f = ((g_constraints.' * p) - pods_constraints) ./ pods_constraints;

    if (~isreal(p) || any(~isfinite(p) | p < 0) || any(~isfinite(f)) || norm(f,Inf) > 1e-6)
        p = NaN(k,1);
        return;
    end

    if (ef == 0)
        warning('SystemicRisk:CIMDOBudgetExhausted','The CIMDO posterior solver reached its iteration or function evaluation limit with a numerically valid solution.');
    end

end

function u = integration_points(n)

    % Use a fixed scramble for repeatable integration without changing the caller's stream.
    stream = RandStream.getGlobalStream();
    cleanup = onCleanup(@()RandStream.setGlobalStream(stream));
    RandStream.setGlobalStream(RandStream('mt19937ar','Seed',12345));

    u = net(scramble(sobolset(n),'MatousekAffineOwen'),256).';
    u(u == 0) = eps() / 2;
    u(u == 1) = 1 - eps() / 2;

end

function [cp,l,u] = cholperm(n,c,l,u)

    s2p = sqrt(2 * pi());

    cp = zeros(n,n);
    z = zeros(n,1);

    for i = 1:n
        i_seq = 1:(i - 1);
        in_seq = i:n;
        ipn_seq = (i + 1):n;

        cp_off = cp(in_seq,i_seq);
        z_off = z(i_seq);
        cpz = cp_off * z_off;

        d = diag(c);
        s = d(in_seq) - sum(cp_off.^2,2);
        s(s < 0) = eps();
        s = sqrt(s);

        lt = (l(in_seq) - cpz) ./ s;
        ut = (u(in_seq) - cpz) ./ s;

        p = Inf(n,1);
        p(in_seq) = logprobs(lt,ut);

        [~,k] = min(p);
        jk = [i k];
        kj = [k i];

        c(jk,:) = c(kj,:);
        c(:,jk) = c(:,kj);

        cp(jk,:) = cp(kj,:);
        l(jk) = l(kj);
        u(jk) = u(kj);

        s = c(i,i) - sum(cp(i,i_seq).^2);
        s(s < 0) = eps();

        cp(i,i) = sqrt(s);
        cp(ipn_seq,i) = (c(ipn_seq,i) - (cp(ipn_seq,i_seq) * (cp(i,i_seq)).')) / cp(i,i);

        cp_ii = cp(i,i);
        cpz = cp(i,i_seq) * z(i_seq);
        lt = (l(i) - cpz) / cp_ii;
        ut = (u(i) - cpz) / cp_ii;

        w = logprobs(lt,ut);
        z(i) = (exp((-0.5 * lt.^2) - w) - exp((-0.5 * ut.^2) - w)) / s2p;
    end

end

function p = logprobs(a,b)

    p = zeros(size(a));
    l2 = log(2);
    s2 = sqrt(2);

    a_indices = a > 0;

    if (any(a_indices))
        x = a(a_indices);
        pa = (-0.5 * x.^2) - l2 + reallog(erfcx(x / s2));

        x = b(a_indices);
        pb = (-0.5 * x.^2) - l2 + reallog(erfcx(x / s2));

        p(a_indices) = pa + log1p(-exp(pb - pa));
    end

    b_indices = b < 0;

    if (any(b_indices))
        x = -a(b_indices);
        pa = (-0.5 * x.^2) - l2 + reallog(erfcx(x / s2));

        x = -b(b_indices);
        pb = (-0.5 * x.^2) - l2 + reallog(erfcx(x / s2));

        p(b_indices) = pb + log1p(-exp(pa - pb));
    end

    indices = ~a_indices & ~b_indices;

    if (any(indices))
        pa = erfc(-a(indices) / s2) / 2;
        pb = erfc(b(indices) / s2) / 2;
        p(indices) = log1p(-pa - pb);
    end

end

function y = mvncdf_fast(c,lb,ub,options,u)

    n = size(c,1);

    [cp,lb,ub] = cholperm(n,c,lb,ub);
    d = diag(cp);

    if any(d < eps())
        y = NaN;
        return;
    end

    lb = lb ./ d;
    ub = ub ./ d;
    cp = (cp ./ repmat(d,1,n)) - eye(n);

    [sol,f,ef] = fsolve(@(x)mvncdf_fast_psi(x,cp,lb,ub),zeros(2 * (n - 1),1),options);

    if (~valid_solution(sol,f,ef))
        y = NaN;
        return;
    end

    mu = zeros(n,1);
    mu(1:n-1) = sol(n:2*n-2);

    y = integrate_normal(cp,lb,ub,mu,u);

    if (ef == 0 && isfinite(y) && y > 0)
        warning('SystemicRisk:CIMDOBudgetExhausted','The CIMDO Gaussian tilting solver reached its iteration or function evaluation limit with a numerically valid solution.');
    end

end

function [g,j] = mvncdf_fast_psi(y,cp,lb,ub)

    d = size(cp,1);
    d_seq = 1:(d - 1);

    x = zeros(d,1);
    x(d_seq) = y(d_seq);

    mu = zeros(d,1);
    mu(d_seq) = y(d:end);

    c = zeros(d,1);
    c(2:d) = cp(2:d,:) * x;

    lt = lb - mu - c;
    ut = ub - mu - c;

    a = ut;
    indices = isinf(ut);
    a(indices) = -lt(indices);
    w = log_normal_cdf(a);
    pd = sqrt(2 * pi());
    pl = exp((-0.5 * lt.^2) - w) / pd;
    pu = exp((-0.5 * ut.^2) - w) / pd;
    p = pl - pu;

    dfdx = -mu(d_seq) + (p.' * cp(:,d_seq)).';
    dfdm = mu - x + p;
    g = [dfdx; dfdm(d_seq)];

    lt(isinf(lt)) = 0;
    ut(isinf(ut)) = 0;

    dp = -p.^2 + (lt .* pl) - (ut .* pu);
    dl = repmat(dp,1,d) .* cp;

    mx = -eye(d) + dl;
    mx = mx(d_seq,d_seq);

    xx = cp.' * dl;
    xx = xx(d_seq,d_seq);

    j = [xx mx.'; mx diag(1 + dp(d_seq))];

end

function y = mvtcdf_fast(c,df,lb,ub,options,u)

    n = size(c,1);

    [cp,lb,ub] = cholperm(n,c,lb,ub);
    d = diag(cp);

    if any(d < eps())
        y = NaN;
        return;
    end

    lb = lb ./ d;
    ub = ub ./ d;
    cp = (cp ./ repmat(d,1,n)) - eye(n);

    x0 = zeros(2 * n,1);
    x0(2 * n) = sqrt(df);
    x0(n) = log(sqrt(df));

    [sol,f,ef] = fsolve(@(x)mvtcdf_fast_psi(x,cp,df,lb,ub),x0,options);

    if (~valid_solution(sol,f,ef))
        y = NaN;
        return;
    end

    mu = sol((n + 1):end);
    eta = mu(n);
    mu(n) = 0;

    y = integrate_student(cp,lb,ub,mu,u,df,eta);

    if (ef == 0 && isfinite(y) && y > 0)
        warning('SystemicRisk:CIMDOBudgetExhausted','The CIMDO Student''s t tilting solver reached its iteration or function evaluation limit with a numerically valid solution.');
    end

end

function g = mvtcdf_fast_psi(y,cp,df,lb,ub)

    d = size(cp,1);
    d_seq = 1:(d - 1);

    x = zeros(d,1);
    x(d_seq) = y(d_seq);

    mu = zeros(d,1);
    mu(d_seq) = y(d+1:2*d-1);

    r = exp(y(d));
    eta = y(2 * d);

    lb = lb ./ sqrt(df);
    ub = ub ./ sqrt(df);

    c = zeros(d,1);
    c(2:d) = cp(2:d,:) * x;

    lt = (r * lb) - mu - c;
    ut = (r * ub) - mu - c;

    w = logprobs(lt,ut);
    pd = sqrt(2 * pi());
    pl = exp((-0.5 * lt.^2) - w) / pd;
    pu = exp((-0.5 * ut.^2) - w) / pd;
    p = pl - pu;

    dfdx = -mu(d_seq) + (p.' * cp(:,d_seq)).';
    dfdm = mu - x + p;

    lb(isinf(lb)) = 0;
    ub(isinf(ub)) = 0;

    dfdr = ((df - 1) / r) - eta + sum((ub .* pu) - (lb .* pl));
    dfde = eta - r + exp((-0.5 * eta^2) - logprobs(-Inf,eta)) / pd;

    g = [dfdx; dfdm(d_seq); dfdr; dfde];

end

function y = integrate_normal(cp,lb,ub,mu,u)

    % Specialized one-sided intervals; no generic interval subtraction.
    n = numel(mu);
    m = size(u,2);
    x = zeros(n - 1,m);
    w = zeros(1,m);
    s = 1 - 2 * isinf(ub);
    b = lb;
    b(s == 1) = ub(s == 1);
    b = s .* (b - mu);
    s2 = sqrt(2);

    for i = 1:n
        a = b(i);
        if (i > 1)
            a = a - s(i) * (cp(i,1:i-1) * x(1:i-1,:));
        end
        lp = log_normal_cdf(a);
        w = w + lp;
        if (i < n)
            v = exp(lp) .* u(i,:);
            x(i,:) = mu(i) - s(i) * s2 * erfcinv(2 * v);
            if (any(~isfinite(x(i,:))))
                y = NaN;
                return;
            end
            w = w - mu(i) * x(i,:);
        end
    end

    if (any(~isfinite(w)))
        y = NaN;
        return;
    end
    maximum = max(w);
    y = exp(0.5 * sum(mu.^2) + maximum + log(mean(exp(w - maximum))));

end

function p = log_normal_cdf(a)

    % Fast central evaluation, with stable logarithmic evaluation in the tail.
    p = log(0.5 * erfc(-a / sqrt(2)));
    indices = a < -10;
    x = a(indices);
    p(indices) = -0.5 * x.^2 - log(2) + log(erfcx(-x / sqrt(2)));

end

function y = integrate_student(cp,lb,ub,mu,u,df,eta)

    n = numel(mu);
    m = size(u,2);
    x = zeros(n - 1,m);
    % R ~ N(eta,1) truncated to (0,Inf), then reweight to chi(df).
    w = logprobs(-Inf,eta);
    r = eta - norminv(exp(w + log(u(1,:))));

    if (any(~isfinite(r) | r <= 0))
        y = NaN;
        return;
    end

    log_weights = (log(2 * pi()) / 2) - gammaln(df / 2) - (log(2) * ((df / 2) - 1)) + ...
        (0.5 * eta^2) - (r * eta) + ((df - 1) * log(r)) + w;
    r = r / sqrt(df);
    u = u(2:end,:);

    for i = 1:n
        c = zeros(1,m);

        if (i > 1)
            c = cp(i,1:i-1) * x(1:i-1,:);
        end

        lt = (r * lb(i)) - mu(i) - c;
        ut = (r * ub(i)) - mu(i) - c;
        w = logprobs(lt,ut);
        log_weights = log_weights + w + (0.5 * mu(i)^2);

        if (i < n)
            % Each CIMDO interval is one-sided. Sample via the small tail.
            v = exp(w + log(u(i,:)));

            if (isinf(lb(i)))
                x(i,:) = mu(i) + norminv(v);
            else
                x(i,:) = mu(i) - norminv(v);
            end

            if (any(~isfinite(x(i,:))))
                y = NaN;
                return;
            end

            log_weights = log_weights - (x(i,:) * mu(i));
        end
    end

    % Final coordinate integrated analytically (its tilt is zero).
    if (any(~isfinite(log_weights)))
        y = NaN;
        return;
    end

    maximum = max(log_weights);
    y = exp(maximum + log(mean(exp(log_weights - maximum))));

end

function [f,p] = objective(x,pods,g,q)

    mu = x(1);
    lambda = x(2:end);

    lp = q - (1 + mu + (g * lambda));
    maximum = max(lp);
    w = exp(lp - maximum);
    mass = log(sum(w));
    f = [maximum + mass; log(g.' * w) - mass - log(pods)];

    if (nargout > 1)
        p = w ./ sum(w);
    end

end

function valid = valid_solution(sol,f,ef)

    valid = ef >= 0 && isreal(sol) && all(isfinite(sol)) && isreal(f) && all(isfinite(f)) && norm(f,Inf) <= 1e-6;

end
