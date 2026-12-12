% [INPUT]
% data = A float t-by-n matrix {~} representing the model input, defined as follows:
%   - for Baseline MEM:
%     * first column: endogenous variable (0,Inf), mandatory;
%     * other columns: exogenous variables (-Inf,Inf), optional, shifted to nonnegative support if needed;
%   - for Asymmetric MEM and Asymmetric Power MEM:
%     * first column: endogenous variable (0,Inf), mandatory;
%     * second column: logarithmic returns (-Inf,Inf), mandatory;
%     * other columns: exogenous variables (-Inf,Inf), optional, shifted to nonnegative support if needed;
%   - for Spline MEM:
%     * first column: endogenous variable (0,Inf), mandatory;
%     * other columns: exogenous variables (-Inf,Inf), optional, used without shifting.
% type = A string representing the model type:
%   - 'B' for Baseline MEM;
%   - 'A' for Asymmetric MEM;
%   - 'P' for Asymmetric Power MEM;
%   - 'S' for Spline MEM.
% q = An integer [1,Inf) representing the first order of the model (optional, default=1).
% p = An integer [1,Inf) representing the second order of the model (optional, default=1).
%
% [OUTPUT]
% m = A column vector of floats (-Inf,Inf) of length t representing the conditional means.
% e = A column vector of floats (-Inf,Inf) of length t representing the Cox-Snell residuals.
% mem_params = A vector of floats (-Inf,Inf) representing the MEM parameters.
% dist_params = A vector of floats (-Inf,Inf) representing the distribution parameters.

function [mu,e,mem_params,dist_params] = multiplicative_error(data,type,q,p)

    arguments
        data
        type
        q = 1
        p = 1
    end

    persistent options;

    if (isempty(options))
        options = optimset(optimset(@fmincon),'Algorithm','sqp','Diagnostics','off','Display','off','TolFun',1e-6);
    end

    [v,d,z,type] = prepare_input(data,type);

    if (strcmp(type,'S'))
        [params,mu,e,dist_params] = multiplicative_error_spline(v,z,q,p,options);
    else
        switch (type)
            case 'B'
                [params,mu,e] = multiplicative_error_baseline(v,z,q,p,options);
            case 'A'
                [params,mu,e] = multiplicative_error_asymmetric(v,d,z,q,p,options);
            otherwise
                [params,mu,e] = multiplicative_error_asymmetric_power(v,d,z,q,p,options);
        end

        [e,dist_params] = transform_mem_residuals(e,params(end));
    
        if (~isreal(e) || any(~isfinite(e) | e < 0))
            error('SystemicRisk:MEMEstimationFailed','MEM Cox-Snell residuals are invalid.');
        end
    end

    mem_params = params(1:end-1);

end

function [params,mu,e] = multiplicative_error_baseline(v,z,q,p,options)

    vn = numel(v);
    vm = mean(v);
    v_log = log(v);

    zn = size(z,2);

    offset = max([zn q p]);

    qp = q + p;
    qpz = qp + zn;

    tol = 2 * options.TolCon;

    x0 = [(ones(q,1) .* (0.10 / q)); (ones(p,1) .* (0.75 / p)); (ones(zn,1) .* (0.01 / zn)); 0.5];
    ai = [[-eye(qpz) zeros(qpz,1)]; [ones(1,qpz) 0]];
    bi = [(ones(qpz,1) .* -tol); (1 - tol)];
    lb = ones(qpz + 1,1) .* tol;
    ub = [Inf(q,1); ones(p,1); Inf(zn + 1,1);];

    [params,mu,e,ll,ef] = fit_mem(@(x)likelihood(x,v,v_log,z,vn,vm,zn,q,p,offset,qp,qpz),x0,ai,bi,lb,ub,options);

    if (~isfinite(ll))
        error('SystemicRisk:MEMEstimationFailed','Baseline MEM estimation failed (exit flag %d).',ef);
    elseif (ef == 0)
        warning('SystemicRisk:MEMNonConvergence','Baseline MEM optimization reached its iteration or evaluation limit; retaining a valid solution.');
    end

    function [ll,mu,e] = likelihood(x,v,v_log,z,vn,vm,zn,q,p,offset,qp,qpz)

        a = x(1:q);
        b = x(q+1:qp);
        y = x(qp+1:qpz);
        o = 1 - sum(a) - sum(b) - sum(y);

        mu = zeros(vn,1);
        mu(1:offset) = vm;

        for i = offset+1:vn
            mu_i = o;

            for j = 1:q
                mu_i = mu_i + (a(j) * v(i - j));
            end

            for j = 1:p
                mu_i = mu_i + (b(j) * mu(i - j));
            end

            for j = 1:zn
                mu_i = mu_i + (y(j) * z(i - j,j));
            end

            mu(i) = mu_i;
        end

        e = v ./ mu;

        ll = generalized_gamma_likelihood(v_log,mu,e,x(end));

    end

end

function [params,mu,e] = multiplicative_error_asymmetric(v,d,z,q,p,options)

    vn = numel(v);
    vm = mean(v);
    v_log = log(v);

    zn = size(z,2);

    offset = max([zn q p]);

    q2 = q * 2;
    q2p = q2 + p;
    q2pz = q2p + zn;

    tol = 2 * options.TolCon;

    x0 = [(ones(q,1) .* (0.05 / q)); (ones(q,1) .* (0.10 / q)); (ones(p,1) .* (0.70 / p)); (ones(zn,1) .* (0.01 / zn)); 0.5];
    ai = [[-eye(q2pz) zeros(q2pz,1)]; [ones(1,q) (ones(1,q) .* 0.5) ones(1,p) ones(1,zn) 0]];
    bi = [(ones(q2pz,1) .* -tol); (1 - tol)];
    lb = ones(q2pz + 1,1) .* tol;
    ub = [Inf(q2,1); ones(p,1); Inf(zn + 1,1);];

    [params,mu,e,ll,ef] = fit_mem(@(x)likelihood(x,v,v_log,d,z,vn,vm,zn,q,p,offset,q2,q2p,q2pz),x0,ai,bi,lb,ub,options);

    if (~isfinite(ll))
        error('SystemicRisk:MEMEstimationFailed','Asymmetric MEM estimation failed (exit flag %d).',ef);
    elseif (ef == 0)
        warning('SystemicRisk:MEMNonConvergence','Asymmetric MEM optimization reached its iteration or evaluation limit; retaining a valid solution.');
    end

    function [ll,mu,e] = likelihood(x,v,v_log,d,z,vn,vm,zn,q,p,offset,q2,q2p,q2pz)

        a = x(1:q);
        g = x(q+1:q2);
        b = x(q2+1:q2p);
        y = x(q2p+1:q2pz);
        o = 1 - sum(a) - (0.5 * sum(g)) - sum(b) - sum(y);

        mu = zeros(vn,1);
        mu(1:offset) = vm;

        for i = offset+1:vn
            mu_i = o;

            for j = 1:q
                mu_i = mu_i + ((a(j) + (g(j) * d(i - j))) * v(i - j));
            end

            for j = 1:p
                mu_i = mu_i + (b(j) * mu(i - j));
            end

            for j = 1:zn
                mu_i = mu_i + (y(j) * z(i - j,j));
            end

            mu(i) = mu_i;
        end

        e = v ./ mu;

        ll = generalized_gamma_likelihood(v_log,mu,e,x(end));

    end

end

function [params,mu,e] = multiplicative_error_asymmetric_power(v,d,z,q,p,options)

    vn = numel(v);
    vm = mean(v);
    v_log = log(v);

    zn = size(z,2);

    offset = max([zn q p]);

    q2 = q * 2;
    q2p = q2 + p;
    q2pz = q2p + zn + 1;
    pz = p + zn + 1;

    tol = 2 * options.TolCon;

    x0 = [(ones(q,1) .* (0.05 / q)); zeros(q,1); (ones(p,1) .* (0.75 / p)); 0.3; (ones(zn,1) .* (0.01 / zn)); 0.5];
    ai = [[-eye(q) zeros(q,q2pz + 1 - q)]; [zeros(pz,q2) -eye(pz) zeros(pz,1)]; [ones(1,q) zeros(1,q) ones(1,p) 0 ones(1,zn) 0]];
    bi = [(ones(q,1) .* -tol); (ones(pz,1) .* -tol); (1 - tol)];
    lb = [(ones(q,1) .* tol); (ones(q,1) .* -1); (ones(pz + 1,1) .* tol)];
    ub = [Inf(q,1); ones(q,1); ones(p,1); Inf(zn + 2,1);];

    [params,mu,e,ll,ef] = fit_mem(@(x)likelihood(x,v,v_log,d,z,vn,vm,zn,q,p,offset,q2,q2p,q2pz),x0,ai,bi,lb,ub,options);

    if (~isfinite(ll))
        error('SystemicRisk:MEMEstimationFailed','Asymmetric power MEM estimation failed (exit flag %d).',ef);
    elseif (ef == 0)
        warning('SystemicRisk:MEMNonConvergence','Asymmetric power MEM optimization reached its iteration or evaluation limit; retaining a valid solution.');
    end

    function [ll,mu,e] = likelihood(x,v,v_log,d,z,vn,vm,zn,q,p,offset,q2,q2p,q2pz)

        a = x(1:q);
        g = x(q+1:q2);
        b = x(q2+1:q2p);
        f = x(q2p+1);
        y = x(q2p+2:q2pz);
        o = 1 - sum(a) - sum(b) - sum(y);

        mu = zeros(vn,1);
        mu(1:offset) = vm;

        for i = offset+1:vn
            mu_i = o;

            for j = 1:q
                mu_i = mu_i + (a(j) * (abs(v(i - j)) - (g(j) * v(i - j) * d(i - j)))^f);
            end

            for j = 1:p
                mu_i = mu_i + (b(j) * mu(i - j)^f);
            end

            for j = 1:zn
                mu_i = mu_i + (y(j) * z(i - j,j));
            end

            mu(i) = mu_i;
        end

        e = v ./ mu;

        ll = generalized_gamma_likelihood(v_log,mu,e,x(end));

    end

end

function [params,mu,e,dist_params] = multiplicative_error_spline(v,z,q,p,options)

    vn = numel(v);
    vm = mean(v);
    v_log = log(v);

    zn = size(z,2);

    offset = max(q,p);

    qp = q + p;

    trend = (1:vn).';
    tol = 2 * options.TolCon;

    knots = 2:15;
    knots_len = numel(knots);

    params_list = cell(knots_len,1);
    mu_list = cell(knots_len,1);
    e_list = cell(knots_len,1);
    exit_flags = NaN(knots_len,1);

    results = [knots.' Inf(knots_len,1)];

    for k = knots
        qpk = qp + k + 2;
        qpkz = qpk + zn;
        kz = k + zn;

        points = round((0:k-1) .* (vn / k),0);
        delta2 = trend - points;
        factors = delta2 > 0;
        delta2 = (delta2 ./ vn).^2;

        x0 = [(ones(q,1) .* (0.10 / q)); (ones(p,1) .* (0.75 / p)); vm; zeros(kz + 1,1); 0.5];
        ai = [[-eye(qp) zeros(qp,kz + 3)]; [ones(1,qp) zeros(1,kz + 2) 0]];
        bi = [(ones(qp,1) .* -tol); (1 - tol)];
        lb = [(ones(qp,1) .* tol); realmin(); -Inf(kz + 1,1); tol];
        ub = [Inf(q,1); ones(p,1); Inf(kz + 3,1)];

        fh = @(x)likelihood(x,v,v_log,z,vn,vm,zn,q,p,offset,qp,qpk,qpkz,trend,factors,delta2);
        [params,mu,e,ll,ef] = fit_mem(fh,x0,ai,bi,lb,ub,options);

        if (~isfinite(ll))
            continue;
        end

        params_list{k - 1} = params;
        mu_list{k - 1} = mu;
        e_list{k - 1} = e;
        exit_flags(k - 1) = ef;

        results(k - 1,2) = (2 * ll) + (log(vn) * numel(params));
    end

    results = sortrows(results,[2 1]);

    if (~isfinite(results(1,2)))
        error('SystemicRisk:MEMEstimationFailed','Spline MEM estimation failed for all candidate knot counts.');
    end

    for idx = 1:knots_len
        if (~isfinite(results(idx,2)))
            break;
        end

        k = results(idx,1);
        params = [k; params_list{k - 1}];
        [e,dist_params] = transform_mem_residuals(e_list{k - 1},params(end));

        if (~isreal(e) || any(~isfinite(e) | e < 0))
            continue;
        end

        mu = mu_list{k - 1};

        if (exit_flags(k - 1) == 0)
            warning('SystemicRisk:MEMNonConvergence','Selected spline MEM optimization (%d knots) reached its iteration or evaluation limit; retaining a valid solution.',k);
        end

        if (idx > 1)
            warning('SystemicRisk:MEMCandidateFallback','Selected spline MEM candidate (%d knots, BIC rank %d) after rejecting candidates with invalid Cox-Snell residuals.',k,idx);
        end

        return;
    end

    error('SystemicRisk:MEMEstimationFailed','Spline MEM Cox-Snell residuals are invalid for all admissible candidate knot counts.');

    function [ll,mu,e] = likelihood(x,v,v_log,z,vn,vm,zn,q,p,offset,qp,qpk,qpkz,trend,factors,delta2)

        a = x(1:q);
        b = x(q+1:qp);
        o = 1 - sum(a) - sum(b);

        c = x(qp+1);
        w = x(qp+2:qpk);
        y = x(qpk+1:qpkz);

        if (zn == 0)
            yz = [];
        else
            yz = y.' .* z;
        end

        t1 = (trend .* w(1)) ./ vn;
        t2 = w(2:end).' .* factors .* delta2;
        t = c .* exp(sum([t1 t2 yz],2));

        if (~isreal(t) || any(~isfinite(t) | t <= 0))
            ll = Inf;
            mu = [];
            e = [];
            return;
        end

        mu = zeros(vn,1);
        mu(1:offset) = vm;

        for i = offset+1:vn
            mu_i = o;

            for j = 1:q
                mu_i = mu_i + (a(j) * (v(i - j)^2 / t(i - j)));
            end

            for j = 1:p
                mu_i = mu_i + (b(j) * mu(i - j));
            end

            mu(i) = mu_i;
        end

        mu = sqrt(mu .* t);
        e = v ./ mu;

        ll = generalized_gamma_likelihood(v_log,mu,e,x(end));

    end

end

function [params,mu,e,ll,ef] = fit_mem(fh,x0,ai,bi,lb,ub,options)

    [params,fval,ef] = fmincon(fh,x0,ai,bi,[],[],lb,ub,[],options);
    mu = [];
    e = [];
    ll = Inf;

    if (ef < 0 || ~isreal(fval) || ~isfinite(fval) || ~isreal(params) || any(~isfinite(params)) || params(end) <= 0)
        return;
    end

    tol = options.TolCon;

    if (any(ai * params - bi > tol) || any(params < lb - tol | params > ub + tol))
        return;
    end

    gamma = params(end);
    kappa = 1 / gamma;
    lambda = exp(gammaln(kappa) - gammaln(kappa + (1 / gamma)));

    if (~isfinite(kappa) || kappa <= 0 || ~isfinite(lambda) || lambda <= 0)
        return;
    end

    [ll,mu,e] = fh(params);

    if (~isreal(ll) || ~isfinite(ll) || ~isreal(mu) || any(~isfinite(mu) | mu <= 0) || ~isreal(e) || any(~isfinite(e) | e <= 0))
        ll = Inf;
    end

end

function [e,dist_params] = transform_mem_residuals(e,gamma)

    kappa = 1 / gamma;
    lambda = exp(gammaln(kappa) - gammaln(kappa + (1 / gamma)));
    dist_params = [gamma; kappa; lambda];

    e = cox_snell_residuals(e,gamma,kappa,lambda);

end

function e = cox_snell_residuals(e,gamma,kappa,lambda)

    log_ratio = log(e) - log(lambda);
    log_x = gamma .* log_ratio;

    small = log_x < log(eps());
    log_p = log_ratio(small) - gammaln(kappa + 1);
    lower = log_p <= -log(2);
    es = zeros(size(log_p));
    es(lower) = -log1p(-exp(log_p(lower)));
    es(~lower) = -log(-expm1(log_p(~lower)));
    e(small) = es;

    x = exp(log_x(~small));
    er = Inf(size(x));
    finite = isfinite(x);
    xf = x(finite);
    q = gammainc(xf,kappa,'upper');
    ef = -log(q);

    lower = q > 0.5;
    ef(lower) = -log1p(-gammainc(xf(lower),kappa,'lower'));

    upper = q < realmin();
    xu = xf(upper);
    ef(upper) = xu - (kappa .* log(xu)) + gammaln(kappa + 1) - log(gammainc(xu,kappa,'scaledupper'));
    er(finite) = ef;
    e(~small) = er;

end

function ll = generalized_gamma_likelihood(v_log,mu,e,gamma)

    kappa = 1 / gamma;
    lambda = exp(gammaln(kappa) - gammaln(kappa + (1 / gamma)));
    psi = kappa * gamma;

    ll_v = log(gamma) - ((1 + psi) * gammaln(kappa)) + (psi * gammaln(kappa + (1 / gamma))) + ((psi - 1) .* v_log) - (e ./ lambda).^gamma - (psi .* log(mu));

    if (~isreal(ll_v) || any(~isfinite(ll_v)))
        ll = Inf;
    else
        ll = -sum(ll_v);
    end

end

function [v,d,z,type] = prepare_input(data,type)

    n = size(data,2);

    v = data(:,1);

    if (any(strcmp(type,{'A' 'P'})))
        if (strcmp(type,'A'))
            d = data(:,2) < 0;
        else
            d = sign(data(:,2));
        end

        zn = n - 2;
        zo = 3;
    else
        d = [];

        zn = n - 1;
        zo = 2;
    end

    if (zn == 0)
        z = [];
    else
        z = data(:,zo:end);

        if (~strcmp(type,'S'))
            for i = 1:zn
                z_i = z(:,i);
                z_min = min(z_i);

                if (z_min < 0)
                    z(:,i) = z_i - z_min;
                end
            end
        end
    end

end