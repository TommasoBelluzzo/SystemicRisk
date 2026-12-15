% [INPUT]
% data = A float t-by-n matrix (-Inf,Inf) representing the model input.
% dcc_q = An integer [1,Inf) representing the lag of the innovation term in the DCC estimator (optional, default=1).
% dcc_p = An integer [1,Inf) representing the lag of correlation matrices in the DCC estimator (optional, default=1).
% arch_q = Optional argument (default=1) with two possible types:
%   - An integer greater than or equal to 1 representing the lag of the innovation terms in the ARCH estimator.
%   - A vector of integers [1,Inf) of length n representing the lag of each innovation term in the ARCH estimator.
% garch_p = Optional argument (default=1) with two possible types:
%   - An integer greater than or equal to 1 representing the lag of the innovation terms in the GARCH estimator.
%   - A vector of integers [1,Inf) of length n representing the lag of each innovation term in the GARCH estimator.
%
% [OUTPUT]
% p = A float n-by-n-by-t matrix [-1,1] representing the conditional correlations.
% h = A float t-by-n matrix [0,Inf) representing the conditional variances.
% e = A float t-by-n matrix (-Inf,Inf) representing the standardized residuals.
% dcc_params = A row vector of floats (-Inf,Inf) of length 2 representing the DCC parameters.
% gjr_params = An n-by-1 cell array of float vectors (-Inf,Inf) containing the GARCH parameters.
%
% [NOTES]
% Credit goes to Kevin Sheppard, the author of the original code.

function [p,h,e,dcc_params,gjr_params] = dcc_gjrgarch(data,dcc_q,dcc_p,arch_q,garch_p)

    arguments
        data
        dcc_q = 1
        dcc_p = 1
        arch_q = 1
        garch_p = 1
    end

    persistent options_dcc options_gjr;

    if (isempty(options_dcc))
        options_dcc = optimset(optimset(@fmincon),'Algorithm','sqp','Diagnostics','off','Display','off','TolFun',1e-6);
        options_gjr = optimset(optimset(@fmincon),'Algorithm','sqp','Diagnostics','off','Display','off','TolFun',1e-6);
    end

    [t,n] = size(data);

    for i = 1:n
        data_i = data(:,i);
        data(:,i) = data_i - mean(data_i);
    end

    if (numel(arch_q) == 1)
        arch_q = ones(1,n) .* arch_q;
    end

    if (numel(garch_p) == 1)
        garch_p = ones(1,n) .* garch_p;
    end

    options_lim = 1000 * max(arch_q + garch_p + 1);
    options = optimset(options_gjr,'MaxFunEvals',options_lim,'MaxIter',options_lim);

    gjr_params = cell(n,1);
    h = zeros(t,n);
    e = zeros(t,n);

    for i = 1:n
        data_i = data(:,i);

        [gjr_p,gjr_h] = gjrgarch(data_i,arch_q(i),garch_p(i),options);
        gjr_params{i} = gjr_p;

        h(:,i) = gjr_h;
        e(:,i) = data_i ./ sqrt(gjr_h);
    end

    if (~isreal(e) || any(~isfinite(e),'all'))
        error('SystemicRisk:GJRGARCHEstimationFailed','GJR-GARCH standardized residuals are invalid.');
    end

    dcc_params = dcc(e,dcc_q,dcc_p,options_dcc);

    m = max(dcc_q,dcc_p);
    m1 = m + 1;
    mt = m + t;

    a = dcc_params(1:dcc_q);
    b = dcc_params(dcc_q+1:dcc_q+dcc_p);
    o = 1 - sum(a) - sum(b);

    q_bar = cov(e);
    q_bar_o = q_bar * o;
    q_bar_r = repmat(q_bar,[1 1 m]);

    e_pad = [zeros(m,n); e];

    pt = zeros(n,n,mt);
    pt(:,:,1:m) = q_bar_r;

    qt = zeros(n,n,mt);
    qt(:,:,1:m) = q_bar_r;

    for i = m1:mt
        qt(:,:,i) = q_bar_o;

        for j = 1:dcc_q
            e_ij = e_pad(i-j,:);
            qt(:,:,i) = qt(:,:,i) + (a(j) * (e_ij.' * e_ij));
        end

        for j = 1:dcc_p
            qt(:,:,i) = qt(:,:,i) + (b(j) * qt(:,:,i-j));
        end

        qt_i = qt(:,:,i);
        qt_i_sd = sqrt(diag(qt_i));

        pt(:,:,i) = qt_i ./ (qt_i_sd * qt_i_sd.');
    end

    p = pt(:,:,(m1:mt));

    if (~isreal(p) || any(~isfinite(p),'all') || any(abs(p) > 1 + (8 * eps()),'all'))
        error('SystemicRisk:DCCEstimationFailed','DCC conditional correlations are invalid.');
    end

end

function params = dcc(e,q,p,options)

    [t,n] = size(e);

    qpm = max(q,p);
    qpmt = t + qpm;

    qp = q + p;

    tol = 2 * options.TolCon;

    x0 = [((ones(1,q) .* 0.01) ./ q) ((ones(1,p) .* 0.97) ./ p)];
    ai = ones(1,qp);
    bi = 1 - tol;
    lb = zeros(1,qp) + tol;

    q_bar = cov(e);
    [~,flag] = chol(q_bar);

    if (flag ~= 0 || rank(q_bar) < n)
        error('SystemicRisk:DCCEstimationFailed','DCC requires a positive definite residual covariance matrix.');
    end

    fh = @(x)dcc_likelihood(x,e,n,q,p,qpm,qpmt,qp);
    [params,fval,ef] = fmincon(fh,x0,ai,bi,[],[],lb,[],[],options);

    if (~valid_fit(params,fval,ef,ai,bi,lb,options.TolCon))
        error('SystemicRisk:DCCEstimationFailed','DCC optimization produced an invalid or infeasible solution (exit flag %d).',ef);
    end

    if (ef == 0)
        warning('SystemicRisk:DCCNonConvergence','DCC optimization reached its iteration or evaluation limit; retaining a valid solution.');
    end

    function ll = dcc_likelihood(x,e,n,q,p,qpm,qpmt,qp)

        a = x(1:q);
        b = x(q+1:qp);
        o = 1 - sum(a) - sum(b);

        q_bar = cov(e);
        q_bar_o = q_bar * o;

        e = [zeros(qpm,n); e];

        qt = zeros(n,n,qpmt);
        qt(:,:,1:qpm) = repmat(q_bar,[1 1 qpm]);

        ll = 0;

        for i = qpm+1:qpmt
            e_i = e(i,:);

            qt_i = q_bar_o;

            for j = 1:q
                e_offset = e(i-j,:);
                qt_i = qt_i + (a(j) * (e_offset.' * e_offset));
            end

            for j = 1:p
                qt_i = qt_i + (b(j) * qt(:,:,i-j));
            end

            qt(:,:,i) = qt_i;
            qt_i_sd = sqrt(diag(qt_i));

            pt_i = qt_i ./ (qt_i_sd * qt_i_sd.');

            ll = ll + log(det(pt_i)) + ((e_i / pt_i) * e_i.');
        end

        ll = 0.5 * ll;

    end

end

function [params,h] = gjrgarch(data,q,p,options)

    qpm = max(p,q);
    qpm1 = qpm + 1;

    q2 = q * 2;
    q2p = q2 + p;

    tol = 2 * options.TolCon;

    x0 = [(ones(q,1) .* (0.05 / q)); (ones(q,1) .* (0.10 / q)); ((ones(p,1) .* 0.75) ./ p)];
    ai = [-eye(q2p); ones(1,q) (ones(1,q) .* 0.5) ones(1,p)];
    bi = [(ones(q2p,1) .* -tol); (1 - tol)];
    lb = ones(1,q2p) .* tol;

    s = std(data,1);
    data = [s(ones(max(p,q),1)); data];
    s2 = var(data);

    fh = @(x)gjrgarch_likelihood(x,data,s,s2,q,p,qpm,qpm1,q2);
    [params,fval,ef] = fmincon(fh,x0,ai,bi,[],[],lb,[],[],options);

    if (~valid_fit(params,fval,ef,ai,bi,lb,options.TolCon))
        error('SystemicRisk:GJRGARCHEstimationFailed','GJR-GARCH optimization produced an invalid or infeasible solution (exit flag %d).',ef);
    end

    [ll,h] = gjrgarch_likelihood(params,data,s,s2,q,p,qpm,qpm1,q2);

    if (~isreal(ll) || ~isfinite(ll) || ~isreal(h) || any(~isfinite(h) | h <= 0))
        error('SystemicRisk:GJRGARCHEstimationFailed','GJR-GARCH conditional variances or likelihood are invalid.');
    end

    if (ef == 0)
        warning('SystemicRisk:GJRGARCHNonConvergence','GJR-GARCH optimization reached its iteration or evaluation limit; retaining a valid solution.');
    end

    function [ll,h] = gjrgarch_likelihood(x,data,s,s2,q,p,qpm,qpm1,q2)

        [t,n] = size(data);

        a = x(1:q);
        g = x(q+1:q2);
        b = x(q2+1:end);

        a_sum = sum(a);
        g_sum = 0.5 * sum(g);
        b_sum = sum(b);

        h = zeros(t,n);
        h(1:qpm,1) = s^2;

        for i = qpm1:t
            data_l = data(i-q:i-1);
            data_l2 = data_l.^2;

            a_i = data_l2.' * a;
            g_i = (data_l2 .* (data_l < 0)).' * g;
            b_i = h(i-p:i-1).' * b;

            h(i) = ((1 - (a_sum + g_sum + b_sum)) * s2) + a_i + g_i + b_i;
        end

        h = h(qpm1:t);

        ll = 0.5 * ((sum(log(h)) + sum(data(qpm1:t).^2 ./ h)) + ((t - qpm) * log(2 * pi())));

    end

end

function valid = valid_fit(params,fval,ef,ai,bi,lb,tol)

    params = params(:);
    valid = ef >= 0 && isreal(fval) && isfinite(fval) && isreal(params) && all(isfinite(params));

    if (valid)
        valid = all(ai * params - bi <= tol) && all(params >= lb(:) - tol);
    end

end
