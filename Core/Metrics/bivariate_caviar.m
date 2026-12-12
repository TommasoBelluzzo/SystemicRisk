% [INPUT]
% r = A float t-by-2 matrix (-Inf,Inf) representing the logarithmic returns, in which:
%   - the first column represents the market returns;
%   - the second column represents the firm returns.
% a = A float [0.01,0.10] representing the target quantile.
% s = A float [0.5,5.0] representing the impulse-response shock magnitude in standard-deviation units (optional, default=2).
%
% [OUTPUT]
% caviar = A column vector of floats [0,Inf) of length t representing the Conditional Autoregressive Value at Risk.
% beta = A column vector of floats (-Inf,Inf) of length 10 representing the model coefficients.
% ir_fm = A float 200-by-3 matrix (-Inf,Inf) representing the reaction of the firm to a shock of the market, in which:
%   - the first column represents the impulse response;
%   - the second column represents the lower pointwise 95% confidence bound;
%   - the third column represents the upper pointwise 95% confidence bound.
% ir_mf = A float 200-by-3 matrix (-Inf,Inf) representing the reaction of the market to a shock of the firm, in which:
%   - the first column represents the impulse response;
%   - the second column represents the lower pointwise 95% confidence bound;
%   - the third column represents the upper pointwise 95% confidence bound.
% se = A column vector of floats [0,Inf) of length 10 representing model standard errors.
% stats = A row vector of floats [0,Inf) of length 2 representing model error statistics, where the first element is the Wald statistic and the second element is the p-value.
%
% [NOTES]
% A degenerate density matrix leaves both impulse-response confidence bounds, standard errors and requested Wald statistics unavailable (NaN).
% A degenerate Wald restriction covariance leaves only the Wald statistic and p-value unavailable (NaN).

function [caviar,beta,ir_fm,ir_mf,se,stats] = bivariate_caviar(r,a,s)

    arguments
        r
        a
        s = 2
    end

    persistent options;

    if (isempty(options))
        options = optimset(optimset(@fminsearch),'Display','none','MaxFunEvals',1000,'MaxIter',1000,'TolFun',1e-6,'TolX',1e-6);
    end

    cir = (nargout >= 3);
    cse = (nargout >= 5);

    seed = double(bitxor(bitxor(uint16('T'),uint16('B')),bitxor(uint16('B'),uint16('C'))));
    stream = RandStream('mt19937ar','Seed',seed);
    um_beta0 = rand(stream,10000,3);

    c = zeros(3,2);
    q = zeros(1,2);

    if (size(r,1) >= 200)
        qo = round(100 * a,0);

        for i = 1:2
            r_i = r(:,i);
            rhs_i = sort(r_i(1:100));
            q_i = rhs_i(qo);

            c(:,i) = univariate_model(r_i,q_i,a,um_beta0,options);
            q(i) = q_i;
        end
    else
        for i = 1:2
            r_i = r(:,i);
            q_i = quantile(r_i,a);

            c(:,i) = univariate_model(r_i,q_i,a,um_beta0,options);
            q(i) = q_i;
        end
    end

    k1 = diag(c(2,:));
    k2 = diag(c(3,:));

    r_abs = abs(r);

    beta0 = [c(1,:).'; k1(:); k2(:)];
    beta = fit_model(@(x)objective(x,r,r_abs,a,q),beta0,options);

    [~,~,caviar_full] = objective(beta,r,r_abs,a,q);
    caviar = -1 .* min(caviar_full(:,2),0);

    if (cir)
        [factor,se,stats] = standard_errors(r,a,beta,caviar_full,nargout >= 6);
        ir_fm = impulse_response(r,beta,factor,true,s);
        ir_mf = impulse_response(r,beta,factor,false,s);

        if (~cse)
            se = [];
            stats = [];
        end
    else
        ir_fm = [];
        ir_mf = [];
        se = [];
        stats = [];
    end

end

function beta = fit_model(fun,beta0,options)

    [beta1,rq1,ef1] = fminsearch(fun,beta0,options);
    if (~isreal(beta1) || any(~isfinite(beta1)))
        error('SystemicRisk:CAViaREstimationFailed','CAViaR optimization produced invalid coefficients (exit flag %d).',ef1);
    end

    [beta2,rq2,ef2] = fminsearch(fun,beta1,options);

    valid1 = ef1 >= 0 && isreal(beta1) && all(isfinite(beta1)) && isreal(rq1) && isfinite(rq1) && rq1 >= 0 && rq1 < 1e100;
    valid2 = ef2 >= 0 && isreal(beta2) && all(isfinite(beta2)) && isreal(rq2) && isfinite(rq2) && rq2 >= 0 && rq2 < 1e100;

    if (valid2 && (~valid1 || rq2 < rq1 || (rq2 == rq1 && (ef2 > 0 || ef1 == 0))))
        beta = beta2;
        ef = ef2;
    elseif (valid1)
        beta = beta1;
        ef = ef1;
    else
        error('SystemicRisk:CAViaREstimationFailed','CAViaR optimization did not produce a valid solution (exit flags %d, %d).',ef1,ef2);
    end

    if (ef == 0)
        warning('SystemicRisk:CAViaRNonConvergence','CAViaR optimization reached its iteration or evaluation limit; retaining the best valid solution.');
    end

end

function ir = impulse_response(r,beta,factor,mkt,s)

    if (mkt)
        shock = [s; 0];
        index = 2;
    else
        shock = [0; s];
        index = 1;
    end

    c = cov(r);
    [cl,flag] = chol(c,'lower');

    if (flag ~= 0 || any(~isfinite(cl),'all'))
        error('SystemicRisk:CAViaREstimationFailed','The return covariance is not positive definite.');
    end

    b = reshape(beta,2,5);
    m1 = b(:,2:3);
    m2 = b(:,4:end);

    ir_all = zeros(200,2);
    ir_all(1,:) = m1 * abs(cl * shock);

    for i = 2:200
        ir_all(i,:) = m2 * ir_all(i-1,:).';
    end

    if (any(~isfinite(ir_all),'all'))
        error('SystemicRisk:CAViaREstimationFailed','CAViaR impulse responses or their standard errors are nonfinite.');
    end

    if (isempty(factor))
        ir = [ir_all(:,index) NaN(200,2)];
        return;
    end

    e2 = eye(2);
    e4 = eye(4);
    z42 = zeros(4,2);
    z44 = zeros(4);

    da = [z42 e4 z44];
    db = [z42 z44 e4];

    g1 = kron(abs(cl * shock).',e2) * da;
    g2 = (m2 * g1) + kron((m1 * abs(cl * shock)).',e2) * db;

    se = zeros(200,2);
    se(1,:) = vecnorm(g1 * factor,2,2).';
    se(2,:) = vecnorm(g2 * factor,2,2).';

    m2_powers = cell(200,1);
    m2t_powers = cell(199,1);

    for i = 0:199
        m2_powers{i+1} = m2^i;
    end

    for i = 0:198
        m2t_powers{i+1} = (m2.')^i;
    end

    for i = 3:200
        sb = zeros(4);

        for j = 0:i-2
            sb = sb + kron(m2t_powers{i-1-j},m2_powers{j+1});
        end

        g = (m2_powers{i} * g1) + kron((m1 * abs(cl * shock)).',e2) * (sb * db);
        se(i,:) = vecnorm(g * factor,2,2).';
    end

    if (any(~isfinite(se),'all'))
        error('SystemicRisk:CAViaREstimationFailed','CAViaR impulse responses or their standard errors are nonfinite.');
    end

    z = norminv(0.975);
    ir_all_lb = ir_all - (z .* se);
    ir_all_ub = ir_all + (z .* se);

    if (any(~isfinite(ir_all_lb),'all') || any(~isfinite(ir_all_ub),'all'))
        error('SystemicRisk:CAViaREstimationFailed','CAViaR impulse-response confidence bounds are nonfinite.');
    end

    ir = [ir_all(:,index) ir_all_lb(:,index) ir_all_ub(:,index)];

end

function [rq,hits,caviar] = objective(beta,r,r_abs,a,q)

    t = size(r,1);

    caviar = zeros(t,2);
    caviar(1,:) = q;

    b = reshape(beta,2,5);
    m0 = b(:,1).';
    m1 = b(:,2:3).';
    m2 = b(:,4:end).';

    for t = 2:t
        caviar(t,:) = m0 + (r_abs(t-1,:) * m1) + (caviar(t-1,:) * m2);
    end

    hits = (a * ones(t,2)) - (r < caviar);
    rq = mean(sum((r - caviar) .* hits,2));

    if (~isfinite(rq))
        rq = 1e100;
    end

end

function [factor,se,stats] = standard_errors(r,a,beta,caviar,cstats)

    t = size(r,1);

    e2 = eye(2);

    m = reshape(beta,2,5);
    dm1 = [e2 zeros(2,8)];
    dm2 = [zeros(4,2) eye(4) zeros(4)];
    dm3 = [zeros(4,6) eye(4)];

    dq = zeros(2,10,t);

    for t = 2:t
        dq(:,:,t) = dm1 + (kron(abs(r(t-1,:)),e2) * dm2) + (m(:,4:end) * dq(:,:,t-1)) + (kron(caviar(t-1,:),e2) * dm3);
    end

    d = r - caviar;

    k = median(abs(d - median(d,1)),1);
    z = norminv(a);
    h = t^(-1/3) * norminv(0.975)^(2/3) * ((1.5 * normpdf(z)^2) / ((2 * z^2) + 1))^(1/3);
    while (a - h <= 0 || a + h >= 1)
        h = h / 2;
    end

    c = k .* (norminv(a + h) - norminv(a - h));

    if (any(~isfinite(c) | c <= 0) || any(~isfinite(dq),'all'))
        error('SystemicRisk:CAViaREstimationFailed','CAViaR covariance estimation requires finite gradients and positive bandwidths.');
    end

    q = zeros(10);
    scores = zeros(t,10);

    for t = 1:t
        psi = a - (d(t,:) < 0).';
        eta = sum(reshape(dq(:,:,t),2,10) .* (psi * ones(1,10)));

        scores(t,:) = eta;

        qt = zeros(10);

        for j = 1:2
            dqt = reshape(dq(j,:,t),10,1);
            qt = qt + ((abs(d(t,j)) < c(j)) * (dqt * dqt.') / (2 * c(j)));
        end

        q = q + qt;
    end

    q = q / t;
    scale = diag(q);

    if (any(~isfinite(q),'all') || any(scale < 0) || any(~isfinite(scores),'all'))
        error('SystemicRisk:CAViaREstimationFailed','The CAViaR density matrix or score matrix is invalid.');
    end

    if (any(scale == 0))
        [factor,se,stats] = unavailable_inference(cstats,'The CAViaR density matrix has a zero diagonal element.');
        return;
    end

    scale = sqrt(scale);
    q = q ./ (scale * scale.');

    if (any(~isfinite(q),'all'))
        error('SystemicRisk:CAViaREstimationFailed','The scaled CAViaR density matrix is invalid.');
    end

    if (rank(q) < size(q,1))
        [factor,se,stats] = unavailable_inference(cstats,'The CAViaR density matrix is rank deficient.');
        return;
    end

    % A square-root sandwich representation avoids negative variances from cancellation.
    [~,rv] = qr(scores,0);
    factor = ((q \ (rv.' ./ scale)) ./ scale) / t;
    se = vecnorm(factor,2,2);

    if (any(~isfinite(factor),'all') || any(~isfinite(se)))
        error('SystemicRisk:CAViaREstimationFailed','The CAViaR covariance estimate is nonfinite.');
    end

    stats = [];

    if (cstats)
        r = [zeros(4,3), [e2; zeros(2)], zeros(4,2), [zeros(2); e2], zeros(4,1)];
        rf = r * factor;
        scale = vecnorm(rf,2,2);

        if (any(~isfinite(scale)))
            error('SystemicRisk:CAViaREstimationFailed','The CAViaR restriction covariance is invalid.');
        end

        if (any(scale == 0))
            stats = NaN(1,2);
            warning('SystemicRisk:CAViaRInferenceUnavailable','The CAViaR restriction covariance has a zero variance; retaining standard errors and impulse-response confidence bounds without the Wald test.');
            return;
        end

        rf = rf ./ scale;

        if (rank(rf) < size(r,1))
            stats = NaN(1,2);
            warning('SystemicRisk:CAViaRInferenceUnavailable','The CAViaR restriction covariance is rank deficient; retaining standard errors and impulse-response confidence bounds without the Wald test.');
            return;
        end

        [~,rr] = qr(rf.',0);
        z = rr.' \ ((r * beta) ./ scale);
        cv = z.' * z;

        if (~isfinite(cv))
            error('SystemicRisk:CAViaREstimationFailed','The CAViaR Wald statistic is nonfinite.');
        end

        stats = [cv chi2cdf(cv,4,'upper')];
    end

end

function [factor,se,stats] = unavailable_inference(cstats,message)

    factor = [];
    se = NaN(10,1);
    stats = [];

    if (cstats)
        stats = NaN(1,2);
    end

    warning('SystemicRisk:CAViaRInferenceUnavailable','%s Retaining point estimates without statistical inference.',message);

end

function beta = univariate_model(r,q,a,beta0,options)

    w = size(beta0,1);
    t = numel(r);
    r_abs = abs(r);
    rq0 = zeros(w,1);

    batch_size = 256;

    for i = 1:batch_size:w
        indices = i:min(i + batch_size - 1,w);
        beta_batch = beta0(indices,:).';
        caviar = zeros(t,numel(indices));
        caviar(1,:) = q;

        for j = 2:t
            caviar(j,:) = beta_batch(1,:) + (beta_batch(2,:) .* r_abs(j-1)) + (beta_batch(3,:) .* caviar(j-1,:));
        end

        for j = 1:numel(indices)
            caviar_j = caviar(:,j);
            hits = -((r < caviar_j) - a);
            rq = hits.' * (r - caviar_j);

            if (~isfinite(rq))
                rq = 1e100;
            end

            rq0(indices(j)) = rq;
        end
    end

    m = [rq0 beta0];
    ms = sortrows(m,1);

    beta1 = ms(1,2:end).';
    beta = fit_model(@(x)univariate_model_objective(x,r,r_abs,a,q),beta1,options);

end

function [rq,hits,caviar] = univariate_model_objective(beta,r,r_abs,a,q)

    t = numel(r);

    caviar = zeros(t,1);
    caviar(1) = q;

    for t = 2:t
        caviar(t) = beta(1) + (beta(2) * r_abs(t-1)) + (beta(3) * caviar(t-1));
    end

    hits = -((r < caviar) - a);
    rq  = hits.' * (r - caviar);

    if (~isfinite(rq))
        rq = 1e100;
    end

end