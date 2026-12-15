% [INPUT]
% r = A float t-by-2 matrix (-Inf,Inf) representing the logarithmic returns, in which:
%   - the first column represents the market returns;
%   - the second column represents the firm returns.
% cp = A vector of floats [0,Inf) of length t representing the market capitalization of the firm.
% lb = A vector of floats [0,Inf) of length t representing the liabilities of the firm.
% lbr = A vector of floats [0,Inf) of length t representing the forward-rolled liabilities of the firm.
% sv = A float t-by-k matrix (-Inf,Inf) representing the state variables.
% a = A float [0.01,0.10] representing the target quantile.
% d = A float [0.1,0.6] representing the crisis threshold for the market index decline used to calculate the LRMES (optional, default=0.4).
% car = A float [0.03,0.20] representing the capital adequacy ratio used to calculate SES and SRISK (optional, default=0.08).
% dcc_q = An integer [1,Inf) representing the DCC innovation order (optional, default=1).
% dcc_p = An integer [1,Inf) representing the DCC persistence order (optional, default=1).
% arch_q = A positive integer or a vector of two positive integers representing the ARCH orders (optional, default=1).
% garch_p = A positive integer or a vector of two positive integers representing the GARCH orders (optional, default=1).
%
% [OUTPUT]
% beta = A column vector of floats [0,Inf) of length t representing the CAPM Beta.
% var = A column vector of floats [0,Inf) of length t representing the Value-at-Risk.
% es = A column vector of floats [0,Inf) of length t representing the Expected Shortfall.
% covar = A column vector of floats [0,Inf) of length t representing the Conditional Value-at-Risk.
% dcovar = A column vector of floats [0,Inf) of length t representing the Delta Conditional Value-at-Risk.
% mes = A column vector of floats [0,Inf) of length t representing the Marginal Expected Shortfall.
% ses = A column vector of floats [0,Inf) of length t representing the Systemic Expected Shortfall.
% srisk = A column vector of floats [0,Inf) of length t representing the Conditional Capital Shortfall Index.

function [beta,var,es,covar,dcovar,mes,ses,srisk] = cross_sectional_metrics(r,cp,lb,lbr,sv,a,d,car,dcc_q,dcc_p,arch_q,garch_p)

    arguments
        r
        cp
        lb
        lbr
        sv
        a
        d = 0.4
        car = 0.08
        dcc_q = 1
        dcc_p = 1
        arch_q = 1
        garch_p = 1
    end

    cp = cp(:);
    lb = lb(:);
    lbr = lbr(:);

    rm = r(:,1);
    rm_0 = rm - mean(rm);

    rf = r(:,2);
    rf_0 = rf - mean(rf);

    [p,h] = dcc_gjrgarch(r,dcc_q,dcc_p,arch_q,garch_p);
    sm = sqrt(h(:,1));
    sf = sqrt(h(:,2));
    rho = squeeze(p(1,2,:));

    rf_s = rf_0 ./ sf;
    c = quantile(rf_s,a);

    beta = rho .* (sf ./ sm);
    var = -1 .* min(sf * c,0);
    es = -1 .* min(sf * -(normpdf(c) / a),0);

    [covar,dcovar] = calculate_covar(rm_0,rf_0,-var,sv,a);
    [mes,lrmes] = calculate_mes(rm_0,sm,rf_s,sf,rho,beta,a,d);
    ses = calculate_ses(cp,lb,car);
    srisk = calculate_srisk(cp,lbr,lrmes,car);

end

function [covar,dcovar] = calculate_covar(rm_0,rf_0,var,sv,a)

    if (isempty(sv))
        b = quantile_regression(rm_0,rf_0,a);
        covar = b(1) + (b(2) .* var);
    else
        b = quantile_regression(rm_0(2:end),[rf_0(2:end) sv(1:end-1,:)],a);
        covar = b(1) + (b(2) .* var(2:end));

        for i = 1:size(sv,2)
            covar = covar + (b(i+2) .* sv(1:end-1,i));
        end
    end

    dcovar = b(2) .* (var - median(rf_0));

    covar = -1 .* min(covar,0);
    dcovar = -1 .* min(dcovar,0);

    if (~isempty(sv))
        covar = [NaN; covar];
    end

end

function [mes,lrmes] = calculate_mes(rm_0,sm,rf_s,sf,rho,beta,a,d)

    c = quantile(rm_0,a);
    z = sqrt(1 - rho.^2);

    u = rm_0 ./ sm;
    x = (rf_s - (rho .* u)) ./ z;

    r0_n = 4 / (3 * length(rm_0));
    r0_s = min([std(u) (iqr(u) ./ 1.349)]);
    h = r0_s * r0_n ^0.2;

    f = normcdf(((c ./ sm) - u) ./ h);
    f_sum = sum(f);

    k1 = sum(u .* f) ./ f_sum;
    k2 = sum(x .* f) ./ f_sum;

    mes = -1 .* min((sf .* rho .* k1) + (sf .* z .* k2),0);
    lrmes = 1 - exp(log(1 - d) .* beta);

end

function ses = calculate_ses(cp,lb,car)

    lb_pc = [NaN; diff(lb) ./ lb(1:end-1)];
    eq_pc = [NaN; diff(cp) ./ cp(1:end-1)];

    ses = (car .* lb .* (1 + lb_pc)) - ((1 - car) .* cp .* (1 + eq_pc));
    ses(ses < 0) = 0;

end

function srisk = calculate_srisk(cp,lb,lrmes,car)

    srisk = (car .* lb) - ((1 - car) .* (1 - lrmes) .* cp);
    srisk(srisk < 0) = 0;

end

function b = quantile_regression(y,x,a)

    persistent options;

    if (isempty(options))
        options = optimoptions('linprog','Display','none');
    end

    n = size(x,1);
    x = [ones(n,1) x];
    m = size(x,2);

    % Scale columns and the response to improve numerical conditioning.
    scale = max(abs(x),[],1);

    if (any(~isfinite(scale) | scale == 0) || any(~isfinite(y)))
        error('SystemicRisk:CoVaREstimationFailed','The CoVaR regression design or response is invalid.');
    end

    x = x ./ scale;

    if (rank(x) < m)
        error('SystemicRisk:CoVaREstimationFailed','The CoVaR regression design is rank deficient.');
    end

    sy = max(abs(y));

    if (sy == 0)
        b = zeros(m,1);
        return;
    end

    y = y / sy;

    % Minimize check loss with unrestricted coefficients and nonnegative residual parts.
    f = [zeros(m,1); a * ones(n,1); (1 - a) * ones(n,1)];
    aeq = [sparse(x) speye(n) -speye(n)];
    lb = [-Inf(m,1); zeros(2*n,1)];
    [solution,fval,ef] = linprog(f,[],[],aeq,y,lb,[],options);

    if (ef ~= 1 || ~isfinite(fval) || any(~isfinite(solution)) || numel(solution) ~= m + 2*n)
        error('SystemicRisk:CoVaREstimationFailed','CoVaR linear programming failed (exit flag %d).',ef);
    end

    b = (solution(1:m) ./ scale.') * sy;

    if (any(~isfinite(b)))
        error('SystemicRisk:CoVaREstimationFailed','CoVaR regression coefficients are nonfinite.');
    end

end