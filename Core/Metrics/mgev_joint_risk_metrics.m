% [INPUT]
% l = A float t-by-n matrix [0,Inf) representing the losses.
% k = A float [0.90,0.99] representing the minimum confidence level. Risk indicators are calculated over all the quantiles {0.900;0.925;0.950;0.975;0.990} greater than or equal to k;
%
% [OUTPUT]
% jvars = A row vector of floats [0,Inf) representing the Joint Values-at-Risk.
% jes = A float [0,Inf) representing the Joint Expected Shortfall.

function [jvars,jes] = mgev_joint_risk_metrics(l,k)

    persistent options;

    if (isempty(options))
        options = optimset(optimset(@fmincon),'Algorithm','sqp','Diagnostics','off','Display','off');
    end

    q = [(0.900:0.025:0.975) 0.99];

    [t,n] = size(l);
    l_sorted = sort(l,1);

    q_fin = q(q >= k);
    q_size = numel(q_fin);
    q_diff = diff([q_fin 1]);

    xi_s = (1:floor(t / 4)).';
    xi_a = sqrt(log((t - xi_s) ./ t) ./ log(xi_s ./ t));
    xi_q0 = xi_s;
    xi_q1 = floor(t .* (xi_s ./ t).^xi_a);
    xi_q2 = t - xi_s;

    xi_scale = max(l_sorted,[],1);
    xi_scale(xi_scale == 0) = 1;
    xi_r = (l_sorted(xi_q2,:) - l_sorted(xi_q1,:)) ./ max(1e-8 .* xi_scale,(l_sorted(xi_q1,:) - l_sorted(xi_q0,:)));

    xi = sum([zeros(1,n); -(log(xi_r) ./ log(xi_a))]).' ./ xi_s(end);
    xi_positive = xi > 0;
    xi(xi_positive) = max(0.01,min(2,xi(xi_positive)));
    xi(~xi_positive) = max(-1,min(-0.01,xi(~xi_positive)));

    ms_d = floor(t / 10);
    ms_s = ((ms_d+1):(t-ms_d)).';
    ms_q = -log((1:t).' ./ (t + 1));

    mu = zeros(n,1);
    sigma = zeros(n,1);
    ms_ones = ones(numel(ms_s),1);

    for j = 1:n
        y = (ms_q.^-xi(j) - 1) ./ xi(j);
        b = regress(l_sorted(ms_s,j),[ms_ones y(ms_s)]);

        mu(j) = b(1);
        sigma(j) = b(2);
    end

    d_p = tiedrank(l) ./ (t + 1);
    d_y = -log(d_p);
    d_v = (d_y ./ mean(d_y,1)) ./ (1 / n);
    d = min(1,max(1 / mean(min(d_v,[],2)),1 / n));

    x0_mu = n * mean(mu);
    x0_sigma = sqrt(n) * mean(sigma);
    x0_xi = mean(xi);

    jvars = zeros(1,q_size);
    jvars_valid = false(1,q_size);

    for j = 1:q_size
        lhs = -log(q_fin(j)) / d;

        if (x0_xi == 0)
            x0 = x0_mu - (x0_sigma * log(lhs));
            v0 = lhs;
        else
            x0 = (x0_mu + (x0_sigma / x0_xi) * (lhs^-x0_xi - 1));
            v0 = (1 + (x0_xi .* ((x0 - x0_mu) ./ x0_sigma))) .^ -(1 ./ x0_xi);
        end

        um0 = repmat(v0,n,1);
        [jvar,fval,ef] = fmincon(@(x)objective(x,um0,lhs,mu,sigma,xi),x0,[],[],[],[],0,Inf,[],options);

        if ((ef > 0) && isfinite(jvar) && (jvar >= 0))
            residual = sqrt(fval) / lhs;

            if (~isfinite(residual) || residual > 1e-6)
                warning('SystemicRisk:SCCAQuantileResidual','Joint VaR estimation returned an excessive relative residual (%.6e).',residual);
            end

            jvars(j) = jvar;
            jvars_valid(j) = true;
        end
    end

    if (any(jvars_valid))
        jes = sum(jvars(jvars_valid) .* q_diff(jvars_valid)) / sum(q_diff(jvars_valid));
    else
        jes = 0;
    end

end

function y = objective(x,um,lhs,mu,sigma,xi)

    um_check = (xi .* (x - mu)) ./ sigma;
    um_valid = isfinite(um_check) & (um_check > -1);

    mu = mu(um_valid);
    sigma = sigma(um_valid);
    xi = xi(um_valid);
    um(um_valid) = (1 + (xi .* ((x - mu) ./ sigma))) .^ -(1 ./ xi);

    y = (sum(um) - lhs)^2;

end