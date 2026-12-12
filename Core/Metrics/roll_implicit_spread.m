% [INPUT]
% p = A vector of floats [0,Inf) of length t representing the prices.
% bw = An integer [21,252] representing the dimension of each rolling window.
% w = An integer [100,Inf) representing the number of sweeps (optional, default=1000).
% s2 = A float (0,Inf) representing the starting variance of innovations (optional, default=0.0004).
%
% [OUTPUT]
% ris = A column vector of floats (0,Inf) of length t representing the Roll implicit spread.
%
% [NOTES]
% The effective cost uses a half-normal prior with standard deviation 0.05.
% The spread estimate averages twice the cost over the final 80% of Gibbs sweeps (after burn-in).

function ris = roll_implicit_spread(p,bw,w,s2)

    arguments
        p
        bw
        w = 1000
        s2 = 0.0004
    end

    p = p(:);

    windows = extract_rolling_windows(log(max(1e-6,p)),bw);
    ris = zeros(numel(windows),1);

    for i = 1:numel(windows)
        ris(i) = gibbs_sampler(windows{i},w,s2);
    end

    alpha = 2 / (bw + 1);

    ris = [ris(1); filter(alpha,[1 (alpha - 1)],ris(2:end),(1 - alpha) * ris(1))];

end

function g = gibbs_sampler(p,w,s2)

    t = numel(p);

    dp = diff(p);
    q = [1; sign(dp)];
    zero = q == 0;
    q(zero) = 1 - (2 * (rand(nnz(zero),1) > 0.5));

    alpha = 1e-12 + (numel(dp) / 2);

    m = mod((1:t).',2);
    didx = [(m == 0) (m == 1)];

    burn_in = floor(w * 0.2);
    c_sum = 0;

    for i = 1:w
        dq = diff(q);

        d = (1 / 0.05^2) + ((1 / s2) * (dq.' * dq));
        mu = ((1 / s2) * (dq.' * dp)) / d;
        rho = 1 / d;
        c = mvnrnd_truncated(mu,rho);

        u = dp - (c .* dq);
        beta = 1e-12 + (sum(u.^2) / 2);
        s2 = beta / gamrnd(alpha,1);

        if (~isfinite(s2) || s2 <= 0)
            error('SystemicRisk:RollEstimationFailed','The Gibbs sampler produced an invalid innovation variance.');
        end

        q = perform_draw(dp,q,c,s2,didx);

        if (i > burn_in)
            c_sum = c_sum + c;
        end
    end

    g = 2 * (c_sum / (w - burn_in));

end

function q = perform_draw(dp,q,c,s2,didx)

    t = numel(q);
    r = rand(t,1);

    for i = 1:2
        o = didx(:,i);

        if (~any(o))
            continue;
        end

        left = [0; dp + (c .* q(1:end-1))];
        right = [dp - (c .* q(2:end)); 0];

        odds_log = (2 * c .* (left(o) - right(o))) ./ s2;

        if (any(isnan(odds_log)))
            error('SystemicRisk:RollEstimationFailed','The Gibbs sampler produced undefined trade-direction log-odds.');
        end

        positive = odds_log >= 0;
        buy = zeros(size(odds_log));

        buy(positive) = 1 ./ (1 + exp(-odds_log(positive)));

        odds = exp(odds_log(~positive));
        buy(~positive) = odds ./ (1 + odds);

        q(o) = 1 - (2 * (r(o) > buy));
    end

end

function r = mvnrnd_truncated(mu,rho)

    f = sqrt(rho);
    low = -mu / f;

    if (~isfinite(low) || ~isfinite(f) || f <= 0)
        error('SystemicRisk:RollEstimationFailed','The Gibbs sampler produced invalid truncated-normal parameters.');
    end

    if (low <= 0)
        while (true)
            r = mu + (f * randn());

            if (r > 0)
                break;
            end
        end
    else
        lambda = (low / 2) + hypot(low / 2,1);

        while (true)
            z = -log(rand()) / lambda;

            if (log(rand()) <= -0.5 * (z - (1 / lambda))^2)
                r = f * z;
                break;
            end
        end
    end

    if (~isfinite(r) || r <= 0)
        error('SystemicRisk:RollEstimationFailed','The Gibbs sampler produced an invalid effective cost.');
    end

end