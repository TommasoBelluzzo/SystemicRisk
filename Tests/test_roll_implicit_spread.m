function tests = test_roll_implicit_spread()

    tests = functiontests(localfunctions);

end

function setupOnce(test_case)

    root = fileparts(fileparts(mfilename('fullpath')));
    test_case.applyFixture(matlab.unittest.fixtures.PathFixture(fullfile(root,'Core','Data')));
    test_case.applyFixture(matlab.unittest.fixtures.PathFixture(fullfile(root,'Core','Metrics')));

end

function value = reference_spread(p,w,s2)

    % Scalar conditional likelihoods, including both end observations.
    p = log(p(:));
    t = numel(p);
    dp = diff(p);
    q = [1; sign(dp)];
    zero = q == 0;
    q(zero) = 1 - (2 * (rand(nnz(zero),1) > 0.5));
    draws = zeros(w,1);

    for i = 1:w
        dq = diff(q);
        precision = 400 + ((1 / s2) * (dq.' * dq));
        rho = 1 / precision;
        mu = ((1 / s2) * (dq.' * dp)) / precision;
        f = sqrt(rho);
        a = -mu / f;

        % Match the proposal stream while evaluating the scalar reference chain.
        if (a <= 0)
            c = mu + (f * randn());

            while (c <= 0)
                c = mu + (f * randn());
            end
        else
            rate = (a / 2) + hypot(a / 2,1);
            accepted = false;

            while (~accepted)
                z = -log(rand()) / rate;
                accepted = log(rand()) <= -0.5 * (z - (1 / rate))^2;
            end

            c = f * z;
        end

        draws(i) = c;
        u = dp - (c .* dq);
        s2 = (1e-12 + (sum(u.^2) / 2)) / gamrnd(1e-12 + (numel(dp) / 2),1);
        uniform = rand(t,1);

        for parity = 0:1
            for j = find(mod((1:t).',2) == parity).'
                plus = q;
                minus = q;
                plus(j) = 1;
                minus(j) = -1;
                affected = max(1,j-1):min(t-1,j);
                % Restrict both residual vectors to the affected increments.
                e_plus = dp - (c .* diff(plus));
                e_minus = dp - (c .* diff(minus));
                lp = -sum(e_plus(affected).^2) / (2 * s2);
                lm = -sum(e_minus(affected).^2) / (2 * s2);
                shift = max(lp,lm);
                probability = exp(lp-shift) / (exp(lp-shift) + exp(lm-shift));
                q(j) = 1 - (2 * (uniform(j) > probability));
            end
        end
    end

    value = 2 * mean(draws(floor(w * 0.2)+1:end));

end

function test_posterior_mean(test_case)

    % A mixed price path with unchanged closes; one full estimation window.
    p = 100 * exp(cumsum([0; repmat([0.01; -0.02; 0; 0.015; 0],4,1)]));
    original_rng = rng();
    test_case.addTeardown(@rng,original_rng);
    rng(42,'twister');
    expected = reference_spread(p,100,0.0004);
    expected_rng = rng();
    rng(42,'twister');
    actual = roll_implicit_spread(p,21,100,0.0004);

    verifyEqual(test_case,actual,expected,AbsTol=1e-12);
    verifyEqual(test_case,rng(),expected_rng);
    verifyGreaterThan(test_case,actual,0);

end

function test_reproducibility(test_case)

    % All zero price changes remain latent trade directions.
    p = ones(23,1) .* 100;
    original_rng = rng();
    test_case.addTeardown(@rng,original_rng);
    rng(12,'twister');
    first = roll_implicit_spread(p,21,100,0.0004);
    rng(12,'twister');
    second = roll_implicit_spread(p,21,100,0.0004);

    assertSize(test_case,first,[23 1]);
    verifyTrue(test_case,all(isfinite(first) & first > 0));
    verifyEqual(test_case,first,second);

end

function test_smoothing(test_case)

    p = 100 * exp(cumsum([0; repmat([0.01; 0; -0.015; 0.02],6,1)]));
    bw = 21;
    original_rng = rng();
    test_case.addTeardown(@rng,original_rng);
    rng(9,'twister');
    windows = extract_rolling_windows(p,bw);
    expected = zeros(numel(windows),1);

    for i = 1:numel(windows)
        expected(i) = reference_spread(windows{i},100,0.0004);
    end

    alpha = 2 / (bw + 1);

    for i = 2:numel(expected)
        expected(i) = (alpha * expected(i)) + ((1 - alpha) * expected(i-1));
    end

    rng(9,'twister');
    actual = roll_implicit_spread(p,bw,100,0.0004);
    verifyEqual(test_case,actual,expected,AbsTol=1e-12);

end
