% [INPUT]
% y = A vector of floats (-Inf,Inf) of length t representing the dependent variable.
% x = A float t-by-n matrix (-Inf,Inf) representing the independent variables.
% a = A float [0.01,0.10] representing the target quantile.
% ms = An integer [50,1000] representing the maximum number of steps (optional, default=100).
%
% [OUTPUT]
% beta = A row vector of floats (-Inf,Inf) representing the Beta coefficients.
% lambda = A float (-Inf,0] representing the L1-norm penalization term.

function [beta,lambda] = lasso_quantile_regression(y,x,a,ms)

    arguments
        y
        x
        a
        ms = 100
    end

    y = y(:);

    if (isvector(x))
        x = x(:);
    end

    [t,n] = size(x);

    if (numel(unique(y)) < t)
        yd = abs(diff(sort(y)));
        yd(yd == 0) = [];

        if (isempty(yd))
            beta = zeros(1,n);
            lambda = 0;
            return;
        end

        yv = max(min(yd) / 100,1e-10);
        y = y + (yv .* randn(t,1));
    end

    idx_t = 1:t;
    idx_n = 1:n;

    ys = sort(y);
    q = ys(floor(t * a) + 1);
    r = y - q;
    [sets,nu,lambda0] = initialize(y,x,a,q);

    beta = zeros(ms+1,n);
    beta0 = [q; zeros(ms,1)];

    o = ones(1,t) .* q;
    gacv = [(gacv_fit(o,y,a) / t); zeros(ms,1)];
    lambda = [lambda0; zeros(ms,1)];

    k = 0;

    while (k < ms)
        k = k + 1;

        % Find the next observation or predictor-drop event.
        exc_t = idx_t;
        exc_t(sets.Interpolated) = [];

        gamma = nu(1) + (x(exc_t,sets.Active) * nu(2:end));
        delta1 = r(exc_t) ./ gamma;
        [delta,drop,event] = select_event(delta1,exc_t,beta(k,:),sets.Active,nu,k > 1);

        if (isinf(delta))
            break;
        end

        % Move to the next knot and evaluate the incoming model.
        r(exc_t) = r(exc_t) - (delta * gamma);
        beta(k+1,:) = beta(k,:);
        beta(k+1,sets.Active) = beta(k+1,sets.Active) + (delta .* nu(2:end)).';
        beta0(k+1) = beta0(k) + (delta * nu(1));

        o = beta0(k+1) + (beta(k+1,:) * x.');
        gacv(k+1) = gacv_fit(o,y,a) / (t - numel(sets.Active));

        % Apply the event before evaluating outgoing directions.
        if (drop)
            sets.Active(sets.Active == event) = [];
        else
            sets.Interpolated = [sets.Interpolated event];
            sets.Left = sort(sets.Left(sets.Left ~= event));
            sets.Right = sort(sets.Right(sets.Right ~= event));
        end

        [sets,nu,penalty] = select_direction(x,a,idx_n,sets,beta(k+1,:));

        if (isempty(penalty))
            break;
        end

        lambda(k+1) = penalty;

        if (abs(lambda(k+1)) < 1e-10)
            break;
        end
    end

    gacv = gacv(1:k+1);
    [~,idx] = min(gacv);

    beta = beta(idx,:);
    lambda = min(lambda(idx),0);

end

function [sets,nu,lambda0] = initialize(y,x,a,q)

    [~,n] = size(x);
    exc = 1:n;
    yc = 1:numel(y);

    sets = struct();
    sets.Active = [];
    sets.Interpolated = find(q == y,1,'last');
    sets.Left = yc(y < y(sets.Interpolated));
    sets.Right = yc(y > y(sets.Interpolated));

    [nu_var,lambda_var] = calculate_predictor_candidates(x,a,exc,[],sets);

    [lambda0,idx] = min(lambda_var);
    sets.Active = exc(idx);
    nu = nu_var(:,idx);

end

function [delta,drop,event] = select_event(delta1,exc_t,beta,idx_v,nu,allow_drop)

    eligible = delta1 > 1e-10;
    [delta,idx] = min([delta1(eligible); Inf]);
    drop = false;
    event = [];

    if (~isinf(delta))
        indices = exc_t(eligible);
        event = indices(idx);
    end

    if (allow_drop)
        delta2 = -beta(idx_v) ./ nu(2:end).';
        eligible = delta2 > 1e-10;
        [z,idx] = min([delta2(eligible) Inf]);

        if (z < delta)
            indices = idx_v(eligible);
            event = indices(idx);
            drop = true;
            delta = z;
        end
    end

end

function [sets,nu,penalty] = select_direction(x,a,idx_n,sets,beta)

    exc_n = idx_n;
    exc_n(sets.Active) = [];

    [predictors,observations] = calculate_direction_candidates(x,a,exc_n,sets,beta);
    lambda1 = min([predictors.Penalties; Inf]);
    lambda2 = min([observations.Penalties Inf]);

    nu = [];
    penalty = [];

    if ((lambda1 < lambda2) && (lambda1 < 0))
        [~,idx] = min(predictors.Penalties);
        sets.Active = [sets.Active exc_n(idx)];
        nu = predictors.Directions(:,idx);
        penalty = lambda1;
    elseif ((lambda2 < lambda1) && (lambda2 < 0))
        [~,idx] = min(observations.Penalties);
        i_star = sets.Interpolated(idx);
        sets.Interpolated(idx) = [];

        if (~observations.Left(idx))
            sets.Right = [sets.Right i_star];
        else
            sets.Left = [sets.Left i_star];
        end

        nu = observations.Directions(:,idx);
        penalty = lambda2;
    end

end

function [predictors,observations] = calculate_direction_candidates(x,a,exc,sets,beta)

    idx_v = sets.Active;
    idx_e = sets.Interpolated;
    idx_l = sets.Left;
    idx_r = sets.Right;

    ta = [[0 sign(beta(idx_v))]; [ones(numel(idx_e),1) x(idx_e,idx_v)]];
    tb = [1 zeros(1,numel(idx_v))];
    obs = numel(tb);

    [predictors,observations] = calculate_fast_candidates(x,a,exc,ta,sets);

    % Evaluate candidates not covered by the shared linear systems.
    if (any(~predictors.Fast))
        [nv,lv] = calculate_predictor_candidates(x,a,exc(~predictors.Fast),ta,sets);
        predictors.Directions(:,~predictors.Fast) = nv;
        predictors.Penalties(~predictors.Fast) = lv;
    end

    for i = find(~observations.Fast)
        ta_i = ta;
        ta_i(i+1,:) = [];

        if (rank(ta_i) < obs)
            lambda_tmp = Inf;
        else
            nu_tmp = linsolve(ta_i,tb.');
            lambda_tmp = ((1 - a) * sum([ones(numel(idx_l),1) x(idx_l,idx_v)] * nu_tmp)) - (a * sum([ones(numel(idx_r),1) x(idx_r,idx_v)] * nu_tmp));

            observations.Directions(:,i) = nu_tmp;

            yf = [1 x(idx_e(i),idx_v)] * nu_tmp;

            if (yf > 0)
                lambda_tmp = lambda_tmp + ((1 - a) * yf);
                observations.Left(i) = true;
            else
                lambda_tmp = lambda_tmp - (a * yf);
            end
        end

        observations.Penalties(i) = lambda_tmp;
    end

end

function [predictors,observations] = calculate_fast_candidates(x,a,exc,ta,sets)

    idx_v = sets.Active;
    idx_e = sets.Interpolated;
    idx_l = sets.Left;
    idx_r = sets.Right;

    obs = numel(idx_v) + 1;
    var = obs + 1;
    m = numel(exc);
    ne = numel(idx_e);

    predictors = struct();
    predictors.Directions = zeros(var,m);
    predictors.Penalties = Inf(m,1);
    predictors.Fast = false(1,m);

    observations = struct();
    observations.Directions = zeros(obs,ne);
    observations.Penalties = Inf(1,ne);
    observations.Left = false(1,ne);
    observations.Fast = false(1,ne);

    if (~isequal(size(ta),[var obs]) || ne ~= obs)
        return;
    end

    h = ta(1,:);
    w = ta(2:end,:);

    % This threshold only determines eligibility for computational reuse.
    % All questionable systems retain the original rank and solve policy.
    tol = max(sqrt(eps(class(w))),10 * var^2 * eps(class(w)));

    if (~all(isfinite(w),'all') || rcond(w) <= tol)
        return;
    end

    xe = x(idx_e,exc);
    v = w \ [eye(obs,'like',w) xe];
    wi = v(:,1:obs);
    c = -v(:,obs+1:end);

    if (~all(isfinite(v),'all'))
        return;
    end

    hw = h * wi;
    nw = norm(wi,1);
    nt = norm(ta,1);

    % The derivative is linear in a direction. Sum the rows only once.
    idx = [idx_v exc];
    g = ((1 - a) * [numel(idx_l) sum(x(idx_l,idx),1)]) - ...
        (a * [numel(idx_r) sum(x(idx_r,idx),1)]);
    gv = g(1:obs);
    ge = g(obs+1:end);

    if (~all(isfinite(g)))
        return;
    end

    % Predictor additions: w*c = -xe, then normalize the L1 direction.
    hc = h * c;
    dp = hc + 1;
    dm = hc - 1;
    na = max(nt,1 + sum(abs(xe),1));
    nb = (sum(abs(c),1) + 1) .* max([1 abs(hw)]);

    % Conservative upper bounds on inverse 1-norms of the augmented systems.
    cp = na .* (nw + (nb ./ abs(dp)));
    cm = na .* (nw + (nb ./ abs(dm)));
    predictors.Fast = isfinite(cp) & isfinite(cm) & (cp < 1 / tol) & (cm < 1 / tol);

    if (any(predictors.Fast))
        j = find(predictors.Fast);
        d = (gv * c(:,j)) + ge(j);
        lp = d ./ dp(j);
        lm = d ./ dm(j);

        lp(dp(j) <= 0) = Inf;
        lm(dm(j) >= 0) = Inf;

        choose_negative = lm < lp;
        selected = lp;
        selected(choose_negative) = lm(choose_negative);
        den = dp(j);
        den(choose_negative) = dm(j(choose_negative));
        nv = [c(:,j); ones(1,numel(j))] ./ den;

        good = isfinite(selected) & all(isfinite(nv),1);
        predictors.Fast(j(~good)) = false;
        predictors.Directions(:,j(good)) = nv(:,good);
        predictors.Penalties(j(good)) = selected(good).';
    end

    % Observation removals: replace row i of w by h. The direction is
    % column i of wi, normalized by h*wi(:,i).
    nb = sum(abs(wi),1) .* max(abs(hw - eye(obs,'like',w)),[],2).';
    cb = nt .* (nw + (nb ./ abs(hw)));
    observations.Fast = isfinite(cb) & (cb < 1 / tol) & (hw ~= 0);

    if (any(observations.Fast))
        j = find(observations.Fast);
        nv = wi(:,j) ./ hw(j);
        yf = 1 ./ hw(j);
        lo = (gv * nv) + ((1 - a) * max(yf,0)) - (a * min(yf,0));
        good = isfinite(lo) & all(isfinite(nv),1);
        observations.Fast(j(~good)) = false;
        observations.Directions(:,j(good)) = nv(:,good);
        observations.Penalties(j(good)) = lo(good);
        observations.Left(j(good)) = yf(good) > 0;
    end

end

function [nu_var,lambda_var] = calculate_predictor_candidates(x,a,exc,tmp,sets)

    idx_v = sets.Active;
    idx_e = sets.Interpolated;
    idx_l = sets.Left;
    idx_r = sets.Right;

    m = numel(exc);

    if (isempty(tmp))
        f = @(tmp,j_star,s)[[0 s]; [ones(numel(idx_e),1) x(idx_e,j_star)]];
    else
        f = @(tmp,j_star,s)[tmp [s * 1; x(idx_e,j_star)]];
    end

    b = [1; zeros(numel(idx_v) + 1,1)];

    var = numel(b);
    nu_var = zeros(var,m);
    lambda_var = Inf(m,1);

    for j = 1:m
        j_star = exc(j);

        z1 = f(tmp,j_star,1);

        if (rank(z1) < var)
            lambda1 = Inf;
        else
            nu1 = linsolve(z1,b);

            if (nu1(var) > 0)
                idx = [idx_v j_star];
                lambda1 = ((1 - a) * sum([ones(numel(idx_l),1) x(idx_l,idx)] * nu1)) - (a * sum([ones(numel(idx_r),1) x(idx_r,idx)] * nu1));
            else
                lambda1 = Inf;
            end
        end

        z2 = f(tmp,j_star,-1);

        if (rank(z2) < var)
            lambda2 = Inf;
        else
            nu2 = linsolve(z2,b);

            if (nu2(var) < 0)
                idx = [idx_v j_star];
                lambda2 = ((1 - a) * sum([ones(numel(idx_l),1) x(idx_l,idx)] * nu2)) - (a * sum([ones(numel(idx_r),1) x(idx_r,idx)] * nu2));
            else
                lambda2 = Inf;
            end
        end

        if (isinf(lambda1) && isinf(lambda2))
            lambda_var(j) = Inf;
        elseif (lambda1 > lambda2)
            nu_var(:,j) = nu2;
            lambda_var(j) = lambda2;
        else
            nu_var(:,j) = nu1;
            lambda_var(j) = lambda1;
        end
    end

end

function x = gacv_fit(beta0,y,a)

    z = y - beta0(:);
    x = sum(a * z(z > 0)) - sum((1 - a) * z(z <= 0));

end