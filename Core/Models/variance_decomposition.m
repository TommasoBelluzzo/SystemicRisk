% [INPUT]
% data = A float t-by-n matrix representing the model input (NaNs allowed).
% fevd = A string representing the FEVD type:
%   - 'G' for generalized FEVD;
%   - 'O' for orthogonal FEVD.
% lags = An integer [1,3] representing the number of lags of the VAR model (optional, default=2).
% h = An integer [1,10] representing the prediction horizon (optional, default=4).
%
% [OUTPUT]
% vd = A float n-by-n matrix [0,1] representing the variance decomposition.
%
% [NOTES]
% Excluded series (unavailable at the end of the window or constant) have NaN
% rows and columns. Fit the active system on complete consecutive lag blocks.
% Use Ridge with GCV when the standardized design is ill-conditioned or the
% OLS residual degrees of freedom cannot span the innovation covariance.
% Orthogonal FEVD uses conditional Ledoit-Wolf innovation covariance shrinkage.
% Fundamentally unestimable systems raise an error; no observations are imputed.

function vd = variance_decomposition(data,fevd,lags,h)

    arguments
        data
        fevd
        lags = 2
        h = 4
    end

    active = active_return_series(data);
    vd = NaN(size(data,2));
    data = data(:,active);
    [t,n] = size(data);
    tolerance = 1e-10;

    if (n < 2 || t <= lags)
        error('SystemicRisk:UnestimableVAR','Insufficient active series or observations for variance decomposition.');
    end

    x = zeros(t-lags,lags*n);
    y = data(lags+1:end,:);

    for i = 1:lags
        x(:,(i-1)*n+1:i*n) = data(lags+1-i:end-i,:);
    end

    valid = all(isfinite([x y]),2);
    x = x(valid,:);
    y = y(valid,:);
    k = size(y,1);

    if (k < 2 || any(max(y,[],1) == min(y,[],1)))
        error('SystemicRisk:UnestimableVAR','Insufficient complete lag rows or constant response.');
    end

    xc = x - mean(x,1);
    yc = y - mean(y,1);
    sx = std(x,0,1);
    sy = std(y,0,1);
    sx(sx == 0) = 1;
    z = xc ./ sx;

    [u,s,v] = svd(z,'econ');
    s = diag(s);
    u = u(:,1:numel(s));
    v = v(:,1:numel(s));
    q = size(z,2);
    rank_z = nnz(s > max(size(z)) * eps(max(s)));
    condition = 0;

    if (rank_z == q)
        condition = min(s) / max(s);
    end

    if (condition < tolerance || k-1-q < n)
        if (max(s) == 0)
            error('SystemicRisk:UnestimableVAR','No varying lag predictors.');
        end

        grid = [1e-4 1e-3 1e-2 1e-1 1 10];
        scores = Inf(size(grid));
        uy = u.' * yc;

        for i = 1:numel(grid)
            lambda = grid(i) * max(s)^2;
            weights = s.^2 ./ (s.^2 + lambda);
            residuals = yc - u * (weights .* uy);
            df = k - 1 - sum(weights);
            scores(i) = sum((residuals ./ sy).^2,'all') / df^2;
        end

        [~,i] = min(scores);
        lambda = grid(i) * max(s)^2;
        b = v * ((s ./ (s.^2 + lambda)) .* uy);
    else
        b = z \ yc;
    end

    b = b ./ sx.';
    residuals = yc - xc * b;
    c = cov(residuals);

    if (any(~isfinite(c),'all') || any(~isfinite(b),'all'))
        error('SystemicRisk:UnestimableVAR','Nonfinite fitted VAR.');
    end

    if (strcmp(fevd,'G'))
        if (any(diag(c) <= 0))
            error('SystemicRisk:UnestimableFEVD','Nonpositive innovation variance.');
        end

        factor = c ./ sqrt(diag(c)).';
    else
        [factor,p] = chol(c,'lower');

        if (p ~= 0 || rcond(c) < tolerance)
            c = ledoit_wolf(residuals);
            [factor,p] = chol(c,'lower');

            if (p ~= 0 || rcond(c) < tolerance)
                error('SystemicRisk:UnestimableFEVD','Orthogonal innovation covariance remains ill-conditioned.');
            end
        end
    end

    ma = cell(h,1);
    ma{1} = eye(n);
    contribution = factor.^2;

    for i = 2:h
        ma{i} = zeros(n);

        for j = 1:min(lags,i-1)
            ma{i} = ma{i} + b((j-1)*n+1:j*n,:).' * ma{i-j};
        end

        contribution = contribution + (ma{i} * factor).^2;
    end

    decomposition = contribution ./ sum(contribution,2);

    if (any(~isfinite(decomposition),'all'))
        error('SystemicRisk:UnestimableFEVD','Nonfinite variance decomposition.');
    end

    vd(active,active) = decomposition;

end
