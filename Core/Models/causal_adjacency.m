% [INPUT]
% r = A float t-by-n matrix (-Inf,Inf) representing the logarithmic returns.
% sst = A float (0.0,0.1] representing the statistical significance threshold for the linear Granger-causality test (optional, default=0.05).
% rp = A boolean indicating whether to use robust p-values for the linear Granger-causality test (optional, default=false).
% hac_bw = A float (0,1] representing the HAC bandwidth as a fraction of the sample length (optional, default=0.1).
%
% [OUTPUT]
% am = A binary n-by-n matrix {0;1} representing the adjacency matrix.
%
% [NOTES]
% Pairwise one-lag regressions include an intercept.

function am = causal_adjacency(r,sst,rp,hac_bw)

    arguments
        r
        sst = 0.05
        rp = false
        hac_bw = 0.1
    end

    n = size(r,2);

    nan_indices = any(~isfinite(r),1);
    nok = sum(~nan_indices);

    seq = (1:n).';
    seq(nan_indices) = [];

    i = repelem(seq,nok,1);
    j = repmat(seq,nok,1);

    indices = i == j;
    i(indices) = [];
    j(indices) = [];

    k = nok^2 - nok;
    pvals = NaN(k,1);

    if (rp)
        for y = 1:k
            [~,pvals(y)] = linear_granger_causality(r(:,i(y)),r(:,j(y)),hac_bw);
        end
    else
        for y = 1:k
            [pvals(y),~] = linear_granger_causality(r(:,i(y)),r(:,j(y)),hac_bw);
        end
    end

    am = zeros(n);
    am(sub2ind([n n],i,j)) = pvals < sst;

end

function [b,c,r,xxi] = hac_regression(y,x,ratio)

    t = length(y);

    [q,rx] = qr(x,0);
    b = rx \ (q.' * y);
    r = y - (x * b);
    xxi = rx \ (rx.' \ eye(size(x,2)));

    % Evaluate the Bartlett sandwich in the orthonormal regression basis.
    h = r .* q;
    o_hat = (h.' * h) / t;

    l = round(ratio * t,0);

    for i = 1:(l - 1)
        o_tmp = (h(1:(t-i),:).' * h((1+i):t,:)) / t;
        o_hat = o_hat + (((l - i) / l) * (o_tmp + o_tmp.'));
    end

    c = (t * (rx \ o_hat)) / rx.';

end

function [pval,pval_robust] = linear_granger_causality(in,out,hac_bw)

    t = length(in);
    pval = NaN;
    pval_robust = NaN;

    if (t <= 4)
        return;
    end

    y = out(2:t,1);
    x = [ones(t-1,1) out(1:t-1) in(1:t-1)];

    if (rank(x) < size(x,2) || rank([x y]) == size(x,2))
        return;
    end

    [b,c,r,xxi] = hac_regression(y,x,hac_bw);

    df = t - 4;
    s2 = (r.' * r) / df;
    variance = s2 * xxi(3,3);

    if (isfinite(b(3)) && isfinite(variance) && variance > 0)
        t_coefficients = b(3) / sqrt(variance);
        pval = 2 * tcdf(abs(t_coefficients),df,'upper');
    end

    variance_robust = c(3,3);

    if (isfinite(b(3)) && isfinite(variance_robust) && variance_robust > 0)
        pval_robust = 2 * normcdf(abs(b(3)) / sqrt(variance_robust),0,1,'upper');
    end

end