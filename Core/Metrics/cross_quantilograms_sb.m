% [INPUT]
% data = A float t-by-n matrix (-Inf,Inf) representing the model input.
% a = A float [0.01,0.10] representing the target quantile.
% k = An integer [1,60] representing the target lag.
% cis = A float (0.0,0.1] representing the significance level of confidence intervals (optional, default=0.050).
% cib = An integer [10,1000] representing the number of bootstrap iterations of confidence intervals (optional, default=100).
%
% [OUTPUT]
% cq = A float (-Inf,Inf) representing the cross-quantilogram.
% ci = A row vector of floats (-Inf,Inf) of length 2 representing the lower and upper confidence intervals.
%
% [NOTES]
% The model computes partial cross-quantilograms when n is greater than 2 using exogenous variables from 3 to n.
% Unidentified partial estimates and confidence intervals requiring unidentified estimates are returned as NaN.

function [cq,ci] = cross_quantilograms_sb(data,a,k,cis,cib)

    arguments
        data
        a
        k
        cis = 0.050
        cib = 100
    end

    [t,n] = size(data);
    len = t - k;
    partial = n > 2;

    cis = cis / 2;

    d = zeros(len,n);
    d(:,1) = data(k+1:t,1);
    d(:,2:n) = data(1:len,2:n);

    block_length = ppw_optimal_block_length(d);
    block_length = mean(block_length(:,1));

    if (~isfinite(block_length) || block_length < 0)
        error('SystemicRisk:InvalidBootstrapBlockLength','The expected stationary bootstrap block length is invalid.');
    end

    g = 1 / max(block_length,1);

    [ds,sidx] = sort(d,1);
    index = 1 + ((len - 1) * a);
    low = floor(index);
    high = ceil(index);
    h = max(index - low,0);

    offsets = (0:n-1) .* len;

    cq_sb = zeros(cib,1);

    for i = 1:cib
        indices = indices_bootstrap(len,g);

        counts = accumarray(indices,1,[len 1]);
        counts_cs = cumsum(counts(sidx),1);

        x_low = ds(sum(counts_cs < low,1) + 1 + offsets);
        x_high = ds(sum(counts_cs < high,1) + 1 + offsets);

        q = (h .* x_high) + ((1 - h) .* x_low);

        d_sb = d(indices,:);
        q_sb = (d_sb <= q) - a;
        h_sb = q_sb.' * q_sb;

        if (partial)
            cq_sb(i) = partial_cross_quantilogram(h_sb,q_sb);
        else
            cq_sb(i) = h_sb(1,2) / sqrt(h_sb(1,1) * h_sb(2,2));
        end
    end

    q = gumbel_quantile(data,a);

    d = zeros(len,n);
    d(:,1) = (data(k+1:t,1) <= q(1)) - a;
    d(:,2:n) = (data(1:len,2:n) <= q(2:n)) - a;

    h = d.' * d;

    if (partial)
        cq = partial_cross_quantilogram(h,d);
    else
        cq = h(1,2) / sqrt(h(1,1) * h(2,2));
    end

    if (isfinite(cq) && all(isfinite(cq_sb)))
        cqc = cq_sb - cq;
        ci = [min(0,gumbel_quantile(cqc,cis)) max(0,gumbel_quantile(cqc,1 - cis))];
    else
        ci = [NaN NaN];
    end

end

function q = gumbel_quantile(x,p)

    index = 1 + ((size(x,1) - 1) * p);
    low = floor(index);
    high = ceil(index);

    x = sort(x);
    x_low = x(low,:);
    x_high = x(high,:);

    h = max(index - low,0);
    q = (h .* x_high) + ((1 - h) .* x_low);

end

function indices = indices_bootstrap(n,g)

    indices = [ceil(n * rand()); zeros(n - 1,1)];

    u = rand(n,1) < g;
    indices(u) = ceil(n .* rand(sum(u),1));

    for i = 2:n
        if (~u(i))
            indices(i) = mod(indices(i-1),n) + 1;
        end
    end

end

function bl = ppw_optimal_block_length(x)

    [t,n] = size(x);

    k = max(sqrt(log10(t)),5);
    c = 2 * sqrt(log10(t) / t);

    b_max = ceil(min(3 * sqrt(t),t / 3));
    m_max = ceil(sqrt(t)) + k;

    bl = zeros(n,2);

    for ppw_i = 1:n
        x_i = x(:,ppw_i);

        p1 = m_lag(x_i,m_max);
        p1 = p1(m_max+1:end,:);
        p1 = corr([x_i(m_max+1:end) p1]);
        p1 = p1(2:end,1);

        p2 = [m_lag(p1,k).' p1(end-k+1:end)];
        p2 = p2(:,k+1:end);
        p2 = sum((abs(p2) < (ones(k,m_max - k + 1) .* c))).';

        p3 = [(1:length(p2)).' p2];
        p3 = p3(p2 == k,:);

        if (isempty(p3))
            m_hat = find(abs(p1) > c,1,'last');
        else
            m_hat = p3(1,1);
        end

        m = min(2 * m_hat,m_max);

        if (m > 0)
            mm = (-m:m).';

            p1 = m_lag(x_i,m);
            p1 = p1(m+1:end,:);
            p1 = cov([x_i(m+1:end),p1]);

            act = sortrows([-(1:m).' p1(2:end,1)],1);
            ac = [act(:,2); p1(:,1)];

            mmn = mm ./ m;
            kernel_weights = ((abs(mmn) >= 0) .* (abs(mmn) < 0.5)) + (2 .* (1 - abs(mmn)) .* (abs(mmn) >= 0.5) .* (abs(mmn) <= 1));

            acw = kernel_weights .* ac;
            acw_ss = sum(acw)^2;

            g_hat = sum(acw .* abs(mm));
            dcb_hat = (4/3) * acw_ss;
            dsb_hat = 2 * acw_ss;

            b_comp1 = 2 * g_hat^2;
            b_comp2 = t^(1 / 3);
            bl_vl = min((b_comp1 / dsb_hat)^(1/3) * b_comp2,b_max);
            bl_cb = min((b_comp1 / dcb_hat)^(1/3) * b_comp2,b_max);

            bl(ppw_i,:) = [bl_vl bl_cb];
        else
            bl(ppw_i,:) = 1;
        end
    end

    function l = m_lag(x,n)

        mn = numel(x);
        l = ones(mn,n);

        for ml_i = 1:n
            l(ml_i+1:mn,ml_i) = x(1:mn-ml_i,1);
        end

    end

end