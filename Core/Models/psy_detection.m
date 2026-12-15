% [INPUT]
% p = A vector of floats [0,Inf) of length t representing the prices.
% cvq = A float [0.90,0.99] representing the quantile of the critical values (optional, default=0.95).
% lag_max = An integer [0,10] representing the maximum lag order to be evaluated for the Augmented Dickey-Fuller test (optional, default=0).
% lag_sel = A string representing the lag order selection criteria for the Augmented Dickey-Fuller test (optional, default='FIX'):
%   - 'AIC' for Akaike's Information Criterion;
%   - 'BIC' for Bayesian Information Criterion;
%   - 'FIX' to use a fixed lag order;
%   - 'FPE' for Final Prediction Error;
%   - 'HQIC' for Hannan-Quinn Information Criterion.
% mbd = An integer [10,Inf) representing the minimum number of consecutive critical-value exceedances (optional, default=NaN).
%   If NaN is provided, the minimum duration is max(10,2 * floor(log(t))).
% iterations = An integer [2,Inf) representing the number of wild bootstrap replications (optional, default=500).
% mbg = An integer [5,Inf) representing the maximum number of intervening observations between retained bubbles to be merged (optional, default=10).
%
% [OUTPUT]
% bsadfs = A vector of floats (-Inf,Inf) and NaN values of length t representing the backward supremum Augmented Dickey-Fuller statistics.
% cvs = A vector of floats (-Inf,Inf) and NaN values of length t representing the critical values.
% detection = A boolean t-by-3 matrix where true values indicate the presence of:
%   - a bubble in the first column;
%   - a boom phase in the second column;
%   - a burst phase in the third column.
% breakdown = An integer k-by-6 matrix [1,Inf), where k is the number of detected bubbles, in which every column is a bubble property:
%   - the first column represents the starting day;
%   - the second column represents the peak day;
%   - the third column represents the ending day;
%   - the fourth column represents the overall duration;
%   - the fifth column represents the boom phase duration;
%   - the sixth column represents the burst phase duration.
%
% [NOTES]
% The target minimum regression window w depends on the full input sample length.
% The first w_min - 1 statistics and critical values are NaN; w_min:w-1 use expanding ADF regressions.
% Critical values are estimated using the wild bootstrap on the full input sample.
% Expanding regressions use pointwise, horizon-specific critical values; mature BSADF statistics use the original constant threshold.
% Calibration and episode dating are retrospective.

function [bsadfs,cvs,detection,breakdown] = psy_detection(p,cvq,lag_max,lag_sel,mbd,iterations,mbg)

    arguments
        p
        cvq = 0.95
        lag_max = 0
        lag_sel = 'FIX'
        mbd = NaN
        iterations = 500
        mbg = 10
    end

    p = p(:);
    t = numel(p);

    w_min = max(21,(2 * lag_max) + 4);
    w = max(w_min,floor((0.01 + (1.8 / sqrt(t))) * t));

    bsadfs = psy_test(p,w,w_min,lag_max,lag_sel);
    cvs = critical_values(p,w,w_min,cvq,lag_max,lag_sel,iterations);

    filler = NaN(w_min - 1,1);
    bsadfs = [filler; bsadfs];
    cvs = [filler; cvs];

    critical_points = bsadfs > cvs;
    indices = find(critical_points == 1);

    if (numel(indices) == 0)
        detection = false(t,3);
        breakdown = [];

        return;
    end

    diffs = [indices(2:end); indices(end)] - indices;
    trans = find(diffs ~= 1);

    bubbles_start = [indices(1); indices(trans(1:end-1) + 1)];
    bubbles_end = indices(trans);
    bubbles_duration = bubbles_end - bubbles_start + 1;

    if (isnan(mbd))
        mbd = max(10,2 * floor(log(t)));
    end

    bubbles_filter = bubbles_duration < mbd;
    bubbles_start(bubbles_filter) = [];
    bubbles_end(bubbles_filter) = [];
    bubbles_duration(bubbles_filter) = [];

    k = numel(bubbles_duration);

    if (k == 0)
        detection = false(t,3);
        breakdown = [];

        return;
    end

    if (k >= 2)
        k = k - 1;

        while (k > 0)
            k1 = k + 1;
            bubble_gap = bubbles_start(k1) - bubbles_end(k) - 1;

            if (bubble_gap > mbg)
                k = k - 1;
                continue;
            end

            bubbles_end(k) = bubbles_end(k1);
            bubbles_duration(k) = bubbles_end(k) - bubbles_start(k) + 1;

            bubbles_start(k1) = [];
            bubbles_end(k1) = [];
            bubbles_duration(k1) = [];

            if (k == numel(bubbles_duration))
                k = k - 1;
            end
        end
    end

    k = numel(bubbles_duration);

    bubbles = false(t,1);
    booms = false(t,1);
    bursts = false(t,1);

    bubbles_peak = NaN(k,1);
    bubbles_duration_boom = NaN(k,1);
    bubbles_duration_burst = NaN(k,1);

    for i = 1:k
        bubble_start = bubbles_start(i);
        bubble_end = bubbles_end(i);
        bubble_duration = bubbles_duration(i);

        [~,peak] = max(p(bubble_start+1:bubble_end));
        bubbles_peak(i) = bubble_start + peak;
        bubbles_duration_boom(i) = peak + 1;
        bubbles_duration_burst(i) = bubble_duration - peak - 1;

        bubbles(bubble_start:bubble_end) = true;

        boom_start = bubble_start;
        boom_end = bubbles_peak(i);
        booms(boom_start:boom_end) = true;

        burst_start = boom_end + 1;
        burst_end = bubble_end;
        bursts(burst_start:burst_end) = true;
    end

    detection = [bubbles booms bursts];
    breakdown = [bubbles_start bubbles_peak bubbles_end bubbles_duration bubbles_duration_boom bubbles_duration_burst];

end

function [b,e,stat,lag] = adf_execute(x_full,dys,lag_max,lag_sel)

    tlm = size(x_full,1);
    x0c = size(x_full,2) - lag_max;

    if (strcmp(lag_sel,'FIX'))
        x = x_full;

        xt = x.';
        x2 = xt * x;

        d = size(x,2);
        v = x2 \ [(xt * dys) [1; zeros(d-1,1)]];

        b = v(:,1);
        e = dys - (x * b);

        rss = e.' * e;
        se = rss / (tlm - d);
        stat = b(1) / sqrt(se * v(1,2));

        lag = lag_max;
    else
        switch (lag_sel)
            case 'AIC'
                icf = @(s2,n,m)log(s2) + (2 * m / n);
            case 'BIC'
                icf = @(s2,n,m)log(s2) + (log(n) * m / n);
            case 'FPE'
                icf = @(s2,n,m)log(s2) + log((n + m) / (n - m));
            otherwise
                icf = @(s2,n,m)log(s2) + (2 * log(log(n)) * m / n);
        end

        best_ic = NaN;
        best_b = [];
        best_e = [];
        best_stat = NaN;
        lag = 0;

        for k = 0:lag_max
            x = x_full(:,1:x0c+k);

            xt = x.';
            x2 = xt * x;

            d = size(x,2);
            v = x2 \ [(xt * dys) [1; zeros(d-1,1)]];

            b = v(:,1);
            e = dys - (x * b);

            rss = e.' * e;
            se = rss / (tlm - d);
            stat = b(1) / sqrt(se * v(1,2));

            ic = icf(rss / tlm,tlm,size(b,1));

            if (k == 0 || (isnan(best_ic) && ~isnan(ic)) || ic < best_ic)
                best_ic = ic;
                best_b = b;
                best_e = e;
                best_stat = stat;
                lag = k;
            end
        end

        b = best_b;
        e = best_e;
        stat = best_stat;
    end

end

function [x,dys] = adf_prepare(res,y,lag_max)

    t1 = numel(y) - 1;
    tlm = t1 - lag_max;
    lm1 = lag_max + 1;

    if (res)
        y0 = [];
    else
        y0 = y(1:t1);
    end

    x0 = [y0 ones(t1,1)];
    x0 = x0(lm1:t1,:);
    x0c = size(x0,2);

    dy = diff(y);
    dys = dy(lm1:t1);

    if (lag_max > 0)
        x = [x0 zeros(tlm,lag_max)];

        for j = 1:lag_max
            x(:,x0c + j) = dy(lm1-j:t1-j);
        end
    else
        x = x0;
    end

end

function cvs = critical_values(y,w,w_min,cvq,lag_max,lag_sel,m)

    t = numel(y);

    [x,dys] = adf_prepare(true,y,lag_max);
    [b,e,~,lag] = adf_execute(x,dys,lag_max,lag_sel);

    dy = diff(y);
    dyb = zeros(w,m);
    dyb(1:lag,:) = repmat(dy(1:lag),1,m);

    ri = randi(numel(e),[(w + 1) m]);
    rn = randn(w + 1,m);

    if (lag == 0)
        for j = 1:m
            dyb(:,j) = rn(1:w,j) .* e(ri(1:w,j));
        end
    else
        x = zeros(1,lag);

        for j = 1:m
            for i = lag+1:w
                for k = 1:lag
                    x(k) = dyb(i - k,j);
                end

                v = i - lag;
                dyb(i,j) = (x * b(2:end)) + (rn(v,j) * e(ri(v,j)));
            end
        end
    end

    yb = cumsum([repmat(y(1),1,m); dyb]);

    z = zeros(m,w-w_min+2);

    for i = 1:m
        z(i,:) = psy_test(yb(:,i),w,w_min,lag_max,lag_sel);
    end

    cvs = ones(t - w + 1,1) .* quantile(max(z(:,end-1:end),[],2),cvq);

    if (w_min < w)
        cvs = [quantile(z(:,1:end-2),cvq,1).'; cvs];
    end

end

function bsadfs = psy_test(y,w,w_min,lag_max,lag_sel)

    t = length(y);
    [x,dys] = adf_prepare(false,y,lag_max);

    fixed_lag = strcmp(lag_sel,'FIX');

    if (fixed_lag)
        lags = lag_max;
    else
        lags = 0:lag_max;
    end

    use_prefix = (t > w + 1);

    if (use_prefix)
        z = [x dys];
        d = size(z,2);
        moments = zeros(d,d,size(z,1)+1);

        for a = 1:d
            for b = a:d
                v = cumsum(z(:,a) .* z(:,b));
                moments(a,b,2:end) = reshape(v,1,1,[]);
                moments(b,a,2:end) = moments(a,b,2:end);
            end
        end

        use_prefix = all(isfinite(moments(:)));

        if (use_prefix)
            x0c = size(x,2) - lag_max;
            penalties = [];
            units = cell(lag_max+1,1);

            if (fixed_lag)
                d = x0c + lag_max;
                units{lag_max+1} = [1; zeros(d-1,1)];
            else
                penalties = zeros(size(x,1),lag_max+1);
            
                for k = 0:lag_max
                    d = x0c + k;
                    units{k+1} = [1; zeros(d-1,1)];
            
                    for n = max(w-lag_max-1,size(x,2)+1):size(x,1)
                        switch (lag_sel)
                            case 'AIC'
                                penalties(n,k+1) = 2 * d / n;
                            case 'BIC'
                                penalties(n,k+1) = log(n) * d / n;
                            case 'FPE'
                                penalties(n,k+1) = log((n + d) / (n - d));
                            otherwise
                                penalties(n,k+1) = 2 * log(log(n)) * d / n;
                        end
                    end
                end
            end
        end
    end

    bsadfs = NaN(t,1);

    for i = w_min:w-1
        last = i - lag_max - 1;
        [~,~,bsadfs(i),~] = adf_execute(x(1:last,:),dys(1:last),lag_max,lag_sel);
    end

    for i = w:t
        k = i - w + 1;
        last = i - lag_max - 1;

        v_bsadfs = zeros(k,1);

        if (use_prefix && k >= 16)
            for first = 1:2048:k
                indices = first:min(first+2047,k);
                m = moments(:,:,last+1) - moments(:,:,indices);
                [stats,valid] = adf_execute_pages(m,last-indices+1,lag_max,lags,fixed_lag,penalties,units);
                v_bsadfs(indices) = stats;

                for j = indices(~valid)
                    m = moments(:,:,last+1) - moments(:,:,j);
                    [stat,ok] = adf_execute_moments(m,last-j+1,lag_max,lags,fixed_lag,penalties,units);

                    if (~ok)
                        [~,~,stat,~] = adf_execute(x(j:last,:),dys(j:last),lag_max,lag_sel);
                    end

                    v_bsadfs(j) = stat;
                end
            end
        else
            for j = 1:k
                if (use_prefix)
                    m = moments(:,:,last+1) - moments(:,:,j);
                    [stat,valid] = adf_execute_moments(m,last-j+1,lag_max,lags,fixed_lag,penalties,units);
    
                    if (~valid)
                        [~,~,stat,~] = adf_execute(x(j:last,:),dys(j:last),lag_max,lag_sel);
                    end
                else
                    [~,~,stat,~] = adf_execute(x(j:last,:),dys(j:last),lag_max,lag_sel);
                end
                v_bsadfs(j) = stat;
            end
        end

        bsadfs(i) = max(v_bsadfs);
    end

    bsadfs = bsadfs(w_min:t);

end

function [stat,valid] = adf_execute_moments(m,tlm,lag_max,lags,fixed_lag,penalties,units)

    stat = NaN;
    valid = false;

    x0c = size(m,1) - lag_max - 1;
    yy = m(end,end);

    if (~isfinite(yy) || yy <= 0 || tlm <= x0c + lag_max)
        return;
    end

    best_ic = Inf;

    for k = lags
        d = x0c + k;
        x2 = m(1:d,1:d);
        xy = m(1:d,end);

        if (any(~isfinite(x2(:))) || any(~isfinite(xy)) || rcond(x2) < 1e-12)
            return;
        end

        v = x2 \ [xy units{k+1}];
        b = v(:,1);

        rss = yy - (2 * (b.' * xy)) + (b.' * (x2 * b));

        if (~isfinite(rss) || rss <= 1e-12 * yy || ~isfinite(v(1,2)) || v(1,2) <= 0)
            return;
        end

        se = rss / (tlm - d);
        current_stat = b(1) / sqrt(se * v(1,2));

        if (~isfinite(current_stat))
            return;
        end

        if (fixed_lag)
            stat = current_stat;
        else
            ic = log(rss / tlm) + penalties(tlm,k+1);

            if (~isfinite(ic))
                return;
            end

            if (k == 0 || ic < best_ic)
                best_ic = ic;
                stat = current_stat;
            end
        end
    end

    valid = true;

end


function [stats,valid] = adf_execute_pages(m,tlm,lag_max,lags,fixed_lag,penalties,units)

    count = numel(tlm);
    x0c = size(m,1) - lag_max - 1;
    yy = reshape(m(end,end,:),1,count);
    valid = isfinite(yy) & yy > 0 & tlm > x0c + lag_max;
    stats = NaN(1,count);
    best_ic = Inf(1,count);

    for k = lags
        indices = find(valid);
        indices = indices(:).';

        if (isempty(indices))
            return;
        end

        d = x0c + k;
        x2 = m(1:d,1:d,indices);
        xy = m(1:d,end,indices);
        finite = reshape(all(all(isfinite(x2),1),2),1,[]) & reshape(all(isfinite(xy),1),1,[]);
        valid(indices(~finite)) = false;
        indices = indices(finite);
        x2 = x2(:,:,finite);
        xy = xy(:,:,finite);

        if (isempty(indices))
            return;
        end

        rhs = cat(2,xy,repmat(units{k+1},1,1,numel(indices)));
        [v,condition] = pagemldivide(x2,rhs);
        b = v(:,1,:);
        variance = reshape(v(1,2,:),1,[]);
        rss = yy(indices) - 2 * reshape(pagemtimes(b,'transpose',xy,'none'),1,[]) + reshape(pagemtimes(b,'transpose',pagemtimes(x2,b),'none'),1,[]);
        condition = reshape(condition,1,[]);
        ok = isfinite(condition) & condition >= 1e-12 & isfinite(rss) & rss > 1e-12 * yy(indices) & isfinite(variance) & variance > 0;
        valid(indices(~ok)) = false;
        indices = indices(ok);
        rss = rss(ok);
        variance = variance(ok);
        b1 = reshape(b(1,1,:),1,[]);
        b1 = b1(ok);

        if (isempty(indices))
            return;
        end

        n = tlm(indices);
        current = b1 ./ sqrt((rss ./ (n - d)) .* variance);

        if (fixed_lag)
            ok = isfinite(current);
            valid(indices(~ok)) = false;
            stats(indices(ok)) = current(ok);
        else
            ic = log(rss ./ n) + reshape(penalties(n,k+1),1,[]);
            ok = isfinite(ic) & isfinite(current);
            valid(indices(~ok)) = false;

            if (k > 0)
                close = abs(ic - best_ic(indices)) <= 1e-10;
                valid(indices(close)) = false;
                ok = ok & ~close;
            end

            better = ok & (ic < best_ic(indices));
            best_ic(indices(better)) = ic(better);
            stats(indices(better)) = current(better);
        end
    end

end