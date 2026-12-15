% [INPUT]
% data = A float t-by-n matrix (-Inf,Inf) representing the model input.
% tail = A string representing the target tail:
%   - 'L' for lower tail;
%   - 'U' for upper tail.
% bw = An integer [21,252] representing the dimension of each rolling window (optional, default=252).
% f = A float [0.05,0.20] representing the percentage of observations to be included in tails (optional, default=0.10).
% pt = A float [0,1) representing the initial penantly term for underrepresented samples with respect to the bandwidth (optional, default=0.5).
% min_window_fraction = A float (0,1) representing the target minimum rolling-window fraction of the sample (optional, default=0.3).
%
% [OUTPUT]
% chi = A float n-by-n-by-t matrix [0,1] representing the Chi coefficients.
% chi_bar = A float n-by-n-by-t matrix [-1,1] representing the Chi Bar coefficients.
%
% [NOTES]
% The bandwidth is automatically expanded as much as possible following an optimality criteria.

function [chi,chi_bar] = asymptotic_tail_dependence(data,tail,bw,f,pt,min_window_fraction)

    arguments
        data
        tail
        bw = 252
        f = 0.10
        pt = 0.5
        min_window_fraction = 0.3
    end
    
    [t,n] = size(data);
    bw = expand_rolling_window(t,bw,min_window_fraction);

    c = nchoosek(1:n,2);
    c_len = size(c,1);

    pt = [linspace(pt,1,bw).'; ones(t-bw,1)];

    en = eye(n);
    chi = repmat(en,1,1,t);
    chi_bar = repmat(en,1,1,t);

    windows = extract_rolling_windows((1:t).',bw);

    for w = 1:t
        data_w = data(windows{w},:);
        tw = size(data_w,1);
        tw1 = tw + 1;
        valid = ~any(isnan(data_w),1);

        z = cell(1,n);

        if (nnz(valid) >= 2)
            for i = find(valid)
                if (strcmp(tail,'L'))
                    u = 1 - (tiedrank(data_w(:,i)) ./ tw1);
                else
                    u = tiedrank(data_w(:,i)) ./ tw1;
                end

                z{i} = -1 ./ log(u);
            end
        end

        for k = 1:c_len
            i = c(k,1);
            j = c(k,2);

            if (valid(i) && valid(j))
                [chi_kw,chibar_kw] = calculate_coefficients(z{i},z{j},tw,f);
            else
                chi_kw = NaN;
                chibar_kw = NaN;
            end

            chi_kw = double(chi_kw) .* pt(w);
            chibar_kw = double(chibar_kw) .* pt(w);
            chi(i,j,w) = chi_kw;
            chi(j,i,w) = chi_kw;
            chi_bar(i,j,w) = chibar_kw;
            chi_bar(j,i,w) = chibar_kw;
        end
    end

    for i = 1:t
        nan_indices = isnan(data(i,:));

        if (any(nan_indices))
            chi(nan_indices,:,i) = NaN;
            chi(:,nan_indices,i) = NaN;

            chi_bar(nan_indices,:,i) = NaN;
            chi_bar(:,nan_indices,i) = NaN;
        end
    end

end

function [chi,chi_bar] = calculate_coefficients(zs,zt,t,f)

    nu = max(round(t * f),1);
    nu1 = nu + 1;

    z = sort(min(zs,zt),'descend');

    u = z(nu1);
    nu = nnz(z > u);

    if (nu == 0)
        chi = NaN;
        chi_bar = NaN;
        return;
    end

    eta = sum(log(z(1:nu) ./ u));

    chi_bar = ((2 / nu) * eta) - 1;

    sigma = (chi_bar + 1)^2 / nu;
    ci = chi_bar + (norminv(0.975) * sigma^0.5);

    if (ci >= 1)
        chi = u * (nu / t);
    else
        chi = 0;
    end

    chi_bar = min(chi_bar,1);

end