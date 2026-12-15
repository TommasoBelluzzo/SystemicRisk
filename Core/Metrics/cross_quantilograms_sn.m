% [INPUT]
% data = A float t-by-n matrix (-Inf,Inf) representing the model input.
% a = A float [0.01,0.10] representing the target quantile.
% k = An integer [1,60] representing the target lag.
% cis = A float {0.005;0.010;0.025;0.050;0.100} representing the significance level of confidence intervals (optional, default=0.050).
% cif = A float {0.00;0.01;0.03;0.05;0.10;0.15;0.20;0.30} representing the minimum subsample size, as a fraction, for confidence intervals (optional, default=0.10).
%
% [OUTPUT]
% cq = A float (-Inf,Inf) representing the cross-quantilogram.
% ci = A row vector of floats (-Inf,Inf) of length 2 representing the lower and upper confidence intervals.
%
% [NOTES]
% The model computes partial cross-quantilograms when n is greater than 2 using exogenous variables from 3 to n.
% Unidentified partial estimates and confidence intervals requiring unidentified estimates are returned as NaN.

function [cq,ci] = cross_quantilograms_sn(data,a,k,cis,cif)

    arguments
        data
        a
        k
        cis = 0.050
        cif = 0.10
    end

    [civ,cif] = validate_input_ci(cis,cif);

    [t,n] = size(data);
    len = max(round(cif * t,0),k + 1);
    partial = n > 2;

    [~,sidx] = sort(data,1);
    cq_sn = zeros(t,1);

    for i = len:t
        x_t_mk = i - k;
        q = gumbel_quantile(data,i,a,sidx);

        d_sn = zeros(x_t_mk,n);
        d_sn(:,1) = (data(k+1:i,1) <= q(1)) - a;
        d_sn(:,2:n) = (data(1:x_t_mk,2:n) <= q(2:n)) - a;

        h_sn = d_sn.' * d_sn;

        if (partial)
            cq_sn(i) = partial_cross_quantilogram(h_sn,d_sn);
        else
            cq_sn(i) = h_sn(1,2) / sqrt(h_sn(1,1) * h_sn(2,2));
        end
    end

    cq = cq_sn(end);

    cqc = (cq_sn - cq) .* (1:t).';
    cv0_bb = cqc(len:t);
    cv0 = sqrt(civ * (cv0_bb.' * cv0_bb) / t^3);
    ci = [-cv0 cv0];

end

function q = gumbel_quantile(x,t,p,sidx)

    index = 1 + ((t - 1) * p);
    low = floor(index);
    high = ceil(index);

    n = size(x,2);
    x_low = zeros(1,n,'like',x);
    x_high = zeros(1,n,'like',x);

    for i = 1:n
        indices = sidx(:,i);
        positions = find(indices <= t,high,'first');
        x_low(i) = x(indices(positions(low)),i);
        x_high(i) = x(indices(positions(high)),i);
    end

    h = max(index - low,0);
    q = (h .* x_high) + ((1 - h) .* x_low);

end

function [civ,cif] = validate_input_ci(cis,cif)

    cif_allowed = [0.00 0.01 0.03 0.05 0.10 0.15 0.20 0.30];
    cis_allowed = [0.005 0.010 0.025 0.050 0.100];

    v = [
        129.15490  99.44085  66.00439 45.43917 28.06313;
        131.82880 101.21590  66.49058 45.48538 28.31850;
        131.83560 101.31700  67.55465 46.02739 28.51908;
        135.24000 103.32090  68.20319 46.48723 28.82658;
        139.34750 106.80970  71.07829 48.55132 30.01695;
        150.60740 115.90190  76.13708 51.38898 31.66900;
        166.53440 127.71000  83.45021 55.85094 34.03793;
        206.01210 155.00120 101.10960 67.53906 40.84930
    ];

    [cis_ok,j] = ismember(cis,cis_allowed);

    if (~cis_ok)
        cis_allowed_text = [sprintf('%.3f',cis_allowed(1)) sprintf(', %.3f',cis_allowed(2:end))];
        error(['The value of ''cis'' is invalid. Expected input to have one of the following values: ' cis_allowed_text '.']);
    end

    [cif_ok,i] = ismember(cif,cif_allowed);

    if (~cif_ok)
        cif_allowed_text = [sprintf('%.2f',cif_allowed(1)) sprintf(', %.2f',cif_allowed(2:end))];
        error(['The value of ''cif'' is invalid. Expected input to have one of the following values: ' cif_allowed_text '.']);
    end

    civ = v(i,j);

end