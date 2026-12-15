% [INPUT]
% r = A vector of floats (-Inf,Inf) of length t representing the logarithmic returns.
% v = A vector of floats [0,Inf) of length t representing the trading volumes.
% sv = A float t-by-k matrix (-Inf,Inf) representing the state variables.
% bw = An integer [21,252] representing the dimension of each rolling window.
% mem = A string representing the MEM type:
%   - 'B' for Baseline MEM;
%   - 'A' for Asymmetric MEM;
%   - 'P' for Asymmetric Power MEM;
%   - 'S' for Spline MEM.
% mag = An integer [1,Inf) obtained as 10^x representing the magnitude of logarithmic returns and trading volumes (optional, default=[]).
% mem_q = An integer [1,Inf) representing the first order of the MEM (optional, default=1).
% mem_p = An integer [1,Inf) representing the second order of the MEM (optional, default=1).
%
% [OUTPUT]
% illiq = A column vector of floats [0,Inf) of length t representing the ILLIQ indicator.
% illiqc = A column vector of floats [0,Inf) of length t representing the ILLIQ indicator with covariates if state variables are provided, an empty array otherwise.
% knots = A row vector of floats [0,Inf) containing the optimal number of knots if Spline MEM is used, an empty array otherwise.

function [illiq,illiqc,knots] = illiq_indicator(r,v,sv,bw,mem,mag,mem_q,mem_p)

    arguments
        r
        v
        sv
        bw
        mem
        mag = []
        mem_q = 1
        mem_p = 1
    end

    [r,v,sv,mag] = prepare_input(r,v,sv,mag);

    alpha = 2 / (bw + 1);

    input = mag .* (abs(r) ./ v);
    input(~isfinite(input) | (input == 0)) = NaN;
    input(isnan(input)) = mean(input,'omitnan');

    if (any(strcmp(mem,{'A' 'P'})))
        input = [input r];
    end

    knots = [];

    [illiq,~,mem_params] = multiplicative_error(input,mem,mem_q,mem_p);
    illiq = [illiq(1); filter(alpha,[1 (alpha - 1)],illiq(2:end),(1 - alpha) * illiq(1))];

    illiq_min = min(illiq);
    illiq = (illiq - illiq_min) ./ (max(illiq) - illiq_min);

    if (strcmp(mem,'S'))
        knots(1) = mem_params(1);
    end

    if (isempty(sv))
        illiqc = [];
    else
        [illiqc,~,mem_params] = multiplicative_error([input sv],mem,mem_q,mem_p);
        illiqc = [illiqc(1); filter(alpha,[1 (alpha - 1)],illiqc(2:end),(1 - alpha) * illiqc(1))];
        
        illiqc_min = min(illiqc);
        illiqc = (illiqc - illiqc_min) ./ (max(illiqc) - illiqc_min);

        if (strcmp(mem,'S'))
            knots(2) = mem_params(1);
        end
    end

end

function [r,v,sv,mag] = prepare_input(r,v,sv,mag)

    r = r(:);
    v = v(:);

    if (isempty(mag))
        mag_r = floor(round((log(abs(r)) ./ log(10)),15));
        mag_r(~isfinite(mag_r)) = [];
        mag_r = round(abs(mean(mag_r)),0);

        mag_v = floor(round((log(abs(v)) ./ log(10)),15));
        mag_v(~isfinite(mag_v)) = [];
        mag_v = round(mean(mag_v),0);

        mag = 10^(mag_r + mag_v);
    end

end