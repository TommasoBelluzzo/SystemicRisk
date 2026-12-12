% [INPUT]
% p = A vector of floats [0,Inf) of length t representing the prices.
% r = A vector of floats (-Inf,Inf) of length t representing the logarithmic returns.
% v = A vector of floats [0,Inf) of length t representing the trading volumes.
% cp = A vector of floats [0,Inf) of length t representing the market capitalization.
% bwl = An integer [90,252] representing the dimension of the long bandwidth.
% bwm = An integer [21,90) representing the dimension of the medium bandwidth.
% bws = An integer [5,21) representing the dimension of the short bandwidth.
%
% [OUTPUT]
% hhlr = A column vector of floats [0,Inf) of length t representing the Hui-Heubel Liquidity Ratio.
% tr = A column vector of floats [0,Inf) of length t representing the Turnover Ratio.
% vr = A column vector of floats [0,Inf) of length t representing the Variance Ratio.

function [hhlr,tr,vr] = liquidity_metrics(p,r,v,cp,bwl,bwm,bws)

    p = p(:);
    r = r(:);
    v = v(:);
    cp = cp(:);

    tr = v ./ cp;
    tr(~isfinite(tr)) = 0;

    hhlr = calculate_hhlr(p,tr,bwl,bws);
    tr = calculate_tr(tr,bwl);
    vr = calculate_vr(r,bwl,bwm);

end

function hhlr = calculate_hhlr(p,tr,bwl,bws)

    windows_p = extract_rolling_windows(p,bws);
    dp = cellfun(@(x)(max(x) - min(x)) / min(x),windows_p);

    alpha = 2 / (bwl + 1);

    hhlr = dp ./ tr;
    hhlr(~isfinite(hhlr)) = 0;
    hhlr(1:bws) = mean(hhlr(bws+1:bws*2+1));
    hhlr = [hhlr(1); filter(alpha,[1 (alpha - 1)],hhlr(2:end),(1 - alpha) * hhlr(1))];
    hhlr = (hhlr - min(hhlr)) ./ (max(hhlr) - min(hhlr));

end

function tr = calculate_tr(tr,bwl)

    alpha = 2 / (bwl + 1);

    tr = [tr(1); filter(alpha,[1 (alpha - 1)],tr(2:end),(1 - alpha) * tr(1))];
    tr = (tr - min(tr)) ./ (max(tr) - min(tr));

end

function vr = calculate_vr(r,bwl,bwm)

    alpha = 2 / (bwl + 1);
    t = bwl / bwm;

    windows_long = extract_rolling_windows(r,bwl);
    var_long = cellfun(@var,windows_long);

    windows_short = extract_rolling_windows(r,bwm);
    var_short = cellfun(@var,windows_short);

    vr = var_long ./ (t .* var_short);
    vr(~isfinite(vr)) = 0;
    vr(1:bwm) = mean(vr(bwm+1:bwm*2+1));
    vr = [vr(1); filter(alpha,[1 (alpha - 1)],vr(2:end),(1 - alpha) * vr(1))];

end

