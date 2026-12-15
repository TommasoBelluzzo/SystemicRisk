% [INPUT]
% vd = A float n-by-n matrix [0,1] representing the variance decomposition.
% Excluded series are represented by entirely NaN rows and columns.
%
% [OUTPUT]
% sf = A row vector of floats [0,Inf) of length n representing the Spillovers From.
% st = A row vector of floats [0,Inf) of length n representing the Spillovers To.
% sn = A row vector of floats (-Inf,Inf) of length n representing the Net Spillovers.
% si = A float [0,1] representing the Spillover Index of the active system.

function [sf,st,sn,si] = spillover_metrics(vd)

    active = ~isnan(diag(vd));
    vd = vd(active,active);
    vd_diag = diag(vd);

    sf = NaN(1,numel(active));
    st = NaN(1,numel(active));

    sf(active) = min(max(sum(vd,2) - vd_diag,0),1).';
    st(active) = sum(vd,1) - vd_diag.';
    sn = st - sf;

    si = sum(sf(active)) / (sum(vd_diag) + sum(sf(active)));

end
