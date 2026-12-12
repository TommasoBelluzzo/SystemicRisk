% [INPUT]
% pods = A vector of floats [0,1] of length n representing the probabilities of default.
% g = A boolean 2^n-by-n matrix representing the posterior density orthants.
% p = A vector of floats [0,1] of length 2^n representing the posterior density probabilities.
%
% [OUTPUT]
% jpod = A float [0,1] representing the Joint Probability of Default.
% fsi = A float [1,n] representing the Financial Stability Index.
% pce = A float [0,1] representing the Probability of Cascade Effects.
% dide = A float n-by-n matrix [0,1] representing the Distress Dependency.
% si = A row vector of floats [0,1] of length n representing the Systemic Importance.
% sv = A row vector of floats [0,1] of length n representing the Systemic Vulnerability.
% cojpods = A row vector of floats [0,1] of length n representing the Conditional Joint Probabilities of Default.

function [jpod,fsi,pce,dide,si,sv,cojpods] = cross_entropy_metrics(pods,g,p)

    pods = pods(:);
    p = p(:);

    n = numel(pods);
    g_refs = sum(g,2);

    jpod = p(g_refs == n,:);
    fsi = min(max(sum(pods,'omitnan') / (1 - p(g_refs == 0,:)),1),n);
    pce = sum(p(g_refs >= 2,:)) / sum(p(g_refs >= 1,:));

    pair_indices = (g_refs == 2);
    g_pairs = (g(pair_indices,:) == 1);
    p_pairs = p(pair_indices,:);

    dide = eye(n);

    for i = 1:n
        for j = 1:n
            if (isnan(pods(j)))
                dide(i,j) = NaN;
            elseif (i ~= j)
                dide(i,j) = p_pairs(g_pairs(:,i) & g_pairs(:,j),:) / pods(j);
            end
        end
    end

    dide_pods = ((dide - eye(n)) .* pods);
    si = sum(dide_pods,2);
    sv = sum(dide_pods,1).';

    jpods = ones(n,1) .* jpod;
    cojpods = (jpods ./ pods).';

end