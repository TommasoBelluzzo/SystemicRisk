% [INPUT]
% m = A variable representing the target measures, with two possible types:
%   - A cell array of length k, where k is the number of measures, of t-by-n matrices of numerical values (-Inf,Inf).
%   - A t-by-n-by-k matrix of numerical values (-Inf,Inf), where k is the number of measures.
%
% [OUTPUT]
% rc = A k-by-k matrix of mean pairwise Kendall concordance coefficients.
% rs = A row vector of length k of mean consecutive-observation Kendall concordance coefficients.
%
% [NOTES]
% Each comparison ranks only the common finite entities, accounting for ties.
% Unidentified comparisons are omitted from the means; the concordance diagonal is one by convention.

function [rc,rs] = kendall_rankings(m)

    m = prepare_input(m);

    [t,~,k] = size(m);
    p = nchoosek(1:k,2);

    rc = eye(k);
    rs = NaN(1,k);

    for i = 1:size(p,1)
        p_i = p(i,:);

        index_1 = p_i(1);
        index_2 = p_i(2);
        coefficients = NaN(t,1);

        for j = 1:t
            coefficients(j) = concordance_coefficient(m(j,:,index_1),m(j,:,index_2));
        end

        rc(index_1,index_2) = mean(coefficients,'omitnan');
        rc(index_2,index_1) = rc(index_1,index_2);
    end

    for i = 1:k
        coefficients = NaN(t-1,1);

        for j = t:-1:2
            coefficients(j-1) = concordance_coefficient(m(j,:,i),m(j-1,:,i));
        end

        rs(i) = mean(coefficients,'omitnan');
    end

end

function cc = concordance_coefficient(values_1,values_2)

    available = isfinite(values_1) & isfinite(values_2);
    g = nnz(available);
    cc = NaN;

    if (g < 2)
        return;
    end

    rank_1 = tiedrank(values_1(available)) - ((g + 1) / 2);
    rank_2 = tiedrank(values_2(available)) - ((g + 1) / 2);

    % Centered rank sums give the tie-adjusted Kendall W denominator directly.
    denominator = 2 * (sum(rank_1.^2) + sum(rank_2.^2));

    if (denominator > 0)
        cc = min(1,sum((rank_1 + rank_2).^2) / denominator);
    end

end

function m_final = prepare_input(m)

    if (iscell(m))
        if (~isvector(m))
            error('The value of ''m'' is invalid. Expected input to be a vector, when specified as a cell array.');
        end

        k = numel(m);

        if (k < 2)
            error('The value of ''m'' is invalid. Expected input to contain at least 2 elements, when specified as a cell array.');
        end

        ts = zeros(k,1);
        ns = zeros(k,1);

        for i = 1:k
            m_i = m{i};

            if (~ismatrix(m_i))
                error('The value of ''m'' is invalid. Expected input to contain only matrices, when specified as a cell array.');
            end

            [t,n] = size(m_i);

            if ((t < 5) || (n < 2))
                error('The value of ''m'' is invalid. Expected input to contain matrices with a minimum size of 5x2.');
            end

            ts(i) = t;
            ns(i) = n;
        end

        ts_uni = unique(ts);
        ns_uni = unique(ns);

        if ((numel(ts_uni) ~= 1) || (numel(ns_uni) ~= 1))
            error('The value of ''m'' is invalid. Expected input to contain equally sized matrices, when specified as a cell array.');
        end

        t = ts_uni(1);
        n = ns_uni(1);
        m_final = zeros(t,n,k);

        for i = 1:k
            m_final(:,:,i) = m{i};
        end
    else
        m_size = size(m);

        if (numel(m_size) ~= 3)
            error('The value of ''m'' is invalid. Expected input to have 3 dimensions, when specified as a matrix.');
        end

        [t,n,k] = deal(m_size(1),m_size(2),m_size(3));

        if (k < 2)
            error('The value of ''m'' is invalid. Expected input to have third dimension greater than or equal to 2, when specified as a matrix.');
        end

        if ((t < 5) || (n < 2))
            error('The value of ''m'' is invalid. Expected input to have a minimum 2-dimensional size of 5x2.');
        end

        m_final = m;
    end

end