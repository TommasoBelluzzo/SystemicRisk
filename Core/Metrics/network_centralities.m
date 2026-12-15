% [INPUT]
% am = A binary n-by-n matrix {0;1} representing the directed adjacency matrix with zero diagonal.
%
% [OUTPUT]
% bc = A row vector of floats [0,1] of length n representing the betweenness centrality values.
% cc = A row vector of floats [0,1] of length n representing the closeness centrality values.
% dc = A row vector of floats [0,1] of length n representing the degree centrality values.
% ec = A row vector of floats [0,1] of length n representing the eigenvector centrality values.
% kc = A row vector of floats [0,1] of length n representing the Katz centrality values.
% clc = A row vector of floats [0,1] of length n representing the outgoing clustering coefficients.
% deg = A row vector of floats [0,2(n-1)] of length n representing the sums of in- and out-degrees.
% deg_in = A row vector of floats [0,n-1] of length n representing the in-degrees.
% deg_out = A row vector of floats [0,n-1] of length n representing the out-degrees.

function [bc,cc,dc,ec,kc,clc,deg,deg_in,deg_out] = network_centralities(am)

    am_len = size(am,1);

    bc = betweenness_centrality(am,am_len);
    [deg,deg_in,deg_out,dc] = degree_centrality(am,am_len);
    cc = closeness_centrality(am,am_len);
    [ec,spectral_radius] = eigenvector_centrality(am);
    kc = katz_centrality(am,am_len,spectral_radius);
    clc = clustering_coefficient(am,am_len,deg_out);

end

function bc = betweenness_centrality(am,am_len)

    bc = zeros(1,am_len);

    if (am_len < 3)
        return;
    end

    for i = 1:am_len
        depth = 0;
        nsp = accumarray([1 i],1,[1 am_len]);
        bfs = false(am_len-1,am_len);
        fringe = am(i,:);

        while (nnz(fringe) > 0)
            depth = depth + 1;
            nsp = nsp + fringe;
            bfs(depth,:) = logical(fringe);
            fringe = (fringe * am) .* ~nsp;
        end

        [rows,cols,v] = find(nsp);
        v = 1 ./ v;

        nsp_inv = accumarray([rows.' cols.'],v,[1 am_len]);

        bcu = ones(1,am_len);

        for depth = depth:-1:2
            w = (bfs(depth,:) .* nsp_inv) .* bcu;
            bcu = bcu + ((am * w.').' .* bfs(depth-1,:)) .* nsp;
        end

        bc = bc + sum(bcu,1);
    end

    bc = bc - am_len;
    bc = bc ./ ((am_len - 1) * (am_len - 2));

end

function cc = closeness_centrality(am,am_len)

    cc = zeros(1,am_len);

    for i = 1:am_len
        paths = breadth_first_shortest_paths(am,am_len,i);

        reachable = isfinite(paths);
        reachable_count = nnz(reachable) - 1;

        if (reachable_count > 0)
            cc(i) = reachable_count^2 / ((am_len - 1) * sum(paths(reachable)));
        end
    end

end

function clc = clustering_coefficient(am,am_len,deg_out)

    clc = zeros(1,am_len);

    for i = 1:am_len
        degree = deg_out(i);

        if (degree < 2)
            continue;
        end

        k_neighbors = find(am(i,:) ~= 0);
        k_subgraph = am(k_neighbors,k_neighbors);
        edges = sum(sum(k_subgraph));

        clc(i) = edges / (degree * (degree - 1));
    end

end

function [deg,deg_in,deg_out,dc] = degree_centrality(am,am_len)

    deg_in = sum(am);
    deg_out = sum(am.');

    deg = deg_in + deg_out;
    dc = deg ./ (2 * (am_len - 1));

end

function [ec,spectral_radius] = eigenvector_centrality(am)

    [eigen_vector,eigen_values] = eig(am);
    eigen_values = diag(eigen_values);
    [~,indices] = max(eigen_values);
    spectral_radius = max(abs(eigen_values));

    ec = abs(eigen_vector(:,indices)).';
    ec = ec ./ sum(ec);

end

function kc = katz_centrality(am,am_len,spectral_radius)

    alpha = 0.1;

    if (alpha * spectral_radius >= 1 - sqrt(eps))
        alpha = 0.9 / spectral_radius;
    end

    kc = linsolve(eye(am_len) - (am .* alpha),ones(am_len,1));
    kc = kc.' ./ (sign(sum(kc)) * norm(kc,'fro'));

end

function paths = breadth_first_shortest_paths(am,am_len,node)

    paths = Inf(1,am_len);
    paths(node) = 0;

    frontier = false(1,am_len);
    frontier(node) = true;
    depth = 0;

    while (any(frontier))
        frontier = any(am(frontier,:),1) & isinf(paths);
        depth = depth + 1;
        paths(frontier) = depth;
    end

end

function paths = dijkstra_shortest_paths(am,am_len,node) %#ok<DEFNU>

    paths = Inf(1,am_len);
    paths(node) = 0;

    s = 1:am_len;

    while (~isempty(s))
        [~,idx] = min(paths(s));
        s_min = s(idx);

        for i = 1:length(s)
            s_i = s(i);

            offset = am(s_min,s_i);
            offset_sum = offset + paths(s_min);

            if ((offset > 0) && (paths(s_i) > offset_sum))
                paths(s_i) = offset_sum;
            end
        end

        s = setdiff(s,s_min);
    end

end