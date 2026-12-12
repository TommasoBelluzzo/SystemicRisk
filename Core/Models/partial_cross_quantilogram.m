% Computes the partial cross-quantilogram from a quantile-hit Gram matrix.
% Ill-conditioned matrices are handled through orthogonal residualization.

function cq = partial_cross_quantilogram(h,d)

    n = size(h,1);

    if (rcond(h) > n * eps(class(h)))
        hi = h \ eye(n,2);

        if (hi(1,1) > 0 && hi(2,2) > 0)
            cq = -hi(1,2) / sqrt(hi(1,1) * hi(2,2));

            if (isfinite(cq) && abs(cq) <= 1)
                return;
            end
        end
    end

    y = d(:,1:2);
    z = d(:,3:end);

    r = y - (z * lsqminnorm(z,y));
    rn = vecnorm(r);
    tol = max(size(d)) .* eps(vecnorm(y));

    if (any(rn <= tol))
        cq = NaN;
    else
        cq = (r(:,1).' * r(:,2)) / (rn(1) * rn(2));
    end

end