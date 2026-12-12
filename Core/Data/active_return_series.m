% [INPUT]
% r = A float t-by-n matrix representing logarithmic returns (NaNs allowed).
%
% [OUTPUT]
% active = A logical row vector identifying currently observed, varying series.

function active = active_return_series(r)

    active = isfinite(r(end,:)) & (max(r,[],1,'omitnan') > min(r,[],1,'omitnan'));

end
