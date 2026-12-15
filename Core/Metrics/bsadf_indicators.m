% Aggregates positive BSADF statistics across institutions with finite statistics.
%
% [INPUT]
% bsadfs = A matrix of BSADF statistics.
% bmph = A matrix of boom phase flags.
% brph = A matrix of burst phase flags.
%
% [OUTPUT]
% mbsadf = Mean positive BSADF across eligible institutions.
% absadf = Mean positive BSADF attributable to appreciation phases.
% dbsadf = Mean positive BSADF attributable to depreciation phases.
% All three outputs use the same denominator and are NaN when no institution is eligible.

function [mbsadf,absadf,dbsadf] = bsadf_indicators(bsadfs,bmph,brph)

    eligible = isfinite(bsadfs);
    denominator = sum(eligible,2);
    denominator(denominator == 0) = NaN;

    positive = bsadfs;
    positive(~eligible | positive < 0) = 0;

    mbsadf = sum(positive,2) ./ denominator;
    absadf = sum(positive .* (bmph == 1),2) ./ denominator;
    dbsadf = sum(positive .* (brph == 1),2) ./ denominator;

end
