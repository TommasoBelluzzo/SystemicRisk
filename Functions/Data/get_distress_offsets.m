% Maps canonical distress dates to one-based observation offsets.
%
% [INPUT]
% dates = The canonical observation dates.
% distress_dates = A row vector of distress dates, with NaT for absent events.
%
% [OUTPUT]
% offsets = A row vector of observation offsets, with NaN for absent events.
%
% [NOTES]
% The canonical dataset loader validates that non-missing distress dates occur in dates.

function offsets = get_distress_offsets(dates,distress_dates)

    offsets = NaN(size(distress_dates));
    [present,indices] = ismember(distress_dates,dates);
    offsets(present) = indices(present);

end
