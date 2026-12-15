% [INPUT]
% data = A float t-by-n matrix containing the daily time series to be rolled forward.
% dates = A vector of length t containing the native datetime reference dates of observations.
% fr = An integer [0,6] representing the number of months of forward-rolling to be applied to the time series.
%
% [OUTPUT]
% ts = A float t-by-n matrix containing the original time series in which distressed observations are replaced with NaNs.

function data = forward_roll_data(data,dates,fr)

    if (isempty(data) || (fr == 0))
        return;
    end

    dates = dates(:);

    [~,a] = unique(dateshift(dates,'start','month'),'stable');
    data_monthly = data(a,:);

    indices_seq = [a(1:fr:numel(a)) - 1; numel(dates)];
    data_seq = data_monthly(1:fr:numel(a),:);

    data_fr = NaN(size(data));

    for i = 2:numel(indices_seq)
        indices = (indices_seq(i-1) + 1):indices_seq(i);
        data_fr(indices,:) = repmat(data_seq(i-1,:),numel(indices),1);
    end

    data = data_fr;

end