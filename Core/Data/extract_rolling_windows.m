% [INPUT]
% data = A float t-by-n matrix containing the time series to be converted into rolling windows.
% bw = An integer [2,Inf) representing the dimension of each rolling window.
% truncate = A boolean that indicates whether to exclude all the rolling windows with a dimension less than the bandwidth (optional, default=false).
%
% [OUTPUT]
% windows = A column cell array of float matrices with n columns representing the rolling windows.
%
% [NOTES]
% If the number of observations is less than or equal to the specified bandwidth, a single rolling window containing all the observations is returned.
% Otherwise, full windows contain bw observations.
% When truncate is false, initial windows use expanding prefixes, with a minimum length k = max(round(nthroot(bw,1.81),0),5).

function windows = extract_rolling_windows(data,bw,truncate)

    arguments
        data
        bw
        truncate = false
    end

    t = size(data,1);

    if (bw >= t)
        windows = cell(1,1);
        windows{1} = data;
        return;
    end

    limit = t - bw + 1;

    if (truncate)
        windows = cell(limit,1);

        for i = 1:limit
            windows{i} = data(i:bw+i-1,:);
        end
    else
        windows = cell(t,1);

        k = max(round(nthroot(bw,1.81),0),5);
        m = min(k,bw - 1);

        windows(1:m) = {data(1:k,:)};

        for i = m+1:bw-1
            windows{i} = data(1:i,:);
        end

        for i = 1:limit
            windows{i+bw-1} = data(i:bw+i-1,:);
        end
    end

end