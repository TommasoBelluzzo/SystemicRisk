% [INPUT]
% data = A float t-by-n matrix containing the time series to be converted into rolling windows.
% bw = An integer [2,Inf) representing the dimension of each rolling window.
% truncate = A boolean that indicates whether to exclude all the rolling windows with a dimension less than the bandwidth (optional, default=false).
%
% [OUTPUT]
% windows = A column cell array of float matrices with n columns representing the rolling windows.
%
% [NOTES]
% Full windows contain bw observations. When truncate is true, no windows are returned if t < bw.
% When truncate is false, the output contains t cells, with empty cells before the minimum length
% k = min(bw,max(round(nthroot(bw,1.81),0),5)), followed by expanding prefixes and full windows.

function windows = extract_rolling_windows(data,bw,truncate)

    arguments
        data
        bw
        truncate = false
    end

    t = size(data,1);

    limit = max(0,t - bw + 1);

    if (truncate)
        windows = cell(limit,1);

        for i = 1:limit
            windows{i} = data(i:bw+i-1,:);
        end
    else
        windows = cell(t,1);

        k = min(bw,max(round(nthroot(bw,1.81),0),5));

        for i = k:min(t,bw-1)
            windows{i} = data(1:i,:);
        end

        for i = 1:limit
            windows{i+bw-1} = data(i:bw+i-1,:);
        end
    end

end