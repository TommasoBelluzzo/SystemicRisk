% Expands a rolling window to meet a minimum fraction of the observation count.
%
% [INPUT]
% t = A positive integer representing the number of observations.
% bw = An integer [2,Inf) representing the initial rolling window length.
% min_window_fraction = A float (0,1) representing the target minimum sample fraction.
%
% [OUTPUT]
% bw = The effective rolling window length.
%
% [NOTES]
% The expansion selects the first multiple of the original bandwidth, starting from twice that bandwidth.

function bw = expand_rolling_window(t,bw,min_window_fraction)

    for i = 2:ceil(t / bw)
        bw_i = bw * i;

        if ((bw_i / t) >= min_window_fraction)
            bw = bw_i;
            break;
        end
    end

end