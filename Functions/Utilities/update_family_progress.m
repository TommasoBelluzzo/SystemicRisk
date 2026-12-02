% Updates a family progress dialog and checks for cancellation.
%
% [INPUT]
% bar = The progress dialog handle, or [] when disabled.
% fraction = The optional completed fraction in [0,1].
% message = The optional new progress message.
%
% [OUTPUT]
% stopped = Whether the dialog was cancelled or closed.
%
% [NOTES]
% Supplying only bar polls cancellation without changing the displayed progress.

function stopped = update_family_progress(bar,fraction,message)

    stopped = false;

    if (isempty(bar))
        return;
    end

    drawnow limitrate;
    stopped = is_cancelled(bar);

    if (stopped || nargin < 2)
        return;
    end

    if (nargin < 3)
        waitbar(fraction,bar);
    else
        waitbar(fraction,bar,message);
    end

    stopped = is_cancelled(bar);

end

function stopped = is_cancelled(bar)

    stopped = ~isgraphics(bar) || isequal(getappdata(bar,'Stop'),true);

end
