% Opens an optional cancellable progress dialog for a measure family.
%
% [INPUT]
% show_progress = Whether to display progress.
% message = The initial progress message.
%
% [OUTPUT]
% bar = The progress dialog handle, or [] when disabled.
% cleanup = An onCleanup object retained by the caller, or [] when disabled.

function [bar,cleanup] = open_family_progress(show_progress,message)

    bar = [];
    cleanup = [];

    if (show_progress)
        bar = waitbar(0,message,'CreateCancelBtn',@(src,event)setappdata(gcbf(),'Stop',true));
        cleanup = onCleanup(@()close_progress(bar));
        setappdata(bar,'Stop',false);
    end

end

function close_progress(bar)

    try
        if (isgraphics(bar))
            delete(bar);
        end
    catch exception
        warning('SystemicRisk:ProgressCleanupFailed', ...
            'Cannot close the progress dialog [%s]:\n%s', ...
            exception.identifier,getReport(exception,'extended','hyperlinks','off'));
    end

end
