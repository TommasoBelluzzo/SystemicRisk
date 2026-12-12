% [INPUT]
% f = A valid figure instance.

function maximize_figure(f)

    pause(0.1);

    if (strcmp(f.WindowStyle,'docked'))
        set(f,'WindowStyle','normal');
    end

    set(f,'WindowState','maximized');
    drawnow();

end