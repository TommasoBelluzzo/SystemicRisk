% Navigates the pages of an existing or reopened sequential figure.
%
% [INPUT]
% obj = The Previous or Next push button.

function switch_time_series(obj,~)

    set(obj,'Enable','off');

    f = get(obj,'Parent');

    direction = get(obj,'String');
    offset = getappdata(f,'Offset');

    if (strcmp(direction,'Next'))
        offset = offset + 1;
        setappdata(f,'Offset',offset);

        obj_other = findobj(f,'String','Previous');
        set(obj_other,'Enable','on');

        n = getappdata(f,'N');
        obj_enable = offset < n;
    else
        offset = offset - 1;
        setappdata(f,'Offset',offset);

        obj_other = findobj(f,'String','Next');
        set(obj_other,'Enable','on');

        obj_enable = offset > 1;
    end

    draw_time_series(f,offset);

    if (obj_enable)
        set(obj,'Enable','on');
        uicontrol(obj);
    end

end

function draw_time_series(f,offset)

    data = getappdata(f,'Data');
    fun = getappdata(f,'Function');
    inner_title = getappdata(f,'InnerTitle');
    sequence_titles = getappdata(f,'SequenceTitles');
    plots_adjustable = getappdata(f,'PlotsAdjustable');
    plots_title = getappdata(f,'PlotsTitle');
    subs_len = getappdata(f,'PlotsCount');
    subs = gobjects(subs_len,1);

    for i = 1:subs_len
        sub = findobj(f,'Type','axes','Tag',sprintf('SystemicRiskSequenceAxes%d',i));

        if (~isscalar(sub))
            error('SystemicRisk:InvalidFigure','The saved sequence axes could not be resolved.');
        end

        subs(i) = sub;
    end

    for i = 1:subs_len
        sub = subs(i);

        cla(sub);
        hold(sub,'on');
    end

    fun(subs,data(:,offset));

    for i = 1:subs_len
        sub = subs(i);

        hold(sub,'off');
        set(sub,'Tag',sprintf('SystemicRiskSequenceAxes%d',i));
        t = title(sub,plots_title{i,offset});
        set(t,'Units','normalized');

        if (plots_adjustable(i))
            t_position = get(t,'Position');
            set(t,'Position',[0.4783 t_position(2) t_position(3)]);
        end
    end

    set(groot(),'CurrentFigure',f);
    figure_title(f,[inner_title ' - ' sequence_titles{offset}]);

end
