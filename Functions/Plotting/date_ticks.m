% [INPUT]
% axes = A vector containing the axes on which the date ticks must be applied.
% monthly_ticks = A logical scalar indicating whether month/year or year tick labels are used.

function date_ticks(axes,monthly_ticks)

    if (monthly_ticks)
        tick_format = 'MM/yyyy';
    else
        tick_format = 'yyyy';
    end

    for i = 1:numel(axes)
        xtickformat(axes(i),tick_format);
    end

end