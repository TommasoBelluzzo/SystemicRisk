% [INPUT]
% core = A structure containing the plot data, functions and parameters.
% id = A cell array of strings representing the dynamic plot labels, one for each time series (optional, default='').

function sequential_plot(core,id)

    arguments
        core
        id = ''
    end

    core = validate_core(core);

    f = figure('Name',core.FigureName,'Units','normalized','Position',[100 100 0.85 0.85],'Tag',id);

    uicontrol('Parent',f,'Style','text','String',core.InnerTitle,'Units','normalized', ...
        'Position',[0.05 0.96 0.90 0.04],'FontSize',get(f,'DefaultAxesFontSize') + 4, ...
        'BackgroundColor',get(f,'Color'),'HorizontalAlignment','center');
    tabs = uitabgroup('Parent',f,'Units','normalized','Position',[0 0 1 0.96]);
    pages = gobjects(core.N,1);

    for offset = 1:core.N
        pages(offset) = uitab(tabs,'Title',core.SequenceTitles{offset});
        draw_page(pages(offset),core,offset);
    end

    set(tabs,'SelectedTab',pages(1));
    maximize_figure(f);

end

function draw_page(page,core,offset)

    plots_span = core.PlotsSpan;
    plots_rows = core.PlotsAllocation(1);
    plots_columns = core.PlotsAllocation(2);
    plots = numel(plots_span);

    subs = gobjects(plots,1);

    for i = 1:plots
        subs(i) = subplot(plots_rows,plots_columns,core.PlotsSpan{i},'Parent',page);
    end

    core.Function(subs,core.Data(:,offset));

    for i = 1:plots
        set(subs(i),'Tag',sprintf('SystemicRiskSequenceAxes%d',i));
    end

    for i = 1:plots
        sub = subs(i);

        x_label = core.XLabel{i};

        if (~isempty(x_label))
             xlabel(sub,x_label);
        end

        y_label = core.YLabel{i};

        if (~isempty(y_label))
             ylabel(sub,y_label);
        end

        x_limits = core.XLimits{i};

        if (~isempty(x_limits))
            set(sub,'XLim',x_limits);
        end

        y_limits = core.YLimits{i};

        if (~isempty(y_limits))
            set(sub,'YLim',y_limits);
        end

        if (core.XGrid{i})
            set(sub,'XGrid','on');
        end

        if (core.YGrid{i})
            set(sub,'YGrid','on');
        end

        x_tick = core.XTick{i};

        if (~isempty(x_tick))
            set(sub,'XTick',x_tick);
        end

        y_tick = core.YTick{i};

        if (~isempty(y_tick))
            set(sub,'YTick',y_tick);
        end

        x_ticklabels = core.XTickLabels{i};

        if (~isempty(x_ticklabels))
            if (isa(x_ticklabels,'function_handle'))
                set(sub,'XTickLabels',arrayfun(@(x)x_ticklabels(x),get(sub,'XTick'),'UniformOutput',false));
            else
                set(sub,'XTickLabels',x_ticklabels);
            end
        end

        y_ticklabels = core.YTickLabels{i};

        if (~isempty(y_ticklabels))
            if (isa(y_ticklabels,'function_handle'))
                set(sub,'YTickLabels',arrayfun(@(x)y_ticklabels(x),get(sub,'YTick'),'UniformOutput',false));
            else
                set(sub,'YTickLabels',y_ticklabels);
            end
        end

        x_rotation = core.XRotation{i};

        if (~isempty(x_rotation))
            set(sub,'XTickLabelRotation',x_rotation);
        end

        y_rotation = core.YRotation{i};

        if (~isempty(y_rotation))
            set(sub,'YTickLabelRotation',y_rotation);
        end

        x_dates = core.XDates{i};

        if (~isempty(x_dates))
            date_ticks(sub,x_dates);
        end

        t = title(sub,core.PlotsTitle{i,offset});
        set(t,'Units','normalized');

        if (core.PlotsAdjustable(i))
            t_position = get(t,'Position');
            set(t,'Position',[0.4783 t_position(2) t_position(3)]);
        end
    end

end

function core = validate_core(core)

    n = validate_field(core,'N',{'double'},{'real' 'finite' 'integer' '>=' 2 'scalar'},{},{});
    validate_field(core,'Data',{'cell'},{'2d' 'nonempty' 'size' [NaN n]},{'double' 'datetime'},{'real' 'nonempty'});
    validate_field(core,'Function',{'function_handle'},{'scalar'},{},{});

    validate_field(core,'FigureName',{'char'},{'nonempty' 'size' [1 NaN]},{},{});
    validate_field(core,'InnerTitle',{'char'},{'nonempty' 'size' [1 NaN]},{},{});
    validate_field(core,'SequenceTitles',{'cellstr'},{'nonempty' 'size' [1 n]},{},{});

    plots_allocation = validate_field(core,'PlotsAllocation',{'double'},{'real' 'finite' 'integer' '>=' 1 'size' [1 2]},{},{});
    plots_span = validate_field(core,'PlotsSpan',{'cell'},{'row' 'nonempty'},{'double'},{'real' 'finite' 'integer' 'increasing' '>=' 1 'size' [1 NaN]});
    plots = numel(plots_span);
    core.PlotsAdjustable = validate_plots_structure(plots_allocation,plots_span);

    validate_field(core,'PlotsTitle',{'cellstr'},{'nonempty' 'size' [plots n]},{},{});

    x_dates = validate_field(core,'XDates',{'cell'},{'nonempty' 'size' [1 plots]},{'logical'},{'optional' 'scalar'});
    validate_field(core,'XGrid',{'cell'},{'nonempty' 'size' [1 plots]},{'logical'},{'scalar'});
    validate_field(core,'XLabel',{'cell'},{'nonempty' 'size' [1 plots]},{'char'},{'optional' 'nonempty' 'size' [1 NaN]});
    validate_field(core,'XLimits',{'cell'},{'nonempty' 'size' [1 plots]},{'double' 'datetime'},{'optional' 'real' 'finite' 'nonempty' 'size' [NaN 2]});
    validate_field(core,'XRotation',{'cell'},{'nonempty' 'size' [1 plots]},{'double'},{'optional' 'real' 'finite' '>=' 0 '<=' 360 'scalar'});
    validate_field(core,'XTick',{'cell'},{'nonempty' 'size' [1 plots]},{'double' 'datetime'},{'optional' 'real' 'finite' 'nonempty' 'size' [1 NaN]});
    x_ticklabels = validate_field(core,'XTickLabels',{'cell'},{'nonempty' 'size' [1 plots]},{'cellfun'},{'optional' 'nonempty' 'size' [1 NaN]});

    for i = 1:plots
        x_dates_i = x_dates{i};
        x_ticklabels_i = x_ticklabels{i};

        if (~isempty(x_dates_i) && ~isempty(x_ticklabels_i))
            error('The structure cannot define both ''XDates'' and ''XTickLabels'' fields content for the same plot.');
        end
    end

    validate_field(core,'YGrid',{'cell'},{'nonempty' 'size' [1 plots]},{'logical'},{'scalar'});
    validate_field(core,'YLabel',{'cell'},{'nonempty' 'size' [1 plots]},{'char'},{'optional' 'nonempty' 'size' [1 NaN]});
    validate_field(core,'YLimits',{'cell'},{'nonempty' 'size' [1 plots]},{'double'},{'optional' 'real' 'finite' 'nonempty' 'size' [NaN 2]});
    validate_field(core,'YRotation',{'cell'},{'nonempty' 'size' [1 plots]},{'double'},{'optional' 'real' 'finite' '>=' 0 '<=' 360 'scalar'});
    validate_field(core,'YTick',{'cell'},{'nonempty' 'size' [1 plots]},{'double'},{'optional' 'real' 'finite' 'nonempty' 'size' [1 NaN]});
    validate_field(core,'YTickLabels',{'cell'},{'nonempty' 'size' [1 plots]},{'cellfun'},{'optional' 'nonempty' 'size' [1 NaN]});

end

function plots_adjustable = validate_plots_structure(plots_allocation,plots_span)

    plots = numel(plots_span);
    plots_rows = plots_allocation(1);
    plots_columns = plots_allocation(2);
    plots_grid = repmat(1:plots_columns,plots_rows,1) + repmat(plots_columns .* (0:plots_rows-1),plots_columns,1).';
    plot_cells_count = false(size(plots_grid));

    plots_adjustable = false(plots,1);
    plots_slots = cell(plots,1);

    for i = 1:plots
        plot_span = plots_span{i};

        [check,indices] = ismember(plot_span,plots_grid);

        if (~all(check))
            error(['The structure field ''PlotsSpan'' is invalid.' newline 'Expected content ' num2str(i) ' to define valid grid cells.']);
        end

        plot_cells = false(size(plots_grid));
        plot_cells(indices) = true;

        horizontal = plot_cells(:,1:end-1) & plot_cells(:,2:end);
        vertical = plot_cells(1:end-1,:) & plot_cells(2:end,:);

        left = plots_grid(:,1:end-1);
        right = plots_grid(:,2:end);
        top = plots_grid(1:end-1,:);
        bottom = plots_grid(2:end,:);

        sources = [reshape(left(horizontal),[],1); reshape(top(vertical),[],1)];
        targets = [reshape(right(horizontal),[],1); reshape(bottom(vertical),[],1)];

        components = conncomp(graph(sources,targets,[],numel(plots_grid)));

        if (numel(unique(components(plot_span))) ~= 1)
            error(['The structure field ''PlotsSpan'' is invalid.' newline 'Expected content ' num2str(i) ' to define a single subset of grid cells.']);
        end

        [rows,columns] = find(plot_cells);
        plot_cells_isolated = plot_cells(min(rows):max(rows),min(columns):max(columns));

        if (any(any(plot_cells_isolated == 0)))
            error(['The structure field ''PlotsSpan'' is invalid.' newline 'Expected content ' num2str(i) ' to define a contiguous subset of grid cells.']);
        end
        
        rc = unique(sum(plot_cells_isolated,2));

        if (rc == plots_columns)
            plots_adjustable(i) = true;
        end

        plot_slots = plots_grid(plot_cells);
        plots_slots{i} = sort(plot_slots(:));

        plot_cells_count = plot_cells_count + plot_cells;
    end

    if (any(any(plot_cells_count > 1)))
        error(['The structure field ''PlotsSpan'' is invalid.' newline 'Expected contents to define non-overlapping subplot areas.']);
    end

end

function validate_content(field_name,content,content_type,content_validator)

    content_iscellfun = (numel(content_type) == 1) && strcmp(content_type{1},'cellfun');
    content_iscellstr = (numel(content_type) == 1) && strcmp(content_type{1},'cellstr');
    content_isoptional = strcmp(content_validator{1},'optional');

    if (content_isoptional)
        empty = false;

        try
            validateattributes(content,{'double'},{'size',[0 0]});
            empty = true;
        catch
        end

        if (empty)
            return;
        end

        content_validator = content_validator(2:end);
    end

    if (isdatetime(content) && any(strcmp(content_type,'datetime')))
        validateattributes(content,{'datetime'},{'vector' 'nonempty'},mfilename,field_name);

        if (~isempty(content.TimeZone))
            error(['The structure field ''' field_name ''' is invalid. Expected unzoned datetime values.']);
        end

        if (strcmp(field_name,'Data'))
            if (~isscalar(content) && any(isnat(content)))
                error('The structure field ''Data'' is invalid. Expected datetime vectors without NaT.');
            end
        elseif (strcmp(field_name,'XLimits'))
            if (~isequal(size(content),[1 2]) || any(isnat(content)) || content(1) >= content(2))
                error('The structure field ''XLimits'' is invalid. Expected two increasing datetime values.');
            end
        elseif (strcmp(field_name,'XTick'))
            if (~isrow(content) || any(isnat(content)) || any(content(2:end) <= content(1:end-1)))
                error('The structure field ''XTick'' is invalid. Expected a row vector of increasing datetime values.');
            end
        end

        return;
    end

    if (content_iscellfun)
        if (isa(content,'function_handle'))
            content_type = {'function_handle'};
            content_validator = {'scalar'};
        elseif (iscellstr(content)) %#ok<ISCLSTR>
            if (any(cellfun(@length,content) == 0))
                error(['The structure field ''' field_name ''' is invalid.' newline 'Expected contents to be function handles or cell arrays of non-empty character vectors.']);
            end

            content_type{1} = 'cell';
        else
            error(['The structure field ''' field_name ''' is invalid.' newline 'Expected contents to be function handles or cell arrays of non-empty character vectors.']);
        end
    elseif (content_iscellstr)
        if (~iscellstr(content) || any(any(cellfun(@length,content) == 0))) %#ok<ISCLSTR>
            error(['The structure field ''' field_name ''' is invalid.' newline 'Expected contents to be cell arrays of non-empty character vectors.']);
        end

        content_type{1} = 'cell';
    end

    validateattributes(content,content_type,content_validator,mfilename,field_name);

end

function value = validate_field(data,field_name,field_type,field_validator,content_type,content_validator)

    if (~isfield(data,field_name))
        error(['The structure does not contain the field ''' field_name '''.']);
    end

    value = data.(field_name);
    value_iscell = (numel(field_type) == 1) && strcmp(field_type{1},'cell');
    value_iscellstr = (numel(field_type) == 1) && strcmp(field_type{1},'cellstr');

    if (value_iscell)
        validateattributes(value,field_type,field_validator,mfilename,field_name);

        if (~isempty(content_type) && ~isempty(content_validator))
            cellfun(@(x)validate_content(field_name,x,content_type,content_validator),value);
        elseif (isempty(content_type) && ~isempty(content_validator)) || (~isempty(content_type) && isempty(content_validator))
            error('The ''content_type'' and ''content_validator'' parameters must be both empty or non-empty.');
        end
    else
        if (~isempty(content_type) || ~isempty(content_validator))
            error('The ''content_type'' and ''content_validator'' parameters can be used only for cell arrays.');
        end

        if (value_iscellstr)
            if (~iscellstr(value) || any(any(cellfun(@length,value) == 0))) %#ok<ISCLSTR>
                error(['The structure field ''' field_name ''' is invalid.' newline 'Expected value to be a cell array of non-empty character vectors.']);
            end

            field_type{1} = 'cell';
        end

        validateattributes(value,field_type,field_validator,mfilename,field_name);
    end

end