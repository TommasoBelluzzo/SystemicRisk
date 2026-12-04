% Displays descriptive analyses of a canonical dataset.
%
% [INPUT]
% dataset = A canonical dataset returned by load_dataset.
% plotter = A function handle that safely generates, saves and closes one plot.
% smoothing_window = The configured smoothing window for plotted series.

function analyze_dataset(dataset,smoothing_window,plotter)

    arguments
        dataset
        smoothing_window
        plotter (1,1) function_handle
    end

    validateattributes(dataset,{'struct'},{'scalar'});
    validateattributes(smoothing_window,{'double'},{'real' 'finite' 'scalar' 'integer' 'positive'});

    if (mod(smoothing_window,2) ~= 1 || smoothing_window > numel(dataset.Dates))
        error('SystemicRisk:InvalidSmoothingWindow','The smoothing window must be odd and must not exceed the number of observations.');
    end

    plotter(@(id)plot_index(dataset,id));
    plotter(@(id)plot_boxes(dataset.Returns,dataset.FirmNames,'Log Returns','log_returns',id));
    plotter(@(id)plot_sequence(dataset.Dates,dataset.Returns,dataset.FirmNames,dataset.DefaultDates,'Log Returns','log_returns',true,true,id));

    fields = {'Prices','Volumes','Capitalizations','CDS','Assets','Equity','Liabilities','SeparateAccounts'};
    labels = {'Prices','Volumes','Capitalizations','CDS','Assets','Equity','Liabilities','Separate Accounts'};
    identifiers = {'prices','volumes','capitalizations','cds','assets','equity','liabilities','separate_accounts'};

    for i = 1:numel(fields)
        field = fields{i};
        label = labels{i};
        identifier = identifiers{i};

        if (isfield(dataset,field))
            plotter(@(id)plot_boxes(dataset.(field),dataset.FirmNames,label,identifier,id));
            plotter(@(id)plot_sequence(dataset.Dates,smooth_data(dataset.(field),smoothing_window),dataset.FirmNames,dataset.DefaultDates,label,identifier,false,false,id));
        end
    end

    if (isfield(dataset,'RiskFreeRate'))
        plotter(@(id)plot_risk_free_rate(dataset,smoothing_window,id));
    end

    if (isfield(dataset,'StateVariables'))
        plotter(@(id)plot_sequence(dataset.Dates,dataset.StateVariables,dataset.StateVariableNames,NaT(1,size(dataset.StateVariables,2)),'State Variables','state_variables',true,false,id));
    end

    if (isfield(dataset,'Crises'))
        plotter(@(id)plot_crises(dataset.Dates,dataset.Crises,id));
    end

end

function plot_boxes(data,names,target,identifier,id)

    finite_values = data(isfinite(data));
    medians = median(data,1,'omitnan');
    medians = medians(isfinite(medians));
    use_log_scale = ~isempty(finite_values) && all(finite_values > 0) && numel(medians) >= 2 && max(medians) / min(medians) >= 20;

    if (use_log_scale)
        target = [target ' (Log Scale)'];
    end

    f = figure('Name',['dataset_' identifier '_box_plots'],'Units','normalized','Position',[100 100 0.85 0.85],'Tag',id);
    ax = axes('Parent',f);
    boxplot(ax,data,'Notch','on','Symbol','');
    set(findobj(ax,'Type','line','Tag','Median'),'Color','g');
    set(findobj(ax,'-regexp','Tag','\w*Whisker'),'LineStyle','-');
    delete(findobj(ax,'-regexp','Tag','\w*Outlier'));

    adjacent = findobj(ax,'-regexp','Tag','(Lower|Upper) Adjacent Value');
    values = [];

    for i = 1:numel(adjacent)
        y = get(adjacent(i),'YData');
        values = [values; y(:)]; %#ok<AGROW>
    end

    values = values(isfinite(values));

    if (use_log_scale)
        set(ax,'YScale','log');
    end

    if (~isempty(values))
        y_low = min(values);
        y_high = max(values);
        limits = [y_low - abs(y_low / 10) y_high + abs(y_high / 10)];

        if (limits(1) == limits(2))
            padding = max(1,abs(y_low)) / 10;
            limits = [y_low - padding y_high + padding];
        end

        if (all(isfinite(limits)) && limits(1) < limits(2) && (~use_log_scale || limits(1) > 0))
            set(ax,'YLim',limits);
        end
    end

    set(ax,'TickLength',[0 0],'XTick',1:numel(names),'XTickLabels',cellstr(names),'XTickLabelRotation',45,'TickLabelInterpreter','none');

    figure_title(f,target);
    maximize_figure(f);

end

function plot_index(dataset,id)

    f = figure('Name','dataset_index','Units','normalized','Position',[100 100 0.85 0.85],'Tag',id);
    sub_1 = subplot(2,1,1);
    plot_series(sub_1,dataset.Dates,dataset.IndexReturns,NaT);
    title(sub_1,'Log Returns');

    sub_2 = subplot(2,1,2);
    plot_distribution(sub_2,dataset.IndexReturns,true);
    title(sub_2,'Log Returns Distribution');

    figure_title(f,['Index (' char(dataset.IndexName) ')']);
    maximize_figure(f);

end

function plot_risk_free_rate(dataset,smoothing_window,id)

    rfr = dataset.RiskFreeRate;
    previous = rfr(1:end-1);
    current = rfr(2:end);
    valid = isfinite(previous) & isfinite(current) & (previous ~= 0);
    changes = NaN(size(previous));
    changes(valid) = ((current(valid) - previous(valid)) ./ previous(valid)) .* 100;
    changes(~isfinite(changes)) = NaN;
    changes = [NaN; changes];

    f = figure('Name','dataset_risk_free_rate','Units','normalized','Position',[100 100 0.85 0.85],'Tag',id);
    sub_1 = subplot(2,1,1);
    plot_series(sub_1,dataset.Dates,smooth_data(rfr,smoothing_window),NaT);
    title(sub_1,'Trend');

    sub_2 = subplot(2,1,2);
    plot_series(sub_2,dataset.Dates,changes,NaT);
    ytickformat(sub_2,'%.0f%%');
    title(sub_2,'Percent Change');

    figure_title(f,'Risk-Free Rate');
    maximize_figure(f);

end

function plot_sequence(dates,data,names,default_dates,target,identifier,distribution,diagnostics,id)

    [t,n] = size(data);
    figure_name = ['dataset_' identifier '_time_series'];
    inner_title = [target ' (Time Series)'];

    if (distribution)
        if (diagnostics)
            plots_title = {'Log Returns'; 'Log Returns Distribution'};
        else
            plots_title = {'Time Series'; 'Distribution'};
        end
    else
        plots_title = {' '};
    end

    plots = numel(plots_title);

    if (n == 1)
        f = figure('Name',figure_name,'Units','normalized','Position',[100 100 0.85 0.85],'Tag',id);
        subs = gobjects(plots,1);

        for i = 1:plots
            subs(i) = subplot(plots,1,i);
        end

        plot_function(subs,{data(:,1); 1});

        for i = 1:plots
            title(subs(i),plots_title{i});
        end

        figure_title(f,[inner_title ' - ' char(names(1))]);
        maximize_figure(f);
        return;
    end

    core = struct();
    core.N = n;
    core.Data = [mat2cell(data,t,ones(1,n)); num2cell(1:n)];
    core.Function = @plot_function;

    core.FigureName = figure_name;
    core.InnerTitle = inner_title;
    core.SequenceTitles = cellstr(names);

    core.PlotsAllocation = [plots 1];
    core.PlotsSpan = num2cell(1:plots);
    core.PlotsTitle = repmat(plots_title,1,n);

    core.XDates = repmat({[]},1,plots);
    core.XGrid = [{true} repmat({false},1,plots-1)];
    core.XLabel = repmat({[]},1,plots);
    core.XLimits = repmat({[]},1,plots);
    core.XRotation = [{45} repmat({[]},1,plots-1)];
    core.XTick = repmat({[]},1,plots);
    core.XTickLabels = repmat({[]},1,plots);

    core.YGrid = core.XGrid;
    core.YLabel = repmat({[]},1,plots);
    core.YLimits = repmat({[]},1,plots);
    core.YRotation = repmat({[]},1,plots);
    core.YTick = repmat({[]},1,plots);
    core.YTickLabels = repmat({[]},1,plots);

    sequential_plot(core,id);

    function plot_function(subs,values)

        y = values{1};
        index = values{2};
        plot_series(subs(1),dates,y,default_dates(index));

        if (distribution)
            plot_distribution(subs(2),y,diagnostics);
        end

    end

end

function plot_series(ax,dates,y,default_date)

    plot(ax,dates,y,'Color',[0.000 0.447 0.741]);
    set(ax,'YLimMode','auto','XGrid','on','YGrid','on');
    format_dates(ax,dates);

    if (~isnat(default_date))
        xline(ax,default_date,'Color',[1.000 0.400 0.400]);
    end

    if (~any(isfinite(y)))
        text(ax,0.5,0.5,'Unavailable','Units','normalized','HorizontalAlignment','center');
    end

end

function plot_distribution(ax,y,diagnostics)

    y = y(isfinite(y));
    n = numel(y);
    set(ax,'XLimMode','auto','YLimMode','auto');

    if (n == 0)
        text(ax,0.5,0.5,'Unavailable','Units','normalized','HorizontalAlignment','center');
        return;
    end

    histogram(ax,y,50,'FaceColor',[0.749 0.862 0.933],'Normalization','pdf');

    if (n > 1 && min(y) < max(y))
        try
            [density,points] = ksdensity(y);
            held = ishold(ax);
            hold(ax,'on');
            plot(ax,points,density,'-b','LineWidth',1.5);

            if (~held)
                hold(ax,'off');
            end
        catch exception
            warning('SystemicRisk:DatasetDensityUnavailable','Cannot estimate the density: %s',exception.message);
        end
    end

    if (~diagnostics)
        return;
    end

    stats = {
        sprintf('Observations: %d',n)
        ['Mean: ' format_value(mean(y))]
        ['Median: ' format_value(median(y))]
        ['Standard Deviation: ' format_value(std(y))]
        ['Skewness: ' format_value(skewness(y,0))]
        ['Kurtosis: ' format_value(kurtosis(y,0))]
    };

    r = y - mean(y);
    shapiro = 'N/A';
    lbq = 'N/A';
    arch = 'N/A';

    if (n >= 5 && min(y) < max(y))
        shapiro = format_test(@()shapiro_test(r,0.05));
        arch = format_test(@()archtest(r,'Alpha',0.05));

        if (all(isfinite(r.^2)) && min(r.^2) < max(r.^2))
            lbq = format_test(@()lbqtest(r.^2,'Alpha',0.05));
        end
    end

    stats = [stats; {''; ['Shapiro: ' shapiro]; ['LBQ: ' lbq]; ['ARCH: ' arch]}];
    text(ax,0.02,0.98,stats,'Units','normalized','VerticalAlignment','top','FontSize',8,'BackgroundColor','w','Interpreter','none');

end

function value = format_value(x)

    if (isfinite(x))
        value = sprintf('%.4f',x);
    else
        value = 'N/A';
    end

end

function value = format_test(handle)

    value = 'N/A';

    try
        [h,pval] = handle();

        if (~isscalar(pval) || ~isfinite(pval) || pval < 0 || pval > 1)
            return;
        end

        if (h)
            value = sprintf('Reject (p=%.4f)',pval);
        else
            value = sprintf('N.R. (p=%.4f)',pval);
        end
    catch exception
        warning('SystemicRisk:DatasetTestUnavailable','Cannot perform a statistical test: %s',exception.message);
    end

end

function plot_crises(dates,crises,id)

    f = figure('Name','dataset_crises','Units','normalized','Tag',id);
    ax = axes('Parent',f);
    c = numel(crises.Names);
    colors = get(ax,'ColorOrder');
    handles = gobjects(c,1);

    plot(ax,dates([1 end]),[NaN NaN],'HandleVisibility','off');
    hold(ax,'on');

    for i = 1:c
        color = colors(mod(i-1,size(colors,1))+1,:);
        start_date = max(crises.StartDates(i),dates(1));
        end_date = min(crises.EndDates(i),dates(end));

        name = char(crises.Names(i));

        if (crises.Type == "events")
            handles(i) = plot(ax,[start_date start_date],[0 1],'-','Color',[1.000 0.400 0.400],'LineWidth',3,'DisplayName',name);
        elseif (start_date == end_date)
            handles(i) = plot(ax,[start_date start_date],[0 1],'-','Color',color,'LineWidth',3,'DisplayName',name);
        else
            handles(i) = fill(ax,[start_date end_date end_date start_date],[0 0 1 1],color,'FaceAlpha',0.35,'EdgeColor','none','DisplayName',name);
        end
    end

    hold(ax,'off');
    format_dates(ax,dates);
    set(ax,'Box','on','YLim',[0 1],'YTick',[],'XGrid','on','Layer','top');
    maximize_figure(f);

    if (crises.Type == "ranges" && c <= 10)
        legend(ax,handles,cellstr(crises.Names),'Location','southoutside','Orientation','horizontal','Interpreter','none');
    end

    enable_cursor = crises.Type == "events" || c > 10;
    set(f,'CreateFcn',{@configure_crisis_datatips,enable_cursor});
    configure_crisis_datatips(f,[],enable_cursor);

    if (crises.Type == "events")
        figure_title(f,'Crises (Events)');
    else
        figure_title(f,'Crises (Ranges)');
    end

end

function configure_crisis_datatips(f,~,enabled)

    dcm = datacursormode(f);
    set(dcm,'SnapToDataVertex','off','UpdateFcn',@crisis_datatip);

    if (enabled)
        set(dcm,'Enable','on');
    end

end

function value = crisis_datatip(~,event)

    value = get(event.Target,'DisplayName');

end

function format_dates(ax,dates)

    set(ax,'XLim',[dates(1) dates(end)],'XTickLabelRotation',45);

    if (numel(unique(year(dates))) <= 3)
        xtickformat(ax,'MM/yyyy');
    else
        xtickformat(ax,'yyyy');
    end

end
