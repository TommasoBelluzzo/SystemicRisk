% Displays Spillover Measures using the original dataset and execution settings.
%
% [INPUT]
% result = A previously validated canonical Spillover result.
% dataset = The canonical dataset used for execution.
% settings = The archived Spillover configuration section.
% plotter = A function handle that safely generates, saves and closes one plot.
% smoothing_window = The configured smoothing window for plotted series.

function analyze_spillover_result(result,dataset,settings,smoothing_window,plotter)

    ds = result;
    [ds.T,ds.N] = size(dataset.Returns);
    ds.Dates = dataset.Dates;
    ds.MonthlyTicks = numel(unique(year(dataset.Dates))) <= 3;
    ds.FirmNames = cellstr(dataset.FirmNames);
    ds.DefaultDates = dataset.DefaultDates;
    ds.H = settings.ForecastHorizon;
    ds.Lags = settings.VARLags;
    ds.FEVD = 'G';

    if (settings.FEVDType == "orthogonal")
        ds.FEVD = 'O';
    end

    plotter(@(id)plot_index(ds,id,smoothing_window));
    plotter(@(id)plot_spillovers(ds,id,smoothing_window));
    plotter(@(id)plot_sequence(ds,id,smoothing_window));

end

function plot_index(ds,id,smoothing_window)

    si = smooth_data(ds.SpilloverIndex,smoothing_window);

    f = figure('Name','spillover_index','Units','normalized','Position',[100 100 0.85 0.85],'Tag',id);

    sub_1 = subplot(1,6,1:5);
    plot(sub_1,ds.Dates,si,'Color',[0.000 0.447 0.741]);
    set(sub_1,'XLim',[ds.Dates(1) ds.Dates(end)],'XTickLabelRotation',45);
    set(sub_1,'XGrid','on','YGrid','on');
    title(sub_1,['SI (' ds.FEVD ', H=' num2str(ds.H) ', LAGS=' num2str(ds.Lags) ')']);

    date_ticks(sub_1,ds.MonthlyTicks);

    sub_2 = subplot(1,6,6);
    boxplot(sub_2,si,'Notch','on','Symbol','k.');
    set(findobj(f,'type','line','Tag','Median'),'Color','g');
    set(findobj(f,'-regexp','Tag','\w*Whisker'),'LineStyle','-');
    set(sub_2,'TickLength',[0 0],'XTick',[],'XTickLabels',[]);

    figure_title(f,'Spillover Index');

    maximize_figure(f);

end

function plot_spillovers(ds,id,smoothing_window)

    from = smooth_data(ds.SpilloversFrom,smoothing_window);
    from = from ./ sum(from,2,'omitnan');
    from(isnan(from)) = 0;

    to = smooth_data(ds.SpilloversTo,smoothing_window);
    to = to ./ sum(to,2,'omitnan');
    to(isnan(to)) = 0;

    net = smooth_data(ds.SpilloversNet,smoothing_window);
    net = [min(net,[],2,'omitnan') max(net,[],2,'omitnan')];

    [y_limits,y_ticks] = spillover_axis(net,-1,1);

    f = figure('Name','spillover_spillovers_panel','Units','normalized','Position',[100 100 0.85 0.85],'Tag',id);

    sub_1 = subplot(2,2,1);
    area(sub_1,ds.Dates,from,'EdgeColor',[0.000 0.447 0.741],'FaceColor','none');
    set(sub_1,'XLim',[ds.Dates(1) ds.Dates(end)],'XTickLabelRotation',45);
    set(sub_1,'YLim',[0 1],'YTick',0:0.2:1,'YTickLabels',arrayfun(@(x)sprintf('%.f%%',x),(0:0.2:1) .* 100,'UniformOutput',false));
    title(sub_1,'Spillovers From Others');

    sub_2 = subplot(2,2,3);
    area(sub_2,ds.Dates,to,'EdgeColor',[0.000 0.447 0.741],'FaceColor','none');
    set(sub_2,'XLim',[ds.Dates(1) ds.Dates(end)],'XTickLabelRotation',45);
    set(sub_2,'YLim',[0 1],'YTick',0:0.2:1,'YTickLabels',arrayfun(@(x)sprintf('%.f%%',x),(0:0.2:1) .* 100,'UniformOutput',false));
    title(sub_2,'Spillovers To Others');

    sub_3 = subplot(2,2,[2 4]);
    fill(sub_3,[ds.Dates; flipud(ds.Dates)],[net(:,1); flipud(net(:,2))],[0.65 0.65 0.65],'EdgeColor','none','FaceAlpha',0.35);
    hold on;
        plot(sub_3,ds.Dates,mean(net,2),'Color',[0.000 0.447 0.741]);
        plot(sub_3,ds.Dates,zeros(ds.T,1),'Color',[1.000 0.400 0.400]);
    hold off;
    set(sub_3,'XLim',[ds.Dates(1) ds.Dates(end)],'XTickLabelRotation',45);
    set(sub_3,'YLim',y_limits,'YTick',y_ticks,'YTickLabels',arrayfun(@(x)sprintf('%.f%%',x),y_ticks .* 100,'UniformOutput',false));
    set(sub_3,'XGrid','on','YGrid','on');
    title(sub_3,'Net Spillovers');

    default_dates = unique(ds.DefaultDates(~isnat(ds.DefaultDates)));

    for i = 1:numel(default_dates)
        xline(sub_1,default_dates(i),'Color',[1.000 0.400 0.400]);
        xline(sub_2,default_dates(i),'Color',[1.000 0.400 0.400]);
    end

    date_ticks([sub_1 sub_2 sub_3],ds.MonthlyTicks);

    figure_title(f,['Spillovers Panel (' ds.FEVD ', H=' num2str(ds.H) ', LAGS=' num2str(ds.Lags) ')']);

    maximize_figure(f);

end

function plot_sequence(ds,id,smoothing_window)

    n = ds.N;
    t = ds.T;
    dates = ds.Dates;
    mt = ds.MonthlyTicks;

    from_all = smooth_data(ds.SpilloversFrom,smoothing_window);
    to_all = smooth_data(ds.SpilloversTo,smoothing_window);
    net_all = smooth_data(ds.SpilloversNet,smoothing_window);

    [~,default_indices] = ismember(ds.DefaultDates,dates);
    data = [repmat({dates},1,n); mat2cell(from_all,t,ones(1,n)); mat2cell(to_all,t,ones(1,n)); mat2cell(net_all,t,ones(1,n)); num2cell(default_indices)];

    plots_title = [repmat({'From'},1,n); repmat({'To'},1,n); repmat({'Net'},1,n)];

    x_limits = [dates(1) dates(end)];
    
    y_limits_from = [0 1];
    y_ticks_from = 0:0.2:1;

    [y_limits_to,y_ticks_to] = spillover_axis(to_all,0,1);
    [y_limits_net,y_ticks_net] = spillover_axis(net_all,-1,1);
    
    y_tick_labels = @(x)sprintf('%.f%%',x * 100);

    core = struct();

    core.N = n;
    core.Data = data;
    core.Function = @(subs,data)plot_function(subs,data);

    core.FigureName = 'spillover_spillovers_time_series';
    core.InnerTitle = 'Spillovers Time Series';
    core.SequenceTitles = ds.FirmNames;

    core.PlotsAllocation = [3 1];
    core.PlotsSpan = {1 2 3};
    core.PlotsTitle = plots_title;

    core.XDates = {mt mt mt};
    core.XGrid = {true true true};
    core.XLabel = {[] [] []};
    core.XLimits = {x_limits x_limits x_limits};
    core.XRotation = {45 45 45};
    core.XTick = {[] [] []};
    core.XTickLabels = {[] [] []};

    core.YGrid = {true true true};
    core.YLabel = {[] [] []};
    core.YLimits = {y_limits_from y_limits_to y_limits_net};
    core.YRotation = {[] [] []};
    core.YTick = {y_ticks_from y_ticks_to y_ticks_net};
    core.YTickLabels = {y_tick_labels y_tick_labels y_tick_labels};

    sequential_plot(core,id);

    function plot_function(subs,data)

        x = data{1};
        from = data{2};
        to = data{3};
        net = data{4};

        default_index = data{5};

        if (default_index == 0)
            xd = [];
        else
            xd = x(default_index) - days(1);
        end

        sub_1 = subs(1);
        plot(sub_1,x,from,'Color',[0.000 0.447 0.741]);
        if (~isempty(xd))
            hold(sub_1,'on');
                xline(sub_1,xd,'Color',[1.000 0.400 0.400]);
            hold(sub_1,'off');
        end

        sub_2 = subs(2);
        plot(sub_2,x,to,'Color',[0.000 0.447 0.741]);
        hold(sub_2,'on');
            plot(sub_2,x,ones(numel(x),1),'Color',[1.000 0.400 0.400]);
            if (~isempty(xd))
                xline(sub_2,xd,'Color',[1.000 0.400 0.400]);
            end
        hold(sub_2,'off');

        sub_3 = subs(3);
        plot(sub_3,x,net,'Color',[0.000 0.447 0.741]);
        hold(sub_3,'on');
            plot(sub_3,x,zeros(numel(x),1),'Color',[1.000 0.400 0.400]);
            if (~isempty(xd))
                xline(sub_3,xd,'Color',[1.000 0.400 0.400]);
            end
        hold(sub_3,'off');

    end

end

function [limits,ticks] = spillover_axis(data,lower,upper)

    values = data(:);
    values = values(isfinite(values));
    
    limits = [min([lower; values]) max([upper; values])];

    step = max(0.2,ceil(diff(limits) / 1.2) / 5);
    bounds = [floor(limits(1) / step) ceil(limits(2) / step)];

    ticks = (bounds(1):bounds(2)) .* step;
    limits = ticks([1 end]);

end