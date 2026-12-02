% Displays Tail Dependence Measures using the original dataset and execution settings.
%
% [INPUT]
% result = A previously validated canonical Tail Dependence result.
% dataset = The canonical dataset used for execution.
% settings = The archived Tail Dependence configuration section.
% plotter = A function handle that safely generates, saves and closes one plot.
% smoothing_window = The configured smoothing window for plotted series.
%
% [NOTES]
% The legacy display format is retained during framework migration.

function analyze_tail_dependence_result(result,dataset,settings,smoothing_window,plotter)

    ds = result;
    [ds.T,ds.N] = size(dataset.Returns);
    ds.DatesNum = datenum(dataset.Dates); %#ok<DATNM>
    ds.MonthlyTicks = numel(unique(year(dataset.Dates))) <= 3;
    ds.FirmNames = cellstr(dataset.FirmNames);

    am_label = [' (F=' num2str(settings.TailFraction * 100) '%, PT=' num2str(settings.InitialSamplePenalty * 100) '%)'];
    frm_label = [' (A=' num2str(settings.FRMQuantile * 100) '%, MS=' num2str(settings.FRMMaxSteps) ')'];
    ds.LabelsMeasures = {['FRM Lambdas' frm_label]};
    ds.LabelsIndicators = {['ACHI' am_label] ['ADR' am_label] ['FRM' frm_label]};

    plotter(@(id)plot_asymptotic_indicators(ds,id,smoothing_window));
    plotter(@(id)plot_frm_lambdas(ds,id,smoothing_window));
    plotter(@(id)plot_frm(ds,id,smoothing_window));

end

function plot_asymptotic_indicators(ds,id,smoothing_window)

    achi = smooth_data(ds.AverageChi,smoothing_window);
    adr = smooth_data(ds.AsymptoticDependenceRate,smoothing_window);

    f = figure('Name','Tail Dependence Measures > Asymptotic Indicators','Units','normalized','Position',[100 100 0.85 0.85],'Tag',id);

    sub_1 = subplot(1,2,1);
    plot(sub_1,ds.DatesNum,achi,'Color',[0.000 0.447 0.741]);
    set(sub_1,'XLim',[ds.DatesNum(1) ds.DatesNum(end)],'XTickLabelRotation',45);
    set(sub_1,'XGrid','on','YGrid','on');
    title(sub_1,ds.LabelsIndicators(1));

    sub_2 = subplot(1,2,2);
    plot(sub_2,ds.DatesNum,adr,'Color',[0.000 0.447 0.741]);
    set(sub_2,'XLim',[ds.DatesNum(1) ds.DatesNum(end)],'XTickLabelRotation',45);
    set(sub_2,'XGrid','on','YGrid','on');
    title(sub_2,ds.LabelsIndicators(2));

    set([sub_1 sub_2],'YLim',[0 1]);

    if (ds.MonthlyTicks)
        date_ticks([sub_1 sub_2],'x','mm/yyyy','KeepLimits','KeepTicks');
    else
        date_ticks([sub_1 sub_2],'x','yyyy','KeepLimits');
    end

    figure_title(f,'Asymptotic Dependence Indicators');

    maximize_figure(f);

end

function plot_frm_lambdas(ds,id,smoothing_window)

    n = ds.N;
    t = ds.T;
    dn = ds.DatesNum;
    mt = ds.MonthlyTicks;

    ts = smooth_data(ds.FRMLambdas,smoothing_window);

    data = [repmat({dn},1,n); mat2cell(ts,t,ones(1,n))];

    plots_title = repmat(ds.LabelsMeasures(1),1,n);

    x_limits = [dn(1) dn(end)];
    if (any(isfinite(ts),'all'))
        y_limits = plot_limits(ts,0.1);
    else
        y_limits = [0 1];
    end

    core = struct();

    core.N = n;
    core.Data = data;
    core.Function = @(subs,data)plot_function(subs,data);

    core.OuterTitle = 'Tail Dependence Measures > FRM Lambdas';
    core.InnerTitle = 'FRM Lambdas Time Series';
    core.SequenceTitles = ds.FirmNames;

    core.PlotsAllocation = [1 1];
    core.PlotsSpan = {1};
    core.PlotsTitle = plots_title;

    core.XDates = {mt};
    core.XGrid = {true};
    core.XLabel = {[]};
    core.XLimits = {x_limits};
    core.XRotation = {45};
    core.XTick = {[]};
    core.XTickLabels = {[]};

    core.YGrid = {true};
    core.YLabel = {[]};
    core.YLimits = {y_limits};
    core.YRotation = {[]};
    core.YTick = {[]};
    core.YTickLabels = {[]};

    sequential_plot(core,id);

    function plot_function(subs,data)

        x = data{1};
        y = data{2};

        d = find(isnan(y),1,'first');

        if (isempty(d))
            xd = [];
        else
            xd = x(d) - 1;
        end
        
        sub_1 = subs(1);
        plot(sub_1,x,y,'Color',[0.000 0.447 0.741]);

        if (~isempty(xd))
            hold(sub_1,'on');
                plot(sub_1,[xd xd],get(sub_1,'YLim'),'Color',[1.000 0.400 0.400]);
            hold(sub_1,'off');
        end

    end

end

function plot_frm(ds,id,smoothing_window)

    y = smooth_data(ds.FinancialRiskMeter,smoothing_window);

    f = figure('Name','Tail Dependence Measures > Financial Risk Meter','Units','normalized','Position',[100 100 0.85 0.85],'Tag',id);

    sub_1 = subplot(1,6,1:5);
    plot(sub_1,ds.DatesNum,y,'Color',[0.000 0.447 0.741]);
    set(sub_1,'XLim',[ds.DatesNum(1) ds.DatesNum(end)],'XTickLabelRotation',45);
    set(sub_1,'XGrid','on','YGrid','on');
    title(sub_1,ds.LabelsIndicators(3));

    if (ds.MonthlyTicks)
        date_ticks(sub_1,'x','mm/yyyy','KeepLimits','KeepTicks');
    else
        date_ticks(sub_1,'x','yyyy','KeepLimits');
    end

    sub_2 = subplot(1,6,6);
    boxplot(sub_2,y,'Notch','on','Symbol','k.');
    set(findobj(f,'type','line','Tag','Median'),'Color','g');
    set(findobj(f,'-regexp','Tag','\w*Whisker'),'LineStyle','-');
    set(sub_2,'TickLength',[0 0],'XTick',[],'XTickLabels',[]);

    figure_title(f,'Financial Risk Meter');

    maximize_figure(f);

end
