% Displays Default Measures using the original dataset and execution settings.
%
% [INPUT]
% result = A previously validated canonical Default result.
% dataset = The canonical dataset used for execution.
% settings = The archived Default configuration section.
% plotter = A function handle that safely generates, saves and closes one plot.
% smoothing_window = The configured smoothing window for plotted series.
%
% [NOTES]
% Presentation fields are reconstructed from archived inputs and saved results.
% No structural or systemic models are re-estimated.

function analyze_default_result(result,dataset,settings,smoothing_window,plotter)

    ds = result;
    [ds.T,ds.N] = size(dataset.Returns);
    ds.DatesNum = datenum(dataset.Dates); %#ok<DATNM>
    ds.MonthlyTicks = numel(unique(year(dataset.Dates))) <= 3;
    ds.FirmNames = cellstr(dataset.FirmNames);
    ds.OP = 'BSM';

    if (settings.OptionPricingModel == "gram_charlier")
        ds.OP = 'GC';
    end

    ds.CAR = settings.CapitalAdequacyRatio;
    ds.K = settings.SCCAConfidenceLevel;
    ds.F = settings.SystematicFactors;
    ds.L = settings.ImportanceSamplingThreshold;
    ds.IT = settings.SimulationIterations;
    ds.LGD = settings.LossGivenDefault;
    op_label = [' (' ds.OP ')'];
    d2c_label = [' (' ds.OP ', CAR=' num2str(ds.CAR * 100) '%)'];
    dip_label = [' (LGD=' num2str(ds.LGD * 100) '%, F=' num2str(ds.F) ', L=' num2str(ds.L * 100) '%, IT=' num2str(ds.IT) ')'];
    scca_label = [' (' ds.OP ', K=' num2str(ds.K * 100) '%)'];
    ds.LabelsMeasuresSimple = {'D2D' 'D2C' 'SCCA EL' 'SCCA CL'};
    ds.LabelsMeasures = {['D2D' op_label] ['D2C' d2c_label] ['SCCA EL' op_label] ['SCCA CL' op_label]};
    ds.LabelsIndicators = {['AD2D' op_label] ['AD2C' d2c_label] ['PD2D' op_label] ['PD2C' d2c_label] ['DIP' dip_label] ['SCCA JES' scca_label]};
    ds.Indicators = [result.AverageD2D result.AverageD2C result.PortfolioD2D result.PortfolioD2C result.DIP result.SCCAJES];

    plotter(@(id)plot_distances(ds,id,smoothing_window));
    plotter(@(id)plot_sequence(ds,'D2D',id,smoothing_window));
    plotter(@(id)plot_sequence(ds,'D2C',id,smoothing_window));
    plotter(@(id)plot_dip(ds,id,smoothing_window));
    plotter(@(id)plot_scca(ds,id,smoothing_window));
    plotter(@(id)plot_sequence(ds,'SCCA EL',id,smoothing_window));
    plotter(@(id)plot_sequence(ds,'SCCA CL',id,smoothing_window));
    plotter(@(id)plot_rankings(ds,id));

end

function plot_distances(ds,id,smoothing_window)

    distances = ds.Indicators(:,1:4);

    op_label =  [' (' ds.OP ')'];
    d2c_label =  [' (' ds.OP ', CAR=' num2str(ds.CAR * 100) ')'];

    y_limits = series_limits(distances,0.1,-1);
    y_min = y_limits(1);
    y_max = y_limits(2);

    y_ticks = floor(y_min):0.5:ceil(y_max);
    y_ticks_labels = arrayfun(@(x)sprintf('%.1f',x),y_ticks,'UniformOutput',false);

    f = figure('Name','Default Measures > Distances','Units','normalized','Position',[100 100 0.85 0.85],'Tag',id);

    sub_1 = subplot(2,2,1);
    plot(sub_1,ds.DatesNum,smooth_data(distances(:,1),smoothing_window),'Color',[0.000 0.447 0.741]);
    hold on;
        p = plot(sub_1,ds.DatesNum,zeros(ds.T,1),'Color',[1.000 0.400 0.400]);
    hold off;
    title(sub_1,['Average D2D' op_label]);

    sub_2 = subplot(2,2,2);
    plot(sub_2,ds.DatesNum,smooth_data(distances(:,2),smoothing_window),'Color',[0.000 0.447 0.741]);
    hold on;
        plot(sub_2,ds.DatesNum,zeros(ds.T,1),'Color',[1.000 0.400 0.400]);
    hold off;
    title(sub_2,['Average D2C' d2c_label]);

    sub_3 = subplot(2,2,3);
    plot(sub_3,ds.DatesNum,smooth_data(distances(:,3),smoothing_window),'Color',[0.000 0.447 0.741]);
    hold on;
        plot(sub_3,ds.DatesNum,zeros(ds.T,1),'Color',[1.000 0.400 0.400]);
    hold off;
    title(sub_3,['Portfolio D2D' op_label]);

    sub_4 = subplot(2,2,4);
    plot(sub_4,ds.DatesNum,smooth_data(distances(:,4),smoothing_window),'Color',[0.000 0.447 0.741]);
    hold on;
        plot(sub_4,ds.DatesNum,zeros(ds.T,1),'Color',[1.000 0.400 0.400]);
    hold off;
    title(sub_4,['Portfolio D2C' d2c_label]);

    set([sub_1 sub_2 sub_3 sub_4],'XLim',[ds.DatesNum(1) ds.DatesNum(end)],'XTickLabelRotation',45);
    set([sub_1 sub_2 sub_3 sub_4],'YLim',y_limits,'YTick',y_ticks,'YTickLabel',y_ticks_labels);
    set([sub_1 sub_2 sub_3 sub_4],'XGrid','on','YGrid','on');

    if (ds.MonthlyTicks)
        date_ticks([sub_1 sub_2 sub_3 sub_4],'x','mm/yyyy','KeepLimits','KeepTicks');
    else
        date_ticks([sub_1 sub_2 sub_3 sub_4],'x','yyyy','KeepLimits');
    end

    l = legend(sub_1,p,'Default Threshold','Location','best');
    set(l,'Units','normalized');
    l_position = get(l,'Position');
    set(l,'Position',[0.4683 0.4799 l_position(3) l_position(4)]);

    figure_title(f,'Distances');

    maximize_figure(f);

end

function plot_dip(ds,id,smoothing_window)

    y = smooth_data(ds.Indicators(:,5),smoothing_window);

    f = figure('Name','Default Measures > Distress Insurance Premium','Units','normalized','Position',[100 100 0.85 0.85],'Tag',id);

    sub_1 = subplot(1,6,1:5);
    plot(sub_1,ds.DatesNum,y,'Color',[0.000 0.447 0.741]);
    set(sub_1,'XLim',[ds.DatesNum(1) ds.DatesNum(end)],'XTickLabelRotation',45);
    set(sub_1,'XGrid','on','YGrid','on');
    title(sub_1,ds.LabelsIndicators(5));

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

    figure_title(f,'Distress Insurance Premium');

    maximize_figure(f);

end

function plot_rankings(ds,id)

    labels = ds.LabelsMeasuresSimple;
    n = numel(labels);
    seq = 1:n;
    off = seq + 0.5;

    [rs,order] = sort(ds.RankingStability);
    rs_names = labels(order);

    rc = ds.RankingConcordance;
    rc(rc <= 0.5) = 0;
    rc(rc > 0.5) = 1;
    rc(logical(eye(n))) = 0.5;

    [rc_x,rc_y] = meshgrid(seq,seq);
    rc_x = rc_x(:) + 0.5;
    rc_y = rc_y(:) + 0.5;
    rc_text = cellstr(num2str(ds.RankingConcordance(:),'%.2f'));

    f = figure('Name','Default Measures > Rankings','Units','normalized','Position',[100 100 0.85 0.85],'Tag',id);

    sub_1 = subplot(1,2,1);
    bar(sub_1,seq,rs,'FaceColor',[0.749 0.862 0.933]);
    set(sub_1,'XTickLabel',rs_names,'XTickLabelRotation',45);
    set(sub_1,'YLim',[0 1]);
    title(sub_1,'Ranking Stability');

    sub_2 = subplot(1,2,2);
    pcolor([rc zeros(n,1); zeros(1,n+1)]);
    colormap([1 1 1; 0.65 0.65 0.65; 0.749 0.862 0.933]);
    axis('image');
    text(rc_x,rc_y,rc_text,'FontSize',9,'HorizontalAlignment','center');
    set(sub_2,'FontWeight','bold','TickLength',[0 0]);
    set(sub_2,'XAxisLocation','bottom','XTick',off,'XTickLabels',labels,'XTickLabelRotation',45);
    set(sub_2,'YDir','reverse','YTick',off,'YTickLabels',labels,'YTickLabelRotation',45);
    title(sub_2,'Ranking Concordance');

    figure_title(f,'Rankings (Kendall''s W)');

    maximize_figure(f);

end

function plot_scca(ds,id,smoothing_window)

    el = sum(ds.SCCAEL,2,'omitnan');
    cl = sum(ds.SCCACL,2,'omitnan');
    alpha = cl ./ el;
    jes = ds.Indicators(:,6);

    f = figure('Name','Default Measures > Systemic CCA','Units','normalized','Position',[100 100 0.85 0.85],'Tag',id);

    sub_1 = subplot(2,2,[1 2]);
    a1 = area(sub_1,ds.DatesNum,smooth_data(el,smoothing_window),'EdgeColor','none','FaceColor',[0.65 0.65 0.65]);
    hold on;
        p1 = plot(sub_1,ds.DatesNum,smooth_data(cl,smoothing_window),'Color',[0.000 0.447 0.741]);
    hold off;
    legend(sub_1,[a1 p1],'Expected Losses','Contingent Liabilities','Location','best');
    t1 = title(sub_1,'Values');
    set(t1,'Units','normalized');
    t1_position = get(t1,'Position');
    set(t1,'Position',[0.4783 t1_position(2) t1_position(3)]);

    sub_2 = subplot(2,2,3);
    plot(sub_2,ds.DatesNum,smooth_data(alpha,smoothing_window),'Color',[0.000 0.447 0.741]);
    title(sub_2,'Average Alpha');

    sub_3 = subplot(2,2,4);
    plot(sub_3,ds.DatesNum,smooth_data(jes,smoothing_window),'Color',[0.000 0.447 0.741]);
    title(sub_3,['Joint ES (K=' num2str(ds.K * 100) '%)']);

    set([sub_1 sub_2 sub_3],'XLim',[ds.DatesNum(1) ds.DatesNum(end)],'XTickLabelRotation',45);
    set([sub_2 sub_3],'XGrid','on','YGrid','on');

    if (ds.MonthlyTicks)
        date_ticks([sub_1 sub_2 sub_3],'x','mm/yyyy','KeepLimits','KeepTicks');
    else
        date_ticks([sub_1 sub_2 sub_3],'x','yyyy','KeepLimits');
    end

    figure_title(f,['Systemic CCA (' ds.OP ')']);

    maximize_figure(f);

end

function plot_sequence(ds,target,id,smoothing_window)

    is_distance = any(strcmp(target,{'D2C' 'D2D'}));

    n = ds.N;
    t = ds.T;
    dn = ds.DatesNum;
    mt = ds.MonthlyTicks;

    ts = smooth_data(ds.(strrep(target,' ','')),smoothing_window);

    data = [repmat({dn},1,n); mat2cell(ts,t,ones(1,n))];

    [~,index] = ismember(target,ds.LabelsMeasuresSimple);
    plots_title = repmat(ds.LabelsMeasures(index),1,n);

    x_limits = [dn(1) dn(end)];

    if (is_distance)
        y_limits = series_limits(ts,0.1,-1);
    else
        y_limits = series_limits(ts,0.1,[]);
    end

    core = struct();

    core.N = n;
    core.Data = data;
    core.Function = @(subs,data)plot_function(subs,data,is_distance);

    core.OuterTitle = ['Default Measures > ' target ' Time Series'];
    core.InnerTitle = [target ' Time Series'];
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

    function plot_function(subs,data,is_distance)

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

        if (is_distance)
            hold(sub_1,'on');
                plot(sub_1,x,zeros(numel(x),1),'Color',[1.000 0.400 0.400]);
            hold(sub_1,'off');
        end

        if (~isempty(xd))
            hold(sub_1,'on');
                plot(sub_1,[xd xd],get(sub_1,'YLim'),'Color',[1.000 0.400 0.400]);
            hold(sub_1,'off');
        end

    end

end

function limits = series_limits(data,spacing,minimum)

    values = data(isfinite(data));

    if (isempty(values))
        limits = [0 1];
    elseif (isempty(minimum))
        limits = plot_limits(values,spacing);
    else
        limits = plot_limits(values,spacing,[],[],minimum);
    end

    if (limits(1) >= limits(2))
        limits = limits(1) + [-spacing spacing];
    end

end
