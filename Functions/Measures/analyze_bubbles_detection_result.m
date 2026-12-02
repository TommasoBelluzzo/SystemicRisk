% Displays Bubbles Detection Measures using the original dataset and execution settings.
%
% [INPUT]
% result = A previously validated canonical Bubbles Detection result.
% dataset = The canonical dataset used for execution.
% settings = The archived Bubbles Detection configuration section.
% plotter = A function handle that safely generates, saves and closes one plot.
% smoothing_window = The configured smoothing window for plotted series.

function analyze_bubbles_detection_result(result,dataset,settings,smoothing_window,plotter)

    ds = result;
    [ds.T,ds.N] = size(dataset.Returns);
    ds.DatesNum = datenum(dataset.Dates); %#ok<DATNM>
    ds.MonthlyTicks = numel(unique(year(dataset.Dates))) <= 3;
    ds.FirmNames = cellstr(dataset.FirmNames);
    ds.Prices = dataset.Prices;

    if (settings.CVMethod == "finite_sample")
        cvm = 'FS';
    else
        cvm = 'WB';
    end

    if (settings.LagSelection == "fixed")
        label = [' (CVM=' cvm ', CVQ=' num2str(settings.CVQuantile * 100) '%, L=' num2str(settings.MaxLag) ')'];
    else
        label = [' (CVM=' cvm ', CVQ=' num2str(settings.CVQuantile * 100) '%, LM=' num2str(settings.MaxLag) ', LS=' upper(char(settings.LagSelection)) ')'];
    end

    ds.LabelsIndicators = {['BC' label] ['BCP' label]};

    plotter(@(id)plot_sequence(ds,id,smoothing_window));
    plotter(@(id)plot_indicators(ds,id,smoothing_window));

end

function plot_indicators(ds,id,smoothing_window)

    bc = ds.BubbleCapitalization;
    bcp = ds.BubbleCapitalizationFraction;

    y_limits_bc = plot_limits(bc,0.1,0);
    y_limits_bcp = [0 1];

    f = figure('Name','Bubbles Detection Measures > Indicators','Units','normalized','Position',[100 100 0.85 0.85],'Tag',id);

    sub_1 = subplot(2,1,1);
    plot(sub_1,ds.DatesNum,smooth_data(bc,smoothing_window),'Color',[0.000 0.447 0.741]);
    set(sub_1,'YLim',y_limits_bc);
    t1 = title(sub_1,ds.LabelsIndicators{1});
    set(t1,'Units','normalized');
    t1_position = get(t1,'Position');
    set(t1,'Position',[0.4783 t1_position(2) t1_position(3)]);

    sub_2 = subplot(2,1,2);
    area(sub_2,ds.DatesNum,smooth_data(bcp,smoothing_window),'EdgeColor',[0.000 0.447 0.741],'FaceAlpha',0.5,'FaceColor',[0.749 0.862 0.933]);
    set(sub_2,'YLim',y_limits_bcp,'YTick',0:0.2:1,'YTickLabels',arrayfun(@(x)sprintf('%.f%%',x * 100),0:0.2:1,'UniformOutput',false));
    t2 = title(sub_2,ds.LabelsIndicators{2});
    set(t2,'Units','normalized');
    t2_position = get(t2,'Position');
    set(t2,'Position',[0.4783 t2_position(2) t2_position(3)]);

    set([sub_1 sub_2],'XLim',[ds.DatesNum(1) ds.DatesNum(end)],'XTickLabelRotation',45);
    set([sub_1 sub_2],'XGrid','on','YGrid','on');

    if (ds.MonthlyTicks)
        date_ticks([sub_1 sub_2],'x','mm/yyyy','KeepLimits','KeepTicks');
    else
        date_ticks([sub_1 sub_2],'x','yyyy','KeepLimits');
    end

    figure_title(f,'Indicators');

    maximize_figure(f);

end

function plot_sequence(ds,id,smoothing_window)

    n = ds.N;
    t = ds.T;
    dn = ds.DatesNum;
    mt = ds.MonthlyTicks;

    bmph = ds.BMPH;
    brph = ds.BRPH;

    data_bsadfs = ds.BSADFS;
    data_cvs = ds.CVS;
    data_ps = smooth_data(ds.Prices,smoothing_window);
    data_ps_bm = data_ps .* bmph;
    data_ps_br = data_ps .* brph;
    data_ps_ot = NaN(t,n);

    data_bds = cell(1,n);

    for i = 1:n
        offset = numel(ds.ObservationIndices{i});
        span = min(smoothing_window,offset);
        data_bsadfs(1:offset,i) = smooth_data(data_bsadfs(1:offset,i),span);
        data_cvs(1:offset,i) = smooth_data(data_cvs(1:offset,i),span);
        data_ps_ot(1:offset,i) = data_ps(1:offset,i) .* ~(bmph(1:offset,i) | brph(1:offset,i));

        bm_count = sum(bmph(1:offset,i));
        br_count = sum(brph(1:offset,i));
        ot_count = offset - (bm_count + br_count);
        data_bds{i} = [ot_count bm_count br_count];
    end

    data_ones = ones(1,n);
    data = [repmat({dn},1,n); mat2cell(data_bsadfs,t,data_ones); mat2cell(data_cvs,t,data_ones); mat2cell(data_ps,t,data_ones); mat2cell(data_ps_bm,t,data_ones); mat2cell(data_ps_br,t,data_ones); mat2cell(data_ps_ot,t,data_ones); data_bds];

    plots_title = [repmat({'Bubbles'},1,n); repmat({'Model'},1,n); repmat({'Breakdown - Percentage'},1,n); repmat({'Breakdown - Count'},1,n)];

    x_limits = [dn(1) dn(end)];

    core = struct();

    core.N = n;
    core.Data = data;
    core.Function = @(subs,data)plot_function(subs,data);

    core.OuterTitle = 'Bubbles Detection Measures > Time Series';
    core.InnerTitle = 'Time Series';
    core.SequenceTitles = ds.FirmNames;

    core.PlotsAllocation = [7 4];
    core.PlotsSpan = {[1:3 5:7 9:11 13:15] [21:23 25:27] [4 8 12] [20 24 28]};
    core.PlotsTitle = plots_title;

    core.XDates = {mt mt [] []};
    core.XGrid = {true true false false};
    core.XLabel = {[] [] [] []};
    core.XLimits = {x_limits x_limits [] []};
    core.XRotation = {45 45 [] []};
    core.XTick = {[] [] [] []};
    core.XTickLabels = {[] [] [] []};

    core.YGrid = {true true false true};
    core.YLabel = {[] [] [] []};
    core.YLimits = {[] [] [] []};
    core.YRotation = {[] [] [] []};
    core.YTick = {[] [] [] []};
    core.YTickLabels = {[] [] [] []};

    sequential_plot(core,id);

    function plot_function(subs,data)

        x = data{1};
        bsadfs = data{2};
        cvs = data{3};
        ps = data{4};
        ps_bm = data{5};
        ps_br = data{6};
        ps_ot = data{7};
        bd = data{8};

        d = find(isnan(ps),1,'first');

        if (isempty(d))
            xd = [];
        else
            xd = x(d) - 1;
        end

        sub_1 = subs(1);
        a1 = area(sub_1,x,ps_ot,'EdgeColor','none','FaceAlpha',0.5,'FaceColor',[0.749 0.862 0.933]);
        hold(sub_1,'on');
            a2 = area(sub_1,x,ps_bm,'EdgeColor','none','FaceColor',[0.200 0.627, 0.173]);
            a3 = area(sub_1,x,ps_br,'EdgeColor','none','FaceColor',[0.984 0.502 0.447]);
            plot(sub_1,x,ps,'Color',[0.000 0.000 0.000])
        hold(sub_1,'off');

        if (~isempty(xd))
            hold(sub_1,'on');
                plot(sub_1,[xd xd],get(sub_1,'YLim'),'Color',[1.000 0.400 0.400]);
            hold(sub_1,'off');
        end

        l = legend(sub_1,[a1 a2 a3],'None','Boom Phase','Burst Phase','Location','south','Orientation','horizontal');
        set(l,'Units','normalized');
        l_position = get(l,'Position');
        set(l,'Position',[l_position(1) 0.3645 l_position(3) l_position(4)]);

        sub_2 = subs(2);
        p1 = plot(sub_2,x,bsadfs,'Color',[0.000 0.447 0.741]);
        hold(sub_2,'on');
            p2 = plot(sub_2,x,cvs,'Color',[0.000 0.000 0.000],'LineStyle','--');
        hold(sub_2,'off');

        if (~isempty(xd))
            hold(sub_2,'on');
                plot(sub_2,[xd xd],get(sub_2,'YLim'),'Color',[1.000 0.400 0.400]);
            hold(sub_2,'off');
        end

        legend(sub_2,[p1 p2],'BSADF','Critical Values','Location','northwest');

        sub_3 = subs(3);
        present = find(bd > 0);
        pc1 = pie(sub_3,bd(present));
        patches = pc1(isgraphics(pc1,'patch'));
        colors = [0.749 0.862 0.933; 0.200 0.627 0.173; 0.984 0.502 0.447];

        for j = 1:numel(patches)
            set(patches(j),'FaceColor',colors(present(j),:));

            if (present(j) == 1)
                set(patches(j),'FaceAlpha',0.5);
            end
        end

        sub_4 = subs(4);
        b1 = bar(sub_4,1,bd(1));
        set(b1,'FaceAlpha',0.5,'FaceColor',[0.749 0.862 0.933]);
        hold(sub_4,'on');
            b2 = bar(sub_4,2,bd(2));
            set(b2,'FaceColor',[0.200 0.627, 0.173]);
            b3 = bar(sub_4,3,bd(3));
            set(b3,'FaceColor',[0.984 0.502 0.447]);
        hold(sub_4,'off');

    end

end
