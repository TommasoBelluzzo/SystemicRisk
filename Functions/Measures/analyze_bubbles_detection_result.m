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
    ds.Dates = dataset.Dates;
    ds.MonthlyTicks = numel(unique(year(dataset.Dates))) <= 3;
    ds.FirmNames = cellstr(dataset.FirmNames);
    ds.Prices = dataset.Prices;
    ds.MinimumWindow = max(31,2 * lag_max + 4);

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

    ds.LabelsIndicators = {['MBSADF' label] ['ABSADF' label] ['DBSADF' label]};

    plotter(@(id)plot_sequence(ds,id,smoothing_window));
    plotter(@(id)plot_indicators(ds,id,smoothing_window));

end

function plot_indicators(ds,id,smoothing_window)

    mbsadf = smooth_data(ds.MBSADF,smoothing_window);
    absadf = smooth_data(ds.ABSADF,smoothing_window);
    dbsadf = smooth_data(ds.DBSADF,smoothing_window);

    if (any(mbsadf > 0))
        y_limits_mbsadf = plot_limits(mbsadf,0.1,0);
    else
        y_limits_mbsadf = [0 1];
    end

    if (any([absadf dbsadf] > 0,'all'))
        y_limits_phases = plot_limits([absadf dbsadf],0.1,0);
    else
        y_limits_phases = [0 1];
    end

    f = figure('Name','bubbles_detection_indicators','Units','normalized','Position',[100 100 0.85 0.85],'Tag',id);

    sub_1 = subplot(2,2,[1 2]);
    plot(sub_1,ds.Dates,mbsadf,'Color',[0.000 0.447 0.741]);
    set(sub_1,'YLim',y_limits_mbsadf);
    title(sub_1,ds.LabelsIndicators{1});

    sub_2 = subplot(2,2,3);
    area(sub_2,ds.Dates,absadf,'EdgeColor',[0.200 0.627 0.173],'FaceAlpha',0.5,'FaceColor',[0.200 0.627 0.173]);
    set(sub_2,'YLim',y_limits_phases);
    title(sub_2,ds.LabelsIndicators{2});

    sub_3 = subplot(2,2,4);
    area(sub_3,ds.Dates,dbsadf,'EdgeColor',[0.984 0.502 0.447],'FaceAlpha',0.5,'FaceColor',[0.984 0.502 0.447]);
    set(sub_3,'YLim',y_limits_phases);
    title(sub_3,ds.LabelsIndicators{3});

    set([sub_1 sub_2 sub_3],'XLim',[ds.Dates(1) ds.Dates(end)],'XTickLabelRotation',45);
    set([sub_1 sub_2 sub_3],'XGrid','on','YGrid','on');

    w = ds.MinimumWindow;
    boundary = ds.Dates(w-1) + (ds.Dates(w) - ds.Dates(w-1)) / 2;

    for ax = [sub_1 sub_2 sub_3]
        plot_availability_boundary(ax,boundary);
    end

    date_ticks([sub_1 sub_2 sub_3],ds.MonthlyTicks);

    figure_title(f,'Indicators');

    maximize_figure(f);

end

function plot_sequence(ds,id,smoothing_window)

    n = ds.N;
    t = ds.T;
    dates = ds.Dates;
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
        available = isfinite(bmph(1:offset,i)) & isfinite(brph(1:offset,i));
        data_ps_ot(1:offset,i) = data_ps(1:offset,i) .* (available & bmph(1:offset,i) == 0 & brph(1:offset,i) == 0);

        bm_count = sum(bmph(1:offset,i) == 1 & available);
        br_count = sum(brph(1:offset,i) == 1 & available);
        ot_count = sum(available) - (bm_count + br_count);
        data_bds{i} = [ot_count bm_count br_count];
    end

    data_ones = ones(1,n);
    data = [repmat({dates},1,n); mat2cell(data_bsadfs,t,data_ones); mat2cell(data_cvs,t,data_ones); mat2cell(data_ps,t,data_ones); mat2cell(data_ps_bm,t,data_ones); mat2cell(data_ps_br,t,data_ones); mat2cell(data_ps_ot,t,data_ones); data_bds];

    plots_title = [repmat({'Price Dynamics'},1,n); repmat({'Model'},1,n); repmat({'Breakdown - Percentage'},1,n); repmat({'Breakdown - Count'},1,n)];

    x_limits = [dates(1) dates(end)];

    core = struct();

    core.N = n;
    core.Data = data;
    core.Function = @(subs,data)plot_function(subs,data);

    core.FigureName = 'bubbles_detection_time_series';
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

        w = ds.MinimumWindow;
        boundary = x(w-1) + (x(w) - x(w-1)) / 2;
        unavailable = (1:numel(x)).' < w;

        d = find(isnan(ps),1,'first');

        if (isempty(d))
            xd = [];
        else
            xd = x(d) - days(1);
        end

        sub_1 = subs(1);

        hold(sub_1,'on');
            a0 = plot_phase(sub_1,x,ps,unavailable,[0.750 0.750 0.750],0.5);
            set(a0,'HandleVisibility','off');
            a1 = plot_phase(sub_1,x,ps,ps_ot,[0.749 0.862 0.933],0.5);
            a2 = plot_phase(sub_1,x,ps,ps_bm,[0.200 0.627 0.173],1);
            a3 = plot_phase(sub_1,x,ps,ps_br,[0.984 0.502 0.447],1);
            plot(sub_1,x,ps,'Color',[0.000 0.000 0.000])
        hold(sub_1,'off');

        if (~isempty(xd))
            hold(sub_1,'on');
                xline(sub_1,xd,'Color',[1.000 0.400 0.400]);
            hold(sub_1,'off');
        end

        plot_availability_boundary(sub_1,boundary);

        l = legend(sub_1,[a1 a2 a3],'None','Appreciation','Depreciation','Location','south','Orientation','horizontal');
        set(l,'Units','normalized');
        l_position = get(l,'Position');
        set(l,'Position',[l_position(1) 0.3645 l_position(3) l_position(4)]);

        sub_2 = subs(2);
        p1 = plot(sub_2,x,bsadfs,'Color',[0.000 0.447 0.741]);
        hold(sub_2,'on');
            p2 = plot(sub_2,x,cvs,'Color',[1.000 0.000 0.000],'LineStyle','--');
        hold(sub_2,'off');

        if (~isempty(xd))
            hold(sub_2,'on');
                xline(sub_2,xd,'Color',[1.000 0.400 0.400]);
            hold(sub_2,'off');
        end

        plot_availability_boundary(sub_2,boundary);

        legend(sub_2,[p1 p2],'BSADF','Critical Values','Location','northwest');

        sub_3 = subs(3);
        present = find(bd > 0);
        pc1 = pie(sub_3,bd(present));
        patches = pc1(isgraphics(pc1,'patch'));
        colors = [0.749 0.862 0.933; 0.200 0.627 0.173; 0.984 0.502 0.447];

        for k = 1:numel(patches)
            set(patches(k),'FaceColor',colors(present(k),:));
        
            if (present(k) == 1)
                set(patches(k),'FaceAlpha',0.5);
            end
        end

        sub_4 = subs(4);
        b1 = bar(sub_4,1,bd(1));
        set(b1,'FaceAlpha',0.5,'FaceColor',[0.749 0.862 0.933]);
        hold(sub_4,'on');
            b2 = bar(sub_4,2,bd(2));
            set(b2,'FaceColor',[0.200 0.627 0.173]);
            b3 = bar(sub_4,3,bd(3));
            set(b3,'FaceColor',[0.984 0.502 0.447]);
        hold(sub_4,'off');

    end

end

function plot_availability_boundary(ax,boundary)

    xline(ax,boundary,'--','Color',[0.500 0.500 0.500],'HandleVisibility','off');

end

function a = plot_phase(ax,x,ps,phase,color,alpha)

    x = x(:);
    ps = ps(:);

    valid = isfinite(ps);
    active = valid & isfinite(phase(:)) & (phase(:) ~= 0);

    edges = diff([false; active; false]);
    starts = find(edges == 1);
    ends = find(edges == -1) - 1;

    a = gobjects(1);

    for i = 1:numel(starts)
        s = starts(i);
        e = ends(i);

        extend_left = (s > 1 && valid(s-1));
        extend_right = (e < numel(x) && valid(e+1));

        len = e - s + 1;
        len_fill = len + extend_left + extend_right;

        x_fill = NaT(len_fill,1);
        ps_fill = NaN(len_fill,1);

        indices = (1:len) + extend_left;
        x_fill(indices) = x(s:e);
        ps_fill(indices) = ps(s:e);

        if (extend_left)
            x_fill(1) = x(s-1) + (x(s) - x(s-1)) / 2;
            ps_fill(1) = (ps(s-1) + ps(s)) / 2;
        end

        if (extend_right)
            x_fill(end) = x(e) + (x(e+1) - x(e)) / 2;
            ps_fill(end) = (ps(e) + ps(e+1)) / 2;
        end

        if (len_fill > 1)
            h = area(ax,x_fill,ps_fill,'EdgeColor','none','FaceAlpha',alpha,'FaceColor',color);

            if (~isgraphics(a))
                a = h;
            end
        end
    end

    if (~isgraphics(a))
        a = area(ax,x,NaN(size(ps)),'EdgeColor','none','FaceAlpha',alpha,'FaceColor',color);
    end

end