% Displays Comparison Measures using the canonical result and execution settings.
%
% [INPUT]
% result = A previously validated canonical Comparison result.
% dataset = The canonical dataset used for execution.
% settings = The Comparison configuration section.
% smoothing_window = The configured smoothing window for plotted series.
% plotter = A function handle that safely generates, saves and closes one plot.

function analyze_comparison_result(result,dataset,settings,smoothing_window,plotter)

    ds = result;
    ds.MData = result.StandardizedMeasures;
    ds.MLabels = cellstr(result.MeasureLabels(:));
    [ds.MT,ds.MN] = size(ds.MData);
    dates = dataset.Dates(result.ObservationIndices);
    ds.MDatesNum = datenum(dates); %#ok<DATNM>
    ds.MMonthlyTicks = numel(unique(year(dates))) <= 3;
    ds.MDummy = [];
    ds.CrisesType = '';

    if (isfield(dataset,'Crises'))
        crises = dataset.Crises;
        ds.MDummy = zeros(numel(dates),1);

        for i = 1:numel(crises.StartDates)
            ds.MDummy(dates >= crises.StartDates(i) & dates <= crises.EndDates(i)) = 1;
        end

        if (crises.Type == "events")
            ds.CrisesType = 'E';
        else
            ds.CrisesType = 'R';
        end
    end

    [~,ds.SC] = get_comparison_methods(dataset,settings,result.ObservationIndices);
    ds.SM = cellstr(result.ScoreMethods);
    ds.LagMax = settings.MaxLag;
    ds.LagSel = char(upper(settings.LagSelection));
    ds.GCA = settings.GrangerSignificance;
    ds.LMA = settings.AdjustedMcFaddenR2;
    ds.PPSK = settings.PredictivePowerFolds;
    ds.PDT = 'GG';

    if (settings.PriceDiscoveryMetric == "hasbrouck")
        ds.PDT = 'H';
    end

    plotter(@(id)plot_measures(ds,id,smoothing_window));
    plotter(@(id)plot_similarity(ds,'Distance Correlation',id));
    plotter(@(id)plot_similarity(ds,'RMS Similarity',id));

    for i = 1:numel(ds.SM)
        switch ds.SM{i}
            case 'GC'
                plotter(@(id)plot_scores_gc(ds,id));
            case 'LM'
                plotter(@(id)plot_scores_lm(ds,id));
            case 'PPS'
                plotter(@(id)plot_scores_pps(ds,id));
            case 'PD'
                plotter(@(id)plot_scores_pd(ds,id));
        end
    end

    if (numel(ds.SM) > 1)
        plotter(@(id)plot_scores_overall(ds,id));
    end

end

function plot_measures(ds,id,smoothing_window)

    ct = ds.CrisesType;

    mn = ds.MN;
    mt = ds.MT;
    mdn = ds.MDatesNum;
    mmt = ds.MMonthlyTicks;

    ts = smooth_data(ds.MData,smoothing_window);
    ts_limits = plot_limits(ts,0.1);

    if (~isempty(ds.MDummy))
        if (strcmp(ct,'E'))
            c1 = ds.MDatesNum(logical(ds.MDummy));
            c2 = ts_limits;
        else
            c1 = ds.MDummy .* ts_limits(2);
            c1(c1 == 0) = NaN;
            c2 = ts_limits(1);
        end
    else
        ct = '';
        c1 = [];
        c2 = [];
    end

    data = [repmat({mdn},1,mn); mat2cell(ts,mt,ones(1,mn))];

    sequence_titles = ds.MLabels.';

    plots_title = repmat({' '},1,mn);

    x_limits = [mdn(1) mdn(end)];
    y_limits = ts_limits;

    core = struct();

    core.N = mn;
    core.Data = data;
    core.Function = @(subs,data)plot_function(subs,data,ct,c1,c2);

    core.OuterTitle = 'Measures Comparison > Measures';
    core.InnerTitle = 'Measures Time Series';
    core.SequenceTitles = sequence_titles;

    core.PlotsAllocation = [1 1];
    core.PlotsSpan = {1};
    core.PlotsTitle = plots_title;

    core.XDates = {mmt};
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

    function plot_function(subs,data,ct,c1,c2)

        x = data{1};
        y = data{2};

        sub_1 = subs(1);

        if (isempty(ct))
            plot(sub_1,x,y,'Color',[0.000 0.447 0.741]);
        else
            if (strcmp(ct,'E'))
                plot(sub_1,x,y,'Color',[0.000 0.447 0.741]);

                hold(sub_1,'on');
                    for i = 1:numel(c1)
                        line(sub_1,ones(2,1) .* c1(i),[c2(1) c2(2)],'Color',[1.000 0.400 0.400]);
                    end
                hold(sub_1,'off');
            else
                area(sub_1,x,c1,c2,'EdgeColor','none','FaceAlpha',0.4,'FaceColor',[0.850 0.325 0.098]);

                hold(sub_1,'on');
                    plot(sub_1,x,y,'Color',[0.000 0.447 0.741]);
                hold(sub_1,'off');
            end
        end

    end

end

function plot_similarity(ds,target,id)

    labels = ds.MLabels;
    n = numel(labels);
    seq = 1:n;
    off = seq + 0.5;

    m = ds.(strrep(target,' ',''));

    s = m;
    s(s <= 0.5) = 0;
    s(s > 0.5) = 1;
    s(logical(eye(n))) = 0.5;

    [s_x,s_y] = meshgrid(seq,seq);
    s_x = s_x(:) + 0.5;
    s_y = s_y(:) + 0.5;
    s_text = cellstr(num2str(m(:),'%.2f'));

    f = figure('Name',['Measures Comparison > ' target],'Units','normalized','Position',[100 100 0.85 0.85],'Tag',id);

    pcolor([s zeros(n,1); zeros(1,n+1)]);
    colormap([1 1 1; 0.65 0.65 0.65; 0.749 0.862 0.933]);

    if (n <= 10)
        axis('image');
    end

    text(s_x,s_y,s_text,'FontSize',9,'HorizontalAlignment','center');

    ax = gca();
    set(ax,'FontWeight','bold','TickLength',[0 0]);
    set(ax,'XAxisLocation','bottom','XTick',off,'XTickLabels',labels,'XTickLabelRotation',45);
    set(ax,'YDir','reverse','YTick',off,'YTickLabels',labels,'YTickLabelRotation',45);

    figure_title(f,target);

    maximize_figure(f);

end

function plot_scores_gc(ds,id)

    mn = ds.MN;
    seq = 1:mn;
    off = seq + 0.5;

    [seq_x,seq_y] = meshgrid(seq,seq);
    seq_x = seq_x(:) + 0.5;
    seq_y = seq_y(:) + 0.5;
    seq_diag = seq_x == seq_y;

    [scores,order] = sort(ds.GCScores);
    labels = ds.MLabels(order);

    data_labels = ds.MLabels;
    data = ds.GCData;

    f = figure('Name','Measures Comparison > Granger-causality','Units','normalized','Position',[100 100 0.85 0.85],'Tag',id);

    sub_1 = subplot(1,2,1);
    bar(sub_1,seq,scores,'FaceColor',[0.749 0.862 0.933]);
    set(sub_1,'XLim',[0 (mn + 1)],'XTick',seq,'XTickLabel',labels,'XTickLabelRotation',90);
    set(sub_1,'YGrid','on','YLim',[0 100]);
    title('Scores');

    sub_2 = subplot(1,2,2);
    s = scatter(seq_x,seq_y,1000,[0.749 0.862 0.933],'.','MarkerFaceColor','none');
    hold on;
        cdata = s.CData;
        cdata = repmat(cdata(1,:),numel(seq_x),1);
        cdata(seq_diag,:) = repmat([0.65 0.65 0.65],sum(seq_diag),1);
        s.CData = cdata;
    hold off;
    set(sub_2,'TickLength',[0 0]);
    set(sub_2,'XLim',[0.5 (mn + 1.5)],'XTick',off,'XTickLabels',ds.MLabels,'XTickLabelRotation',90);
    set(sub_2,'YDir','reverse','YLim',[0.5 (mn + 1.5)],'YTick',off,'YTickLabels',ds.MLabels,'YTickLabelRotation',0);
    set(sub_2,'Box','on','XGrid','on','YGrid','on');
    title('Data Browser');

    figure_title(f,['Granger-causality (A=' num2str(ds.GCA * 100) '%, LM=' num2str(ds.LagMax) ', LS=' ds.LagSel ')']);

    maximize_figure(f);

    dcm = datacursormode(f);
    set(dcm,'Enable','on','SnapToDataVertex','off','UpdateFcn',@(targ,evtd)create_tooltip(targ,evtd,s,data_labels,data));

    function tooltip = create_tooltip(~,evtd,element,data_labels,data)

        targ = get(evtd,'Target');

        if (targ ~= element)
            tooltip = [];
            return;
        end

        [i,j] = ind2sub(size(data),get(evtd,'DataIndex'));
        data_ij = data{i,j};

        if (isempty(data_ij))
            tooltip = '';
        else
            vs = [data_labels{min(i,j)} ' vs ' data_labels{max(i,j)}];
            tooltip = sprintf('%s\nF: %.4f | CV: %.4f\nRestricted Lag: %d\nUnrestricted Lag: %d',vs,data_ij.Stat,data_ij.CV,data_ij.LagR,data_ij.LagU);
        end

    end

end

function plot_scores_lm(ds,id)

    mn = ds.MN;
    seq = 1:mn;

    [scores,order] = sort(ds.LMScores);
    labels = ds.MLabels(order);
    mfr2 = ds.LMData(order);

    if (ds.LMA)
        lma_label = 'Y';
    else
        lma_label = 'N';
    end

    f = figure('Name','Measures Comparison > Logistic Model','Units','normalized','Position',[100 100 0.85 0.85],'Tag',id);

    b = bar(seq,scores,'FaceColor',[0.749 0.862 0.933]);
    t = title('Scores');
    set(t,'Units','normalized');
    t_position = get(t,'Position');
    set(t,'Position',[0.4783 t_position(2) t_position(3)]);

    ax = gca();
    set(ax,'XLim',[0 (mn + 1)],'XTick',seq,'XTickLabel',labels,'XTickLabelRotation',45);
    set(ax,'YGrid','on','YLim',[0 100]);

    figure_title(f,['Logistic Model (ADJ=' lma_label ')']);

    maximize_figure(f);

    dcm = datacursormode(f);
    set(dcm,'Enable','on','UpdateFcn',@(targ,evtd)create_tooltip(targ,evtd,mfr2));

    function tooltip = create_tooltip(~,evtd,mfr2)

        index = get(evtd,'DataIndex');
        tooltip = sprintf('MFR2: %.4f',mfr2(index));

    end

end

function plot_scores_pps(ds,id)

    mn = ds.MN;
    seq = 1:mn;

    [scores,order] = sort(ds.PPSScores);
    labels = ds.MLabels(order);
    pps = ds.PPSData(order);

    f = figure('Name','Measures Comparison > Predictive Power Score Model','Units','normalized','Position',[100 100 0.85 0.85],'Tag',id);

    b = bar(seq,scores,'FaceColor',[0.749 0.862 0.933]);
    t = title('Scores');
    set(t,'Units','normalized');
    t_position = get(t,'Position');
    set(t,'Position',[0.4783 t_position(2) t_position(3)]);

    ax = gca();
    set(ax,'XLim',[0 (mn + 1)],'XTick',seq,'XTickLabel',labels,'XTickLabelRotation',45);
    set(ax,'YGrid','on','YLim',[0 100]);

    figure_title(f,['Predictive Power Score Model (K=' num2str(ds.PPSK) ')']);

    maximize_figure(f);

    dcm = datacursormode(f);
    set(dcm,'Enable','on','UpdateFcn',@(targ,evtd)create_tooltip(targ,evtd,pps));

    function tooltip = create_tooltip(~,evtd,mfr2)

        index = get(evtd,'DataIndex');
        tooltip = sprintf('PPS: %.4f',mfr2(index));

    end

end

function plot_scores_pd(ds,id)

    mn = ds.MN;
    seq = 1:mn;
    off = seq + 0.5;

    [seq_x,seq_y] = meshgrid(seq,seq);
    seq_x = seq_x(:) + 0.5;
    seq_y = seq_y(:) + 0.5;
    seq_diag = seq_x == seq_y;

    [scores,order] = sort(ds.PDScores);
    labels = ds.MLabels(order);

    data_labels = ds.MLabels;
    data = ds.PDData;

    f = figure('Name','Measures Comparison > Price Discovery','Units','normalized','Position',[100 100 0.85 0.85],'Tag',id);

    sub_1 = subplot(1,2,1);
    bar(sub_1,seq,scores,'FaceColor',[0.749 0.862 0.933]);
    set(sub_1,'XLim',[0 (mn + 1)],'XTick',seq,'XTickLabel',labels,'XTickLabelRotation',90);
    set(sub_1,'YGrid','on','YLim',[0 100]);
    title('Scores');

    sub_2 = subplot(1,2,2);
    s = scatter(seq_x,seq_y,1000,[0.749 0.862 0.933],'.','MarkerFaceColor','none');
    hold on;
        cdata = s.CData;
        cdata = repmat(cdata(1,:),numel(seq_x),1);
        cdata(seq_diag,:) = repmat([0.65 0.65 0.65],sum(seq_diag),1);
        s.CData = cdata;
    hold off;
    set(sub_2,'TickLength',[0 0]);
    set(sub_2,'XLim',[0.5 (mn + 1.5)],'XTick',off,'XTickLabels',ds.MLabels,'XTickLabelRotation',90);
    set(sub_2,'YDir','reverse','YLim',[0.5 (mn + 1.5)],'YTick',off,'YTickLabels',ds.MLabels,'YTickLabelRotation',0);
    set(sub_2,'Box','on','XGrid','on','YGrid','on');
    title('Data Browser');

    figure_title(f,['Price Discovery (' ds.PDT ', LM=' num2str(ds.LagMax) ', LS=' ds.LagSel ')']);

    maximize_figure(f);

    dcm = datacursormode(f);
    set(dcm,'Enable','on','SnapToDataVertex','off','UpdateFcn',@(targ,evtd)create_tooltip(targ,evtd,s,data_labels,data));

    function tooltip = create_tooltip(~,evtd,element,data_labels,data)

        targ = get(evtd,'Target');

        if (targ ~= element)
            tooltip = [];
            return;
        end

        [i,j] = ind2sub(size(data),get(evtd,'DataIndex'));
        data_ij = data{i,j};

        if (isempty(data_ij))
            tooltip = '';
        else
            vs = [data_labels{min(i,j)} ' vs ' data_labels{max(i,j)}];
            tooltip = sprintf('%s\nM1: %f\nM2: %f\nLag: %d',vs,data_ij.M1,data_ij.M2,data_ij.Lag);
        end

    end

end

function plot_scores_overall(ds,id)

    mn = ds.MN;
    seq = 1:mn;

    [scores,order] = sort(ds.OverallScores);
    labels = ds.MLabels(order);

    sm_len = numel(ds.SM);
    sm_scores = zeros(sm_len,mn);

    ctitles = cell(sm_len,1);

    for i = 1:sm_len
        ctitles{i} = [ds.SM{i} '=' num2str(ds.SC(i))];
        sm_scores(i,:) = ds.([ds.SM{i} 'Scores']);
    end

    sm_scores = sm_scores(:,order);

    ctooltips = cell(mn,1);

    for i = 1:mn
        ctooltip = cell(sm_len,1);

        for j = 1:sm_len
            ctooltip{j} = [ds.SM{j} ': ' sprintf('%.2f',sm_scores(j,i))];
        end

        ctooltips{i} = strjoin(ctooltip,newline);
    end

    f = figure('Name','Measures Comparison > Overall Scores','Units','normalized','Position',[100 100 0.85 0.85],'Tag',id);

    b = bar(seq,scores,'FaceColor',[0.749 0.862 0.933]);
    t = title(['Score Coefficients: ' strjoin(ctitles,' | ')]);
    set(t,'Units','normalized');
    t_position = get(t,'Position');
    set(t,'Position',[0.4783 t_position(2) t_position(3)]);

    ax = gca();
    set(ax,'XLim',[0 (mn + 1)],'XTick',seq,'XTickLabel',labels,'XTickLabelRotation',45);
    set(ax,'YGrid','on','YLim',[0 100]);

    figure_title(f,'Overall Scores');

    maximize_figure(f);

    dcm = datacursormode(f);
    set(dcm,'Enable','on','UpdateFcn',@(targ,evtd)create_tooltip(targ,evtd,ctooltips));

    function tooltip = create_tooltip(~,evtd,ctooltips)

        index = get(evtd,'DataIndex');
        tooltip = ctooltips{index};

    end

end
