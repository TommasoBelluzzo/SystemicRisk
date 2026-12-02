% Displays Regime Switching Measures using the original dataset and execution settings.
%
% [INPUT]
% result = A previously validated canonical Regime Switching result.
% dataset = The canonical dataset used for execution.
% settings = The archived Regime Switching configuration section.
% plotter = A function handle that safely generates, saves and closes one plot.
% smoothing_window = The configured smoothing window for plotted series.
%
% [NOTES]
% Model labels and firm names are reconstructed from the archived inputs.
% The legacy display format and conditional dispersion quantity are retained.

function analyze_regime_switching_result(result,dataset,settings,smoothing_window,plotter)

    ds = result;
    [ds.T,ds.N] = size(dataset.Returns);
    ds.DatesNum = datenum(dataset.Dates); %#ok<DATNM>
    ds.MonthlyTicks = numel(unique(year(dataset.Dates))) <= 3;
    ds.FirmNames = cellstr(dataset.FirmNames);
    ds.Returns = dataset.Returns;

    for k = ds.StateCounts
        plotter(@(id)plot_indicators(ds,k,id,smoothing_window));
        plotter(@(id)plot_sequence(ds,k,id,smoothing_window));
    end

end

function plot_indicators(ds,k,id,smoothing_window)

    model = sprintf('(%d States)',k);
    offset = find(ds.StateCounts == k,1,'first');
    ap = smooth_data(ds.AverageProbabilities(:,offset),smoothing_window);
    jp = smooth_data(ds.JointProbabilities(:,offset),smoothing_window);

    f = figure('Name',['Regime-Switching Measures > Indicators ' model],'Units','normalized','Position',[100 100 0.85 0.85],'Tag',id);

    sub_1 = subplot(2,1,1);
    plot(ds.DatesNum,ap);
    set(sub_1,'XLim',[ds.DatesNum(1) ds.DatesNum(end)]);
    set(sub_1,'YLim',[0 1]);
    set(sub_1,'YTick',0:0.1:1,'YTickLabels',arrayfun(@(x)sprintf('%.f%%',x),(0:0.1:1) .* 100,'UniformOutput',false));
    set(sub_1,'XGrid','on','YGrid','on');

    if (ds.MonthlyTicks)
        date_ticks(sub_1,'x','mm/yyyy','KeepLimits','KeepTicks');
    else
        date_ticks(sub_1,'x','yyyy','KeepLimits');
    end

    t1 = title(sub_1,'Average Probability of High Variance');
    set(t1,'Units','normalized');
    t1_position = get(t1,'Position');
    set(t1,'Position',[0.4783 t1_position(2) t1_position(3)]);

    sub_2 = subplot(2,1,2);
    plot(ds.DatesNum,jp);
    set(sub_2,'XLim',[ds.DatesNum(1) ds.DatesNum(end)],'XTickLabelRotation',45);
    if (any(isfinite(jp)) && max(jp,[],'omitnan') > 0)
        set(sub_2,'YLim',plot_limits(jp,0,0));
    else
        set(sub_2,'YLim',[0 1]);
    end
    set(sub_2,'YTickLabels',arrayfun(@(x)sprintf('%.f%%',x),get(sub_2,'YTick') .* 100,'UniformOutput',false));
    set(sub_2,'XGrid','on','YGrid','on');

    if (ds.MonthlyTicks)
        date_ticks(sub_2,'x','mm/yyyy','KeepLimits','KeepTicks');
    else
        date_ticks(sub_2,'x','yyyy','KeepLimits');
    end

    t2 = title(sub_2,'Joint Probability of High Variance');
    set(t2,'Units','normalized');
    t2_position = get(t2,'Position');
    set(t2,'Position',[0.4783 t2_position(2) t2_position(3)]);

    figure_title(f,['Indicators ' model]);

    maximize_figure(f);

end

function plot_sequence(ds,k,id,smoothing_window)

    n = ds.N;
    t = ds.T;
    dn = ds.DatesNum;
    mt = ds.MonthlyTicks;

    model = sprintf('%d States',k);

    if (k == 2)
        states = {'HV' 'LV'};
    elseif (k == 3)
        states = {'HV' 'MV' 'LV'};
    else
        states = {'HV' 'HVC' 'LVC' 'LV'};
    end

    offset = find(ds.StateCounts == k,1,'first');

    data_r = cell(1,n);

    for i = 1:n
        r_i = ds.Returns(:,i);

        r_i_m = mean(r_i,'omitnan');
        r_i_s = std(r_i,'omitnan');
        r_i((r_i < (r_i_m - (r_i_s * 3))) | (r_i > (r_i_m + (r_i_s * 3)))) = NaN;

        r_i_min = min(r_i,[],'omitnan');
        r_i_max = max(r_i,[],'omitnan');
        r_i = 0.25 + (0.5 .* ((r_i - r_i_min) ./ (r_i_max -r_i_min)));

        data_r{i} = r_i;
    end

    cs2_sd = smooth_data(cell2mat(ds.ConditionalVariances(offset,:)),smoothing_window);
    data_cs2 = mat2cell(cs2_sd,t,ones(1,n));

    data_tm = ds.TransitionMatrices(offset,:);

    for i = 1:n
        data_tm{i} = flipud(data_tm{i});
    end

    data_dur = ds.Durations(offset,:);

    for i = 1:n
        data_dur_i = data_dur{i};
        data_dur{i} = data_dur_i ./ sum(data_dur_i);
    end

    data_sprob = cell2mat(ds.SmoothedProbabilities(offset,:));

    if (k == 2)
        data_sprob_hv = mat2cell(smooth_data(data_sprob(:,1:2:n*2),smoothing_window),t,ones(1,n));
    elseif (k == 3)
        data_sprob_hv = mat2cell(smooth_data(data_sprob(:,1:3:n*3),smoothing_window),t,ones(1,n));
    else
        data_sprob_hv = mat2cell(smooth_data(data_sprob(:,1:4:n*4) + data_sprob(:,2:4:n*4),smoothing_window),t,ones(1,n));
    end

    data = [repmat({dn},1,n); data_r; data_cs2; data_tm; data_dur; data_sprob_hv];

    plots_title = [repmat({'Conditional Variance'},1,n); repmat({'Transition Matrix'},1,n); repmat({'Probability of High Variance'},1,n); repmat({'Relative Durations'},1,n)];

    x_limits_dur = [0 (k + 1)];
    x_limits_tm = [1 (k + 1)];
    x_limits_ts = [dn(1) dn(end)];

    x_tick_dur = 1:k;
    x_tick_tm = 1.5:(k+0.5);

    x_tick_labels_small = states;

    all_cs2 = reshape(cell2mat(data(3,:)),n*t,1);
    all_cs2(isnan(all_cs2)) = [];
    if (any(isfinite(all_cs2)) && any(all_cs2(isfinite(all_cs2)) ~= 0))
        y_limits_cs2 = plot_limits(all_cs2,0.1);
    else
        y_limits_cs2 = [0 1];
    end
    y_limits_pc = [0 1];
    y_limits_tm = [1 (k + 1)];

    y_ticks_pc = 0:0.1:1;
    y_ticks_tm = 1.5:(k+0.5);

    y_tick_labels_pc = @(x)sprintf('%.f%%',x .* 100);
    y_tick_labels_tm = fliplr(states);

    core = struct();

    core.N = n;
    core.Data = data;
    core.Function = @(subs,data)plot_function(subs,data,k);

    core.OuterTitle = ['Regime-Switching Measures > ' model ' Time Series'];
    core.InnerTitle = [model ' Time Series'];
    core.SequenceTitles = ds.FirmNames;

    core.PlotsAllocation = [2 7];
    core.PlotsSpan = {(1:5) (6:7) (8:12) (13:14)};
    core.PlotsTitle = plots_title;

    core.XDates = {mt [] mt []};
    core.XGrid = {true false true false};
    core.XLabel = {[] [] [] []};
    core.XLimits = {x_limits_ts x_limits_tm x_limits_ts x_limits_dur};
    core.XRotation = {45 [] 45 []};
    core.XTick = {[] x_tick_tm [] x_tick_dur};
    core.XTickLabels = {[] x_tick_labels_small [] x_tick_labels_small};

    core.YGrid = {true false true true};
    core.YLabel = {[] [] [] []};
    core.YLimits = {y_limits_cs2 y_limits_tm y_limits_pc y_limits_pc};
    core.YRotation = {[] [] [] []};
    core.YTick = {[] y_ticks_tm y_ticks_pc y_ticks_pc};
    core.YTickLabels = {[] y_tick_labels_tm y_tick_labels_pc y_tick_labels_pc};

    sequential_plot(core,id);

    function plot_function(subs,data,k)

        x = data{1};
        r = data{2};
        cs2 = data{3};
        tm = data{4};
        dur = data{5};
        sprob_hv = data{6};

        d = find(isnan(cs2),1,'first');

        if (isempty(d))
            xd = [];
        else
            xd = x(d) - 1;
        end

        tmn = tm;
        tmn(tmn >= 0.5) = 1;
        tmn((tmn > 0) & (tmn < 0.5)) = 0.5;

        tmv = tm(:);

        [tm_x,tm_y] = meshgrid(1:k,1:k);
        tm_x = tm_x(:) + 0.5;
        tm_y = tm_y(:) + 0.5;
        tm_txt = cellstr(num2str(round(tmv .* 100,2),'~%.2f%%'));

        for j = 1:k^2
            tmv_j = tmv(j);

            if ((tmv_j == 0) || (tmv_j == 1))
                tm_txt{j} = strrep(tm_txt{j},'~','');
            end
        end

        tmnv = tmn(:);

        if (all(tmnv == 0))
            tm_cmap = [0.65 0.65 0.65];
        elseif (all(tmnv == 0.5))
            tm_cmap = [1 1 1];
        elseif (all(tmnv == 1))
            tm_cmap = [0.749 0.862 0.933];
        else
            tm_cmap = [0.65 0.65 0.65; 1 1 1; 0.749 0.862 0.933];
        end

        sub_1 = subs(1);
        plot(sub_1,x,cs2,'Color',[0.000 0.447 0.741]);

        if (~isempty(xd))
            hold(sub_1,'on');
                plot(sub_1,[xd xd],get(sub_1,'YLim'),'Color',[1.000 0.400 0.400]);
            hold(sub_1,'off');
        end

        sub_2 = subs(2);
        pcolor(sub_2,[tmn zeros(k,1); zeros(1,k+1)]);
        colormap(sub_2,tm_cmap);
        text(sub_2,tm_x,tm_y,tm_txt,'FontSize',9 + 4 - k,'HorizontalAlignment','center');

        sub_3 = subs(3);
        plot(sub_3,x,r,'Color',[0.650 0.650 0.650])
        hold(sub_3,'on');
            area(sub_3,x,sprob_hv,'EdgeColor',[0.000 0.447 0.741],'FaceAlpha',0.5,'FaceColor',[0.749 0.862 0.933]);
        hold(sub_3,'off');

        if (~isempty(xd))
            hold(sub_3,'on');
                plot(sub_3,[xd xd],get(sub_3,'YLim'),'Color',[1.000 0.400 0.400]);
            hold(sub_3,'off');
        end

        sub_4 = subs(4);
        bar(sub_4,1:k,dur,'FaceColor',[0.749 0.862 0.933]);

    end

end
