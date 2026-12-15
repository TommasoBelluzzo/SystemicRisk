% Displays Component Measures using the original dataset and execution settings.
%
% [INPUT]
% result = A previously validated canonical Component result.
% dataset = The canonical dataset used for execution.
% settings = The archived Component configuration section.
% plotter = A function handle that safely generates, saves and closes one plot.
% smoothing_window = The configured smoothing window for plotted series.

function analyze_component_result(result,dataset,settings,smoothing_window,plotter)

    ds = result;
    [ds.T,ds.N] = size(dataset.Returns);
    ds.Dates = dataset.Dates;
    ds.MonthlyTicks = numel(unique(year(dataset.Dates))) <= 3;
    ds.BW = settings.WindowLength;
    ds.K = settings.CATFINConfidenceLevel;
    ds.F = settings.AbsorptionFraction;
    ds.Q = settings.SurpriseQuantile;
    ds.Indicators = [result.AbsorptionRatio result.CATFIN result.CorrelationSurprise result.TurbulenceIndex];
    ds.LabelsCATFINVaRs = {['NP (G=' num2str(settings.CATFINDecayFactor) ')'] ...
        ['GPD (U=' num2str(settings.CATFINGPDThreshold) ')'] 'GEV' 'SGED'};
    ds.PCAExplainedSums = NaN(ds.T,4);

    for i = 1:ds.T
        explained = result.PCAExplained{i};

        if (~isempty(explained))
            ds.PCAExplainedSums(i,:) = fliplr([cumsum([explained(1) explained(2) explained(3)]) 100]);
        end
    end

    plotter(@(id)plot_catfin(ds,id,smoothing_window));
    plotter(@(id)plot_indicators_other(ds,id,smoothing_window));
    plotter(@(id)plot_pca(ds,id));

end

function plot_catfin(ds,id,smoothing_window)

    r = max(0,-ds.CATFINReturns);
    y_limits = plot_limits([-ds.CATFINVaRs r],0.1,0);

    cf = smooth_data(ds.Indicators(:,2),smoothing_window);
    cf_label = ['CATFIN (K=' num2str(ds.K * 100) '%, PCA.EV=' sprintf('%.2f%%',ds.CATFINFirstExplained) ')'];

    f = figure('Name','component_catfin','Units','normalized','Position',[100 100 0.85 0.85],'Tag',id);

    subs = gobjects(5,1);

    sub_1 = subplot(2,4,[1 4]);
    plot(sub_1,ds.Dates,cf,'Color',[0.000 0.447 0.741]);
    set(sub_1,'XGrid','on','YGrid','on');
    t1 = title(sub_1,cf_label);
    set(t1,'Units','normalized');
    t1_position = get(t1,'Position');
    set(t1,'Position',[0.4783 t1_position(2) t1_position(3)]);

    subs(1) = sub_1;

    coefficients = NaN(1,4);
    coefficients(ds.CATFINPCAIndices) = ds.CATFINFirstCoefficients;

    for i = 1:4
        sub = subplot(2,4,i + 4);
        plot(sub,ds.Dates,r,'Color',[0.000 0.447 0.741]);
        hold on;
            plot(sub,ds.Dates,smooth_data(ds.CATFINVaRs(:,i),5),'Color',[1.000 0.400 0.400],'LineWidth',1.5);
        hold off;
        set(sub,'YLim',y_limits);

        label = ds.LabelsCATFINVaRs{i};

        if (regexp(label,'^[^(]+\([^)]+\)$'))
            title(sub,strrep(strrep(ds.LabelsCATFINVaRs{i},'(','Var ('),')',[ ', PCA.C=' sprintf('%.4f',coefficients(i)) ')']));
        else
            title(sub,[ds.LabelsCATFINVaRs{i} ' VaR (PCA.C=' sprintf('%.4f',coefficients(i)) ')']);
        end

        subs(i+1) = sub;
    end

    set(subs,'XLim',[ds.Dates(1) ds.Dates(end)],'XTickLabelRotation',45);

    available = [ds.Indicators(:,2) ds.CATFINVaRs];

    for i = 1:numel(subs)
        w = find(isfinite(available(:,i)),1,'first');

        if (~isempty(w) && w > 1)
            boundary = ds.Dates(w-1) + (ds.Dates(w) - ds.Dates(w-1)) / 2;
            plot_availability_boundary(subs(i),boundary);
        end
    end

    date_ticks(subs,ds.MonthlyTicks);

    figure_title(f,'CATFIN');

    maximize_figure(f);

end

function plot_indicators_other(ds,id,smoothing_window)

    alpha = 2 / (ds.BW + 1);

    ar = smooth_data(ds.Indicators(:,1),smoothing_window);
    ar_limit = fix(min(ar) * 10) / 10;

    ti = ds.Indicators(:,4);
    ti_ma = NaN(ds.T,1);
    k = find(isfinite(ti),1,'first');

    if (~isempty(k))
        ti_ma(k:end) = [ti(k); filter(alpha,[1 (alpha - 1)],ti(k+1:end),(1 - alpha) * ti(k))];
    end

    ti_th = NaN(ds.T,1);

    for i = 1:ds.T
        ti_th(i) = quantile(ti(max(1,i-ds.BW):min(ds.T,i+ds.BW)),ds.Q);
    end

    ti_math = ti_ma;
    ti_math(ti_ma <= ti_th) = NaN;

    cs = ds.Indicators(:,3);
    cs_ma = NaN(ds.T,1);
    k = find(isfinite(cs),1,'first');

    if (~isempty(k))
        cs_ma(k:end) = [cs(k); filter(alpha,[1 (alpha - 1)],cs(k+1:end),(1 - alpha) * cs(k))];
    end

    cs_th = NaN(ds.T,1);

    for i = 1:ds.T
        cs_th(i) = quantile(cs(max(1,i-ds.BW):min(ds.T,i+ds.BW)),ds.Q);
    end

    cs_math = cs_ma;
    cs_math(cs_ma <= cs_th) = NaN;

    f = figure('Name','component_other_indicators','Units','normalized','Position',[100 100 0.85 0.85],'Tag',id);

    sub_1 = subplot(2,2,[1 3]);
    plot(sub_1,ds.Dates,ar,'Color',[0.000 0.447 0.741]);
    set(sub_1,'XLim',[ds.Dates(1) ds.Dates(end)],'XTickLabelRotation',45);
    set(sub_1,'YLim',[ar_limit 1],'YTick',ar_limit:0.1:1,'YTickLabels',arrayfun(@(x)sprintf('%.f%%',x),(ar_limit:0.1:1) .* 100,'UniformOutput',false));
    set(sub_1,'XGrid','on','YGrid','on');
    t1 = title(sub_1,['Absorption Ratio (F=' num2str(ds.F * 100) '%)']);
    set(t1,'Units','normalized');
    t1_position = get(t1,'Position');
    set(t1,'Position',[0.4783 t1_position(2) t1_position(3)]);

    sub_2 = subplot(2,2,2);
    p2 = plot(sub_2,ds.Dates,ti,'Color',[0.65 0.65 0.65]);
    p2.Color(4) = 0.35;
    hold on;
        p21 = plot(sub_2,ds.Dates,ti_ma,'Color',[0.000 0.447 0.741],'LineWidth',1);
        p22 = plot(sub_2,ds.Dates,ti_math,'Color',[1.000 0.400 0.400],'LineWidth',1);
    hold off;
    set(sub_2,'XLim',[ds.Dates(1) ds.Dates(end)],'XTickLabelRotation',45);
    l = legend(sub_2,[p21 p22],'EWMA','Threshold Exceeded','Location','best','Orientation','horizontal');
    set(l,'Units','normalized');
    l_position = get(l,'Position');
    set(l,'Position',[0.6710 0.4895 l_position(3) l_position(4)]);
    t2 = title(sub_2,['Turbulence Index (Q=' num2str(ds.Q) ')']);
    set(t2,'Units','normalized');
    t2_position = get(t2,'Position');
    set(t2,'Position',[0.4783 t2_position(2) t2_position(3)]);

    sub_3 = subplot(2,2,4);
    p3 = plot(sub_3,ds.Dates,cs,'Color',[0.65 0.65 0.65]);
    p3.Color(4) = 0.35;
    hold on;
        plot(sub_3,ds.Dates,cs_ma,'Color',[0.000 0.447 0.741],'LineWidth',1);
        plot(sub_3,ds.Dates,cs_math,'Color',[1.000 0.400 0.400],'LineWidth',1);
    hold off;
    set(sub_3,'XLim',[ds.Dates(1) ds.Dates(end)],'XTickLabelRotation',45);
    t3 = title(sub_3,['Correlation Surprise (Q=' num2str(ds.Q) ')']);
    set(t3,'Units','normalized');
    t3_position = get(t3,'Position');
    set(t3,'Position',[0.4783 t3_position(2) t3_position(3)]);

    available = ds.Indicators(:,[1 4 3]);
    subs = [sub_1 sub_2 sub_3];

    for i = 1:numel(subs)
        w = find(isfinite(available(:,i)),1,'first');

        if (~isempty(w) && w > 1)
            boundary = ds.Dates(w-1) + (ds.Dates(w) - ds.Dates(w-1)) / 2;
            plot_availability_boundary(subs(i),boundary);
        end
    end

    date_ticks([sub_1 sub_2 sub_3],ds.MonthlyTicks);

    figure_title(f,'Other Indicators');

    maximize_figure(f);

end

function plot_pca(ds,id)

    coefficients = ds.PCACoefficientsOverall(:,1:3);
    [coefficients_rows,coefficients_columns] = size(coefficients);
    [~,indices] = max(abs(coefficients),[],1);
    coefficients_max_len = sqrt(max(sum(coefficients.^2,2)));
    coefficients_columns_sign = sign(coefficients(indices + (0:coefficients_rows:((coefficients_columns-1)*coefficients_rows))));
    coefficients = coefficients .* coefficients_columns_sign;

    scores = ds.PCAScoresOverall(:,1:3);
    scores_rows = size(scores,1);
    scores = (coefficients_max_len .* (scores ./ max(abs(scores(:))))) .* coefficients_columns_sign;

    area_begin = zeros(coefficients_rows,1);
    area_end = NaN(coefficients_rows,1);
    x_area = [area_begin coefficients(:,1) area_end].';
    y_area = [area_begin coefficients(:,2) area_end].';
    z_area = [area_begin coefficients(:,3) area_end].';

    area_end = NaN(scores_rows,1);
    x_points = [scores(:,1) area_end]';
    y_points = [scores(:,2) area_end]';
    z_points = [scores(:,3) area_end]';

    limits_high = 1.1 * max(abs(coefficients(:)));
    limits_low = -limits_high;

    y_ticks = 0:10:100;
    y_tick_labels = arrayfun(@(x)sprintf('%d%%',x),y_ticks,'UniformOutput',false);

    f = figure('Name','component_pca','Units','normalized','Tag',id);

    sub_1 = subplot(3,2,[1 3]);
    line(x_area(1:2,:),y_area(1:2,:),z_area(1:2,:),'Color',[0 0 1],'LineStyle','-','Marker','none');
    hold on;
        line(x_area(2:3,:),y_area(2:3,:),z_area(2:3,:),'Color',[0 0 1],'LineStyle','none','Marker','o','MarkerSize',4,'MarkerFaceColor',[0 0 1]);
        line(x_points,y_points,z_points,'Color',[1 0 0],'LineStyle','none','Marker','.');
        line([limits_low limits_high NaN 0 0 NaN 0 0],[0 0 NaN limits_low limits_high NaN 0 0],[0 0 NaN 0 0 NaN limits_low limits_high],'Color',[0.000 0.000 0.000]);
    hold off;
    view(sub_1,coefficients_columns);
    axis('tight');
    set(sub_1,'XGrid','on','YGrid','on','ZGrid','on');
    xlabel(sub_1,'PC 1');
    ylabel(sub_1,'PC 2');
    zlabel(sub_1,'PC 3');
    title('Coefficients & Scores');

    sub_2 = subplot(3,2,[2 4]);
    a1 = area(sub_2,ds.Dates,ds.PCAExplainedSums(:,1),'FaceColor',[0.7 0.7 0.7]);
    hold on;
        a2 = area(sub_2,ds.Dates,ds.PCAExplainedSums(:,2),'FaceColor','g');
        a3 = area(sub_2,ds.Dates,ds.PCAExplainedSums(:,3),'FaceColor','b');
        a4 = area(sub_2,ds.Dates,ds.PCAExplainedSums(:,4),'FaceColor','r');
    hold off;
    set([a1 a2 a3 a4],'EdgeColor','none');
    set(sub_2,'XLim',[ds.Dates(1) ds.Dates(end)],'XTick',[]);
    set(sub_2,'YLim',[y_ticks(1) y_ticks(end)],'YTick',y_ticks,'YTickLabel',y_tick_labels);
    legend(sub_2,sprintf('PC 4-%d',ds.N),'PC 3','PC 2','PC 1','Location','southeast');
    title('Explained Variance');

    if (~ds.MonthlyTicks)
        set(sub_2,'XTickMode','auto');
    end

    sub_3 = subplot(3,2,[5 6]);
    p = plot(sub_3,ds.Dates,ds.PCAScoresOverall(:,1:3) .* coefficients_columns_sign);
    set(p,{'Color'},{[1 0 0]; [0 0 1]; [0 1 0]});
    set(sub_3,'XLim',[ds.Dates(1) ds.Dates(end)],'XTickLabelRotation',45);
    set(sub_3,'XGrid','on','YGrid','on');
    l = legend(sub_3,'PC 1','PC 2','PC 3','Location','best','Orientation','horizontal');
    l.ItemHitFcn = str2func('@(~,event)set(event.Peer,''Visible'',~strcmp(event.Peer.Visible,''on''))');
    title(sub_3,'Scores Panel');

    w = find(~cellfun(@isempty,ds.PCAExplained),1,'first');

    if (~isempty(w) && w > 1)
        boundary = ds.Dates(w-1) + (ds.Dates(w) - ds.Dates(w-1)) / 2;
        plot_availability_boundary(sub_2,boundary);
    end

    date_ticks([sub_2 sub_3],ds.MonthlyTicks);

    figure_title(f,'Principal Component Analysis');

    maximize_figure(f);

    linkaxes([sub_2 sub_3],'x');
    xlim(sub_3,[ds.Dates(1) ds.Dates(end)]);

end