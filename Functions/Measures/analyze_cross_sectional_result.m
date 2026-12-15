% Displays Cross Sectional Measures using the original dataset and execution settings.
%
% [INPUT]
% result = A previously validated canonical Cross Sectional result.
% dataset = The canonical dataset used for execution.
% settings = The archived Cross Sectional configuration section.
% plotter = A function handle that safely generates, saves and closes one plot.
% smoothing_window = The configured smoothing window for plotted series.

function analyze_cross_sectional_result(result,dataset,settings,smoothing_window,plotter)

    ds = result;
    [ds.T,ds.N] = size(dataset.Returns);
    ds.Dates = dataset.Dates;
    ds.MonthlyTicks = numel(unique(year(dataset.Dates))) <= 3;
    ds.FirmNames = cellstr(dataset.FirmNames);
    ds.K = settings.ConfidenceLevel;
    ds.CAR = settings.CapitalAdequacyRatio;
    ds.D = settings.MarketDecline;
    ds.HasStateVariables = isfield(dataset,'StateVariables');

    k_all_label = [' (K=' num2str(ds.K * 100) '%)'];
    ses_label = [' (CAR=' num2str(ds.CAR * 100) '%)'];
    srisk_label = [' (D=' num2str(ds.D * 100) '%, CAR=' num2str(ds.CAR * 100) '%)'];
    ds.LabelsMeasuresSimple = {'Beta' 'VaR' 'ES' 'CAViaR' 'CoVaR' 'Delta CoVaR' 'MES' 'SES' 'SRISK'};
    ds.LabelsMeasures = {'Beta' ['VaR' k_all_label] ['ES' k_all_label] ['CAViaR' k_all_label] ['CoVaR' k_all_label] ['Delta CoVaR' k_all_label] ['MES' k_all_label] ['SES' ses_label] ['SRISK' srisk_label]};
    ds.Averages = NaN(ds.T,numel(ds.LabelsMeasuresSimple));

    for i = 1:numel(ds.LabelsMeasuresSimple)
        field = strrep(ds.LabelsMeasuresSimple{i},' ','');
        ds.Averages(:,i) = result.(['Average' field]);
    end

    plotter(@(id)plot_sequence_other(ds,'Beta',id,smoothing_window));
    plotter(@(id)plot_sequence_other(ds,'VaR',id,smoothing_window));
    plotter(@(id)plot_sequence_other(ds,'ES',id,smoothing_window));
    plotter(@(id)plot_sequence_caviar(ds,id,smoothing_window));
    plotter(@(id)plot_sequence_other(ds,'CoVaR',id,smoothing_window));
    plotter(@(id)plot_sequence_other(ds,'Delta CoVaR',id,smoothing_window));
    plotter(@(id)plot_sequence_other(ds,'MES',id,smoothing_window));
    plotter(@(id)plot_sequence_other(ds,'SES',id,smoothing_window));
    plotter(@(id)plot_sequence_other(ds,'SRISK',id,smoothing_window));
    plotter(@(id)plot_idiosyncratic_averages(ds,id,smoothing_window));
    plotter(@(id)plot_systemic_averages(ds,id,smoothing_window));
    plotter(@(id)plot_correlations(ds,id));
    plotter(@(id)plot_rankings(ds,id));

end

function [ax,big_ax] = gplotmatrix_stable(f,x,labels)

    n = size(x,2);

    clf(f);
    big_ax = newplot();
    hold_state = ishold();

    set(big_ax,'Color','none','Parent',f,'Visible','off');

    position = get(big_ax,'Position');
    width = position(3) / n;
    height = position(4) / n;
    position(1:2) = position(1:2) + (0.02 .* [width height]);

    [m,~,k] = size(x);

    x_min = min(x,[],1,'omitnan');
    x_max = max(x,[],1,'omitnan');

    for i = 1:n
        if (~isfinite(x_min(i)) || ~isfinite(x_max(i)))
            x_min(i) = 0;
            x_max(i) = 1;
        elseif (x_min(i) == x_max(i))
            delta = max(1,abs(x_min(i))) * 0.01;
            x_min(i) = x_min(i) - delta;
            x_max(i) = x_max(i) + delta;
        end
    end
    x_limits = repmat(cat(3,x_min,x_max),[n 1 1]);
    y_limits = repmat(cat(3,x_min.',x_max.'),[1 n 1]);

    for i = n:-1:1
        for j = 1:1:n
            ax_position = [(position(1) + (j - 1) * width) (position(2) + (n - i) * height) (width * 0.98) (height * 0.98)];
            ax1(i,j) = axes('Box','on','Parent',f,'Position',ax_position,'Visible','on');

            if (i == j)
                ax2(j) = axes('Parent',f,'Position',ax_position);
                histogram(reshape(x(:,i,:),[m k]),'BinMethod','scott','DisplayStyle','bar','FaceColor',[0.678 0.922 1],'Normalization','pdf');
                set(ax2(j),'YAxisLocation','right','XGrid','off','XTick',[],'XTickLabel','');
                set(ax2(j),'YGrid','off','YLim',get(ax2(j),'YLim') .* [1 1.05],'YTick',[],'YTickLabel','');
                set(ax2(j),'Visible','off');
                axis(ax2(j),'tight');
                x_limits(i,j,:) = get(ax2(j),'XLim');      
            else
                scatter(ax1(i,j),reshape(x(:,j,:),[m k]),reshape(x(:,i,:),[m k]),4,[0 0 1],'o');
                axis(ax1(i,j),'tight');
                x_limits(i,j,:) = get(ax1(i,j),'XLim');
                y_limits(i,j,:) = get(ax1(i,j),'YLim');
            end

            set(ax1(i,j),'XGrid','off','XLimMode','auto','YGrid','off','YLimMode','auto');
        end
    end

    x_limits_min = min(x_limits(:,:,1),[],1);
    x_limits_max = max(x_limits(:,:,2),[],1);

    y_limits_min = min(y_limits(:,:,1),[],2);
    y_limits_max = max(y_limits(:,:,2),[],2);

    for i = 1:n
        set(ax1(i,1),'YLim',[y_limits_min(i,1) y_limits_max(i,1)]);
        dy = diff(get(ax1(i,1),'YLim')) * 0.05;
        set(ax1(i,:),'YLim',[(y_limits_min(i,1)-dy) y_limits_max(i,1)+dy]);

        set(ax1(1,i),'XLim',[x_limits_min(1,i) x_limits_max(1,i)])
        dx = diff(get(ax1(1,i),'XLim')) * 0.05;
        set(ax1(:,i),'XLim',[(x_limits_min(1,i) - dx) (x_limits_max(1,i) + dx)])
        set(ax2(i),'XLim',[(x_limits_min(1,i) - dx) (x_limits_max(1,i) + dx)])
    end

    for i = 1:n
        set(get(ax1(i,1),'YLabel'),'String',labels{i});
        set(get(ax1(n,i),'XLabel'),'String',labels{i});
    end

    set(ax1(1:n-1,:),'XTickLabel','');
    set(ax1(:,2:n),'YTickLabel','');

    set(f,'CurrentAxes',big_ax);
    set([get(big_ax,'Title'); get(big_ax,'XLabel'); get(big_ax,'YLabel')],'String','','Visible','on');

    if (~hold_state)
        set(f,'NextPlot','replace')
    end

    for i = 1:n
        hz = zoom();

        linkprop(ax1(i,:),{'YLim' 'YScale'});
        linkprop(ax1(:,i),{'XLim' 'XScale'});

        setAxesZoomMotion(hz,ax2(i),'horizontal');        
    end

    set(ax1(:,1),'YTickLabelMode','auto');
    set(ax1(n,:),'XTickLabelMode','auto');

    ax = [ax1; ax2(:).'];

end

function plot_idiosyncratic_averages(ds,id,smoothing_window)

    averages = ds.Averages(:,1:3);
    beta = averages(:,1);
    others = averages(:,2:3);

    y_limits_beta = plot_limits(beta,0.1,0);
    y_limits_others = plot_limits(others,0.1);

    f = figure('Name','cross_sectional_idiosyncratic_averages','Units','normalized','Position',[100 100 0.85 0.85],'Tag',id);

    sub_1 = subplot(2,2,[1 3]);
    plot(sub_1,ds.Dates,smooth_data(beta,smoothing_window),'Color',[0.000 0.447 0.741]);
    set(sub_1,'YLim',y_limits_beta);
    title(sub_1,ds.LabelsMeasures{1});

    sub_2 = subplot(2,2,2);
    plot(sub_2,ds.Dates,smooth_data(averages(:,2),smoothing_window),'Color',[0.000 0.447 0.741]);
    set(sub_2,'YLim',y_limits_others);
    title(sub_2,ds.LabelsMeasures{2});

    sub_3 = subplot(2,2,4);
    plot(sub_3,ds.Dates,smooth_data(averages(:,3),smoothing_window),'Color',[0.000 0.447 0.741]);
    set(sub_3,'YLim',y_limits_others,'YTick',get(sub_2,'YTick'),'YTickLabel',get(sub_2,'YTickLabel'),'YTickLabelMode',get(sub_2,'YTickLabelMode'),'YTickMode',get(sub_2,'YTickMode'));
    title(sub_3,ds.LabelsMeasures{3});

    set([sub_1 sub_2 sub_3],'XLim',[ds.Dates(1) ds.Dates(end)],'XTickLabelRotation',45);
    set([sub_1 sub_2 sub_3],'XGrid','on','YGrid','on');

    date_ticks([sub_1 sub_2 sub_3],ds.MonthlyTicks);

    figure_title(f,'Idiosyncratic Averages');

    maximize_figure(f);

end

function plot_systemic_averages(ds,id,smoothing_window)

    y_limits = zeros(6,2);

    averages_quantile = ds.Averages(:,4:7);
    y_limits(1:4,:) = repmat(plot_limits(averages_quantile,0.1),4,1);

    averages_volume = ds.Averages(:,8:9);
    y_limits(5:6,:) = repmat(plot_limits(averages_volume,0.1),2,1);

    subplot_offsets = [1; 3; 5; 2; 4; 6];

    f = figure('Name','cross_sectional_systemic_averages','Units','normalized','Position',[100 100 0.85 0.85],'Tag',id);

    subs = gobjects(6,1);

    for i = 1:6
        sub = subplot(3,2,subplot_offsets(i));
        plot(sub,ds.Dates,smooth_data(ds.Averages(:,i+3),smoothing_window),'Color',[0.000 0.447 0.741]);
        set(sub,'YLim',y_limits(i,:));
        title(sub,ds.LabelsMeasures{i+3});

        if (i == 5 || (i == 2 && ds.HasStateVariables))
            boundary = ds.Dates(1) + (ds.Dates(2) - ds.Dates(1)) / 2;
            plot_availability_boundary(sub,boundary);
        end

        subs(i) = sub;
    end

    set(subs,'XLim',[ds.Dates(1) ds.Dates(end)],'XTickLabelRotation',45);
    set(subs,'XGrid','on','YGrid','on');

    date_ticks(subs,ds.MonthlyTicks);

    y_ticks = get(subs(1),'YTick');
    y_tick_labels = arrayfun(@(x)sprintf('%.2f',x),y_ticks,'UniformOutput',false);
    set(subs(1:4),'YTick',y_ticks,'YTickLabel',y_tick_labels);

    y_ticks = get(subs(5),'YTick');
    y_tick_labels = arrayfun(@(x)sprintf('%.0f',x),y_ticks,'UniformOutput',false);
    set(subs(5:6),'YTick',y_ticks,'YTickLabel',y_tick_labels);

    figure_title(f,'Systemic Averages');

    maximize_figure(f);

end

function plot_correlations(ds,id)

    averages = ds.Averages(all(isfinite(ds.Averages),2),:);

    f = figure('Name','cross_sectional_correlation_matrix','Units','normalized','Tag',id);

    if (size(averages,1) < 2)
        annotation('TextBox',[0 0 1 1],'String','Insufficient complete observations for correlation analysis.','EdgeColor','none','FontName','Helvetica','FontSize',14,'HorizontalAlignment','center');
        maximize_figure(f);
        return;
    end

    mu = mean(averages,1);
    sigma = std(averages,1);
    sigma(sigma == 0) = NaN;

    [rho,pval] = corr(averages);

    z = averages - mu;
    z = z ./ sigma;
    z = z(isfinite(z));
    z_limits = [NaN NaN];

    if (~isempty(z))
        z_limits = [min(z) max(z)];
    end

    n = numel(ds.LabelsMeasures);

    [ax,big_ax] = gplotmatrix_stable(f,averages,ds.LabelsMeasuresSimple);

    x_labels = get(ax,'XLabel');
    y_labels = get(ax,'YLabel');
    set([x_labels{:}; y_labels{:}],'FontWeight','bold');

    x_labels_grey = cellfun(@(x)x.String,x_labels,'UniformOutput',false);
    x_labels_grey_indices = ismember(x_labels_grey,ds.LabelsMeasuresSimple(1:3));
    y_labels_grey = cellfun(@(x)x.String,y_labels,'UniformOutput',false);
    y_labels_grey_indices = ismember(y_labels_grey,ds.LabelsMeasuresSimple(1:3));
    set([x_labels{x_labels_grey_indices}; y_labels{y_labels_grey_indices}],'Color',[0.500 0.500 0.500]);

    for i = 1:n
        for j = 1:n
            ax_ij = ax(i,j);

            z_limits_current = 1.1 .* z_limits;
            x_limits = mu(j) + (z_limits_current * sigma(j));
            y_limits = mu(i) + (z_limits_current * sigma(i));

            set(get(big_ax,'Parent'),'CurrentAxes',ax_ij);
            if (all(isfinite(x_limits)) && x_limits(2) > x_limits(1))
                set(ax_ij,'XLim',x_limits);
            end

            if (all(isfinite(y_limits)) && y_limits(2) > y_limits(1))
                set(ax_ij,'YLim',y_limits);
            end

            set(ax_ij,'XTick',[],'YTick',[]);
            axis(ax_ij,'normal');

            if (i ~= j)
                if (isfinite(rho(i,j)))
                    line = lsline();
                    set(line,'Color','r');
                end

                if (pval(i,j) < 0.05)
                    color = 'r';
                else
                    color = 'k';
                end

                annotation('TextBox',get(ax_ij,'Position'),'String',num2str(rho(i,j),'%.2f'),'Color',color,'EdgeColor','none','FontWeight','Bold');
            end
        end
    end

    annotation('TextBox',[0 0 1 1],'String','Correlation Matrix','EdgeColor','none','FontName','Helvetica','FontSize',14,'HorizontalAlignment','center');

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
    rc(rc < 0.75) = 0;
    rc(rc >= 0.75) = 1;
    rc(logical(eye(n))) = 0.5;

    [rc_x,rc_y] = meshgrid(seq,seq);
    rc_x = rc_x(:) + 0.5;
    rc_y = rc_y(:) + 0.5;
    rc_text = cellstr(num2str(ds.RankingConcordance(:),'%.2f'));

    f = figure('Name','cross_sectional_rankings','Units','normalized','Position',[100 100 0.85 0.85],'Tag',id);

    sub_1 = subplot(1,2,1);
    bar(sub_1,seq,rs,'FaceColor',[0.749 0.862 0.933]);
    set(sub_1,'XTick',seq,'XTickLabel',rs_names,'XTickLabelRotation',45);
    set(sub_1,'Tag','SystemicRiskFormattedTickLabels','TickLabelInterpreter','tex');
    set(sub_1,'YLim',[0 1]);
    title(sub_1,'Ranking Stability');

    tl = get(sub_1,'XTickLabel');
    tl_new = cell(size(tl));

    for i = 1:length(tl)
        tl_i = tl{i};

        if (ismember(tl_i,labels(1:3)))
            tl_new{i} = ['\color[rgb]{0.5 0.5 0.5}\bf{' tl_i '}'];
        else
            tl_new{i} = ['\bf{' tl_i '}'];
        end
    end

    set(sub_1,'XTickLabel',tl_new);

    sub_2 = subplot(1,2,2);
    pcolor([rc zeros(n,1); zeros(1,n + 1)]);
    colormap([1 1 1; 0.65 0.65 0.65; 0.749 0.862 0.933]);
    clim(sub_2,[0 1]);
    axis('image');
    text(rc_x,rc_y,rc_text,'FontSize',9,'HorizontalAlignment','center');
    set(sub_2,'FontWeight','bold','TickLength',[0 0]);
    set(sub_2,'XAxisLocation','bottom','XTick',off,'XTickLabels',labels,'XTickLabelRotation',45);
    set(sub_2,'YDir','reverse','YTick',off,'YTickLabels',labels,'YTickLabelRotation',45);
    set(sub_2,'Tag','SystemicRiskFormattedTickLabels','TickLabelInterpreter','tex');
    title(sub_2,'Ranking Concordance');

    tl = get(sub_2,'XTickLabel');
    tl_new = cell(size(tl));

    for i = 1:length(tl)
        tl_i = tl{i};

        if (ismember(tl_i,labels(1:3)))
            tl_new{i} = ['\color[rgb]{0.5 0.5 0.5}\bf{' tl_i '}'];
        else
            tl_new{i} = ['\bf{' tl_i '}'];
        end
    end

    set(sub_2,'XTickLabel',tl_new);

    tl = get(sub_2,'YTickLabel');
    tl_new = cell(size(tl));

    for i = 1:length(tl)
        tl_i = tl{i};

        if (ismember(tl_i,labels(1:3)))
            tl_new{i} = ['\color[rgb]{0.5 0.5 0.5}\bf{' tl_i '} '];
        else
            tl_new{i} = ['\bf{' tl_i '} '];
        end
    end

    set(sub_2,'YTickLabel',tl_new);

    figure_title(f,'Rankings (Kendall''s W)');

    maximize_figure(f);

end

function plot_sequence_caviar(ds,id,smoothing_window)

    n = ds.N;
    t = ds.T;
    dates = ds.Dates;
    mt = ds.MonthlyTicks;

    ts = smooth_data(ds.CAViaR,smoothing_window);

    data = [repmat({dates},1,n); mat2cell(ts,t,ones(1,n)); repmat({1:200},1,n); ds.CAViaRIRFM.'; ds.CAViaRIRMF.'; num2cell(cellfun(@numel,ds.ObservationIndices).')];

    [~,index] = ismember('CAViaR',ds.LabelsMeasuresSimple);
    plots_title = cell(3,n);
    plots_title(1,:) = repmat(ds.LabelsMeasures(index),1,n);
    plots_title(2,:) = repmat({'Impulse Response - Firm on Market Shock'},1,n);
    plots_title(3,:) = repmat({'Impulse Response - Market on Firm Shock'},1,n);

    x_limits = {[dates(1) dates(end)] [1 200] [1 200]};
    y_limits = {plot_limits(ts,0.1) [] []};

    core = struct();

    core.N = n;
    core.Data = data;
    core.Function = @(subs,data)plot_function(subs,data);

    core.FigureName = 'cross_sectional_caviar_time_series';
    core.InnerTitle = 'CAViaR Time Series';
    core.SequenceTitles = ds.FirmNames;

    core.PlotsAllocation = [2 2];
    core.PlotsSpan = {[1 2] 3 4};
    core.PlotsTitle = plots_title;

    core.XDates = {mt [] []};
    core.XGrid = {true true true};
    core.XLabel = {[] [] []};
    core.XLimits = x_limits;
    core.XRotation = {45 [] []};
    core.XTick = {[] [] []};
    core.XTickLabels = {[] [] []};

    core.YGrid = {true true true};
    core.YLabel = {[] [] []};
    core.YLimits = y_limits;
    core.YRotation = {[] [] []};
    core.YTick = {[] [] []};
    core.YTickLabels = {[] [] []};

    sequential_plot(core,id);

    function plot_function(subs,data)

        x_caviar = data{1};
        caviar = data{2};

        x_ir = data{3};
        ir_fm = data{4};
        ir_mf = data{5};

        d = data{6};

        sub_1 = subs(1);
        plot(sub_1,x_caviar,caviar,'Color',[0.000 0.447 0.741]);

        if (d < t)
            boundary = x_caviar(d) + (x_caviar(d+1) - x_caviar(d)) / 2;
            plot_availability_boundary(sub_1,boundary);
        end

        sub_2 = subs(2);
        plot(sub_2,x_ir,ir_fm(:,1),'Color',[0.000 0.447 0.741]);
        hold(sub_2,'on');
            plot(sub_2,x_ir,ir_fm(:,2),'Color',[1.000 0.400 0.400],'LineStyle','--');
            plot(sub_2,x_ir,ir_fm(:,3),'Color',[1.000 0.400 0.400],'LineStyle','--');
        hold(sub_2,'off');

        sub_3 = subs(3);
        plot(sub_3,x_ir,ir_mf(:,1),'Color',[0.000 0.447 0.741]);
        hold(sub_3,'on');
            plot(sub_3,x_ir,ir_mf(:,2),'Color',[1.000 0.400 0.400],'LineStyle','--');
            plot(sub_3,x_ir,ir_mf(:,3),'Color',[1.000 0.400 0.400],'LineStyle','--');
        hold(sub_3,'off');

    end

end

function plot_sequence_other(ds,target,id,smoothing_window)

    n = ds.N;
    t = ds.T;
    dates = ds.Dates;
    mt = ds.MonthlyTicks;

    ts = smooth_data(ds.(strrep(target,' ','')),smoothing_window);

    data = [repmat({dates},1,n); mat2cell(ts,t,ones(1,n)); num2cell(cellfun(@numel,ds.ObservationIndices).')];

    [~,index] = ismember(target,ds.LabelsMeasuresSimple);
    plots_title = repmat(ds.LabelsMeasures(index),1,n);

    x_limits = [dates(1) dates(end)];
    y_limits = plot_limits(ts,0.1);

    core = struct();

    core.N = n;
    core.Data = data;
    core.Function = @(subs,data)plot_function(subs,data);

    core.FigureName = ['cross_sectional_' lower(strrep(target,' ','_')) '_time_series'];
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

    function plot_function(subs,data)

        x = data{1};
        y = data{2};

        d = data{3};

        sub_1 = subs(1);
        plot(sub_1,x,y,'Color',[0.000 0.447 0.741]);

        if (strcmp(target,'SES') || (strcmp(target,'CoVaR') && ds.HasStateVariables))
            boundary = x(1) + (x(2) - x(1)) / 2;
            plot_availability_boundary(sub_1,boundary);
        end

        if (d < t)
            boundary = x(d) + (x(d+1) - x(d)) / 2;
            plot_availability_boundary(sub_1,boundary);
        end

    end

end
