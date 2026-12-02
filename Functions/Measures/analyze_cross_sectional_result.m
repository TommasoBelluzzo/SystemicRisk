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
    ds.DatesNum = datenum(dataset.Dates); %#ok<DATNM>
    ds.MonthlyTicks = numel(unique(year(dataset.Dates))) <= 3;
    ds.FirmNames = cellstr(dataset.FirmNames);
    ds.K = settings.ConfidenceLevel;
    ds.CAR = settings.CapitalAdequacyRatio;
    ds.D = settings.MarketDecline;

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

    for i = 1:n
        for j = 1:n
            set(ax1(i,j),'Tag',sprintf('SystemicRiskScatterAxes%d_%d',i,j));
        end
    end

    set(f,'CreateFcn',{@configure_scatter_pan,n});
    configure_scatter_pan(f,[],n);

    ax = [ax1; ax2(:).'];

end

function configure_scatter_pan(f,~,n)

    set(pan(f),'ActionPreCallback',{@scatter_pan_callback,n});

end

function scatter_pan_callback(f,event,n)

    if (~isgraphics(f,'figure'))
        f = ancestor(event.Axes,'figure');
    end

    left = findobj(f,'Type','axes','-regexp','Tag','^SystemicRiskScatterAxes[0-9]+_1$');
    bottom = findobj(f,'Type','axes','-regexp','Tag',sprintf('^SystemicRiskScatterAxes%d_[0-9]+$',n));

    if (numel(left) ~= n || numel(bottom) ~= n)
        return;
    end

    set(left,'YTickLabelMode','auto');
    set(bottom,'XTickLabelMode','auto');

end

function plot_idiosyncratic_averages(ds,id,smoothing_window)

    averages = ds.Averages(:,1:3);
    beta = averages(:,1);
    others = averages(:,2:3);

    y_limits_beta = plot_limits(beta,0.1,0);
    y_limits_others = plot_limits(others,0.1);

    f = figure('Name','Cross-Sectional Measures > Idiosyncratic Averages','Units','normalized','Position',[100 100 0.85 0.85],'Tag',id);

    sub_1 = subplot(2,2,[1 3]);
    plot(sub_1,ds.DatesNum,smooth_data(beta,smoothing_window),'Color',[0.000 0.447 0.741]);
    set(sub_1,'YLim',y_limits_beta);
    title(sub_1,ds.LabelsMeasures{1});

    sub_2 = subplot(2,2,2);
    plot(sub_2,ds.DatesNum,smooth_data(averages(:,2),smoothing_window),'Color',[0.000 0.447 0.741]);
    set(sub_2,'YLim',y_limits_others);
    title(sub_2,ds.LabelsMeasures{2});

    sub_3 = subplot(2,2,4);
    plot(sub_3,ds.DatesNum,smooth_data(averages(:,3),smoothing_window),'Color',[0.000 0.447 0.741]);
    set(sub_3,'YLim',y_limits_others,'YTick',get(sub_2,'YTick'),'YTickLabel',get(sub_2,'YTickLabel'),'YTickLabelMode',get(sub_2,'YTickLabelMode'),'YTickMode',get(sub_2,'YTickMode'));
    title(sub_3,ds.LabelsMeasures{3});

    set([sub_1 sub_2 sub_3],'XLim',[ds.DatesNum(1) ds.DatesNum(end)],'XTickLabelRotation',45);
    set([sub_1 sub_2 sub_3],'XGrid','on','YGrid','on');

    if (ds.MonthlyTicks)
        date_ticks([sub_1 sub_2 sub_3],'x','mm/yyyy','KeepLimits','KeepTicks');
    else
        date_ticks([sub_1 sub_2 sub_3],'x','yyyy','KeepLimits');
    end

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

    f = figure('Name','Cross-Sectional Measures > Systemic Averages','Units','normalized','Position',[100 100 0.85 0.85],'Tag',id);

    subs = gobjects(6,1);

    for i = 1:6
        sub = subplot(3,2,subplot_offsets(i));
        plot(sub,ds.DatesNum,smooth_data(ds.Averages(:,i+3),smoothing_window),'Color',[0.000 0.447 0.741]);
        set(sub,'YLim',y_limits(i,:));
        title(sub,ds.LabelsMeasures{i+3});

        subs(i) = sub;
    end

    set(subs,'XLim',[ds.DatesNum(1) ds.DatesNum(end)],'XTickLabelRotation',45);
    set(subs,'XGrid','on','YGrid','on');

    if (ds.MonthlyTicks)
        date_ticks(subs,'x','mm/yyyy','KeepLimits','KeepTicks');
    else
        date_ticks(subs,'x','yyyy','KeepLimits');
    end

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

    mu = mean(ds.Averages,1);
    sigma = std(ds.Averages,1);

    [rho,pval] = corr(ds.Averages);
    rho(isnan(rho)) = 0;

    z = bsxfun(@minus,ds.Averages,mu);
    z = bsxfun(@rdivide,z,sigma);
    z = z(:);
    z_limits = [min(z,[],'omitnan') max(z,[],'omitnan')];

    n = numel(ds.LabelsMeasures);

    f = figure('Name','Cross-Sectional Measures > Correlation Matrix','Units','normalized','Tag',id);

    [ax,big_ax] = gplotmatrix_stable(f,ds.Averages,ds.LabelsMeasuresSimple);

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
                line = lsline();
                set(line,'Color','r');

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
    rc(rc <= 0.5) = 0;
    rc(rc > 0.5) = 1;
    rc(logical(eye(n))) = 0.5;

    [rc_x,rc_y] = meshgrid(seq,seq);
    rc_x = rc_x(:) + 0.5;
    rc_y = rc_y(:) + 0.5;
    rc_text = cellstr(num2str(ds.RankingConcordance(:),'%.2f'));

    f = figure('Name','Cross-Sectional Measures > Rankings','Units','normalized','Position',[100 100 0.85 0.85],'Tag',id);

    sub_1 = subplot(1,2,1);
    bar(sub_1,seq,rs,'FaceColor',[0.749 0.862 0.933]);
    set(sub_1,'XTickLabel',rs_names,'XTickLabelRotation',45);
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
    axis('image');
    text(rc_x,rc_y,rc_text,'FontSize',9,'HorizontalAlignment','center');
    set(sub_2,'FontWeight','bold','TickLength',[0 0]);
    set(sub_2,'XAxisLocation','bottom','XTick',off,'XTickLabels',labels,'XTickLabelRotation',45);
    set(sub_2,'YDir','reverse','YTick',off,'YTickLabels',labels,'YTickLabelRotation',45);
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
    dn = ds.DatesNum;
    mt = ds.MonthlyTicks;

    ts = smooth_data(ds.CAViaR,smoothing_window);

    data = [repmat({dn},1,n); mat2cell(ts,t,ones(1,n)); repmat({1:200},1,n); ds.CAViaRIRFM.'; ds.CAViaRIRMF.'];

    [~,index] = ismember('CAViaR',ds.LabelsMeasuresSimple);
    plots_title = cell(3,n);
    plots_title(1,:) = repmat(ds.LabelsMeasures(index),1,n);
    plots_title(2,:) = repmat({'Impulse Response - Firm on Market Shock'},1,n);
    plots_title(3,:) = repmat({'Impulse Response - Market on Firm Shock'},1,n);

    x_limits = {[dn(1) dn(end)] [1 200] [1 200]};
    y_limits = {plot_limits(ts,0.1) [] []};

    core = struct();

    core.N = n;
    core.Data = data;
    core.Function = @(subs,data)plot_function(subs,data);

    core.OuterTitle = 'Cross-Sectional Measures > CAViaR Time Series';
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

        d = find(isnan(caviar),1,'first');

        if (isempty(d))
            xd = [];
        else
            xd = x_caviar(d) - 1;
        end

        sub_1 = subs(1);
        plot(sub_1,x_caviar,caviar,'Color',[0.000 0.447 0.741]);

        if (~isempty(xd))
            hold(sub_1,'on');
                plot(sub_1,[xd xd],get(sub_1,'YLim'),'Color',[1.000 0.400 0.400]);
            hold(sub_1,'off');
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
    dn = ds.DatesNum;
    mt = ds.MonthlyTicks;

    ts = smooth_data(ds.(strrep(target,' ','')),smoothing_window);

    data = [repmat({dn},1,n); mat2cell(ts,t,ones(1,n))];

    [~,index] = ismember(target,ds.LabelsMeasuresSimple);
    plots_title = repmat(ds.LabelsMeasures(index),1,n);

    x_limits = [dn(1) dn(end)];
    y_limits = plot_limits(ts,0.1);

    core = struct();

    core.N = n;
    core.Data = data;
    core.Function = @(subs,data)plot_function(subs,data);

    core.OuterTitle = ['Cross-Sectional Measures > ' target ' Time Series'];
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
