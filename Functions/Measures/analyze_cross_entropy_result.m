% Displays Cross Entropy Measures using the original dataset and execution settings.
%
% [INPUT]
% result = A previously validated canonical Cross Entropy result.
% dataset = The canonical dataset used for execution.
% settings = The archived Cross Entropy configuration section.
% plotter = A function handle that safely generates, saves and closes one plot.
% smoothing_window = The configured smoothing window for plotted series.
%
% [NOTES]
% Presentation fields are reconstructed from archived inputs and saved results.
% Neither portfolios nor models are re-estimated.

function analyze_cross_entropy_result(result,dataset,settings,smoothing_window,plotter)

    ds = result;
    [ds.T,ds.N] = size(dataset.Returns);
    ds.DatesNum = datenum(dataset.Dates); %#ok<DATNM>
    ds.MonthlyTicks = numel(unique(year(dataset.Dates))) <= 3;
    ds.FirmNames = cellstr(dataset.FirmNames);
    ds.SEL = 'F';
    ds.PW = 'W';
    ds.MD = 'N';
    ds.RR = settings.RecoveryRate;

    if (settings.EntityType == "groups")
        ds.SEL = 'G';
        ds.Groups = numel(dataset.Groups.Names);
        ds.GroupShortNames = cellstr(dataset.Groups.ShortNames);
        labels = ds.GroupShortNames.';
    else
        labels = ds.FirmNames;
    end

    if (settings.ProbabilityWeighting == "equal")
        ds.PW = 'A';
    end

    if (settings.Distribution == "student_t")
        ds.MD = 'T';
    end

    ds.PortfolioComponents = labels;
    ds.Portfolios = {'Unique',[],[],result.PortfolioMembership{1}};

    if (numel(labels) > 10)
        ds.PortfolioComponents = arrayfun(@(x)sprintf('C%d',x),1:6,'UniformOutput',false);
        names = {'CDS Spreads';'Log Returns Variance'};

        if (isfield(dataset,'Capitalizations'))
            names{end+1,1} = 'Capitalization';
        end

        if (isfield(dataset,'Liabilities'))
            names{end+1,1} = 'Liabilities';
        end

        ds.Portfolios = [names cell(numel(names),2) result.PortfolioMembership];
    end

    all_label = [' (RR=' num2str(ds.RR * 100) '%, ' ds.PW ', ' ds.MD ')'];
    ds.LabelsMeasures = {['SI' all_label] ['SV' all_label] ['CoJPoDs' all_label]};
    ds.LabelsIndicatorsSimple = {'JPoD' 'FSI' 'PCE'};
    ds.Indicators = [result.JPoD result.FSI result.PCE];

    if (size(ds.Portfolios,1) > 1)
        plotter(@(id)plot_portfolios_coverage(ds,id));
    end

    plotter(@(id)plot_indicators(ds,id,smoothing_window));
    plotter(@(id)plot_dide(ds,id));
    plotter(@(id)plot_sequence_dide(ds,id));
    plotter(@(id)plot_sequence_cojpods(ds,id,smoothing_window));

end

function plot_portfolios_coverage(ds,id)

    if (strcmp(ds.SEL,'G'))
        n = ds.Groups;
        labels = ds.GroupShortNames.';
    else
        n = ds.N;
        labels = ds.FirmNames;
    end

    nc = numel(ds.PortfolioComponents);

    k = size(ds.Portfolios,1);

    seq = 1:n;

    counts = cell(k + 1,2);
    count_total = zeros(n,1);

    for i = 1:k
        pf_indices = ds.Portfolios{i,4};
        pf_indices = pf_indices(:);
        pf_indices(isnan(pf_indices)) = [];

        count = zeros(n,1);

        if (~isempty(pf_indices))
            count = accumarray(pf_indices,1,[n 1]);
        end

        count_total = count_total + count;

        [count,order] = sort(count);
        counts(i + 1,:) = {(count ./ (sum(count) / nc)) labels(order)};
    end

    [count_total,order] = sort(count_total);
    counts(1,:) = {(count_total ./ (sum(count_total) / nc)) labels(order)};

    if (k == 4)
        spp = [2 3];
        spo = {[1 4] 2 3 5 6};
    elseif (k == 3)
        spp = [3 2];
        spo = {[1 5] 2 4 6};
    else
        spp = [2 2];
        spo = {[1 3] 2 4};
    end

    f = figure('Name','Cross-Entropy Measures > Reduced Portfolios Coverage','Units','normalized','Position',[100 100 0.85 0.85],'Tag',id);

    subs = gobjects(k + 1,1);

    sub_1 = subplot(spp(1),spp(2),spo{1});
    bar(sub_1,seq,counts{1,1},'FaceColor',[0.749 0.862 0.933]);
    set(sub_1,'XLim',[0 (n + 1)],'XTick',seq,'XTickLabel',counts{1,2},'XTickLabelRotation',90);
    set(sub_1,'YLim',[0 1],'YTick',0:0.1:1,'YTickLabels',arrayfun(@(x)sprintf('%.f%%',x),(0:0.1:1) .* 100,'UniformOutput',false));
    title('Overall');

    subs(1) = sub_1;

    for i = 1:k
        sub = subplot(spp(1),spp(2),spo{i + 1});
        bar(sub,seq,counts{i + 1,1},'FaceColor',[0.749 0.862 0.933]);
        set(sub,'XLim',[0 (n + 1)],'XTick',seq,'XTickLabel',counts{i + 1,2},'XTickLabelRotation',90);
        set(sub,'YLim',[0 1],'YTick',0:0.1:1,'YTickLabels',arrayfun(@(x)sprintf('%.f%%',x),(0:0.1:1) .* 100,'UniformOutput',false));
        title(ds.Portfolios{i,1});

        subs(i + 1) = sub;
    end

    set(subs,'YGrid','on');

    figure_title(f,'Reduced Portfolios Coverage');

    maximize_figure(f);

end

function plot_indicators(ds,id,smoothing_window)

    nc = numel(ds.PortfolioComponents);

    jpod = smooth_data(ds.Indicators(:,1),smoothing_window);
    fsi = smooth_data(ds.Indicators(:,2),smoothing_window);
    pce = smooth_data(ds.Indicators(:,3),smoothing_window);

    f = figure('Name','Cross-Entropy Measures > Indicators','Units','normalized','Position',[100 100 0.85 0.85],'Tag',id);

    sub_1 = subplot(2,2,1:2);
    plot(sub_1,ds.DatesNum,jpod);
    set(sub_1,'YLim',probability_limits(jpod));
    t1 = title(sub_1,ds.LabelsIndicatorsSimple{1});
    set(t1,'Units','normalized');
    t1_position = get(t1,'Position');
    set(t1,'Position',[0.4783 t1_position(2) t1_position(3)]);

    sub_2 = subplot(2,2,3);
    plot(sub_2,ds.DatesNum,fsi);
    set(sub_2,'YLim',[1 nc],'YTick',1:nc);
    title(sub_2,ds.LabelsIndicatorsSimple{2});

    sub_3 = subplot(2,2,4);
    plot(sub_3,ds.DatesNum,pce);
    set(sub_3,'YLim',[0 1],'YTick',0:0.1:1,'YTickLabels',arrayfun(@(x)sprintf('%.f%%',x),(0:0.1:1) .* 100,'UniformOutput',false));
    title(sub_3,ds.LabelsIndicatorsSimple{3});

    set([sub_1 sub_2 sub_3],'XLim',[ds.DatesNum(1) ds.DatesNum(end)],'XTickLabelRotation',45);
    set([sub_1 sub_2 sub_3],'XGrid','on','YGrid','on');

    if (ds.MonthlyTicks)
        date_ticks([sub_1 sub_2 sub_3],'x','mm/yyyy','KeepLimits','KeepTicks');
    else
        date_ticks([sub_1 sub_2 sub_3],'x','yyyy','KeepLimits');
    end

    figure_title(f,['Indicators (RR=' num2str(ds.RR * 100) '%, ' ds.PW ', ' ds.MD ')']);

    maximize_figure(f);

end

function plot_dide(ds,id)

    nc = numel(ds.PortfolioComponents);

    dide = ds.AverageDiDe;
    didev = dide(:);

    [dide_x,dide_y] = meshgrid(1:nc,1:nc);
    dide_x = dide_x(:) + 0.5;
    dide_y = dide_y(:) + 0.5;

    dide_txt = cellstr(num2str(didev,'~%.4f'));

    for i = 1:nc^2
        didev_i = didev(i);

        if (didev_i == 0)
            dide_txt{i} = '0';
        elseif (didev_i == 1)
            dide_txt{i} = '';
        end
    end

    lt_indices = (dide < 0.2) & (dide ~= 1);
    ge_indices = (dide >= 0.2) & (dide ~= 1);

    dide(lt_indices) =  0;
    dide(ge_indices) =  1;
    dide = dide - (eye(nc) .* 0.5);
    dide = [dide zeros(nc,1); zeros(1,nc + 1)];

    didev = dide(:);
    didev_ones = any(didev == 1);
    didev_zeros = any(didev == 0);

    f = figure('Name','Cross-Entropy Measures > Average Distress Dependency','Units','normalized','Position',[100 100 0.85 0.85],'Tag',id);

    pcolor(dide);

    if (didev_ones && didev_zeros)
        colormap([1 1 1; 0.65 0.65 0.65; 0.749 0.862 0.933]);
    else
        if (didev_ones)
            colormap([0.65 0.65 0.65; 0.749 0.862 0.933]);
        else
            colormap([1 1 1; 0.65 0.65 0.65]);
        end
    end

    text(dide_x,dide_y,dide_txt,'HorizontalAlignment','center');
    axis image;

    ax = gca();
    set(ax,'TickLength',[0 0]);
    set(ax,'XAxisLocation','top','XTick',1.5:(nc + 0.5),'XTickLabels',ds.PortfolioComponents,'XTickLabelRotation',45);
    set(ax,'YDir','reverse','YTick',1.5:(nc + 0.5),'YTickLabels',ds.PortfolioComponents,'YTickLabelRotation',45);

    figure_title(f,'Average Distress Dependency');

    maximize_figure(f);

end

function plot_sequence_dide(ds,id)

    nc = numel(ds.PortfolioComponents);
    nc_ones = ones(1,nc);

    t = ds.T;
    dn = ds.DatesNum;
    mt = ds.MonthlyTicks;

    ts_si = ds.SI;
    ts_sv = ds.SV;

    data = [repmat({dn},1,nc); mat2cell(ts_si,t,nc_ones); mat2cell(ts_sv,t,nc_ones)];

    sequence_titles = ds.PortfolioComponents;

    plots_title = [repmat(ds.LabelsMeasures(1),1,nc); repmat(ds.LabelsMeasures(2),1,nc)];

    x_limits = [dn(1) dn(end)];

    y_limits = [0 1];
    y_ticks = 0:0.1:1;

    core = struct();

    core.N = nc;
    core.Data = data;
    core.Function = @(subs,data)plot_function(subs,data);

    core.OuterTitle = 'Cross-Entropy Measures > Distress Dependency Time Series';
    core.InnerTitle = 'Distress Dependency Time Series';
    core.SequenceTitles = sequence_titles;

    core.PlotsAllocation = [2 1];
    core.PlotsSpan = {1 2};
    core.PlotsTitle = plots_title;

    core.XDates = {mt mt};
    core.XGrid = {true true};
    core.XLabel = {[] []};
    core.XLimits = {x_limits x_limits};
    core.XRotation = {[] []};
    core.XTick = {[] []};
    core.XTickLabels = {[] []};

    core.YGrid = {true true};
    core.YLabel = {[] []};
    core.YLimits = {y_limits y_limits};
    core.YRotation = {[] []};
    core.YTick = {y_ticks y_ticks};
    core.YTickLabels = {[] []};

    sequential_plot(core,id);

    function plot_function(subs,data)

        x = data{1};
        si = data{2};
        sv = data{3};

        d = find(isnan(si) | isnan(sv),1,'first');

        if (isempty(d))
            xd = [];
        else
            xd = x(d) - 1;
        end

        sub_1 = subs(1);
        plot(sub_1,x,si,'Color',[0.000 0.447 0.741]);

        if (~isempty(xd))
            hold(sub_1,'on');
                plot(sub_1,[xd xd],get(sub_1,'YLim'),'Color',[1.000 0.400 0.400]);
            hold(sub_1,'off');
        end

        sub_2 = subs(2);
        plot(sub_2,x,sv,'Color',[0.000 0.447 0.741]);

        if (~isempty(xd))
            hold(sub_2,'on');
                plot(sub_2,[xd xd],get(sub_2,'YLim'),'Color',[1.000 0.400 0.400]);
            hold(sub_2,'off');
        end

    end

end

function plot_sequence_cojpods(ds,id,smoothing_window)

    nc = numel(ds.PortfolioComponents);

    t = ds.T;
    dn = ds.DatesNum;
    mt = ds.MonthlyTicks;

    ts = smooth_data(ds.CoJPoDs,smoothing_window);

    data = [repmat({dn},1,nc); mat2cell(ts,t,ones(1,nc))];

    sequence_titles = ds.PortfolioComponents;

    plots_title = repmat(ds.LabelsMeasures(3),1,nc);

    x_limits = [dn(1) dn(end)];
    y_limits = probability_limits(ts);

    y_tick_labels = @(x)sprintf('%.2f%%',x .* 100);

    core = struct();

    core.N = nc;
    core.Data = data;
    core.Function = @(subs,data)plot_function(subs,data);

    core.OuterTitle = 'Cross-Entropy Measures > CoJPoDs Time Series';
    core.InnerTitle = 'CoJPoDs Time Series';
    core.SequenceTitles = sequence_titles;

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
    core.YTickLabels = {y_tick_labels};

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

function limits = probability_limits(data)

    if (any(isfinite(data),'all'))
        limits = plot_limits(data,0.1,0);
    else
        limits = [0 1];
    end

end
