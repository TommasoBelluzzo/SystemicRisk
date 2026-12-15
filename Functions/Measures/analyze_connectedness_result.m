% Displays Connectedness Measures using the original dataset and execution settings.
%
% [INPUT]
% result = A previously validated canonical Connectedness result.
% dataset = The canonical dataset used for execution.
% settings = The archived Connectedness configuration section.
% plotter = A function handle that safely generates, saves and closes one plot.
% smoothing_window = The configured smoothing window for plotted series.
%
% [NOTES]
% Firm labels and group memberships are reconstructed from the archived dataset.

function analyze_connectedness_result(result,dataset,settings,smoothing_window,plotter)

    ds = result;
    [ds.T,ds.N] = size(dataset.Returns);
    ds.Dates = dataset.Dates;
    ds.MonthlyTicks = numel(unique(year(dataset.Dates))) <= 3;
    ds.FirmNames = cellstr(dataset.FirmNames(:));
    ds.CL = settings.DCIConfidenceLevel;
    ds.SST = settings.GrangerSignificance;
    ds.RP = settings.RobustPValues;
    ds.Groups = 0;

    if (isfield(dataset,'Groups'))
        ds.Groups = numel(dataset.Groups.Names);
        ds.GroupMembership = dataset.Groups.Membership;
        ds.GroupShortNames = cellstr(dataset.Groups.ShortNames);
    end

    ds.LabelsCentralities = {'Betweenness Centrality' 'Closeness Centrality' 'Degree Centrality' 'Eigenvector Centrality' 'Katz Centrality' 'Clustering Coefficient'};

    plotter(@(id)plot_indicators(ds,id,smoothing_window));
    plotter(@(id)plot_network(ds,id));
    plotter(@(id)plot_adjacency_matrix(ds,id));
    plotter(@(id)plot_centralities(ds,id));

end

function plot_indicators(ds,id,smoothing_window)

    dci = ds.DCI;
    cio = smooth_data(ds.ConnectionsInOut,smoothing_window);
    cioo = smooth_data(ds.ConnectionsInOutOther,smoothing_window);

    connections = [cio;cioo];
    connections = connections(isfinite(connections));
    connections_max = 1;

    if (~isempty(connections) && max(connections) > 0)
        connections_max = max(connections) * 1.1;
    end

    threshold_indices = dci > ds.DCIThreshold;
    threshold = NaN(ds.T,1);
    threshold(threshold_indices) = connections_max;

    if (ds.RP)
        label = [' (SST=' num2str(ds.SST) ', CL=' num2str(ds.CL) ', R)'];
    else
        label = [' (SST=' num2str(ds.SST) ', CL=' num2str(ds.CL) ')'];
    end

    f = figure('Name','connectedness_indicators','Units','normalized','Position',[100 100 0.85 0.85],'Tag',id);

    sub_1 = subplot(2,1,1,'Parent',f);
    p1 = plot(sub_1,ds.Dates,dci);
    hold(sub_1,'on');
        p2 = plot(sub_1,ds.Dates,repmat(ds.DCIThreshold,[ds.T 1]),'Color',[1.000 0.400 0.400]);
    hold(sub_1,'off');
    set(sub_1,'XLim',[ds.Dates(1) ds.Dates(end)],'XTickLabelRotation',45);
    set(sub_1,'XGrid','on','YGrid','on');
    legend(sub_1,[p1 p2],'Indicator','Threshold','Location','eastoutside');
    title(sub_1,['DCI' label]);

    sub_2 = subplot(2,1,2,'Parent',f);
    a1 = area(sub_2,ds.Dates,threshold,'EdgeColor','none','FaceColor',[1.000 0.400 0.400]);
    hold(sub_2,'on');
        a2 = area(sub_2,ds.Dates,cio,'EdgeColor','none','FaceColor','b');
        a3 = area(sub_2,ds.Dates,cioo,'EdgeColor','none','FaceColor',[0.678 0.922 1]);
    hold(sub_2,'off');
    set(sub_2,'XLim',[ds.Dates(1) ds.Dates(end)],'XTickLabelRotation',45,'YLim',[0 connections_max]);
    legend(sub_2,[a2 a3 a1],'CIO','CIOO','Threshold Exceeded','Location','eastoutside');
    title(sub_2,['Connections' label]);

    w = find(~cellfun(@isempty,ds.ObservationIndices),1,'first');

    if (~isempty(w) && w > 1)
        boundary = ds.Dates(w-1) + (ds.Dates(w) - ds.Dates(w-1)) / 2;

        for ax = [sub_1 sub_2]
            plot_availability_boundary(ax,boundary);
        end
    end

    date_ticks([sub_1 sub_2],ds.MonthlyTicks);

    sub_1_position = get(sub_1,'Position');
    sub_2_position = get(sub_2,'Position');
    set(sub_1,'Position',[sub_2_position(1) sub_1_position(2) sub_2_position(3) sub_1_position(4)]);

    figure_title(f,'Indicators');

    maximize_figure(f);

end

function plot_network(ds,id)

    if (ds.Groups == 0)
        group_colors = repmat(lines(1),ds.N,1);
    else
        group_lines = lines(ds.Groups);
        group_colors = group_lines(ds.GroupMembership,:);
    end

    weights = mean(ds.Degrees,1,'omitnan');
    weights(~isfinite(weights)) = 0;

    % Equal node degrees require a common display size rather than 0/0.
    if (max(weights) > min(weights))
        weights = (weights - min(weights)) ./ (max(weights) - min(weights));
        weights = (weights .* 3.75) + 0.25;
    else
        weights = ones(1,ds.N);
    end

    theta = linspace(0,(2 * pi),(ds.N + 1)).';
    theta(end) = [];
    xy = [cos(theta) sin(theta)];
    [i,j] = find(ds.AverageAdjacencyMatrix);
    [~,order] = sort(max(i,j));
    i = i(order);
    j = j(order);
    x = [xy(i,1) xy(j,1)].';
    y = [xy(i,2) xy(j,2)].';

    f = figure('Name','connectedness_network_graph','Units','normalized','Position',[100 100 0.85 0.85],'Tag',id);

    sub = subplot(100,1,10:100);

    hold on;
        if (ds.Groups == 0)
            for k = 1:size(x,2)
                plot(sub,x(:,k),y(:,k),'Color',group_colors(i(k),:));
            end
        else
            lines_ref = gobjects(ds.Groups,1);

            for k = 1:ds.Groups
                selected = ds.GroupMembership(i) == k;
                group_x = [x(:,selected); NaN(1,nnz(selected))];
                group_y = [y(:,selected); NaN(1,nnz(selected))];
                lines_ref(k) = plot(sub,[group_x(:); NaN],[group_y(:); NaN],'Color',group_lines(k,:));
            end
        end

        for k = 1:ds.N
            line(sub,xy(k,1),xy(k,2),'Color',group_colors(k,:),'LineStyle','none','Marker','.','MarkerSize',(35 + (15 * weights(k))));
        end
    hold off;

    if (ds.Groups > 0)
        l = legend(sub,lines_ref,ds.GroupShortNames,'Units','normalized','Position',[0.725 0.131 0.040 0.076]);
        l.ItemHitFcn = str2func('@(~,event)set(event.Peer,''Visible'',~strcmp(event.Peer.Visible,''on''))');
    end

    axis(sub,[-1 1 -1 1]);
    axis(sub,'equal','off');

    labels = text(sub,(xy(:,1) .* 1.075),(xy(:,2) .* 1.075),ds.FirmNames,'FontSize',10);
    set(labels,{'Rotation'},num2cell(theta * (180 / pi())));

    figure_title(f,'Network Graph');

    maximize_figure(f);

end

function plot_adjacency_matrix(ds,id)

    am = ds.AverageAdjacencyMatrix;
    am(logical(eye(ds.N))) = 0.5;
    am(ds.N+1,:) = 0;
    am(:,ds.N+1) = 0;

    off = ds.N + 0.5;

    f = figure('Name','connectedness_average_adjacency_matrix','Units','normalized','Position',[100 100 0.85 0.85],'Tag',id);

    pcolor(am);
    colormap([1 1 1; 0.65 0.65 0.65; 0.749 0.862 0.933]);
    axis image;

    ax = gca();
    set(ax,'TickLength',[0 0]);
    set(ax,'XAxisLocation','top','XTick',1.5:off,'XTickLabels',ds.FirmNames,'XTickLabelRotation',45);
    set(ax,'YDir','reverse','YTick',1.5:off,'YTickLabels',ds.FirmNames,'YTickLabelRotation',45);

    figure_title(f,'Average Adjacency Matrix');

    maximize_figure(f);

end

function plot_centralities(ds,id)

    seq = 1:ds.N;

    [bc,order] = sort(ds.AverageBetweennessCentralities);
    bc_names = ds.FirmNames(order);
    [cc,order] = sort(ds.AverageClosenessCentralities);
    cc_names = ds.FirmNames(order);
    [dc,order] = sort(ds.AverageDegreeCentralities);
    dc_names = ds.FirmNames(order);
    [ec,order] = sort(ds.AverageEigenvectorCentralities);
    ec_names = ds.FirmNames(order);
    [kc,order] = sort(ds.AverageKatzCentralities);
    kc_names = ds.FirmNames(order);
    [clc,order] = sort(ds.AverageClusteringCoefficients);
    clc_names = ds.FirmNames(order);

    f = figure('Name','connectedness_average_centrality_measures','Units','normalized','Position',[100 100 0.85 0.85],'Tag',id);

    sub_1 = subplot(2,3,1);
    bar(sub_1,seq,bc,'FaceColor',[0.749 0.862 0.933]);
    set(sub_1,'XTickLabel',bc_names);
    title(ds.LabelsCentralities{1});

    sub_2 = subplot(2,3,2);
    bar(sub_2,seq,cc,'FaceColor',[0.749 0.862 0.933]);
    set(sub_2,'XTickLabel',cc_names);
    title(ds.LabelsCentralities{2});

    sub_3 = subplot(2,3,3);
    bar(sub_3,seq,dc,'FaceColor',[0.749 0.862 0.933]);
    set(sub_3,'XTickLabel',dc_names);
    title(ds.LabelsCentralities{3});

    sub_4 = subplot(2,3,4);
    bar(sub_4,seq,ec,'FaceColor',[0.749 0.862 0.933]);
    set(sub_4,'XTickLabel',ec_names);
    title(ds.LabelsCentralities{4});

    sub_5 = subplot(2,3,5);
    bar(sub_5,seq,kc,'FaceColor',[0.749 0.862 0.933]);
    set(sub_5,'XTickLabel',kc_names);
    title(ds.LabelsCentralities{5});

    sub_6 = subplot(2,3,6);
    bar(sub_6,seq,clc,'FaceColor',[0.749 0.862 0.933]);
    set(sub_6,'XTickLabel',clc_names);
    title(ds.LabelsCentralities{6});

    set([sub_1 sub_2 sub_3 sub_4 sub_5 sub_6],'XLim',[0 (ds.N + 1)],'XTick',seq,'XTickLabelRotation',90);
    set([sub_1 sub_2 sub_3 sub_4 sub_5 sub_6],'YGrid','on');

    figure_title(f,'Average Centrality Measures');

    maximize_figure(f);

end
