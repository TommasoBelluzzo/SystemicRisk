% Displays Cross Quantilogram Measures using the original dataset and execution settings.
%
% [INPUT]
% result = A previously validated canonical Cross Quantilogram result.
% dataset = The canonical dataset used for execution.
% settings = The archived Cross Quantilogram configuration section.
% plotter = A function handle that safely generates, saves and closes one plot.
% smoothing_window = The configured smoothing window (not used for lag-indexed plots).
%
% [NOTES]
% Cross-quantilograms are indexed by lag, not observation date.
% The legacy unsmoothed display format is retained.

function analyze_cross_quantilogram_result(result,dataset,settings,~,plotter)

    ds = result;
    ds.N = size(dataset.Returns,2);
    ds.Lags = settings.MaxLag;
    ds.PI = isfield(dataset,'StateVariables');
    ds.FirmNames = cellstr(dataset.FirmNames);

    if (settings.ConfidenceMethod == "stationary_bootstrap")
        cim = 'SB';
        cis = settings.SignificanceLevelSB;
        cip = settings.BootstrapIterations;
    else
        cim = 'SN';
        cis = settings.SignificanceLevelSN;
        cip = settings.MinSubsampleFraction;
    end

    label = [' (' cim ', ' num2str(cis) ', P=' num2str(cip) ')'];
    ds.LabelsMeasures = {['Full From' label] ['Full To' label]};

    if (ds.PI)
        ds.LabelsMeasures = [ds.LabelsMeasures {['Partial From' label] ['Partial To' label]}];
    end

    plotter(@(id)plot_sequence(ds,'Full',id));

    if (ds.PI)
        plotter(@(id)plot_sequence(ds,'Partial',id));
    end

end

function plot_sequence(ds,target,id)

    n = ds.N;
    lags = ds.Lags;
    cq_from_all = ds.(['CQ' target 'From']);
    cq_to_all = ds.(['CQ' target 'To']);

    data = [repmat({(1:lags).'},1,n); cell(6,n)];

    if (strcmp(target,'Full'))
        plots_title = [repmat(ds.LabelsMeasures(1),1,n); repmat(ds.LabelsMeasures(2),1,n)];
    else
        plots_title = [repmat(ds.LabelsMeasures(3),1,n); repmat(ds.LabelsMeasures(4),1,n)];
    end

    for i = 1:n
        for j = 2:4
            data{j,i} = cq_from_all(:,i,j-1);
        end

        for j = 5:7
            data{j,i} = cq_to_all(:,i,j-4);
        end
    end

    x_limits = [0.3 (lags + 0.7)];

    if (lags <= 10)
        x_tick = 1:lags;
    elseif (lags <= 20)
        x_tick = [1 5:5:lags];
    else
        x_tick = [1 10:10:lags];
    end

    if (ds.PI)
        values = [ds.CQFullFrom(:); ds.CQFullTo(:); ds.CQPartialFrom(:); ds.CQPartialTo(:)];
    else
        values = [ds.CQFullFrom(:); ds.CQFullTo(:)];
    end

    if (any(isfinite(values)) && any(values(isfinite(values)) ~= 0))
        y_limits = plot_limits(values,0.1,[],[],0,0);
    else
        y_limits = [-1 1];
    end

    y_tick_labels = @(x)sprintf('%.2f',x);

    core = struct();

    core.N = n;
    core.Data = data;
    core.Function = @(subs,data)plot_function(subs,data);

    core.OuterTitle = ['Cross-Quantilogram Measures > ' target ' Cross-Quantilograms'];
    core.InnerTitle = [target ' Cross-Quantilograms'];
    core.SequenceTitles = ds.FirmNames;

    core.PlotsAllocation = [2 1];
    core.PlotsSpan = {1 2};
    core.PlotsTitle = plots_title;

    core.XDates = {[] []};
    core.XGrid = {false false};
    core.XLabel = {[] []};
    core.XLimits = {x_limits x_limits};
    core.XRotation = {[] []};
    core.XTick = {x_tick x_tick};
    core.XTickLabels = {[] []};

    core.YGrid = {false false};
    core.YLabel = {[] []};
    core.YLimits = {y_limits y_limits};
    core.YRotation = {[] []};
    core.YTick = {[] []};
    core.YTickLabels = {y_tick_labels y_tick_labels};

    sequential_plot(core,id);

    function plot_function(subs,data)

        x = data{1};
        cq_from = data{2};
        cq_from_cl = data{3};
        cq_from_ch = data{4};
        cq_to = data{5};
        cq_to_cl = data{6};
        cq_to_ch = data{7};

        sub_1 = subs(1);
        bar(sub_1,x,cq_from,0.6,'EdgeColor','none','FaceColor',[0.749 0.862 0.933]);
        hold(sub_1,'on');
            plot(sub_1,x,cq_from_cl,'Color',[1.000 0.400 0.400],'LineWidth',1);
            plot(sub_1,x,cq_from_ch,'Color',[1.000 0.400 0.400],'LineWidth',1);
        hold(sub_1,'off');

        sub_2 = subs(2);
        bar(sub_2,x,cq_to,0.6,'EdgeColor','none','FaceColor',[0.749 0.862 0.933]);
        hold(sub_2,'on');
            plot(sub_2,x,cq_to_cl,'Color',[1.000 0.400 0.400],'LineWidth',1);
            plot(sub_2,x,cq_to_ch,'Color',[1.000 0.400 0.400],'LineWidth',1);
        hold(sub_2,'off');

    end

end
