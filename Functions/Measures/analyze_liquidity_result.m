% Displays Liquidity Measures using the original dataset and execution settings.
%
% [INPUT]
% result = A previously validated canonical Liquidity result.
% dataset = The canonical dataset used for execution.
% settings = The archived Liquidity configuration section.
% plotter = A function handle that safely generates, saves and closes one plot.
% smoothing_window = The configured smoothing window (unused for Liquidity plots).

function analyze_liquidity_result(result,dataset,settings,smoothing_window,plotter) %#ok<INUSD>

    ds = result;
    [ds.T,ds.N] = size(dataset.Returns);
    ds.DatesNum = datenum(dataset.Dates); %#ok<DATNM>
    ds.MonthlyTicks = numel(unique(year(dataset.Dates))) <= 3;
    ds.FirmNames = cellstr(dataset.FirmNames);
    ds.CI = isfield(result,'ILLIQC');
    ds.DefaultMarkers = NaN(1,ds.N);
    offsets = get_distress_offsets(dataset.Dates,dataset.DefaultDates);
    present = ~isnan(offsets);
    ds.DefaultMarkers(present) = ds.DatesNum(offsets(present));

    switch (settings.MEMType)
        case "baseline"
            ds.MEM = 'B';
        case "asymmetric"
            ds.MEM = 'A';
        case "asymmetric_power"
            ds.MEM = 'P';
        otherwise
            ds.MEM = 'S';
    end

    mem_label = [' (MEM=' ds.MEM ')'];
    ris_label = [' (W=' num2str(settings.RollSweeps) ', C=' num2str(settings.RollInitialCoefficient) ', S2=' num2str(settings.RollInitialInnovationVariance) ')'];

    if (ds.CI)
        ds.LabelsMeasuresSimple = {'HHLR' 'ILLIQ' 'ILLIQC' 'RIS' 'TR' 'VR'};
        ds.LabelsMeasures = {'HHLR' ['ILLIQ' mem_label] ['ILLIQC' mem_label] ['RIS' ris_label] 'TR' 'VR'};
    else
        ds.LabelsMeasuresSimple = {'HHLR' 'ILLIQ' 'RIS' 'TR' 'VR'};
        ds.LabelsMeasures = {'HHLR' ['ILLIQ' mem_label] ['RIS' ris_label] 'TR' 'VR'};
    end

    ds.Averages = NaN(ds.T,numel(ds.LabelsMeasuresSimple));

    for i = 1:numel(ds.LabelsMeasuresSimple)
        field = ds.LabelsMeasuresSimple{i};
        ds.Averages(:,i) = result.(['Average' field]);
    end

    plotter(@(id)plot_averages(ds,id));
    plotter(@(id)plot_sequence_other(ds,'HHLR',id));
    plotter(@(id)plot_sequence_illiq(ds,id));
    plotter(@(id)plot_sequence_other(ds,'RIS',id));
    plotter(@(id)plot_sequence_other(ds,'TR',id));
    plotter(@(id)plot_sequence_other(ds,'VR',id));

end

function plot_averages(ds,id)

    averages = ds.Averages;
    hhlr = averages(:,1);
    illiq = averages(:,find(strcmp('ILLIQ',ds.LabelsMeasuresSimple),1,'first'));
    ris = averages(:,find(strcmp('RIS',ds.LabelsMeasuresSimple),1,'first'));
    tr = averages(:,find(strcmp('TR',ds.LabelsMeasuresSimple),1,'first'));
    vr = averages(:,find(strcmp('VR',ds.LabelsMeasuresSimple),1,'first'));

    f = figure('Name','Liquidity Measures > Averages','Units','normalized','Position',[100 100 0.85 0.85],'Tag',id);

    if (ds.CI)
        illiqc = averages(:,find(strcmp('ILLIQC',ds.LabelsMeasuresSimple),1,'first'));

        indices = (abs(illiqc - illiq) > 0.025);
        illiq_delta = NaN(ds.T,1);
        illiq_delta(indices) = illiqc(indices);

        sub_1 = subplot(3,2,1);
        plot(sub_1,ds.DatesNum,illiq,'Color',[0.000 0.447 0.741]);
        set(sub_1,'YLim',[0 1.1]);
        title(sub_1,ds.LabelsMeasures{2});

        sub_6 = subplot(3,2,2);
        plot(sub_6,ds.DatesNum,illiqc,'Color',[0.000 0.447 0.741]);
        hold on;
            plot(sub_6,ds.DatesNum,illiq_delta,'Color',[0.494 0.184 0.556]);
        hold off;
        set(sub_6,'YLim',[0 1.1]);
        title(sub_6,ds.LabelsMeasures{3});
    else
        sub_1 = subplot(3,2,1:2);
        plot(sub_1,ds.DatesNum,illiq,'Color',[0.000 0.447 0.741]);
        set(sub_1,'YLim',[0 1.1]);
        title(sub_1,ds.LabelsMeasures{2});
    end

    sub_2 = subplot(3,2,3);
    plot(sub_2,ds.DatesNum,hhlr,'Color',[0.000 0.447 0.741]);
    set(sub_2,'YLim',[0 1]);
    title(sub_2,ds.LabelsMeasures{1});

    sub_3 = subplot(3,2,4);
    plot(sub_3,ds.DatesNum,ris,'Color',[0.000 0.447 0.741]);
    set(sub_3,'YLim',nonnegative_plot_limits(ris));
    title(sub_3,ds.LabelsMeasures{strcmp('RIS',ds.LabelsMeasuresSimple)});

    sub_4 = subplot(3,2,5);
    plot(sub_4,ds.DatesNum,tr,'Color',[0.000 0.447 0.741]);
    set(sub_4,'YLim',[0 1]);
    title(sub_4,ds.LabelsMeasures{strcmp('TR',ds.LabelsMeasuresSimple)});

    sub_5 = subplot(3,2,6);
    plot(sub_5,ds.DatesNum,vr,'Color',[0.000 0.447 0.741]);
    set(sub_5,'YLim',nonnegative_plot_limits(vr));
    title(sub_5,ds.LabelsMeasures{strcmp('VR',ds.LabelsMeasuresSimple)});

    if (ds.CI)
        set([sub_1 sub_2 sub_3 sub_4 sub_5 sub_6],'XLim',[ds.DatesNum(1) ds.DatesNum(end)],'XTickLabelRotation',45);
        set([sub_1 sub_2 sub_3 sub_4 sub_5 sub_6],'XGrid','on','YGrid','on');
    else
        set([sub_1 sub_2 sub_3 sub_4 sub_5],'XLim',[ds.DatesNum(1) ds.DatesNum(end)],'XTickLabelRotation',45);
        set([sub_1 sub_2 sub_3 sub_4 sub_5],'XGrid','on','YGrid','on');
    end

    if (ds.MonthlyTicks)
        if (ds.CI)
            date_ticks([sub_1 sub_2 sub_3 sub_4 sub_5 sub_6],'x','mm/yyyy','KeepLimits','KeepTicks');
        else
            date_ticks([sub_1 sub_2 sub_3 sub_4 sub_5],'x','mm/yyyy','KeepLimits','KeepTicks');
        end
    else
        if (ds.CI)
            date_ticks([sub_1 sub_2 sub_3 sub_4 sub_5 sub_6],'x','yyyy','KeepLimits');
        else
            date_ticks([sub_1 sub_2 sub_3 sub_4 sub_5],'x','yyyy','KeepLimits');
        end
    end

    figure_title(f,'Averages');

    maximize_figure(f);

end

function plot_sequence_illiq(ds,id)

    n = ds.N;
    t = ds.T;
    dn = ds.DatesNum;
    mt = ds.MonthlyTicks;

    if (ds.CI)
        k = 2;

        data = [repmat({dn},1,n); mat2cell(ds.ILLIQ,t,ones(1,n)); mat2cell(ds.ILLIQC,t,ones(1,n)); num2cell(ds.DefaultMarkers)];

        plots_allocation = [2 1];
        plots_span = {1 2};

        if (strcmp(ds.MEM,'S'))
            label_1 = strrep(ds.LabelsMeasures{2},')','');
            titles_1 = arrayfun(@(x)sprintf([label_1 ', KT=%d)'],x),ds.ILLIQKnots,'UniformOutput',false);
            label_2 = strrep(ds.LabelsMeasures{3},')','');
            titles_2 = arrayfun(@(x)sprintf([label_2 ', KT=%d)'],x),ds.ILLIQCKnots,'UniformOutput',false);
            plots_title = [titles_1; titles_2];
        else
            plots_title = [repmat(ds.LabelsMeasures(2),1,n); repmat(ds.LabelsMeasures(3),1,n)];
        end
    else
        k = 1;

        data = [repmat({dn},1,n); mat2cell(ds.ILLIQ,t,ones(1,n)); num2cell(ds.DefaultMarkers)];

        plots_allocation = [1 1];
        plots_span = {1};

        if (strcmp(ds.MEM,'S'))
            label = strrep(ds.LabelsMeasures{2},')','');
            plots_title = arrayfun(@(x)sprintf([label ', KT=%d)'],x),ds.ILLIQKnots,'UniformOutput',false);
        else
            plots_title = repmat(ds.LabelsMeasures(2),1,n);
        end
    end

    empty_param = repmat({[]},1,k);

    x_dates = repmat({mt},1,k);
    x_grid = repmat({true},1,k);
    x_limits = repmat({[dn(1) dn(end)]},1,k);
    x_rotation = repmat({45},1,k);

    y_grid = repmat({true},1,k);
    y_limits = repmat({[0 1]},1,k);

    core = struct();

    core.N = n;
    core.Data = data;
    core.Function = @(subs,data)plot_function(subs,data,k);

    core.OuterTitle = 'Liquidity Measures > ILLIQ Time Series';
    core.InnerTitle = 'ILLIQ Time Series';
    core.SequenceTitles = ds.FirmNames;

    core.PlotsAllocation = plots_allocation;
    core.PlotsSpan = plots_span;
    core.PlotsTitle = plots_title;

    core.XDates = x_dates;
    core.XGrid = x_grid;
    core.XLabel = empty_param;
    core.XLimits = x_limits;
    core.XRotation = x_rotation;
    core.XTick = empty_param;
    core.XTickLabels = empty_param;

    core.YGrid = y_grid;
    core.YLabel = empty_param;
    core.YLimits = y_limits;
    core.YRotation = empty_param;
    core.YTick = empty_param;
    core.YTickLabels = empty_param;

    sequential_plot(core,id);

    function plot_function(subs,data,k)

        x = data{1};
        y1 = data{2};

        xd = data{end};

        sub_1 = subs(1);
        plot(sub_1,x,y1,'Color',[0.000 0.447 0.741]);

        if (isfinite(xd))
            hold(sub_1,'on');
                plot(sub_1,[xd xd],get(sub_1,'YLim'),'Color',[1.000 0.400 0.400]);
            hold(sub_1,'off');
        end

        if (k == 2)
            y2 = data{3};

            indices = (abs(y2 - y1) > 0.025);
            delta = NaN(numel(y2),1);
            delta(indices) = y2(indices);

            plot(subs(2),x,y2,'Color',[0.000 0.447 0.741]);

            hold(subs(2),'on');
                plot(subs(2),x,delta,'Color',[0.494 0.184 0.556]);
                if (isfinite(xd))
                    plot(subs(2),[xd xd],get(subs(2),'YLim'),'Color',[1.000 0.400 0.400]);
                end
            hold(subs(2),'off');
        end

    end

end

function plot_sequence_other(ds,target,id)

    n = ds.N;
    t = ds.T;
    dn = ds.DatesNum;
    mt = ds.MonthlyTicks;

    ts = ds.(strrep(target,' ',''));

    data = [repmat({dn},1,n); mat2cell(ts,t,ones(1,n)); num2cell(ds.DefaultMarkers)];

    plots_title = repmat(ds.LabelsMeasures(find(strcmp(target,ds.LabelsMeasuresSimple),1,'first')),1,n);

    x_limits = [dn(1) dn(end)];

    if (strcmp(target,'HHLR') || strcmp(target,'TR'))
        y_limits = [0 1];
    else
        y_limits = nonnegative_plot_limits(ts);
    end

    core = struct();

    core.N = n;
    core.Data = data;
    core.Function = @(subs,data)plot_function(subs,data);

    core.OuterTitle = ['Liquidity Measures > ' target ' Time Series'];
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

        xd = data{end};

        sub_1 = subs(1);
        plot(sub_1,x,y,'Color',[0.000 0.447 0.741]);

        if (isfinite(xd))
            hold(sub_1,'on');
                plot(sub_1,[xd xd],get(sub_1,'YLim'),'Color',[1.000 0.400 0.400]);
            hold(sub_1,'off');
        end

    end

end

function limits = nonnegative_plot_limits(data)

    data = data(isfinite(data));

    if (isempty(data) || all(data == 0))
        limits = [0 1];
    else
        limits = plot_limits(data,0.1,0);
    end

end
