function tests = test_plot_persistence()

    tests = functiontests(localfunctions);

end

function setupOnce(test_case)

    root = string(fileparts(fileparts(fileparts(mfilename('fullpath')))));
    paths = {
        fullfile(root,'Core','Utilities')
        fullfile(root,'Functions','Data')
        fullfile(root,'Functions','Dataset')
        fullfile(root,'Functions','Measures')
        fullfile(root,'Functions','Plotting')
        fullfile(root,'Functions','Utilities')
        fullfile(root,'Functions','Validation')
        fullfile(root,'Tests','Fixtures')
    };

    for i = 1:numel(paths)
        test_case.applyFixture(matlab.unittest.fixtures.PathFixture(paths{i}));
    end

end

function setup(test_case)

    fixture = test_case.applyFixture(matlab.unittest.fixtures.TemporaryFolderFixture());
    test_case.TestData.Directory = string(fixture.Folder);
    visibility = get(groot(),'DefaultFigureVisible');
    set(groot(),'DefaultFigureVisible','off');
    test_case.addTeardown(@()set(groot(),'DefaultFigureVisible',visibility));
    [message,identifier] = lastwarn();
    test_case.addTeardown(@()lastwarn(message,identifier));

end

function test_success_and_cleanup(test_case)

    directory = test_case.TestData.Directory;
    unrelated = figure('Visible','off');
    cleanup = onCleanup(@()delete(unrelated));
    before = findall(groot(),'Type','figure');
    [saved,failed] = safe_plot(@draw_test_figure,directory);
    verifyEqual(test_case,[saved failed],[1 0]);
    verifyEqual(test_case,findall(groot(),'Type','figure'),before);
    entries = dir(fullfile(directory,'*.fig'));
    assertEqual(test_case,numel(entries),1);
    verifyEqual(test_case,entries(1).name,'dataset_fixture.fig');
    f = openfig(fullfile(directory,entries(1).name),'new','invisible');
    cleanup_fig = onCleanup(@()delete(f));
    verifyEqual(test_case,get(f,'Name'),'dataset_fixture');
    verifyEqual(test_case,get(findobj(f,'Type','line'),'YData'),[1 4 9]);
    verifyTrue(test_case,isgraphics(unrelated));

end

function test_plot_error_cleanup(test_case)

    before = findall(groot(),'Type','figure');
    lastwarn('','');
    [~,saved,failed] = evalc('safe_plot(@draw_failed_figure,test_case.TestData.Directory)');
    [message,identifier] = lastwarn();
    verifyEqual(test_case,identifier,'MATLAB:SystemicRisk');
    verifyTrue(test_case,contains(message,'Expected plotting failure.'));
    verifyEqual(test_case,[saved failed],[0 1]);
    verifyEqual(test_case,findall(groot(),'Type','figure'),before);
    verifyEmpty(test_case,dir(fullfile(test_case.TestData.Directory,'*.fig')));

end

function test_save_error_cleanup(test_case)

    before = findall(groot(),'Type','figure');
    missing = fullfile(test_case.TestData.Directory,'missing'); %#ok<NASGU>
    lastwarn('','');
    [~,saved,failed] = evalc('safe_plot(@draw_test_figure,missing)');
    [message,identifier] = lastwarn();
    verifyEqual(test_case,identifier,'MATLAB:SystemicRisk');
    verifyTrue(test_case,contains(message,'The following exception occurred in the plotting function ''draw_test_figure'''));
    verifyEqual(test_case,[saved failed],[0 1]);
    verifyEqual(test_case,findall(groot(),'Type','figure'),before);
    verifyEmpty(test_case,dir(fullfile(test_case.TestData.Directory,'*.fig')));

end

function test_duplicate_figure_name(test_case)

    directory = test_case.TestData.Directory;
    before = findall(groot(),'Type','figure');
    [saved,failed] = safe_plot(@draw_test_figure,directory);
    assertEqual(test_case,[saved failed],[1 0]);
    original = dir(fullfile(directory,'dataset_fixture.fig'));
    lastwarn('','');
    [~,saved,failed] = evalc('safe_plot(@draw_test_figure,directory)');
    [message,identifier] = lastwarn();
    verifyEqual(test_case,identifier,'MATLAB:SystemicRisk');
    verifyTrue(test_case,contains(message,'The analysis figure already exists.'));
    verifyEqual(test_case,[saved failed],[0 1]);
    verifyEqual(test_case,dir(fullfile(directory,'*.fig')),original);
    verifyEqual(test_case,findall(groot(),'Type','figure'),before);

end

function test_figure_title_parent(test_case)

    f = figure('Visible','off');
    cleanup = onCleanup(@()delete(f));
    unrelated = figure('Visible','off');
    cleanup_unrelated = onCleanup(@()delete(unrelated));
    before = findall(groot(),'Type','figure');
    figure_title(f,'Fixture title');
    verifyEqual(test_case,numel(findobj(f,'Type','axes','Tag','FigureTitle')),1);
    verifyEmpty(test_case,findobj(unrelated,'Type','axes','Tag','FigureTitle'));
    verifyEqual(test_case,numel(findall(groot(),'Type','figure')),numel(before));

end

function test_connectedness_cleanup(test_case)

    directory = test_case.TestData.Directory;
    dataset = load_test_dataset();
    [t,n] = size(dataset.Returns);
    if (isfield(dataset,'Groups'))
        dataset = rmfield(dataset,'Groups');
    end
    result = struct();
    result.DCI = linspace(0,1,t).';
    result.ConnectionsInOut = ones(t,1);
    result.ConnectionsInOutOther = zeros(t,1);
    result.Degrees = ones(t,n);
    result.AverageAdjacencyMatrix = ones(n) - eye(n);
    result.AverageBetweennessCentralities = zeros(1,n);
    result.AverageClosenessCentralities = ones(1,n);
    result.AverageDegreeCentralities = ones(1,n);
    result.AverageEigenvectorCentralities = ones(1,n);
    result.AverageKatzCentralities = ones(1,n);
    result.AverageClusteringCoefficients = ones(1,n);
    settings = struct('DCIThreshold',0.5,'GrangerSignificance',0.05,'RobustPValues',false);
    unrelated = figure('Visible','off');
    cleanup = onCleanup(@()delete(unrelated));
    before = findall(groot(),'Type','figure');
    analyze_connectedness_result(result,dataset,settings,21,@save_plot);
    entries = dir(fullfile(directory,'*.fig'));
    expected = {'connectedness_indicators.fig','connectedness_network_graph.fig', ...
        'connectedness_average_adjacency_matrix.fig','connectedness_average_centrality_measures.fig'};
    verifyEqual(test_case,sort({entries.name}),sort(expected));
    verifyEqual(test_case,findall(groot(),'Type','figure'),before);
    verifyTrue(test_case,isgraphics(unrelated));

    function save_plot(handle)

        [saved,failed] = safe_plot(handle,directory);
        verifyEqual(test_case,[saved failed],[1 0]);
        verifyEqual(test_case,findall(groot(),'Type','figure'),before);

    end

end

function test_reopened_dataset_sequence(test_case)

    directory = test_case.TestData.Directory;
    dataset = load_test_dataset();
    dataset_path = fullfile(directory,'dataset.mat');
    save(dataset_path,'dataset');
    dataset = load_dataset(dataset_path);
    dataset.Crises = struct('Type',"events",'Names',"Fixture crisis", ...
        'StartDates',dataset.Dates(10),'EndDates',dataset.Dates(10));
    dataset.Equity = abs(dataset.Returns);
    analyze_dataset(dataset,21,@save_plot);

    range_directory = fullfile(directory,'ranges');
    mkdir(range_directory);
    dataset.Crises = struct('Type',"ranges",'Names',"Fixture range", ...
        'StartDates',dataset.Dates(10),'EndDates',dataset.Dates(20));
    analyze_dataset(dataset,21,@save_range_plot);

    equity = smooth_data(dataset.Equity,21);

    clear analyze_dataset sequential_plot shapiro_test figure_title;

    original_path = path();
    original_directory = pwd();
    cleanup_path = onCleanup(@()path(original_path));
    cleanup_directory = onCleanup(@()cd(original_directory));
    cd(directory);
    reset_test_path();
    assertEmpty(test_case,which('analyze_dataset'));
    assertEmpty(test_case,which('shapiro_test'));
    assertEmpty(test_case,which('figure_title'));

    entries = dir(fullfile(directory,'dataset_log_returns_time_series.fig'));
    assertEqual(test_case,numel(entries),1);
    f = openfig(fullfile(directory,entries(1).name),'new','invisible');
    cleanup = onCleanup(@()delete(f));
    tabs = findall(f,'Type','uitabgroup');
    assertEqual(test_case,numel(tabs),1);
    verifyEmpty(test_case,get(tabs,'SelectionChangedFcn'));
    verifyFalse(test_case,isappdata(f,'Function'));
    verifyFalse(test_case,isappdata(f,'Data'));
    verifyEqual(test_case,numel(tabs.Children),numel(dataset.FirmNames));
    verifyEqual(test_case,tabs.SelectedTab.Title,char(dataset.FirmNames(1)));

    for i = 1:numel(dataset.FirmNames)
        page = findall(tabs,'Type','uitab','Title',char(dataset.FirmNames(i)));
        assertEqual(test_case,numel(page),1);
        ax = findall(page,'Type','axes','Tag','SystemicRiskSequenceAxes1');
        assertEqual(test_case,numel(ax),1);
        line = findobj(ax,'Type','line');
        assertEqual(test_case,numel(line),1);
        verifyEqual(test_case,line.YData(:),dataset.Returns(:,i));
        distribution = findall(page,'Type','axes','Tag','SystemicRiskSequenceAxes2');
        assertEqual(test_case,numel(distribution),1);
        verifyNotEmpty(test_case,findobj(distribution,'Type','histogram'));
        labels = findobj(distribution,'Type','text');
        found = false;

        for j = 1:numel(labels)
            found = found || any(contains(string(labels(j).String),'Shapiro:'),'all');
        end

        verifyTrue(test_case,found);
        tabs.SelectedTab = page;
        drawnow();
        verifyEqual(test_case,tabs.SelectedTab,page);
    end

    clear cleanup;

    f = openfig(fullfile(directory,'dataset_equity_time_series.fig'),'new','invisible');
    cleanup = onCleanup(@()delete(f));
    tabs = findall(f,'Type','uitabgroup');
    assertEqual(test_case,numel(tabs),1);
    verifyEqual(test_case,tabs.SelectedTab.Title,char(dataset.FirmNames(1)));

    for i = 1:numel(dataset.FirmNames)
        page = findall(tabs,'Type','uitab','Title',char(dataset.FirmNames(i)));
        assertEqual(test_case,numel(page),1);
        ax = findall(page,'Type','axes','Tag','SystemicRiskSequenceAxes1');
        assertEqual(test_case,numel(ax),1);
        series = findobj(ax,'Type','line');
        assertEqual(test_case,numel(series),1);
        verifyEqual(test_case,series.YData(:),equity(:,i));
        tabs.SelectedTab = page;
        drawnow();
        verifyEqual(test_case,tabs.SelectedTab,page);
    end

    clear cleanup;

    entries = dir(fullfile(directory,'dataset_crises.fig'));
    assertEqual(test_case,numel(entries),1);
    f = openfig(fullfile(directory,entries(1).name),'new','invisible');
    cleanup = onCleanup(@()delete(f));
    verifyEmpty(test_case,get(f,'CreateFcn'));
    target = findobj(f,'Type','line','DisplayName','Fixture crisis');
    assertEqual(test_case,numel(target),1);
    rows = target.DataTipTemplate.DataTipRows;
    verifyEqual(test_case,string(rows(1).Label),"Crisis");
    verifyEqual(test_case,string(rows(1).Value(:)),repmat("Fixture crisis",numel(target.XData),1));

    clear cleanup;

    f = openfig(fullfile(range_directory,'dataset_crises.fig'),'new','invisible');
    cleanup = onCleanup(@()delete(f));
    verifyEmpty(test_case,get(f,'CreateFcn'));
    target = findobj(f,'Type','patch','DisplayName','Fixture range');
    assertEqual(test_case,numel(target),1);
    if (isprop(target,'DataTipTemplate'))
        rows = target.DataTipTemplate.DataTipRows;
        verifyEqual(test_case,string(rows(1).Label),"Crisis");
        verifyEqual(test_case,string(rows(1).Value(:)),repmat("Fixture range",numel(target.XData),1));
    end

    legends = findall(f,'Type','legend');
    assertEqual(test_case,numel(legends),1);
    verifyEqual(test_case,string(legends.String),"Fixture range");

    function save_range_plot(handle)

        [saved,failed] = safe_plot(handle,range_directory);
        verifyEqual(test_case,[saved failed],[1 0]);

    end

    function save_plot(handle)

        [saved,failed] = safe_plot(handle,directory);
        verifyEqual(test_case,[saved failed],[1 0]);

    end

end

function draw_test_figure(id)

    f = figure('Name','dataset_fixture','Tag',id,'Visible','off');
    ax = axes('Parent',f);
    plot(ax,1:3,[1 4 9]);

end

function draw_failed_figure(id)

    draw_test_figure(id);
    error('SystemicRisk:TestPlotFailure','Expected plotting failure.');

end

function reset_test_path()

    restoredefaultpath();
    rehash();

end
