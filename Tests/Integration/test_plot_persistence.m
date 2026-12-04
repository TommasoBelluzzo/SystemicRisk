function tests = test_plot_persistence()

    tests = functiontests(localfunctions);

end

function setupOnce(test_case)

    root = string(fileparts(fileparts(fileparts(mfilename('fullpath')))));
    paths = {
        fullfile(root,'Core','Utilities')
        fullfile(root,'Functions','Data')
        fullfile(root,'Functions','Dataset')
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
    [saved,failed] = safe_plot(@draw_test_figure,directory,"dataset",1);
    verifyEqual(test_case,[saved failed],[1 0]);
    verifyEqual(test_case,findall(groot(),'Type','figure'),before);
    entries = dir(fullfile(directory,'*.fig'));
    assertEqual(test_case,numel(entries),1);
    f = openfig(fullfile(directory,entries(1).name),'new','invisible');
    cleanup_fig = onCleanup(@()delete(f));
    verifyEqual(test_case,get(f,'Name'),'Fixture');
    verifyEqual(test_case,get(findobj(f,'Type','line'),'YData'),[1 4 9]);
    verifyTrue(test_case,isgraphics(unrelated));

end

function test_plot_error_cleanup(test_case)

    before = findall(groot(),'Type','figure');
    lastwarn('','');
    [~,saved,failed] = evalc('safe_plot(@draw_failed_figure,test_case.TestData.Directory,"dataset",1)');
    [message,identifier] = lastwarn();
    verifyEqual(test_case,identifier,'MATLAB:SystemicRisk');
    verifyTrue(test_case,contains(message,'Expected plotting failure.'));
    verifyEqual(test_case,[saved failed],[0 1]);
    verifyEqual(test_case,findall(groot(),'Type','figure'),before);
    verifyEmpty(test_case,dir(fullfile(test_case.TestData.Directory,'*.fig')));

end

function test_save_error_cleanup(test_case)

    before = findall(groot(),'Type','figure');
    missing = fullfile(test_case.TestData.Directory,'missing');
    lastwarn('','');
    [~,saved,failed] = evalc('safe_plot(@draw_test_figure,missing,"dataset",1)');
    [message,identifier] = lastwarn();
    verifyEqual(test_case,identifier,'MATLAB:SystemicRisk');
    verifyTrue(test_case,contains(message,'The following exception occurred in the plotting function ''draw_test_figure'''));
    verifyEqual(test_case,[saved failed],[0 1]);
    verifyEqual(test_case,findall(groot(),'Type','figure'),before);
    verifyEmpty(test_case,dir(fullfile(test_case.TestData.Directory,'*.fig')));

end

function test_reopened_dataset_sequence(test_case)

    % Exercise the real analyzer, nested page-drawing handle, restored axes
    % and both buttons after the original plotting workspace has returned.
    directory = test_case.TestData.Directory;
    dataset = load_test_dataset();
    path = fullfile(directory,'dataset.mat');
    save(path,'dataset');
    dataset = load_dataset(path);
    dataset.Crises = struct('Type',"events",'Names',"Fixture crisis", ...
        'StartDates',dataset.Dates(10),'EndDates',dataset.Dates(10));
    index = 0;
    analyze_dataset(dataset,21,@save_plot);
    entries = dir(fullfile(directory,'*log_returns_time_series.fig'));
    assertEqual(test_case,numel(entries),1);
    clear analyze_dataset sequential_plot switch_time_series;
    f = openfig(fullfile(directory,entries(1).name),'new','invisible');
    cleanup = onCleanup(@()delete(f));
    next = findobj(f,'Type','uicontrol','String','Next');
    previous = findobj(f,'Type','uicontrol','String','Previous');
    assertEqual(test_case,numel(next),1);
    assertEqual(test_case,numel(previous),1);
    verifyEqual(test_case,getappdata(f,'Offset'),1);
    first_axis = findobj(f,'Type','axes','Tag','SystemicRiskSequenceAxes1');
    assertEqual(test_case,numel(first_axis),1);
    first_title = get(findobj(f,'Type','text','Parent',findobj(f,'Type','axes','Tag','FigureTitle')),'String');
    callback = get(next,'Callback');
    callback(next,[]);
    verifyEqual(test_case,getappdata(f,'Offset'),2);
    verifyEqual(test_case,get(previous,'Enable'),'on');
    second_title = get(findobj(f,'Type','text','Parent',findobj(f,'Type','axes','Tag','FigureTitle')),'String');
    verifyNotEqual(test_case,second_title,first_title);
    callback = get(previous,'Callback');
    callback(previous,[]);
    verifyEqual(test_case,getappdata(f,'Offset'),1);
    verifyEqual(test_case,get(previous,'Enable'),'off');
    verifyNotEmpty(test_case,findobj(f,'Type','axes','Tag','SystemicRiskSequenceAxes1'));
    clear cleanup;

    entries = dir(fullfile(directory,'*dataset_crises.fig'));
    assertEqual(test_case,numel(entries),1);
    f = openfig(fullfile(directory,entries(1).name),'new','invisible');
    cleanup = onCleanup(@()delete(f));
    dcm = datacursormode(f);
    callback = get(dcm,'UpdateFcn');
    assertTrue(test_case,isa(callback,'function_handle'));
    target = findobj(f,'Type','line','DisplayName','Fixture crisis');
    assertEqual(test_case,numel(target),1);
    verifyEqual(test_case,callback([],struct('Target',target)),'Fixture crisis');

    function save_plot(handle)

        index = index + 1;
        safe_plot(handle,directory,"dataset",index);

    end

end

function draw_test_figure(id)

    f = figure('Name','Fixture','Tag',id,'Visible','off');
    ax = axes('Parent',f);
    plot(ax,1:3,[1 4 9]);

end

function draw_failed_figure(id)

    draw_test_figure(id);
    error('SystemicRisk:TestPlotFailure','Expected plotting failure.');

end
