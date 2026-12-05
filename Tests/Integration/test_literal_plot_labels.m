function tests = test_literal_plot_labels()

    tests = functiontests(localfunctions);

end

function setupOnce(test_case)

    root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
    test_case.applyFixture(matlab.unittest.fixtures.PathFixture(fullfile(root,'Functions','Plotting')));
    test_case.applyFixture(matlab.unittest.fixtures.PathFixture(fullfile(root,'Functions','Utilities')));

end

function test_persisted_literal_labels(test_case)

    fixture = test_case.applyFixture(matlab.unittest.fixtures.TemporaryFolderFixture());
    [saved,failed] = safe_plot(@draw_fixture,string(fixture.Folder));
    assertEqual(test_case,[saved failed],[1 0]);
    f = openfig(fullfile(fixture.Folder,'literal_fixture.fig'),'new','invisible');
    cleanup = onCleanup(@()delete(f));
    ax = findobj(f,'Type','axes');
    verifyEqual(test_case,ax.TickLabelInterpreter,'none');
    verifyEqual(test_case,reshape(string(ax.XTickLabel),[],1),["A_B";"C_D"]);
    verifyEqual(test_case,ax.Title.Interpreter,'none');
    verifyEqual(test_case,ax.Title.String,'A_B');
    l = findobj(f,'Type','legend');
    verifyEqual(test_case,l.Interpreter,'none');

end

function draw_fixture(id)

    f = figure('Name','literal_fixture','Tag',id,'Visible','off');
    ax = axes('Parent',f);
    plot(ax,1:2,[1 2],'DisplayName','A_B');
    set(ax,'XTick',1:2,'XTickLabel',{'A_B','C_D'});
    title(ax,'A_B');
    legend(ax,'show');

end
