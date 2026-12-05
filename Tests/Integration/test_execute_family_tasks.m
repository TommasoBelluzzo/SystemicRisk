function tests = test_execute_family_tasks()

    tests = functiontests(localfunctions);

end

function setupOnce(test_case)

    root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
    test_case.applyFixture(matlab.unittest.fixtures.PathFixture(fullfile(root,'Functions','Utilities')));
    test_case.applyFixture(matlab.unittest.fixtures.PathFixture(fullfile(root,'Functions','Data')));

end

function test_serial_task_order_and_shape(test_case)

    task_arguments = {{1,2},{3,4};{5,6},{7,8}};
    [results,stopped] = execute_family_tasks(@plus,task_arguments,"serial",[],[],[0 1]);
    verifyEqual(test_case,results,{3,7;11,15});
    verifyFalse(test_case,stopped);

end

function test_serial_multiple_stages(test_case)

    [first,stopped] = execute_family_tasks(@plus,{{1,2};{3,4}},"serial",[],[],[0 0.25]);
    verifyFalse(test_case,stopped);
    task_arguments = {{first{1},2};{first{2},2}};
    [second,stopped] = execute_family_tasks(@times,task_arguments,"serial",[],[],[0.25 1]);
    verifyFalse(test_case,stopped);
    verifyEqual(test_case,second,{6;14});

end

function test_task_error_propagates(test_case)

    verifyError(test_case,@()execute_family_tasks(@failing_task,{{1}},"serial",[],[],[0 1]),'SystemicRisk:TestTaskFailure');

end

function test_parallel_mode_requires_pool(test_case)

    verifyError(test_case,@()execute_family_tasks(@plus,{{1,2}},"parallel",[],[],[0 1]),'SystemicRisk:InvalidExecutionPool');

end

function test_invalid_progress_interval(test_case)

    verifyError(test_case,@()execute_family_tasks(@plus,{{1,2}},"serial",[],[],[0.8 0.2]),'SystemicRisk:InvalidProgressRange');

end

function test_progress_disabled(test_case)

    [bar,cleanup] = open_family_progress(false,'Calculating test measures...');
    verifyEmpty(test_case,bar);
    verifyEmpty(test_case,cleanup);
    verifyFalse(test_case,update_family_progress(bar));
    verifyFalse(test_case,update_family_progress(bar,1,'Finished.'));

end

function test_distress_offsets(test_case)

    dates = datetime(2020,1,(1:3).');
    distress_dates = [NaT dates(2) dates(1)];
    verifyEqual(test_case,get_distress_offsets(dates,distress_dates),[NaN 2 1]);

end

function value = failing_task(~) %#ok<STOUT>

    error('SystemicRisk:TestTaskFailure','Expected task failure.');

end
