function tests = test_smooth_data()

    tests = functiontests(localfunctions);

end

function setupOnce(test_case)

    root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
    test_case.applyFixture(matlab.unittest.fixtures.PathFixture(fullfile(root,"Core","Utilities")));

end

function test_symmetric_endpoints(test_case)

    data = [10;20;40;30;80;60;90;90];
    expected = [10;70/3;36;46;60;70;80;90];
    verifyEqual(test_case,smooth_data(data,5),expected,'AbsTol',1e-12);
    verifyEqual(test_case,smooth_data([data 2 .* data],5),[expected 2 .* expected],'AbsTol',1e-12);

end

function test_missing_values(test_case)

    data = [10;20;NaN;40;50];
    expected = [10;15;NaN;45;50];
    actual = smooth_data(data,3);
    verifyEqual(test_case,isnan(actual),isnan(expected));
    verifyEqual(test_case,actual(~isnan(expected)),expected(~isnan(expected)),'AbsTol',1e-12);

    data = [10;NaN;NaN;40;50;NaN;70];
    actual = smooth_data(data,5);
    expected = [10;NaN;NaN;45;160/3;NaN;70];
    verifyEqual(test_case,isnan(actual),isnan(expected));
    verifyEqual(test_case,actual(~isnan(expected)),expected(~isnan(expected)),'AbsTol',1e-12);
    verifyTrue(test_case,all(isnan(smooth_data(NaN(5,1),5))));

end

function test_identity(test_case)

    data = [1 NaN;NaN 2;3 4];
    verifyTrue(test_case,isequaln(smooth_data(data,1),data));

end

function test_even_window(test_case)

    data = (1:5).';
    verifyError(test_case,@()smooth_data(data,2),'SystemicRisk:InvalidSmoothingWindow');
    verifyError(test_case,@()smooth_data(data,4),'SystemicRisk:InvalidSmoothingWindow');

end
