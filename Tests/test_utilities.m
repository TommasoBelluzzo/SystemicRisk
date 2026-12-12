function tests = test_utilities()

    tests = functiontests(localfunctions);

end

function setupOnce(test_case)

    root = fileparts(fileparts(mfilename('fullpath')));
    test_case.applyFixture(matlab.unittest.fixtures.PathFixture(fullfile(root,'Core','Data')));
    test_case.applyFixture(matlab.unittest.fixtures.PathFixture(fullfile(root,'Functions','Data')));

end

function test_extract_rolling_windows_legacy_initial_windows(test_case)

    data = reshape(1:16,8,2);

    windows = extract_rolling_windows(data,5,false);

    verifySize(test_case,windows,[8 1]);
    verifyEqual(test_case,windows{1},data(1:5,:));
    verifyEqual(test_case,windows{5},data(1:5,:));
    verifyEqual(test_case,windows{end},data(4:8,:));

end

function test_extract_rolling_windows_short_sample(test_case)

    data = reshape(1:8,4,2);

    windows = extract_rolling_windows(data,5,true);

    verifyEqual(test_case,windows,{data});

end

function test_extract_rolling_windows_truncated_windows(test_case)

    data = reshape(1:16,8,2);

    windows = extract_rolling_windows(data,5,true);

    verifySize(test_case,windows,[4 1]);
    verifyEqual(test_case,windows{1},data(1:5,:));
    verifyEqual(test_case,windows{end},data(4:8,:));

end

function test_forward_roll_data_calendar_months(test_case)

    dates = [datetime(2023,12,28); datetime(2023,12,29); datetime(2024,1,2); datetime(2024,1,31); ...
        datetime(2024,2,29); datetime(2024,3,4); datetime(2024,5,1); datetime(2024,5,2)];
    data = [(1:8).' (11:18).'];

    verifyEqual(test_case,forward_roll_data(data,dates,0),data);
    verifyEqual(test_case,forward_roll_data(data,dates,1),data([1 1 3 3 5 6 7 7],:));
    verifyEqual(test_case,forward_roll_data(data,dates,2),data([1 1 1 1 5 5 7 7],:));

end

function test_get_distress_offsets(test_case)

    dates = datetime(2020,1,(1:3).');
    distress_dates = [NaT dates(2) dates(1)];

    verifyEqual(test_case,get_distress_offsets(dates,distress_dates),[NaN 2 1]);

end

function test_sanitize_data_elapsed_day_interpolation(test_case)

    dates = [datetime(2024,2,28); datetime(2024,2,29); datetime(2024,3,1); ...
        datetime(2024,3,4); datetime(2024,3,6)];
    x = days(dates - dates(1));

    verifyEqual(test_case,x,[0; 1; 2; 5; 7]);

    expected = [0; 1; 8; 125; 343];
    data = expected;
    data(3) = NaN;

    verifyEqual(test_case,sanitize_data(data,x,[],[]),expected,AbsTol=1e-10);
    verifyEqual(test_case,sanitize_data(data,x + 10000,[],[]),expected,AbsTol=1e-10);

end

function test_smooth_data_identity(test_case)

    data = [1 NaN;NaN 2;3 4];

    verifyTrue(test_case,isequaln(smooth_data(data,1),data));

end

function test_smooth_data_missing_values(test_case)

    data = [10;20;NaN;40;50];
    expected = [10;15;NaN;45;50];

    actual = smooth_data(data,3);

    verifyEqual(test_case,isnan(actual),isnan(expected));
    verifyEqual(test_case,actual(~isnan(expected)),expected(~isnan(expected)),AbsTol=1e-12);

    data = [10;NaN;NaN;40;50;NaN;70];

    actual = smooth_data(data,5);
    expected = [10;NaN;NaN;45;160/3;NaN;70];

    verifyEqual(test_case,isnan(actual),isnan(expected));
    verifyEqual(test_case,actual(~isnan(expected)),expected(~isnan(expected)),AbsTol=1e-12);

    verifyTrue(test_case,all(isnan(smooth_data(NaN(5,1),5))));

end

function test_smooth_data_symmetric_endpoints(test_case)

    data = [10;20;40;30;80;60;90;90];
    expected = [10;70/3;36;46;60;70;80;90];

    verifyEqual(test_case,smooth_data(data,5),expected,AbsTol=1e-12);
    verifyEqual(test_case,smooth_data([data 2 .* data],5),[expected 2 .* expected],AbsTol=1e-12);

end
