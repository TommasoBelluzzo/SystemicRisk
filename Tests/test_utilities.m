function tests = test_utilities()

    tests = functiontests(localfunctions);

end

function setupOnce(test_case)

    root = fileparts(fileparts(mfilename('fullpath')));
    test_case.applyFixture(matlab.unittest.fixtures.PathFixture(fullfile(root,'Core','Data')));
    test_case.applyFixture(matlab.unittest.fixtures.PathFixture(fullfile(root,'Functions','Data')));

end

function test_extract_rolling_windows_initial_windows(test_case)

    data = reshape(1:50,25,2);

    windows = extract_rolling_windows(data,21,false);

    verifySize(test_case,windows,[25 1]);
    verifyTrue(test_case,all(cellfun(@isempty,windows(1:4))));

    for i = 5:25
        verifyEqual(test_case,windows{i},data(max(1,i-20):i,:));
    end

    for i = 1:25
        verifyEqual(test_case,extract_rolling_windows(data(1:i,:),21),windows(1:i));
    end

end

function test_extract_rolling_windows_short_sample(test_case)

    data = reshape(1:42,21,2);

    for i = [1 4 5 20 21]
        windows = extract_rolling_windows(data(1:i,:),21,false);

        verifySize(test_case,windows,[i 1]);
        verifyTrue(test_case,all(cellfun(@isempty,windows(1:min(4,i)))));

        for j = 5:i
            verifyEqual(test_case,windows{j},data(1:j,:));
        end

        truncated = extract_rolling_windows(data(1:i,:),21,true);

        if (i < 21)
            verifySize(test_case,truncated,[0 1]);
        else
            verifyEqual(test_case,truncated,{data});
        end
    end

    windows = extract_rolling_windows(data(1:3,:),2);

    verifyEqual(test_case,windows,{[];data(1:2,:);data(2:3,:)});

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

function test_sanitize_data_availability(test_case)

    data = [NaN NaN NaN;NaN 2 NaN;0 NaN NaN;1 NaN NaN;NaN NaN NaN;125 NaN NaN;343 NaN NaN;NaN NaN NaN];
    x = [-2;-1;0;1;2;5;7;9];
    expected = [NaN NaN NaN;NaN 2 NaN;0 2 NaN;1 2 NaN;8 2 NaN;125 2 NaN;343 2 NaN;343 2 NaN];

    actual = sanitize_data(data,x,[],[]);

    verifyEqual(test_case,isnan(actual),isnan(expected));
    verifyEqual(test_case,actual(~isnan(expected)),expected(~isnan(expected)),AbsTol=1e-10);

    actual = sanitize_data(data,x,[],[1 200]);
    expected(~isnan(expected)) = min(max(expected(~isnan(expected)),1),200);

    verifyEqual(test_case,isnan(actual),isnan(expected));
    verifyEqual(test_case,actual(~isnan(expected)),expected(~isnan(expected)),AbsTol=1e-10);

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

function test_sanitize_data_outlier_windows(test_case)

    for n = [1 2 5 10 15 20 21 22 1050]
        data = [NaN;NaN;ones(n,1)];

        if (n >= 5)
            data(2+ceil(n/2)) = 100;
        end

        actual = sanitize_data(data,[],21,[]);

        verifyTrue(test_case,all(isnan(actual(1:2))));
        verifyEqual(test_case,actual(3:end),ones(n,1),AbsTol=1e-12);
    end

    data = [NaN;100;1;1;1;100];
    actual = sanitize_data(data,[],21,[]);

    verifyTrue(test_case,isnan(actual(1)));
    verifyEqual(test_case,actual(2:end),ones(5,1),AbsTol=1e-12);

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
