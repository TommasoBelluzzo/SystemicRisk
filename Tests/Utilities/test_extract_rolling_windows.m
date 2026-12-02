function tests = test_extract_rolling_windows()

    tests = functiontests(localfunctions);

end

function setupOnce(test_case)

    root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
    test_case.applyFixture(matlab.unittest.fixtures.PathFixture(fullfile(root,"Core","Utilities")));

end

function test_truncated_windows(test_case)

    data = reshape(1:16,8,2);
    windows = extract_rolling_windows(data,5,true);

    verifySize(test_case,windows,[4 1]);
    verifyEqual(test_case,windows{1},data(1:5,:));
    verifyEqual(test_case,windows{end},data(4:8,:));

end

function test_legacy_initial_windows(test_case)

    data = reshape(1:16,8,2);
    windows = extract_rolling_windows(data,5,false);

    % The legacy implementation uses a five-observation minimum.
    verifySize(test_case,windows,[8 1]);
    verifyEqual(test_case,windows{1},data(1:5,:));
    verifyEqual(test_case,windows{5},data(1:5,:));
    verifyEqual(test_case,windows{end},data(4:8,:));

end

function test_short_sample(test_case)

    data = reshape(1:8,4,2);
    windows = extract_rolling_windows(data,5,true);

    verifyEqual(test_case,windows,{data});

end
