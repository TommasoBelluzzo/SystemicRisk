function tests = test_component_metrics()

    tests = functiontests(localfunctions);

end

function setupOnce(test_case)

    root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
    test_case.applyFixture(matlab.unittest.fixtures.PathFixture(fullfile(root,"Core","Metrics")));

end

function test_diagonal_covariance(test_case)

    % Zero-free, orthogonal centered columns with unequal variances.
    r = [-3 1; -2 -1; -1 -1; 1 -1; 2 -1; 3 1];
    [ar,cs,ti] = component_metrics(r,0.2);

    verifyEqual(test_case,ar,0.84,AbsTol=1e-12);
    verifyEqual(test_case,cs,1,AbsTol=1e-12);
    verifyEqual(test_case,ti,33/7,AbsTol=1e-12);

end

function test_correlated_covariance(test_case)

    r = [-3 1; -2 -1; -1 -1; 1 -1; 2 -1; 3 1];
    r(:,2) = r(:,2) + 0.25 .* r(:,1);

    [ar,cs,ti] = component_metrics(r,0.2);

    % Independent double-precision references for the legacy covariance window.
    verifyEqual(test_case,ar,0.858711123765771,AbsTol=1e-12);
    verifyEqual(test_case,cs,0.7008995502248875,AbsTol=1e-12);
    verifyEqual(test_case,ti,33/7,AbsTol=1e-12);

end

function test_missing_column_legacy_behavior(test_case)

    r = [-3 1; -2 -1; -1 -1; 1 -1; 2 -1; 3 1];
    [ar,cs,ti] = component_metrics([r [NaN; 1; 2; 3; 4; 5]],0.2);

    verifyEqual(test_case,ar,0.84,AbsTol=1e-12);
    verifyEqual(test_case,cs,1,AbsTol=1e-12);
    verifyEqual(test_case,ti,33/7,AbsTol=1e-12);

end
