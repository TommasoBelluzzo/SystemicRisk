function tests = test_kendall_rankings()

    tests = functiontests(localfunctions);

end

function setupOnce(test_case)

    root = string(fileparts(fileparts(mfilename('fullpath'))));
    test_case.applyFixture(matlab.unittest.fixtures.PathFixture(fullfile(root,'Core','Metrics')));

end

function test_strict_rankings(test_case)

    a = repmat([1 2 4 3],5,1);
    b = repmat([1 3 4 2],5,1);

    [rc,rs] = kendall_rankings({a,a});
    verifyEqual(test_case,rc,ones(2),AbsTol=1e-12);
    verifyEqual(test_case,rs,[1 1],AbsTol=1e-12);

    [rc,rs] = kendall_rankings({a,-a});
    verifyEqual(test_case,rc,eye(2),AbsTol=1e-12);
    verifyEqual(test_case,rs,[1 1],AbsTol=1e-12);

    % Strict ranks differ by squared distance two, so W = 1 - 2/20.
    [rc,rs] = kendall_rankings({a,b});
    verifyEqual(test_case,rc,[1 0.9; 0.9 1],AbsTol=1e-12);
    verifyEqual(test_case,rs,[1 1],AbsTol=1e-12);

end

function test_ties(test_case)

    a = repmat([0 0 1 2],5,1);
    b = repmat([0 1 1 2],5,1);
    c = zeros(5,4);

    [rc,rs] = kendall_rankings({a,a});
    verifyEqual(test_case,rc,ones(2),AbsTol=1e-12);
    verifyEqual(test_case,rs,[1 1],AbsTol=1e-12);

    % Rank sums [2.5 4 5.5 8], mean 5, S = 16.5; each tie correction is 6.
    expected = (12 * 16.5) / (4 * (4^3 - 4) - 2 * (6 + 6));
    [rc,rs] = kendall_rankings({a,b});
    verifyEqual(test_case,rc,[1 expected; expected 1],AbsTol=1e-12);
    verifyEqual(test_case,rs,[1 1],AbsTol=1e-12);

    [rc,rs] = kendall_rankings({a,c});
    verifyEqual(test_case,rc,[1 0.5; 0.5 1],AbsTol=1e-12);
    verifyEqual(test_case,rs(1),1,AbsTol=1e-12);
    verifyTrue(test_case,isnan(rs(2)));

    [rc,rs] = kendall_rankings({c,c});
    verifyTrue(test_case,isequaln(rc,[1 NaN; NaN 1]));
    verifyTrue(test_case,all(isnan(rs)));

end

function test_common_entities(test_case)

    a = repmat([1 NaN 3 4 Inf],5,1);
    b = repmat([3 2 1 4 5],5,1);

    % Common entities 1, 3 and 4 have ranks [1 2 3] and [2 1 3].
    [rc,rs] = kendall_rankings({a,b});
    verifyEqual(test_case,rc,[1 0.75; 0.75 1],AbsTol=1e-12);
    verifyEqual(test_case,rs,[1 1],AbsTol=1e-12);

    a(:,3:4) = NaN;
    [rc,rs] = kendall_rankings({a,b});
    verifyTrue(test_case,isequaln(rc,[1 NaN; NaN 1]));
    verifyTrue(test_case,isnan(rs(1)));
    verifyEqual(test_case,rs(2),1,AbsTol=1e-12);

    [rc,rs] = kendall_rankings({NaN(5,5),NaN(5,5)});
    verifyTrue(test_case,isequaln(rc,[1 NaN; NaN 1]));
    verifyTrue(test_case,all(isnan(rs)));

end

function test_default_transition(test_case)

    a = repmat([1 2 3 4],5,1);
    b = a;
    a(3:end,2) = NaN;
    b(3:end,2) = NaN;
    b(3:end,[1 3 4]) = repmat([4 3 1],3,1);

    [rc,rs] = kendall_rankings({a,b});

    % Two pre-default agreements, three post-default reversals.
    verifyEqual(test_case,rc,[1 0.4; 0.4 1],AbsTol=1e-12);
    % Default alone does not change a's stability; b reverses only at default.
    verifyEqual(test_case,rs,[1 0.75],AbsTol=1e-12);

end

function test_temporal_availability(test_case)

    a = [NaN NaN NaN; 1 2 3; NaN NaN NaN; 3 2 1; 3 2 1];
    b = [1 2 3; 1 2 3; 1 2 3; 1 2 3; 3 2 1];

    [rc,rs] = kendall_rankings({a,b});
    verifyEqual(test_case,rc,[1 2/3; 2/3 1],AbsTol=1e-12);
    % The only eligible transition in a is 4 to 5, not 2 to 4.
    verifyEqual(test_case,rs,[1 0.75],AbsTol=1e-12);

end

function test_entity_permutation_and_input_format(test_case)

    a = [1 2 4 3; 1 1 3 2; 4 NaN 2 1; 3 2 1 4; 1 2 3 4];
    b = [1 3 4 2; 3 2 1 1; 4 2 1 NaN; 1 2 4 3; 4 3 2 1];
    c = [1 2 3 4; 1 2 2 4; NaN 3 1 2; 4 3 2 1; 1 2 3 4];

    [rc,rs] = kendall_rankings({a,b,c});
    order = [3 1 4 2];
    [rc_permuted,rs_permuted] = kendall_rankings({a(:,order),b(:,order),c(:,order)});
    [rc_matrix,rs_matrix] = kendall_rankings(cat(3,a,b,c));

    verifyEqual(test_case,rc_permuted,rc,AbsTol=1e-12);
    verifyEqual(test_case,rs_permuted,rs,AbsTol=1e-12);
    verifyTrue(test_case,isequaln(rc_matrix,rc));
    verifyTrue(test_case,isequaln(rs_matrix,rs));
    verifyEqual(test_case,rc,rc.');
    verifyEqual(test_case,diag(rc),ones(3,1));

end
