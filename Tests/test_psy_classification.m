function tests = test_psy_classification()

    tests = functiontests(localfunctions);

end

function test_classification_and_boundaries(test_case)

    history = 100 * ones(20,1);
    episodes = {[100 110 120 130 140 125 110 95 90 85], [100 90 80 70 60 70 80 90 100 110], 100:10:190, 100:-8:28, 100 * ones(1,10)};
    p = history;
    boundaries = zeros(5,2);

    for i = 1:5
        a = numel(p) + 1;
        p = [p; episodes{i}(:)]; %#ok<AGROW>
        boundaries(i,:) = [a numel(p)];
        p = [p; 100 * ones(253,1)]; %#ok<AGROW>
    end

    [detection,breakdown] = psy_classification(p,boundaries);
    verifyEqual(test_case,breakdown(:,[1 3]),boundaries);
    verifyEqual(test_case,breakdown(:,4),[1; 2; 3; 4; 0]);
    verifyEqual(test_case,breakdown(1:2,2),boundaries(1:2,1) + 4);
    verifyTrue(test_case,all(isnan(breakdown(3:5,2))));
    verifyEqual(test_case,sum(detection,1),[10 20 20 10 10 10]);
    verifyEqual(test_case,sum(detection(:,[1 4 5 6]),2),sum(detection(:,2:3),2));
    verifyTrue(test_case,all(sum(detection(:,[1 4 5 6]),2) <= 1));
    verifyTrue(test_case,all(sum(detection(:,2:3),2) <= 1));

    expected = false(numel(p),2);
    expected(boundaries(1,1):breakdown(1,2),1) = true;
    expected(breakdown(1,2)+1:boundaries(1,2),2) = true;
    expected(boundaries(2,1):breakdown(2,2),2) = true;
    expected(breakdown(2,2)+1:boundaries(2,2),1) = true;
    expected(boundaries(3,1):boundaries(3,2),1) = true;
    expected(boundaries(4,1):boundaries(4,2),2) = true;
    verifyEqual(test_case,detection(:,2:3),expected);

end

function test_empty_and_invalid_history(test_case)

    [detection,breakdown] = psy_classification(ones(10,1),zeros(0,2));
    verifySize(test_case,detection,[10 6]);
    verifySize(test_case,breakdown,[0 4]);
    verifyFalse(test_case,any(detection,'all'));

    [detection,breakdown] = psy_classification((1:10).',[1 10]);
    verifyEqual(test_case,breakdown,[1 NaN 10 0]);
    verifyFalse(test_case,any(detection,'all'));

end
