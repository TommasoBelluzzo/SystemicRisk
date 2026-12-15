function tests = test_granger_causality()

    tests = functiontests(localfunctions);

end

function setupOnce(test_case)

    root = string(fileparts(fileparts(mfilename('fullpath'))));
    test_case.applyFixture(matlab.unittest.fixtures.PathFixture(fullfile(root,'Core','Stats')));
    test_case.applyFixture(matlab.unittest.fixtures.PathFixture(fullfile(root,'Core','Models')));

end

function test_nested_f_test(test_case)

    x = [6 -5 -7 -4 -2 6 -1 -8 -3 NaN 6 4 9 -6 7 -8 1 -4 -6 3 -4 1 -5 -7 5 -1 3 3 8 -1 -5 3 8 9 7 3].';
    y = [-2 -2 -9 -6 -3 -3 2 0 4 7 7 5 9 -3 8 8 -5 -1 NaN 4 4 -7 0 -8 9 -6 -1 7 0 3 0 7 2 3 -1 -2].';

    [h0,stat,cv,lag_r,lag_u] = granger_causality(x,y,0.05,3,'FPE');

    % Independent common-sample OLS reference: 26 observations, five coefficients.
    % The legacy FPE formula instead selects three restricted lags.
    verifyEqual(test_case,lag_r,1);
    verifyEqual(test_case,lag_u,3);
    verifyEqual(test_case,stat,1.850154049340812,AbsTol=1e-10);
    verifyEqual(test_case,cv,3.0724669863968774,AbsTol=1e-10);
    verifyTrue(test_case,h0);

    [~,stat,cv,lag_r,lag_u] = granger_causality(x,y,0.05,1,'AIC');

    valid = isfinite(x(2:end)) & isfinite(x(1:end-1)) & isfinite(y(1:end-1));
    target = x(2:end);
    design = [ones(numel(x)-1,1) x(1:end-1) y(1:end-1)];
    target = target(valid);
    design = design(valid,:);
    [~,~,er] = regress(target,design(:,1:2));
    [~,~,eu] = regress(target,design);
    df = numel(target) - 3;

    verifyEqual(test_case,[lag_r lag_u],[1 1]);
    verifyEqual(test_case,stat,((er.' * er) - (eu.' * eu)) / ((eu.' * eu) / df),AbsTol=1e-10);
    verifyEqual(test_case,cv,finv(0.95,1,df),AbsTol=1e-12);

end

function test_unavailable_regressions(test_case)

    x = [1 3 2 4 8 1 5 7 2 9 4 1].';
    inputs = {x x; ones(size(x)) x; x ones(size(x)); x(1:3) x(1:3); (1:12).' x; x NaN(size(x))};

    for i = 1:size(inputs,1)
        [h0,stat,cv] = granger_causality(inputs{i,1},inputs{i,2},0.05,1,'AIC');

        verifyTrue(test_case,h0);
        verifyTrue(test_case,isnan(stat));
        verifyTrue(test_case,isnan(cv));
    end

end

function test_two_sided_ols_adjacency(test_case)

    x = [-2 5 7 5 3 -7 -8 1 2 5 3 7 -2 -1 4 -5 8 -4 7 7].';
    y = [2 2 3 -3 -5 2 5 4 -4 1 1 -5 8 -2 -8 -8 5 -8 0 -6].';
    r = [x y];

    % Independent intercept-inclusive reference: 19 observations, 16 residual degrees of freedom.
    % Student-t statistic -1.7656576764647365, two-sided p = 0.09652590563022667.
    % A two-sided normal test would already reject at 0.085.
    am = causal_adjacency(r,0.085,false);
    verifyEqual(test_case,am(1,2),0);

    pval = 0.09652590563022667;
    am = causal_adjacency(r,pval-1e-8,false);
    verifyEqual(test_case,am(1,2),0);
    am = causal_adjacency(r,pval+1e-8,false);
    verifyEqual(test_case,am(1,2),1);
    verifyEqual(test_case,causal_adjacency([-x y],pval+1e-8,false),am);
    verifyEqual(test_case,causal_adjacency(r+[10 -7],pval+1e-8,false),am);
    verifyEqual(test_case,diag(am),zeros(2,1));

end

function test_hac_adjacency(test_case)

    x = [8 6 4 6 -5 -5 5 -5 2 0 -3 4 0 3 -7 8 5 -7 3 0 -2 -3 -2 2 -8].';
    y = [-8 -1 -3 3 -7 0 8 8 2 -4 0 5 8 3 -2 1 -1 1 0 -8 -8 3 -8 1 -3].';
    r = [x y];

    % Independent intercept-inclusive Bartlett sandwich: 24 observations, bandwidth 5.
    % The legacy lag-dependent denominator gives p = 0.04855518019034105.
    pval = 0.06223684008126349;
    am = causal_adjacency(r,0.055,true,0.2);
    verifyEqual(test_case,am(1,2),0);
    am = causal_adjacency(r,pval-1e-8,true,0.2);
    verifyEqual(test_case,am(1,2),0);
    am = causal_adjacency(r,pval+1e-8,true,0.2);
    verifyEqual(test_case,am(1,2),1);
    verifyEqual(test_case,causal_adjacency([-x y],pval+1e-8,true,0.2),am);
    verifyEqual(test_case,causal_adjacency(r+[10 -7],pval+1e-8,true,0.2),am);
    verifyEqual(test_case,diag(am),zeros(2,1));

end

function test_invalid_adjacency(test_case)

    x = [1 3 2 4 8 1 5 7 2 9 4 1].';
    inputs = {[x x] [x zeros(size(x))] [x NaN(size(x))] [x Inf(size(x))] [x(1:3) x(2:4)] [x(1:4) x(2:5)] [x ones(size(x))] [x x+3]};

    for rp = [false true]
        for i = 1:numel(inputs)
            verifyEqual(test_case,causal_adjacency(inputs{i},0.05,rp),zeros(2));
        end
    end

end
