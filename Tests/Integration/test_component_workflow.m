function tests = test_component_workflow()

    tests = functiontests(localfunctions);

end

function setupOnce(test_case)

    root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
    test_case.applyFixture(matlab.unittest.fixtures.PathFixture(fullfile(root,"Core","Metrics")));
    test_case.applyFixture(matlab.unittest.fixtures.PathFixture(fullfile(root,"Core","Utilities")));
    test_case.applyFixture(matlab.unittest.fixtures.PathFixture(fullfile(root,"Tests","Fixtures")));

end

function test_component_window(test_case)

    % Use the complete 252-observation shared reference dataset.
    dataset = load_test_dataset();
    n = size(dataset.Returns,2);

    r = dataset.Returns;
    assertTrue(test_case,all(isfinite(r),'all'));
    rp = mean(r,2);

    % The legacy component_metrics randomly perturbs zero returns.
    original_rng = rng();
    test_case.addTeardown(@rng,original_rng);
    rng(0,'twister');

    [ar,cs,ti] = component_metrics(r,0.2);
    [coefficients,scores,explained] = pca_shorthand(r,true);
    [var_np,var_gpd,var_gev,var_sged] = catfin(rp,1-0.99,0.98,0.05);

    verifyTrue(test_case,isfinite(ar) && ar >= 0 && ar <= 1);
    verifyTrue(test_case,isfinite(cs) && cs >= 0);
    verifyTrue(test_case,isfinite(ti) && ti >= 0);
    verifySize(test_case,coefficients,[n n]);
    verifySize(test_case,scores,[252 n]);
    verifyEqual(test_case,sum(explained),100,AbsTol=1e-8);

    % Independent reference for the exponentially weighted empirical quantile.
    verifyEqual(test_case,var_np,-0.05444759792717169,AbsTol=1e-12);
    verifyTrue(test_case,isfinite(var_gpd) && var_gpd <= 0);
    verifyTrue(test_case,isfinite(var_gev) && var_gev <= 0);
    % The existing SGED implementation explicitly permits estimation failure.
    verifyTrue(test_case,isnan(var_sged) || (isfinite(var_sged) && var_sged <= 0));

end
