function tests = test_kmv_cca()

    tests = functiontests(localfunctions);

end

function setupOnce(test_case)

    root = fileparts(fileparts(mfilename('fullpath')));
    test_case.applyFixture(matlab.unittest.fixtures.PathFixture(fullfile(root,'Core','Models')));
    test_case.applyFixture(matlab.unittest.fixtures.PathFixture(fullfile(root,'Core','Metrics')));

end

function test_cca_deterministic_prices(test_case)

    va = [0; 0; 80; 100; 120; 10];
    db = [100; 100; 100; 100; 100; 0];
    cds = [0; 0.01; 0; 0.01; 0.01; 0.01];
    [el,cl,a] = contingent_claims_analysis(va,[0 0 0],cds,db,0,1);

    verifyEqual(test_case,el,[100; 100; 20; 0; 0; 0]);
    verifyEqual(test_case,cl,[100; 0; 20; 0; 0; 0]);
    verifyEqual(test_case,a,[1; 0; 1; 0; 0; 0]);

end

function test_cca_gram_charlier_bounds(test_case)

    % Deliberately extreme moments violate the upper bound and the positive
    % intrinsic lower bound, respectively, despite finite option prices.
    dbd = 100 * exp(-0.02);
    expected_upper = dbd;
    expected_lower = dbd - 80;
    expected_cl = expected_lower + (dbd * expm1(-0.005));

    [el,cl,a] = contingent_claims_analysis(100,[0.2 1000 0],0.01,100,0.02,1);
    verifyEqual(test_case,el,expected_upper,AbsTol=1e-10);
    verifyEqual(test_case,cl,0);
    verifyEqual(test_case,a,0);

    [el,cl,a] = contingent_claims_analysis(80,[0.2 -100 0],0.01,100,0.02,1);
    verifyEqual(test_case,el,expected_lower,AbsTol=1e-10);
    verifyEqual(test_case,cl,expected_cl,AbsTol=1e-10);
    verifyEqual(test_case,a,expected_cl / expected_lower,AbsTol=1e-10);

end

function test_cca_gram_charlier_clipping(test_case)

    va = [100; 150; 200];
    cds = [0.01; 0.01; 0.01];
    [el,cl,a] = contingent_claims_analysis(va,[0.2 0.5 0],cds,100,0.02,1);

    % Preserve the admissible GC price and clip the negative GC prices.
    expected = [7.0662521739065625; 0; 0];
    expected_cl = expected;
    expected_cl(1) = expected(1) + (100 * exp(-0.02) * expm1(-0.005));

    verifyEqual(test_case,el,expected,AbsTol=1e-10);
    verifyEqual(test_case,cl,expected_cl,AbsTol=1e-10);
    verifyEqual(test_case,a,[expected_cl(1) / expected(1); 0; 0],AbsTol=1e-10);

end

function test_cca_maturity_and_floor(test_case)

    va = repmat(120,3,1);
    t = [0.5; 1; 2];
    cds = repmat(0.01,3,1);
    [el,cl,a] = contingent_claims_analysis(va,[0.2 -0.5 2],cds,100,0.02,t);

    % Independent numerical reference for Backus et al. equation (15).
    expected = [1.1477150043242985; 1.934166682908364; 3.6553438657257207];
    dbd = 100 .* exp(-0.02 .* t);
    multiplier = max(0.5,(100 ./ (dbd - expected)) - 1);
    expected_cl = max(expected + (dbd .* expm1(-cds .* multiplier .* t)),0);

    verifyEqual(test_case,el,expected,AbsTol=1e-10);
    verifyEqual(test_case,cl,expected_cl,AbsTol=1e-10);
    verifyEqual(test_case,a,expected_cl ./ expected,AbsTol=1e-10);

    [bsm,bsm_cl,bsm_a] = contingent_claims_analysis(va,0.2,cds,100,0.02,t);
    [gc,gc_cl,gc_a] = contingent_claims_analysis(va,[0.2 0 0],cds,100,0.02,t);
    verifyEqual(test_case,gc,bsm);
    verifyEqual(test_case,gc_cl,bsm_cl);
    verifyEqual(test_case,gc_a,bsm_a);

end

function test_cca_small_spread(test_case)

    [el,cl,a] = contingent_claims_analysis(100,0.2,1e-12,100,0.02,1);
    expected = -100 * exp(-0.02) * expm1(-0.5e-12);

    verifyEqual(test_case,el - cl,expected,AbsTol=2e-15);
    verifyEqual(test_case,a,cl / el);

end

function test_kmv_deterministic_assets(test_case)

    [va,vap] = kmv_structural(repmat(20,5,1),100,0,1,'GC');

    verifyEqual(test_case,va,repmat(120,5,1));
    verifyEqual(test_case,vap,[0 0 0]);
    assertError(test_case,@()default_metrics(va,vap(1),100,0,1),"SystemicRisk:DefaultMetricsEstimationFailed");

end

function test_kmv_scale_and_pricing(test_case)

    j = (1:120).';
    eq = 40 .* exp((0.002 .* j) + (0.05 .* sin(0.5 .* j)));
    db = 100 + (2 .* sin(0.12 .* j));
    r = 0.02;
    t = 1.5;
    [va,vap] = kmv_structural(eq,db,r,t);
    [explicit,explicit_vap] = kmv_structural(eq,db,r,t,'BSM');

    verifyEqual(test_case,va,explicit);
    verifyEqual(test_case,vap,explicit_vap);
    verifyEqual(test_case,vap,sqrt(252) * std(diff(log(va))),AbsTol=1e-12);
    dbd = db .* exp(-r * t);
    sst = vap * sqrt(t);
    d1 = (log(va ./ dbd) ./ sst) + (sst / 2);
    implied = (va .* normcdf(d1)) - (dbd .* normcdf(d1 - sst));
    verifyLessThanOrEqual(test_case,max(abs(implied - eq) ./ max(va,dbd)),1e-6);

    for scale = [1e-9 1e-6 1e6 1e9]
        [scaled,scaled_vap] = kmv_structural(eq .* scale,db .* scale,r,t);
        verifyEqual(test_case,scaled ./ scale,va,RelTol=1e-6);
        verifyEqual(test_case,scaled_vap,vap,AbsTol=1e-6);
    end

    [gc,gc_vap] = kmv_structural(eq,db,r,t,'GC');
    asset_returns = diff(log(gc));
    verifyEqual(test_case,gc,va);
    verifyEqual(test_case,gc_vap,[vap skewness(asset_returns,0) / sqrt(252) (kurtosis(asset_returns,0) - 3) / 252],AbsTol=1e-12);

end
