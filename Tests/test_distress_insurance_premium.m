function tests = test_distress_insurance_premium()

    tests = functiontests(localfunctions);

end

function setupOnce(test_case)

    root = fileparts(fileparts(mfilename('fullpath')));
    test_case.applyFixture(matlab.unittest.fixtures.PathFixture(fullfile(root,'Core','Metrics')));

end

function test_lgd_and_loss_payoff(test_case)

    % Spreads force survival probabilities to underflow; all default events
    % are deterministic. With unit LGD the payoff is exactly known.
    r = [sin((1:32).') cos((1:32).')];
    lb = [100 200];

    full = distress_insurance_premium(r,[1000 1000],lb,2,1,0.10,50,5,0.005,500);
    single = distress_insurance_premium(r,[1000 0],lb,2,1,0.10,50,5,0.005,500);
    none = distress_insurance_premium(r,[0 0],lb,2,1,0.10,50,5,0.005,500);

    verifyEqual(test_case,full,300,AbsTol=1e-12);
    verifyEqual(test_case,single,100,AbsTol=1e-12);
    verifyEqual(test_case,none,0);

end

function test_stochastic_lgd_tail(test_case)

    % All exposure is in the first firm, which defaults with probability 1.
    % LGD is triangular on [0,0.2] with mode 0.1. The expected loss above
    % 0.15 is 100 * integral of x*(0.2-x)/0.01 from 0.15 to 0.2.
    % A fixed-mean LGD model would incorrectly return zero.
    r = [sin((1:32).') cos((1:32).')];
    original_rng = rng();
    test_case.addTeardown(@rng,original_rng);
    rng(41,'twister');

    actual = distress_insurance_premium(r,[1000 0],[100 0],2,0.1,0.15,150,5,0.005,500);
    expected = 100 * ((0.2 * (0.2^2 - 0.15^2) / 2) - ((0.2^3 - 0.15^3) / 3)) / 0.01;

    verifyGreaterThan(test_case,actual,0);
    verifyEqual(test_case,actual,expected,AbsTol=0.5);

end

function test_stochastic_lgd_reproducibility(test_case)

    r = [sin((1:32).') cos((1:32).')];
    original_rng = rng();
    test_case.addTeardown(@rng,original_rng);
    rng(19,'twister');
    first = distress_insurance_premium(r,[0.04 0.09],[100 200],2,0.55,0.10,50,5,0.005,500);
    rng(19,'twister');
    second = distress_insurance_premium(r,[0.04 0.09],[100 200],2,0.55,0.10,50,5,0.005,500);

    verifyTrue(test_case,isreal(first) && isfinite(first) && first >= 0);
    verifyEqual(test_case,first,second);

end

function test_unattainable_loss_threshold(test_case)

    r = [sin((1:32).') cos((1:32).')];
    original_rng = rng();
    test_case.addTeardown(@rng,original_rng);
    rng(17,'twister');

    % With mean LGD 0.025, the triangular support ends at 0.05.
    % Even simultaneous default of both firms cannot exceed 0.10.
    dip = distress_insurance_premium(r,[0.02 0.03],[100 200],2,0.025,0.10,50,5,0.005,500);
    verifyEqual(test_case,dip,0);

end

function test_cca_decimal_spreads(test_case)

    [el,cl,a] = contingent_claims_analysis(100,0.2,1.2,100,0.02,1);
    [els,cls,as] = contingent_claims_analysis([100;100],0.2,[1.2;0.001],[100;100],[0.02;0.02],[1;1]);

    verifyGreaterThan(test_case,el,0);
    verifyEqual(test_case,cl,0);
    verifyEqual(test_case,a,0);
    verifyEqual(test_case,els(1),el,AbsTol=1e-12);
    verifyEqual(test_case,cls(1),cl,AbsTol=1e-12);
    verifyEqual(test_case,as(1),a,AbsTol=1e-12);
    verifyGreaterThan(test_case,cls(2),0);

end
