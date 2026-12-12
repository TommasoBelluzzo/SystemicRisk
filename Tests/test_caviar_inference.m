function tests = test_caviar_inference()

    tests = functiontests(localfunctions);

end

function setupOnce(test_case)

    root = string(fileparts(fileparts(mfilename('fullpath'))));
    test_case.applyFixture(matlab.unittest.fixtures.PathFixture(fullfile(root,'Core','Metrics')));
    fixture = test_case.applyFixture(matlab.unittest.fixtures.TemporaryFolderFixture());
    test_case.applyFixture(matlab.unittest.fixtures.PathFixture(fixture.Folder));
    test_case.TestData.ProbeDirectory = fixture.Folder;
    test_case.TestData.Source = fileread(fullfile(root,'Core','Metrics','bivariate_caviar.m'));

    % Reproduce the synthetic 252-observation inference benchmark.
    original_rng = rng();
    cleanup_rng = onCleanup(@()rng(original_rng));
    rng(41,'twister');
    z = randn(1000,2);
    clear cleanup_rng;
    z(:,2) = (0.55 .* z(:,1)) + (sqrt(1 - 0.55^2) .* z(:,2));
    r = zeros(252,2);
    h = [0.0001 0.000225];
    r(1,:) = sqrt(h) .* z(1,:);

    for i = 2:size(r,1)
        h = [0.000005 0.00001125] + (0.08 .* r(i-1,:).^2) + (0.87 .* h);
        r(i,:) = sqrt(h) .* z(i,:);
    end

    test_case.TestData.Returns = r;
    test_case.TestData.Quantile = 0.05;

    [caviar,beta,ir_fm,ir_mf,se,stats] = bivariate_caviar(r,0.05);
    assertTrue(test_case,all(isfinite([caviar; beta; se; stats(:)])));
    assertTrue(test_case,all(isfinite([ir_fm ir_mf]),'all'));
    test_case.TestData.Reference = struct('CAViaR',caviar,'Beta',beta,'IRFM',ir_fm,'IRMF',ir_mf,'SE',se,'Stats',stats);

end

function setup(test_case)

    state = warning('on','SystemicRisk:CAViaRInferenceUnavailable');
    test_case.addTeardown(@warning,state);
    [message,identifier] = lastwarn();
    test_case.addTeardown(@()lastwarn(message,identifier));

end

function test_normal_inference(test_case)

    r = test_case.TestData.Returns;
    a = test_case.TestData.Quantile;
    reference = test_case.TestData.Reference;
    lastwarn('','');
    [caviar,beta,ir_fm,ir_mf] = bivariate_caviar(r,a);
    [~,identifier] = lastwarn();

    verifyNotEqual(test_case,identifier,'SystemicRisk:CAViaRInferenceUnavailable');
    verifyEqual(test_case,caviar,reference.CAViaR);
    verifyEqual(test_case,beta,reference.Beta);
    verifyEqual(test_case,ir_fm,reference.IRFM);
    verifyEqual(test_case,ir_mf,reference.IRMF);

end

function test_rank_deficient_density(test_case)

    probe = make_probe(test_case,'density_rank',{'q = q / t;','q = ones(10);'});
    verify_density_fallback(test_case,probe,'rank deficient');

    % The operational family requests four outputs, not six.
    lastwarn('','');
    [caviar,beta,ir_fm,ir_mf] = probe(test_case.TestData.Returns,test_case.TestData.Quantile);
    verify_inference_warning(test_case,'rank deficient');
    verify_point_outputs(test_case,caviar,beta,ir_fm,ir_mf);
    verifyTrue(test_case,all(isnan([ir_fm(:,2:3) ir_mf(:,2:3)]),'all'));

end

function test_zero_density_diagonal(test_case)

    probe = make_probe(test_case,'density_zero',{'q = q / t;','q(1,:) = 0; q(:,1) = 0;'});
    verify_density_fallback(test_case,probe,'zero diagonal element');

    lastwarn('','');
    [caviar,beta,ir_fm,ir_mf,se] = probe(test_case.TestData.Returns,test_case.TestData.Quantile);
    verify_inference_warning(test_case,'zero diagonal element');
    verify_point_outputs(test_case,caviar,beta,ir_fm,ir_mf);
    verifyTrue(test_case,all(isnan([ir_fm(:,2:3) ir_mf(:,2:3)]),'all'));
    verifySize(test_case,se,[10 1]);
    verifyTrue(test_case,all(isnan(se)));

end

function test_rank_deficient_wald(test_case)

    probe = make_probe(test_case,'wald_rank',{'rf = r * factor;','rf = repmat(ones(1,size(rf,2)),size(rf,1),1);'});
    verify_wald_fallback(test_case,probe,'rank deficient');

end

function test_zero_wald_variance(test_case)

    probe = make_probe(test_case,'wald_zero',{'rf = r * factor;','rf(1,:) = 0;'});
    verify_wald_fallback(test_case,probe,'zero variance');

end

function test_invalid_density(test_case)

    % An invalid matrix must not be accepted even if a diagonal is also zero.
    probe = make_probe(test_case,'density_invalid',{'q = q / t;','q(1,:) = 0; q(:,1) = 0; q(2,2) = NaN;'});
    verify_fatal(test_case,probe,'density matrix or score matrix is invalid');

end

function test_invalid_point_responses(test_case)

    probe = make_probe(test_case,'point_invalid',{
        'q = q / t;','q = ones(10);'
        ['ir_all(i,:) = m2 * ir_all(i-1,:).'';' newline '    end'],'ir_all(200,1) = Inf;'
    });
    verify_fatal(test_case,probe,'impulse responses or their standard errors are nonfinite');

end

function test_invalid_return_covariance(test_case)

    probe = make_probe(test_case,'return_covariance_invalid',{
        'q = q / t;','q = ones(10);'
        'c = cov(r);','c = zeros(2);'
    });
    verify_fatal(test_case,probe,'return covariance is not positive definite');

end

function probe = make_probe(test_case,suffix,injections)

    % Instrument temporary copies of the actual implementation, not production hooks.
    source = strrep(test_case.TestData.Source,sprintf('\r\n'),newline);
    name = ['caviar_inference_probe_' suffix];
    signature = 'bivariate_caviar(r,a,s)';
    assertEqual(test_case,numel(strfind(source,signature)),1);
    source = strrep(source,signature,[name '(r,a,s)']);

    for i = 1:size(injections,1)
        anchor = injections{i,1};
        assertEqual(test_case,numel(strfind(source,anchor)),1,['Missing or ambiguous probe anchor: ' anchor]);
        source = strrep(source,anchor,[anchor newline '    ' injections{i,2}]);
    end

    destination = fullfile(test_case.TestData.ProbeDirectory,[name '.m']);
    fid = fopen(destination,'w');
    assertGreaterThan(test_case,fid,0);
    cleanup = onCleanup(@()fclose(fid));
    fprintf(fid,'%s',source);
    clear cleanup;
    rehash();
    probe = str2func(name);

end

function verify_density_fallback(test_case,probe,message)

    lastwarn('','');
    [caviar,beta,ir_fm,ir_mf,se,stats] = probe(test_case.TestData.Returns,test_case.TestData.Quantile);
    verify_inference_warning(test_case,message);
    verify_point_outputs(test_case,caviar,beta,ir_fm,ir_mf);
    verifyTrue(test_case,all(isnan([ir_fm(:,2:3) ir_mf(:,2:3)]),'all'));
    verifySize(test_case,se,[10 1]);
    verifyTrue(test_case,all(isnan(se)));
    verifySize(test_case,stats,[1 2]);
    verifyTrue(test_case,all(isnan(stats)));

end

function verify_wald_fallback(test_case,probe,message)

    reference = test_case.TestData.Reference;
    lastwarn('','');
    [caviar,beta,ir_fm,ir_mf,se,stats] = probe(test_case.TestData.Returns,test_case.TestData.Quantile);
    verify_inference_warning(test_case,message);
    verify_point_outputs(test_case,caviar,beta,ir_fm,ir_mf);
    verifyEqual(test_case,ir_fm,reference.IRFM);
    verifyEqual(test_case,ir_mf,reference.IRMF);
    verifyEqual(test_case,se,reference.SE);
    verifySize(test_case,stats,[1 2]);
    verifyTrue(test_case,all(isnan(stats)));

end

function verify_point_outputs(test_case,caviar,beta,ir_fm,ir_mf)

    reference = test_case.TestData.Reference;
    verifyEqual(test_case,caviar,reference.CAViaR);
    verifyEqual(test_case,beta,reference.Beta);
    verifySize(test_case,ir_fm,[200 3]);
    verifySize(test_case,ir_mf,[200 3]);
    verifyEqual(test_case,ir_fm(:,1),reference.IRFM(:,1));
    verifyEqual(test_case,ir_mf(:,1),reference.IRMF(:,1));

end

function verify_inference_warning(test_case,expected)

    [message,identifier] = lastwarn();
    verifyEqual(test_case,identifier,'SystemicRisk:CAViaRInferenceUnavailable');
    verifyTrue(test_case,contains(message,expected));

end

function verify_fatal(test_case,probe,message)

    try
        [caviar,~,~,~] = probe(test_case.TestData.Returns,test_case.TestData.Quantile); %#ok<ASGLU>
    catch exception
        verifyEqual(test_case,exception.identifier,'SystemicRisk:CAViaREstimationFailed');
        verifyTrue(test_case,contains(exception.message,message));
        return;
    end

    verifyFail(test_case,['Expected fatal estimation error: ' message]);

end
