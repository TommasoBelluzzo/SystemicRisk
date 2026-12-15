function tests = test_measures_cross_sectional()

    tests = functiontests(localfunctions);

end

function setupOnce(test_case)

    root = string(fileparts(fileparts(mfilename('fullpath'))));
    test_case.applyFixture(matlab.unittest.fixtures.PathFixture(fullfile(root,'Tests','Fixtures')));
    setup_execution_suite(test_case,root);

    dataset = load_test_dataset(false);
    test_case.TestData.ReferenceFullDataset = dataset;
    dataset.DefaultDates(4) = dataset.Dates(241);

    raw = test_case.TestData.ReferenceConfiguration;
    raw.measures.component.enabled = false;
    raw.measures.cross_sectional.enabled = true;
    raw.measures.cross_sectional.confidence_level = 0.95;
    raw.measures.cross_sectional.liability_roll_months = 3;
    dataset = select_state_variables(dataset,false,[7 9]);
    dataset = rmfield(dataset,'SeparateAccounts');

    test_case.TestData.ReferenceConfiguration = raw;

    % Canonical reference inputs are read-only; execution cases own separate archives.
    fixture = test_case.applyFixture(matlab.unittest.fixtures.TemporaryFolderFixture(WithSuffix="_reference"));
    directory = string(fixture.Folder);
    test_case.TestData.CanonicalDataset = persist_test_dataset(fullfile(directory,'source.mat'),dataset);
    test_case.TestData.CanonicalConfiguration = write_configuration(directory,raw);

end

function [se,ir_fm,ir_mf] = reference_caviar_bands(r,a,beta,s)

    t = size(r,1);
    if (t >= 200)
        initial = sort(r(1:100,:),1);
        initial = initial(round(100 * a,0),:);
    else
        initial = quantile(r,a,1);
    end

    fitted = reference_caviar_path(r,beta,initial);
    d = r - fitted;
    dq = zeros(t,2,10);
    step = 1e-20;

    % Complex-step derivatives of the full recursion, independent of the analytic gradients.
    for j = 1:10
        perturbed = beta;
        perturbed(j) = perturbed(j) + (1i * step);
        dq(:,:,j) = imag(reference_caviar_path(r,perturbed,initial)) / step;
    end

    z = norminv(a);
    h = t^(-1/3) * norminv(0.975)^(2/3) * ((1.5 * normpdf(z)^2) / ((2 * z^2) + 1))^(1/3);
    while (a - h <= 0 || a + h >= 1)
        h = h / 2;
    end
    c = median(abs(d - median(d,1)),1) .* (norminv(a + h) - norminv(a - h));

    q = zeros(10);
    scores = zeros(t,10);

    for j = 1:2
        gradient = reshape(dq(:,j,:),t,10);
        selected = gradient(abs(d(:,j)) < c(j),:);
        q = q + (selected.' * selected) / (2 * c(j) * t);
        scores = scores + (gradient .* (a - (d(:,j) < 0)));
    end

    factor = (q \ scores.') / t;
    se = vecnorm(factor,2,2);
    shocks = abs(chol(cov(r),'lower') * (s * eye(2)));
    response = reference_impulses(beta,shocks);
    gradients = zeros(200,2,2,10);

    for j = 1:10
        perturbed = beta;
        perturbed(j) = perturbed(j) + (1i * step);
        gradients(:,:,:,j) = imag(reference_impulses(perturbed,shocks)) / step;
    end

    g_fm = reshape(gradients(:,2,1,:),200,10);
    g_mf = reshape(gradients(:,1,2,:),200,10);
    response_fm = response(:,2,1);
    response_mf = response(:,1,2);
    width_fm = norminv(0.975) * vecnorm(g_fm * factor,2,2);
    width_mf = norminv(0.975) * vecnorm(g_mf * factor,2,2);
    ir_fm = [response_fm response_fm-width_fm response_fm+width_fm];
    ir_mf = [response_mf response_mf-width_mf response_mf+width_mf];

end

function fitted = reference_caviar_path(r,beta,initial)

    b = reshape(beta,2,5);
    fitted = zeros(size(r));
    fitted(1,:) = initial;
    m0 = b(:,1).';
    m1 = b(:,2:3).';
    m2 = b(:,4:5).';

    for i = 2:size(r,1)
        fitted(i,:) = m0 + (abs(r(i-1,:)) * m1) + (fitted(i-1,:) * m2);
    end

end

function response = reference_impulses(beta,shocks)

    b = reshape(beta,2,5);
    response = zeros(200,2,2);
    value = b(:,2:3) * shocks;

    for i = 1:200
        response(i,:,:) = reshape(value,1,2,2);
        value = b(:,4:5) * value;
    end

end

function b = reference_quantile_line(y,x,a)

    % Enumerate vertices of the two-coefficient quantile regression objective.
    loss = Inf;
    b = zeros(2,1);

    for i = 1:numel(x)-1
        for j = i+1:numel(x)
            if (x(i) == x(j))
                continue;
            end

            slope = (y(j) - y(i)) / (x(j) - x(i));
            intercept = y(i) - (slope * x(i));
            residual = y - intercept - (slope * x);
            candidate = sum((a .* max(residual,0)) + ((1 - a) .* max(-residual,0)));

            if (candidate < loss)
                loss = candidate;
                b = [intercept; slope];
            end
        end
    end

end

function test_dcc_gjrgarch_fit(test_case)

    dataset = test_case.TestData.CanonicalDataset;
    r = [dataset.IndexReturns dataset.Returns(:,1)];
    [p,h,e,dcc_params,gjr_params] = dcc_gjrgarch(r);

    assertTrue(test_case,isreal(h) && all(isfinite(h) & h > 0,'all'));
    verifyEqual(test_case,e,(r - mean(r,1)) ./ sqrt(h),AbsTol=1e-12,RelTol=1e-10);
    verifyTrue(test_case,isreal(p) && all(isfinite(p) & abs(p) <= 1 + (8 * eps()),'all'));
    verifyTrue(test_case,all(dcc_params > 0) && sum(dcc_params) < 1);

    for i = 1:2
        params = gjr_params{i};
        verifyTrue(test_case,all(params > 0) && ([1 0.5 1] * params(:)) < 1);
    end

    verifyEqual(test_case,squeeze(p(1,1,:)),ones(size(r,1),1),AbsTol=1e-12);
    verifyEqual(test_case,squeeze(p(2,2,:)),ones(size(r,1),1),AbsTol=1e-12);
    verifyEqual(test_case,p,permute(p,[2 1 3]),AbsTol=1e-12);

end

function test_execution_round_trip(test_case)

    dataset = test_case.TestData.ReferenceFullDataset;
    dataset.DefaultDates(4) = dataset.Dates(241);
    dataset = select_state_variables(dataset,true,[7 9]);
    raw = test_case.TestData.ReferenceConfiguration;
    raw.measures.cross_sectional.caviar_shock = 4;
    setup_execution_case(test_case,raw,dataset);
    configuration = test_case.TestData.Configuration;

    [results,directory] = execute(test_case,configuration);

    assertTrue(test_case,isfield(results,'CrossSectional'));
    result = results.CrossSectional;
    verifyEqual(test_case,result.ObservationIndices,{(1:252).';(1:252).';(1:252).';(1:240).'});

    verifySize(test_case,result.RankingConcordance,[9 9]);
    verifySize(test_case,result.RankingStability,[1 9]);

    assertSize(test_case,result.CAViaRIRFM,[4 1]);
    assertSize(test_case,result.CAViaRIRMF,[4 1]);

    dataset = test_case.TestData.Dataset;
    settings = configuration.Measures.CrossSectional;
    lb = dataset.Liabilities;
    sa = dataset.SeparateAccounts;
    expected = lb - ((1 - settings.SeparateAccountsFraction) .* sa);

    verifyTrue(test_case,isequaln(result.TargetLiabilities,expected));

    dates = dataset.Dates;
    expected = forward_roll_data(lb,dates,settings.LiabilityRollMonths) - ((1 - settings.SeparateAccountsFraction) .* forward_roll_data(sa,dates,settings.LiabilityRollMonths));

    expected(241:end,4) = NaN;
    verifyTrue(test_case,isequaln(result.TargetLiabilitiesRolled,expected));

    caps = dataset.Capitalizations;
    measures = {'Beta','VaR','ES','CAViaR','CoVaR','DeltaCoVaR','MES','SES','SRISK'};

    for j = 1:numel(measures)
        field = measures{j};
        values = result.(field);
        assertSize(test_case,values,[252 4]);
        verifyTrue(test_case,all(isnan(values(241:end,4))));
        expected = NaN(252,1);

        for i = 1:252
            available = isfinite(values(i,:)) & isfinite(caps(i,:)) & caps(i,:) > 0;

            if (any(available))
                expected(i) = sum(values(i,available) .* caps(i,available)) / sum(caps(i,available));
            end
        end

        average = result.(['Average' field]);
        available = isfinite(expected);
        verifyEqual(test_case,isnan(average),isnan(expected));
        verifyEqual(test_case,average(available),expected(available),AbsTol=1e-12,RelTol=1e-12);
    end

    verifyTrue(test_case,all(isnan(result.CoVaR(1,:))));
    verifyTrue(test_case,all(isnan(result.SES(1,:))));
    verifyTrue(test_case,isnan(result.AverageCoVaR(1)));
    verifyTrue(test_case,isnan(result.AverageSES(1)));
    verifyTrue(test_case,all(isfinite(result.CoVaR(2,:))));
    verifyTrue(test_case,all(isfinite(result.SES(2,:))));
    verifyTrue(test_case,all(isfinite(result.DeltaCoVaR(1,:))));

    for i = 1:4
        verifySize(test_case,result.CAViaRIRFM{i},[200 3]);
        verifySize(test_case,result.CAViaRIRMF{i},[200 3]);
    end

    indices = result.ObservationIndices{1};
    r = [dataset.IndexReturns(indices) dataset.Returns(indices,1)];
    a = round(1 - settings.ConfidenceLevel,15);
    [caviar,beta,ir_fm,ir_mf,se] = bivariate_caviar(r,a);
    [explicit_caviar,explicit_beta,explicit_ir_fm,explicit_ir_mf] = bivariate_caviar(r,a,2);

    verifyEqual(test_case,settings.CAViaRShock,4);
    verifyEqual(test_case,explicit_caviar,caviar);
    verifyEqual(test_case,explicit_beta,beta);
    verifyTrue(test_case,isequaln(explicit_ir_fm,ir_fm));
    verifyTrue(test_case,isequaln(explicit_ir_mf,ir_mf));
    assertTrue(test_case,any(isfinite(ir_fm(:,1)) & ir_fm(:,1) ~= 0) || any(isfinite(ir_mf(:,1)) & ir_mf(:,1) ~= 0));
    verifyEqual(test_case,result.CAViaR(indices,1),caviar,AbsTol=1e-12,RelTol=1e-10);
    verifyEqual(test_case,result.CAViaRIRFM{1},2 .* ir_fm,AbsTol=1e-12,RelTol=1e-10);
    verifyEqual(test_case,result.CAViaRIRMF{1},2 .* ir_mf,AbsTol=1e-12,RelTol=1e-10);

    [expected_se,expected_fm,expected_mf] = reference_caviar_bands(r,a,beta,2);
    verifyEqual(test_case,se,expected_se,AbsTol=1e-9,RelTol=1e-6);
    verifyEqual(test_case,ir_fm,expected_fm,AbsTol=1e-9,RelTol=1e-6);
    verifyEqual(test_case,ir_mf,expected_mf,AbsTol=1e-9,RelTol=1e-6);

    assertTrue(test_case,isfile(fullfile(directory,'cross_sectional.mat')));
    contents = load(fullfile(directory,'cross_sectional.mat'),'result');
    verifyTrue(test_case,isequaln(contents.result,result));

    invalid = result;
    invalid.CoVaR(1,1) = 0;
    verifyError(test_case,@()validate_cross_sectional_result(invalid,dataset,settings),"SystemicRisk:InvalidCrossSectionalResult");

    invalid = result;
    invalid.SES(1,1) = 0;
    verifyError(test_case,@()validate_cross_sectional_result(invalid,dataset,settings),"SystemicRisk:InvalidCrossSectionalResult");

    invalid = result;
    invalid.AverageSES(1) = 0;
    verifyError(test_case,@()validate_cross_sectional_result(invalid,dataset,settings),"SystemicRisk:InvalidCrossSectionalResult");

    invalid = result;
    invalid.TargetLiabilitiesRolled(241,4) = 0;
    verifyError(test_case,@()validate_cross_sectional_result(invalid,dataset,settings),"SystemicRisk:InvalidCrossSectionalResult");

    result.Beta(241,4) = 0;

    assertError(test_case,@()validate_cross_sectional_result(result,test_case.TestData.Dataset,configuration.Measures.CrossSectional),"SystemicRisk:InvalidCrossSectionalResult");

end

function test_invalid_dataset(test_case)

    fixture = test_case.applyFixture(matlab.unittest.fixtures.TemporaryFolderFixture());
    directory = string(fixture.Folder);
    configuration = test_case.TestData.CanonicalConfiguration;
    dataset = test_case.TestData.CanonicalDataset;
    alternative = configuration;
    alternative.Measures.CrossSectional.ARCHQ = [1 252];

    verify_preflight_rejection(test_case,preflight_cross_sectional(dataset,alternative.Measures.CrossSectional),"SystemicRisk:InvalidCrossSectionalDataset");

    alternative = configuration;
    alternative.Measures.CrossSectional.GARCHP = [252 1];

    verify_preflight_rejection(test_case,preflight_cross_sectional(dataset,alternative.Measures.CrossSectional),"SystemicRisk:InvalidCrossSectionalDataset");

    missing = rmfield(dataset,{'Liabilities','Assets','Equity'});

    verify_preflight_rejection(test_case,preflight_cross_sectional(missing,configuration.Measures.CrossSectional),"SystemicRisk:InvalidCrossSectionalDataset");

    missing = rmfield(dataset,'Capitalizations');

    verify_preflight_rejection(test_case,preflight_cross_sectional(missing,configuration.Measures.CrossSectional),"SystemicRisk:InvalidCrossSectionalDataset");

    dataset = test_case.TestData.ReferenceFullDataset;
    dataset.DefaultDates(4) = dataset.Dates(61);
    dataset.StateVariableNames = "State" + string(1:58);
    dataset.StateVariables = repmat(dataset.StateVariables(:,1),1,58);

    dataset = persist_test_dataset(fullfile(directory,'variant.mat'),dataset);

    verify_preflight_rejection(test_case,preflight_cross_sectional(dataset,configuration.Measures.CrossSectional),"SystemicRisk:InvalidCrossSectionalDataset");

    dataset = test_case.TestData.CanonicalDataset;
    dataset.Capitalizations(1,1) = 0;

    dataset = persist_test_dataset(fullfile(directory,'variant.mat'),dataset);

    verify_preflight_rejection(test_case,preflight_cross_sectional(dataset,configuration.Measures.CrossSectional),"SystemicRisk:InvalidCrossSectionalDataset");

    invalid = test_case.TestData.CanonicalDataset;
    invalid.Liabilities(1,1) = NaN;

    decision = preflight_cross_sectional(invalid,configuration.Measures.CrossSectional);

    verify_preflight_rejection(test_case,decision,"SystemicRisk:InvalidCrossSectionalDataset");
    verifyTrue(test_case,contains(decision.Message,"finite pre-default target and rolled liabilities"));

    invalid = test_case.TestData.CanonicalDataset;
    invalid.Returns(:,1) = invalid.IndexReturns;

    decision = preflight_cross_sectional(invalid,configuration.Measures.CrossSectional);

    verify_preflight_rejection(test_case,decision,"SystemicRisk:InvalidCrossSectionalDataset");
    verifyTrue(test_case,contains(decision.Message,"linearly independent market and firm returns"));

    invalid = test_case.TestData.CanonicalDataset;
    invalid.StateVariables = [ones(size(invalid.Returns,1),1) invalid.IndexReturns];
    invalid.StateVariableNames = ["Constant" "Market"];

    decision = preflight_cross_sectional(invalid,configuration.Measures.CrossSectional);

    verify_preflight_rejection(test_case,decision,"SystemicRisk:InvalidCrossSectionalDataset");
    verifyTrue(test_case,contains(decision.Message,"full-rank CoVaR regression design"));

end

function test_valid_dataset(test_case)

    configuration = test_case.TestData.CanonicalConfiguration;

    decision = preflight_cross_sectional(test_case.TestData.CanonicalDataset,configuration.Measures.CrossSectional);

    assertTrue(test_case,decision.Eligible,decision.Message);
    verifyEqual(test_case,decision.Identifier,"");
    verifyEqual(test_case,decision.Message,"");

end

function test_without_separate_accounts(test_case)

    configuration = test_case.TestData.CanonicalConfiguration;
    dataset = test_case.TestData.CanonicalDataset;
    dataset.Capitalizations(end,isfinite(dataset.Capitalizations(end,:))) = 0;

    decision = preflight_cross_sectional(dataset,configuration.Measures.CrossSectional);
    assertTrue(test_case,decision.Eligible,decision.Message);

    [result,stopped] = run_cross_sectional(dataset,configuration,test_case.TestData.Pool);

    assertFalse(test_case,stopped);
    verifyTrue(test_case,isequaln(result.TargetLiabilities,dataset.Liabilities));
    verifyTrue(test_case,all(isfinite(result.CoVaR(1,:))));
    verifyTrue(test_case,all(isnan(result.SES(1,:))));

    measures = {'Beta','VaR','ES','CAViaR','CoVaR','DeltaCoVaR','MES','SES','SRISK'};

    for j = 1:numel(measures)
        average = result.(['Average' measures{j}]);
        verifyTrue(test_case,isnan(average(end)));
    end

    indices = result.ObservationIndices{1};
    y = dataset.IndexReturns(indices);
    y = y - mean(y);
    x = dataset.Returns(indices,1);
    x = x - mean(x);
    a = round(1 - configuration.Measures.CrossSectional.ConfidenceLevel,15);
    b = reference_quantile_line(y,x,a);
    var = -result.VaR(indices,1);

    verifyEqual(test_case,result.CoVaR(indices,1),-min(b(1) + (b(2) .* var),0),AbsTol=1e-8,RelTol=1e-6);
    verifyEqual(test_case,result.DeltaCoVaR(indices,1),-min(b(2) .* (var - median(x)),0),AbsTol=1e-8,RelTol=1e-6);

end
