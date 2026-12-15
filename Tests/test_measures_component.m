function tests = test_measures_component()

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
    raw.measures.component.window_length = 126;
    raw.measures.component.catfin_gpd_threshold = 0.10;

    test_case.TestData.ReferenceRawDataset = dataset;
    test_case.TestData.ReferenceConfiguration = raw;

    % Canonical reference inputs are read-only; execution cases own separate archives.
    fixture = test_case.applyFixture(matlab.unittest.fixtures.TemporaryFolderFixture(WithSuffix="_reference"));
    directory = string(fixture.Folder);
    test_case.TestData.CanonicalDataset = persist_test_dataset(fullfile(directory,'source.mat'),dataset);
    test_case.TestData.CanonicalConfiguration = write_configuration(directory,raw);

end

function test_catfin_extreme_value_quantiles(test_case)

    t = 240;
    a = 0.02;
    u = 0.10;
    losses = -log(1 - (((1:t).' - 0.5) / t));
    losses(216:218) = losses(216);
    [~,indices] = sort(sin((1:t).' * sqrt(2)));
    r = -losses(indices);

    [~,var_gpd,var_gev,~] = catfin(r,a,0.98,u);

    % The tied threshold leaves fewer strict exceedances than the nominal count.
    threshold = losses(216);
    excess = -r(-r > threshold) - threshold;
    assertEqual(test_case,numel(excess),22);
    params = gpfit(excess);
    expected_gpd = -gpinv(1 - (a * t / numel(excess)),params(1),params(2),threshold);
    verifyEqual(test_case,var_gpd,min(0,expected_gpd),AbsTol=1e-10);

    % Independent equal-block construction, empirical CDF and marginal quantile.
    k = max(round(t^(1 / 1.81),0),5);
    b = floor(t / k);
    x = -r;
    maxima = max(reshape(x(1:k*b),b,k),[],1).';
    y = zeros(t-b+1,1);

    for i = 1:numel(y)
        y(i) = nnz(x <= max(x(i:i+b-1))) / t;
    end

    theta = 1 / mean(-b * log(y));
    assertGreaterThan(test_case,theta,1);
    params = gevfit(maxima);
    expected_gev = -gevinv((1 - a)^(b * min(theta,1)),params(1),params(2),params(3));
    verifyEqual(test_case,var_gev,min(0,expected_gev),AbsTol=1e-10);

    % A probability above the actual fitted tail must not produce a GPD estimate.
    [~,unavailable,~,~] = catfin(r,0.10,0.98,u);
    verifyTrue(test_case,isnan(unavailable));

end

function test_correlated_covariance(test_case)

    r = [-3 1; -2 -1; -1 -1; 1 -1; 2 -1; 3 1];
    r(:,2) = r(:,2) + 0.25 .* r(:,1);

    [ar,cs,ti] = component_metrics(r,0.2);

    verifyEqual(test_case,ar,0.858711123765771,AbsTol=1e-12);
    verifyEqual(test_case,cs,0.7008995502248875,AbsTol=1e-12);
    verifyEqual(test_case,ti,33/7,AbsTol=1e-12);

end

function test_diagonal_covariance(test_case)

    % Zero-free, orthogonal centered columns with unequal variances.
    r = [-3 1; -2 -1; -1 -1; 1 -1; 2 -1; 3 1];

    [ar,cs,ti] = component_metrics(r,0.2);

    verifyEqual(test_case,ar,0.84,AbsTol=1e-12);
    verifyEqual(test_case,cs,1,AbsTol=1e-12);
    verifyEqual(test_case,ti,33/7,AbsTol=1e-12);

end

function test_execution_round_trip(test_case)

    setup_execution_case(test_case,test_case.TestData.ReferenceConfiguration,test_case.TestData.ReferenceRawDataset);
    configuration = test_case.TestData.Configuration;
    dataset = test_case.TestData.Dataset;
    settings = configuration.Measures.Component;

    [results,directory] = execute(test_case,configuration);

    assertTrue(test_case,isfield(results,'Component'));
    result = results.Component;
    [t,n] = size(dataset.Returns);
    fields = {'AbsorptionRatio','CATFIN','CorrelationSurprise','TurbulenceIndex','CATFINReturns'};

    for i = 1:numel(fields)
        assertSize(test_case,result.(fields{i}),[t 1]);
        verifyTrue(test_case,any(isfinite(result.(fields{i}))));
    end

    indices = isfinite(result.AbsorptionRatio);

    assertTrue(test_case,any(indices));
    verifyTrue(test_case,all(result.AbsorptionRatio(indices) >= 0 & result.AbsorptionRatio(indices) <= 1));

    verifyEqual(test_case,result.TailProbability,1 - settings.CATFINConfidenceLevel);
    verifyEqual(test_case,result.CATFINReturns,mean(dataset.Returns,2,'omitnan'),AbsTol=1e-12);
    verifySize(test_case,result.CATFINVaRs,[t 4]);

    first_window = min(settings.WindowLength,max(round(nthroot(settings.WindowLength,1.81),0),5));
    verifyEqual(test_case,find(~cellfun(@isempty,result.PCAObservationIndices),1,'first'),first_window);
    verifyTrue(test_case,all(isnan(result.CATFINVaRs(1:first_window-1,:)),'all'));

    for i = 1:4
        verifyTrue(test_case,all(isnan(result.(fields{i})(1:first_window-1))));
    end
    verifyTrue(test_case,ismember(2,result.CATFINPCAIndices));
    complete = all(isfinite(result.CATFINVaRs(:,result.CATFINPCAIndices)),2);
    verifyEqual(test_case,isfinite(result.CATFIN),complete);
    verifyTrue(test_case,all(isfinite(result.CATFINVaRs(settings.WindowLength:end,2))));

    verifySize(test_case,result.PCACoefficientsOverall,[n n]);
    verifySize(test_case,result.PCAScoresOverall,[t n]);
    verifyEqual(test_case,sum(result.PCAExplainedOverall),100,AbsTol=1e-8);

    observations = extract_rolling_windows((1:t).',settings.WindowLength);

    assertEqual(test_case,result.PCAObservationIndices,observations);
    assertSize(test_case,result.PCAFirmIndices,[t 1]);
    assertSize(test_case,result.PCACoefficients,[t 1]);
    assertSize(test_case,result.PCAExplained,[t 1]);
    assertSize(test_case,result.PCAScores,[t 1]);

    for i = 1:t
        if (isempty(observations{i}))
            verifyEmpty(test_case,result.PCAFirmIndices{i});
            verifyEmpty(test_case,result.PCACoefficients{i});
            verifyEmpty(test_case,result.PCAExplained{i});
            verifyEmpty(test_case,result.PCAScores{i});
            continue;
        end

        firms = find(all(isfinite(dataset.Returns(observations{i},:)),1));
        verifyEqual(test_case,result.PCAFirmIndices{i},firms);
        verifySize(test_case,result.PCACoefficients{i},[numel(firms) numel(firms)]);
        verifySize(test_case,result.PCAExplained{i},[numel(firms) 1]);
        verifySize(test_case,result.PCAScores{i},[numel(observations{i}) numel(firms)]);
        verifyEqual(test_case,sum(result.PCAExplained{i}),100,AbsTol=1e-8);
    end

    verifyEqual(test_case,result.PCAFirmIndices{240},1:4);
    verifyEqual(test_case,result.PCAFirmIndices{241},1:3);

    verifyFalse(test_case,isfield(result,'Returns'));
    verifyFalse(test_case,isfield(result,'BW'));

    assertTrue(test_case,isfile(fullfile(directory,'component.mat')));
    contents = load(fullfile(directory,'component.mat'),'result');
    verifyTrue(test_case,isequaln(contents.result,result));

    analyze_component_result(result,dataset,settings,configuration.Analysis.SmoothingWindow,@(~)[]);

    invalid = result;
    invalid.AbsorptionRatio(1) = 0;
    assertError(test_case,@()validate_component_result(invalid,dataset,settings),"SystemicRisk:InvalidComponentResult");

    invalid = result;
    invalid.PCAFirmIndices{1} = 1:3;
    assertError(test_case,@()validate_component_result(invalid,dataset,settings),"SystemicRisk:InvalidComponentResult");

    result.PCAFirmIndices{end} = [1 2];

    assertError(test_case,@()validate_component_result(result,dataset,settings),"SystemicRisk:InvalidComponentResult");

end

function test_invalid_dataset(test_case)

    configuration = test_case.TestData.CanonicalConfiguration;
    dataset = test_case.TestData.CanonicalDataset;
    settings = configuration.Measures.Component;
    settings.WindowLength = size(dataset.Returns,1);

    verify_preflight_rejection(test_case,preflight_component(dataset,settings),"SystemicRisk:InvalidComponentDataset");

    % Threshold ties can invalidate an otherwise compatible configuration.
    losses = [(1:238).'; repmat(239,5,1); (240:249).'];
    invalid = struct('Returns',repmat(-losses,1,3));
    settings = struct('WindowLength',252,'CATFINGPDThreshold',0.05,'CATFINConfidenceLevel',0.95);
    decision = preflight_component(invalid,settings);
    verify_preflight_rejection(test_case,decision,"SystemicRisk:InvalidComponentDataset");
    verifyTrue(test_case,contains(decision.Message,"above the empirical GPD exceedance probability"));

    settings = configuration.Measures.Component;
    invalid = dataset;
    invalid.Returns(:,3:4) = NaN;

    verify_preflight_rejection(test_case,preflight_component(invalid,settings),"SystemicRisk:InvalidComponentDataset");

    % A constant portfolio has no distinct GPD exceedances despite enough observations.
    invalid = struct('Returns',ones(252,3));

    decision = preflight_component(invalid,settings);

    verify_preflight_rejection(test_case,decision,"SystemicRisk:InvalidComponentDataset");
    verifyTrue(test_case,contains(decision.Message,"distinct finite GPD exceedances"));

end

function test_missing_column_legacy_behavior(test_case)

    r = [-3 1; -2 -1; -1 -1; 1 -1; 2 -1; 3 1];

    [ar,cs,ti] = component_metrics([r [NaN; 1; 2; 3; 4; 5]],0.2);

    verifyEqual(test_case,ar,0.84,AbsTol=1e-12);
    verifyEqual(test_case,cs,1,AbsTol=1e-12);
    verifyEqual(test_case,ti,33/7,AbsTol=1e-12);

end

function test_reference_window_metrics(test_case)

    % Use the complete 252-observation shared reference dataset.
    dataset = test_case.TestData.ReferenceFullDataset;
    n = size(dataset.Returns,2);

    r = dataset.Returns;

    assertTrue(test_case,all(isfinite(r),'all'));

    rp = mean(r,2);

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

function test_shrinkage_covariance(test_case)

    r = [1 1 0; 2 2 0; 4 4 0; 7 7 0; 8 8 0];
    % Independent Ledoit-Wolf covariance reference, rescaled to the sample divisor.
    expected = [1 0.5202576024597848 2.3538565375529643];

    state = rng();
    [ar,cs,ti] = component_metrics(r,0.2);

    verifyEqual(test_case,[ar cs ti],expected,AbsTol=1e-12);
    verifyEqual(test_case,rng(),state);

    for scale = [1e-6 1e6]
        [ar,cs,ti] = component_metrics(scale .* r,0.2);
        verifyEqual(test_case,[ar cs ti],expected,AbsTol=1e-10);
    end

end

function test_undefined_covariance(test_case)

    [ar,cs,ti] = component_metrics(ones(5,3),0.2);

    verifyTrue(test_case,all(isnan([ar cs ti])));

    % Constant outer products yield zero shrinkage intensity despite singularity.
    [ar,cs,ti] = component_metrics([1 1 0; -1 -1 0],0.2);

    verifyEqual(test_case,ar,1,AbsTol=1e-12);
    verifyTrue(test_case,all(isnan([cs ti])));

end

function test_valid_dataset(test_case)

    configuration = test_case.TestData.CanonicalConfiguration;

    decision = preflight_component(test_case.TestData.CanonicalDataset,configuration.Measures.Component);

    assertTrue(test_case,decision.Eligible,decision.Message);
    verifyEqual(test_case,decision.Identifier,"");
    verifyEqual(test_case,decision.Message,"");

    dataset = struct('Returns',repmat((1:253).',1,3));
    settings = struct('WindowLength',252,'CATFINGPDThreshold',0.05,'CATFINConfidenceLevel',0.99);

    decision = preflight_component(dataset,settings);

    assertTrue(test_case,decision.Eligible,decision.Message);
    verifyEqual(test_case,decision.Identifier,"");
    verifyEqual(test_case,decision.Message,"");

end

function test_zero_returns(test_case)

    r = [-3 1; -2 -1; 0 -1; 1 -1; 2 -1; 3 1];
    expected = [0.8348389221922499 1.0589350994998241 4.822429906542055];
    state = rng();

    [ar,cs,ti] = component_metrics(r,0.2);

    verifyEqual(test_case,[ar cs ti],expected,AbsTol=1e-12);
    verifyEqual(test_case,rng(),state);

end
