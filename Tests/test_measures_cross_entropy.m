function tests = test_measures_cross_entropy()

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
    raw.measures.cross_entropy.enabled = true;
    raw.measures.cross_entropy.window_length = 21;
    raw.measures.cross_entropy.entity_type = 'firms';
    raw.measures.cross_entropy.probability_weighting = 'exponential';
    raw.measures.cross_entropy.distribution = 'normal';

    test_case.TestData.ReferenceRawDataset = dataset;
    test_case.TestData.ReferenceConfiguration = raw;

    % Canonical reference inputs are read-only; execution cases own separate archives.
    fixture = test_case.applyFixture(matlab.unittest.fixtures.TemporaryFolderFixture(WithSuffix="_reference"));
    directory = string(fixture.Folder);
    test_case.TestData.CanonicalDataset = persist_test_dataset(fullfile(directory,'source.mat'),dataset);
    test_case.TestData.CanonicalConfiguration = write_configuration(directory,raw);

end

function r = student_returns()

    x = tinv(((1:128).' - 0.5) ./ 128,4);
    indices = mod((0:127).' .* 37,128) + 1;
    r = [x (0.5 .* x + sqrt(0.75) .* x(indices))];

end

function test_cimdo_extreme_probabilities(test_case)

    r = [1 1; 1 -1; -1 1; -1 -1];
    pods = [1e-18; 1 - 1e-12];
    expected_g = dec2bin(0:3,2) - '0';
    expected_p = prod(expected_g .* pods.' + (1 - expected_g) .* (1 - pods.'),2);

    [g,p] = cimdo(r,pods,pods,'N');

    assertTrue(test_case,all(isfinite(p) & p > 0));
    verifyEqual(test_case,g,expected_g);
    verifyEqual(test_case,p,expected_p,RelTol=1e-6);
    verifyEqual(test_case,sum(p),1,AbsTol=1e-12);
    verifyEqual(test_case,sum(p(g(:,1) == 1)),pods(1),RelTol=1e-6);
    verifyEqual(test_case,sum(p(g(:,2) == 0)),1 - pods(2),RelTol=1e-6);

end

function test_cimdo_normal_dependence(test_case)

    x = [1; 1; -1; -1];
    y = [1; -1; 1; -1];
    rho = 0.5;
    r = [x (rho .* x + sqrt(1 - rho^2) .* y)];
    pods = [0.5; 0.5];
    jpod = 1 / 4 + asin(rho) / (2 * pi());
    expected = [jpod; 0.5 - jpod; 0.5 - jpod; jpod];

    [g,p] = cimdo(r,pods,pods,'N');

    assertTrue(test_case,all(isfinite(p) & p > 0));
    verifyEqual(test_case,p,expected,RelTol=0.01);
    verifyEqual(test_case,g.' * p,pods,RelTol=1e-6);
    verifyEqual(test_case,sum(p),1,AbsTol=1e-12);

end

function test_cimdo_normal_independence(test_case)

    r = [1 1; 1 -1; -1 1; -1 -1];
    pods_ref = [0.07; 0.12];
    pods = [0.11; 0.18];
    expected_g = dec2bin(0:3,2) - '0';
    expected_p = prod(expected_g .* pods.' + (1 - expected_g) .* (1 - pods.'),2);

    [g,p] = cimdo(r,pods_ref,pods,'N');

    assertTrue(test_case,all(isfinite(p) & p > 0));
    verifyEqual(test_case,g,expected_g);
    verifyEqual(test_case,p,expected_p,RelTol=2e-6);
    verifyEqual(test_case,g.' * p,pods,RelTol=1e-6);
    verifyEqual(test_case,sum(p),1,AbsTol=1e-12);

end

function test_cimdo_posterior_constraints(test_case)

    x = [1; 1; -1; -1];
    y = [1; -1; 1; -1];
    rho = 0.5;
    r = [x (rho .* x + sqrt(1 - rho^2) .* y)];
    pods_ref = [0.5; 0.5];
    pods = [0.07; 0.12];

    % The bivariate exponential tilt preserves the prior odds ratio.
    prior_jpod = 1 / 4 + asin(rho) / (2 * pi());
    odds = (prior_jpod / (0.5 - prior_jpod))^2;
    jpod = fzero(@(z)z * (1 - sum(pods) + z) - odds * (pods(1) - z) * (pods(2) - z),[0 min(pods)]);
    expected = [1 - sum(pods) + jpod; pods(2) - jpod; pods(1) - jpod; jpod];

    [g,p] = cimdo(r,pods_ref,pods,'N');

    assertTrue(test_case,all(isfinite(p) & p > 0));
    verifyEqual(test_case,p,expected,RelTol=0.01);
    verifyEqual(test_case,g.' * p,pods,RelTol=1e-6);
    verifyEqual(test_case,sum(p),1,AbsTol=1e-12);

end

function test_cimdo_reproducibility(test_case)

    r = student_returns();
    pods_ref = [0.07; 0.12];
    pods = [0.11; 0.18];
    stream = RandStream.getGlobalStream();
    cleanup = onCleanup(@()RandStream.setGlobalStream(stream));

    for md = ['N' 'T']
        RandStream.setGlobalStream(RandStream('mt19937ar','Seed',17));
        state = rng();
        [g,p] = cimdo(r,pods_ref,pods,md);

        assertTrue(test_case,all(isfinite(p)));
        verifyEqual(test_case,rng(),state);

        RandStream.setGlobalStream(RandStream('mt19937ar','Seed',29));
        state = rng();
        [g_repeat,p_repeat] = cimdo(r,pods_ref,pods,md);

        verifyEqual(test_case,rng(),state);
        verifyEqual(test_case,g_repeat,g);
        verifyEqual(test_case,p_repeat,p);
    end

end

function test_cimdo_student_dependence(test_case)

    r = student_returns();
    pods = [0.07; 0.12];
    rn = (r - mean(r)) ./ std(r);
    params = mle(rn(:),'Distribution','tLocationScale');
    df = max(1.01,min(params(3),6));
    c = cov(rn);
    jpod = mvtcdf(tinv(pods,df).',c,df);
    expected = [1 - sum(pods) + jpod; pods(2) - jpod; pods(1) - jpod; jpod];

    [g,p] = cimdo(r,pods,pods,'T');

    assertTrue(test_case,all(isfinite(p) & p > 0));
    verifyEqual(test_case,p,expected,RelTol=0.01);
    verifyEqual(test_case,g.' * p,pods,RelTol=1e-6);
    verifyEqual(test_case,sum(p),1,AbsTol=1e-12);

end

function test_execution_round_trip(test_case)

    setup_execution_case(test_case,test_case.TestData.ReferenceConfiguration,test_case.TestData.ReferenceRawDataset);
    configuration = test_case.TestData.Configuration;

    [results,directory] = execute(test_case,configuration);

    assertTrue(test_case,isfield(results,'CrossEntropy'));
    result = results.CrossEntropy;
    verifyEqual(test_case,result.PortfolioMembership,{});
    verifyEqual(test_case,result.ObservationIndices,extract_rolling_windows((1:252).',21));
    available = ~cellfun(@isempty,result.ObservationIndices);
    verifyEqual(test_case,find(available,1,'first'),5);

    verifySize(test_case,result.JPoD,[252 1]);
    assertSize(test_case,result.DiDe,[252 1]);
    verifyTrue(test_case,all(cellfun(@isempty,result.DiDe(~available))));
    verifyTrue(test_case,isequaln(result.AverageDiDe,mean(cat(3,result.DiDe{available}),3,'omitnan')));
    verifyTrue(test_case,all(isnan([result.JPoD(~available) result.FSI(~available) result.PCE(~available)]),'all'));

    verifySize(test_case,result.SI,[252 4]);
    verifySize(test_case,result.SV,[252 4]);
    verifyTrue(test_case,all(isnan([result.SI(~available,:) result.SV(~available,:) result.CoJPoDs(~available,:)]),'all'));
    verifyTrue(test_case,any(isfinite(result.JPoD)));

    assertSize(test_case,result.CoJPoDs,[252 4]);
    verifyTrue(test_case,all(isnan(result.CoJPoDs(241:end,4))));

    for i = 241:252
        verifyTrue(test_case,all(isnan(result.DiDe{i}(4,:))));
        verifyTrue(test_case,all(isnan(result.DiDe{i}(:,4))));
    end

    % An entity's unavailable terminal estimates must not invalidate its historical average.
    assertTrue(test_case,any(cellfun(@(x)isfinite(x(4,4)),result.DiDe(available))));
    verifyEqual(test_case,result.AverageDiDe(4,4),1);

    assertTrue(test_case,isfile(fullfile(directory,'cross_entropy.mat')));
    contents = load(fullfile(directory,'cross_entropy.mat'),'result');
    verifyTrue(test_case,isequaln(contents.result,result));

    invalid_result = result;
    invalid_result.JPoD(1) = 0;
    assertError(test_case,@()validate_cross_entropy_result(invalid_result,test_case.TestData.Dataset,configuration.Measures.CrossEntropy),"SystemicRisk:InvalidCrossEntropyResult");

    invalid_result = result;
    invalid_result.SI(1,:) = 0;
    assertError(test_case,@()validate_cross_entropy_result(invalid_result,test_case.TestData.Dataset,configuration.Measures.CrossEntropy),"SystemicRisk:InvalidCrossEntropyResult");

    invalid_result = result;
    invalid_result.DiDe{1} = NaN(4);
    assertError(test_case,@()validate_cross_entropy_result(invalid_result,test_case.TestData.Dataset,configuration.Measures.CrossEntropy),"SystemicRisk:InvalidCrossEntropyResult");

    invalid_result = result;
    invalid_result.DiDe{5} = [];
    assertError(test_case,@()validate_cross_entropy_result(invalid_result,test_case.TestData.Dataset,configuration.Measures.CrossEntropy),"SystemicRisk:InvalidCrossEntropyResult");

    result.PortfolioMembership = {[NaN(4,4); repmat(1:4,248,1)]};

    assertError(test_case,@()validate_cross_entropy_result(result,test_case.TestData.Dataset,configuration.Measures.CrossEntropy),"SystemicRisk:InvalidCrossEntropyResult");

end

function test_fixed_calibration(test_case)

    configuration = test_case.TestData.CanonicalConfiguration;
    configuration.Execution.Mode = "serial";
    configuration.Measures.CrossEntropy.WindowLength = 21;
    configuration.Measures.CrossEntropy.EntityType = "firms";
    configuration.Measures.CrossEntropy.ProbabilityWeighting = "equal";
    configuration.Measures.CrossEntropy.FullLimit = 10;
    configuration.Measures.CrossEntropy.ReducedSize = 4;

    settings = configuration.Measures.CrossEntropy;
    dataset = test_case.TestData.ReferenceFullDataset;
    fields = {'SchemaVersion','Dates','FirmNames','Returns','DefaultDates','IndexName','IndexReturns'};
    dataset = orderfields(rmfield(dataset,setdiff(fieldnames(dataset),fields)),fields);
    dataset.FirmNames = "Firm" + string(1:11);
    dataset.Dates = dataset.Dates(1:23);
    dataset.IndexReturns = dataset.IndexReturns(1:23,:);
    dataset.Returns = sin(2 * pi() .* (1:23).' .* (1:11) ./ 23);
    dataset.DefaultDates = NaT(1,11);
    dataset.CDS = repmat((0.02:0.01:0.12) .* settings.RecoveryRate,23,1);
    dataset.CDS(1:10,:) = 0.75 .* dataset.CDS(1:10,:);
    dataset.CDS(22:23,:) = fliplr(dataset.CDS(22:23,:));

    [result,stopped] = run_cross_entropy(dataset,configuration,[]);

    assertFalse(test_case,stopped);
    verifyFalse(test_case,isequal(result.PortfolioMembership{1}(21,:),result.PortfolioMembership{1}(23,:)));

    pods = dataset.CDS ./ settings.RecoveryRate;
    for i = [20 21 23]
        rows = max(1,i - settings.WindowLength + 1):i;
        reference_rows = 1:min(i,settings.WindowLength);
        expected = NaN(numel(result.PortfolioMembership),1);

        for j = 1:numel(result.PortfolioMembership)
            members = result.PortfolioMembership{j}(i,:);
            pods_ref = mean(pods(reference_rows,members),1).';
            current = mean(pods(rows,members),1).';
            [g,p] = cimdo(dataset.Returns(rows,members),pods_ref,current,'N');

            assertTrue(test_case,all(isfinite(p)));
            expected(j) = p(all(g == 1,2));
        end

        verifyEqual(test_case,result.JPoD(i),mean(expected),AbsTol=1e-12);
    end

    % An unavailable additional ranking must not invalidate other portfolio estimates.
    dataset.Capitalizations = NaN(size(dataset.Returns));
    [variant,stopped] = run_cross_entropy(dataset,configuration,[]);

    assertFalse(test_case,stopped);
    assertSize(test_case,variant.PortfolioMembership,[3 1]);
    verifyTrue(test_case,isequaln(variant.PortfolioMembership(1:2),result.PortfolioMembership));
    verifyTrue(test_case,all(isnan(variant.PortfolioMembership{3}),'all'));
    verifyTrue(test_case,any(isfinite(result.SI),'all'));
    verifyTrue(test_case,any(isfinite(result.SV),'all'));
    verifyTrue(test_case,any(isfinite(result.CoJPoDs),'all'));
    verifyTrue(test_case,any(isfinite(result.AverageDiDe),'all'));
    verifyTrue(test_case,isequaln(rmfield(variant,'PortfolioMembership'),rmfield(result,'PortfolioMembership')));

end

function test_group_aggregation(test_case)

    fixture = test_case.applyFixture(matlab.unittest.fixtures.TemporaryFolderFixture());
    directory = string(fixture.Folder);
    configuration = test_case.TestData.CanonicalConfiguration;
    configuration.Measures.CrossEntropy.EntityType = "groups";
    configuration.Measures.CrossEntropy.ProbabilityWeighting = "equal";
    dataset = test_case.TestData.CanonicalDataset;
    dataset.Groups = struct('Names',["Group A";"Group B";"Group C"],'ShortNames',["GA";"GB";"GC"],'Membership',[1 2 3 2]);

    dataset = persist_test_dataset(fullfile(directory,'variant.mat'),dataset);
    [result,stopped] = run_cross_entropy(dataset,configuration,test_case.TestData.Pool);

    assertFalse(test_case,stopped);

    verifySize(test_case,result.SI,[252 3]);
    verifyEqual(test_case,result.PortfolioMembership,{});
    verifyTrue(test_case,any(isfinite(result.JPoD)));

    % Independently construct the same three groups in canonical membership order.
    grouped = test_case.TestData.ReferenceFullDataset;
    fields = {'SchemaVersion','Dates','FirmNames','Returns','DefaultDates','IndexName','IndexReturns'};
    grouped = orderfields(rmfield(grouped,setdiff(fieldnames(grouped),fields)),fields);
    grouped.FirmNames = ["GA","GB","GC"];
    grouped.Returns = [dataset.Returns(:,1) mean(dataset.Returns(:,[2 4]),2,'omitnan') dataset.Returns(:,3)];
    grouped.CDS = [dataset.CDS(:,1) mean(dataset.CDS(:,[2 4]),2,'omitnan') dataset.CDS(:,3)];
    grouped.DefaultDates = NaT(1,3);

    grouped = persist_test_dataset(fullfile(directory,'variant.mat'),grouped);
    configuration.Measures.CrossEntropy.EntityType = "firms";

    [expected,stopped] = run_cross_entropy(grouped,configuration,test_case.TestData.Pool);

    assertFalse(test_case,stopped);
    verifyTrue(test_case,isequaln(result,expected));

end

function test_invalid_dataset(test_case)

    configuration = test_case.TestData.CanonicalConfiguration;
    configuration.Measures.CrossEntropy.EntityType = "groups";
    configuration.Measures.CrossEntropy.ProbabilityWeighting = "equal";
    dataset = test_case.TestData.CanonicalDataset;

    verify_preflight_rejection(test_case,preflight_cross_entropy(rmfield(dataset,'CDS'),configuration.Measures.CrossEntropy),"SystemicRisk:InvalidCrossEntropyDataset");
    verify_preflight_rejection(test_case,preflight_cross_entropy(rmfield(dataset,'Groups'),configuration.Measures.CrossEntropy),"SystemicRisk:InvalidCrossEntropyDataset");

    dataset.CDS(:,1) = 2 .* configuration.Measures.CrossEntropy.RecoveryRate;

    verify_preflight_rejection(test_case,preflight_cross_entropy(dataset,configuration.Measures.CrossEntropy),"SystemicRisk:InvalidCrossEntropyDataset");

    dataset = test_case.TestData.CanonicalDataset;
    configuration.Measures.CrossEntropy.WindowLength = size(dataset.Returns,1);

    verify_preflight_rejection(test_case,preflight_cross_entropy(dataset,configuration.Measures.CrossEntropy),"SystemicRisk:InvalidCrossEntropyDataset");

    configuration = test_case.TestData.CanonicalConfiguration;
    configuration.Measures.CrossEntropy.EntityType = "groups";
    configuration.Measures.CrossEntropy.ProbabilityWeighting = "equal";
    invalid = test_case.TestData.CanonicalDataset;
    invalid.Groups = struct('Names',"Group A",'ShortNames',"GA",'Membership',ones(1,size(invalid.Returns,2)));

    decision = preflight_cross_entropy(invalid,configuration.Measures.CrossEntropy);

    verify_preflight_rejection(test_case,decision,"SystemicRisk:InvalidCrossEntropyDataset");
    verifyTrue(test_case,contains(decision.Message,"at least two defined groups"));

end

function test_orthant_dimensions(test_case)

    pods = [0.07; 0.12; 0.20];
    g = dec2bin(0:7,3) - '0';
    p = prod(g .* pods.' + (1 - g) .* (1 - pods.'),2);

    [jpod,fsi,pce,dide,si,sv,cojpods] = cross_entropy_metrics(pods,g,p);

    verifyEqual(test_case,jpod,prod(pods),AbsTol=1e-12);
    verifyEqual(test_case,fsi,sum(pods) / (1 - p(1)),AbsTol=1e-12);
    verifyEqual(test_case,pce,sum(p(sum(g,2) >= 2)) / (1 - p(1)),AbsTol=1e-12);
    verifyEqual(test_case,diag(dide),ones(3,1));
    verifySize(test_case,dide,[3 3]);
    verifyEqual(test_case,numel(si),3);
    verifyEqual(test_case,numel(sv),3);
    verifyEqual(test_case,cojpods,(jpod ./ pods).',AbsTol=1e-12);

end

function test_reduced_portfolios(test_case)

    fixture = test_case.applyFixture(matlab.unittest.fixtures.TemporaryFolderFixture());
    directory = string(fixture.Folder);
    configuration = test_case.TestData.CanonicalConfiguration;
    configuration.Measures.CrossEntropy.ProbabilityWeighting = "equal";
    dataset = test_case.TestData.ReferenceFullDataset;
    fields = {'SchemaVersion','Dates','FirmNames','Returns','DefaultDates','IndexName','IndexReturns'};
    dataset = orderfields(rmfield(dataset,setdiff(fieldnames(dataset),fields)),fields);
    dataset.FirmNames = "Firm" + string(1:11);
    dataset.Returns = zeros(252,11);
    dataset.CDS = repmat((1:11) .* 0.001,252,1);
    dataset.DefaultDates = NaT(1,11);
    dataset.Capitalizations = repmat(11:-1:1,252,1);
    dataset.Liabilities = repmat(1:11,252,1);
    dataset.Currency = "USD";

    dataset = persist_test_dataset(fullfile(directory,'variant.mat'),dataset);
    [result,stopped] = run_cross_entropy(dataset,configuration,test_case.TestData.Pool);

    assertFalse(test_case,stopped);
    verifySize(test_case,result.PortfolioMembership,[4 1]);
    verifyEqual(test_case,result.PortfolioMembership{1},[NaN(4,6); repmat([11 10 9 3 2 1],248,1)]);
    verifyEqual(test_case,result.PortfolioMembership{3},[NaN(4,6); repmat([1 2 3 9 10 11],248,1)]);
    verifyEqual(test_case,result.PortfolioMembership{4},result.PortfolioMembership{1});
    verifyTrue(test_case,all(isnan(result.PortfolioMembership{2}(1:4,:)),'all'));
    verifyTrue(test_case,all(isfinite(result.PortfolioMembership{2}(5:end,:)),'all'));
    verifySize(test_case,result.SV,[252 6]);
    verifyTrue(test_case,all(isnan(result.JPoD)));

    % At the permitted default concentration, eligible rankings exclude defaults.
    dataset.DefaultDates(1:3) = dataset.Dates(241);

    dataset = persist_test_dataset(fullfile(directory,'variant.mat'),dataset);
    [result,stopped] = run_cross_entropy(dataset,configuration,test_case.TestData.Pool);

    assertFalse(test_case,stopped);
    verifyEqual(test_case,result.PortfolioMembership{1}(241:end,:),repmat([11 10 9 6 5 4],12,1));
    verifyTrue(test_case,all(isnan(result.JPoD)));

    % No optional ranking criteria: keep the two mandatory portfolio rows.
    dataset = rmfield(dataset,{'Capitalizations','Liabilities'});

    [result,stopped] = run_cross_entropy(dataset,configuration,test_case.TestData.Pool);

    assertFalse(test_case,stopped);
    verifySize(test_case,result.PortfolioMembership,[2 1]);

    % Six groups may become unavailable while the firm-level distress cap holds.
    dataset = test_case.TestData.ReferenceFullDataset;
    fields = {'SchemaVersion','Dates','FirmNames','Returns','DefaultDates','IndexName','IndexReturns'};
    dataset = orderfields(rmfield(dataset,setdiff(fieldnames(dataset),fields)),fields);
    dataset.FirmNames = "Firm" + string(1:24);
    dataset.Returns = zeros(252,24);
    dataset.CDS = repmat((1:24) .* 0.001,252,1);
    dataset.DefaultDates = NaT(1,24);
    dataset.DefaultDates(1:6) = dataset.Dates(241);
    dataset.Groups = struct('Names',"Group" + string((1:11).'), ...
        'ShortNames',"G" + string((1:11).'),'Membership',[1:6 repmat(7:11,1,3) 7:9]);
    dataset = persist_test_dataset(fullfile(directory,'variant.mat'),dataset);
    configuration.Measures.CrossEntropy.EntityType = "groups";

    [result,stopped] = run_cross_entropy(dataset,configuration,test_case.TestData.Pool);

    assertFalse(test_case,stopped);
    verifyTrue(test_case,all(isnan(result.PortfolioMembership{1}(1:4,:)),'all'));
    verifyTrue(test_case,all(isfinite(result.PortfolioMembership{1}(5:240,:)),'all'));
    verifyTrue(test_case,all(isnan(result.PortfolioMembership{1}(241:end,:)),'all'));
    verifyTrue(test_case,all(isnan(result.JPoD)));

end

function test_valid_dataset(test_case)

    configuration = test_case.TestData.CanonicalConfiguration;

    decision = preflight_cross_entropy(test_case.TestData.CanonicalDataset,configuration.Measures.CrossEntropy);

    assertTrue(test_case,decision.Eligible,decision.Message);
    verifyEqual(test_case,decision.Identifier,"");
    verifyEqual(test_case,decision.Message,"");

    configuration.Measures.CrossEntropy.EntityType = "groups";

    decision = preflight_cross_entropy(test_case.TestData.CanonicalDataset,configuration.Measures.CrossEntropy);

    assertTrue(test_case,decision.Eligible,decision.Message);
    verifyEqual(test_case,decision.Identifier,"");
    verifyEqual(test_case,decision.Message,"");

end
