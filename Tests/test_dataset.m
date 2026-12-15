function tests = test_dataset()
% TEST_DATASET Validate the canonical MAT dataset loading contract.

    tests = functiontests(localfunctions);

end

function setup(test_case)

    fixture = test_case.applyFixture(matlab.unittest.fixtures.TemporaryFolderFixture());
    test_case.TestData.Path = fullfile(string(fixture.Folder),"dataset.mat");

end

function setupOnce(test_case)

    test_directory = fileparts(mfilename('fullpath'));
    project_root = fileparts(test_directory);
    test_case.TestData.Root = project_root;
    test_case.applyFixture(matlab.unittest.fixtures.PathFixture(fullfile(project_root,'Functions','Utilities')));
    test_case.applyFixture(matlab.unittest.fixtures.PathFixture(fullfile(project_root,'Functions','Validation')));
    test_case.applyFixture(matlab.unittest.fixtures.PathFixture(fullfile(project_root,'Tests','Fixtures')));
    test_case.TestData.ReferenceMinimalDataset = load_test_dataset(true);
    test_case.TestData.ReferenceFullDataset = load_test_dataset(false);

end

function result = load_source(test_case,dataset)

    file = test_case.TestData.Path;
    save(file,'dataset');
    result = load_dataset(file);

end

function test_balance_sheet_combinations(test_case)

    base = test_case.TestData.ReferenceMinimalDataset;
    base.Currency = "USD";
    fields = {'Assets','Equity','Liabilities'};
    values = {10*ones(252,3),-2*ones(252,3),12*ones(252,3)};

    for mask = 0:7
        supplied = logical(bitget(mask,1:3));
        dataset = base;

        for i = find(supplied)
            dataset.(fields{i}) = values{i};
        end

        actual = load_source(test_case,dataset);

        for i = 1:3
            if (supplied(i) || nnz(supplied) >= 2)
                verifyEqual(test_case,actual.(fields{i}),values{i});
            else
                verifyFalse(test_case,isfield(actual,fields{i}));
            end
        end
    end

end

function test_balance_sheet_reconstruction(test_case)

    dataset = test_case.TestData.ReferenceMinimalDataset;
    dataset.Currency = "USD";
    dataset.Assets = 10*ones(252,3);
    dataset.Equity = 4*ones(252,3);
    dataset.Liabilities = 6*ones(252,3);

    dataset.Assets(1) = NaN;
    dataset.Equity(2) = NaN;
    dataset.Liabilities(3) = NaN;

    actual = load_source(test_case,dataset);

    verifyEqual(test_case,actual.Assets(1),10);
    verifyEqual(test_case,actual.Equity(2),4);
    verifyEqual(test_case,actual.Liabilities(3),6);

    assertError(test_case,@()load_dataset(test_case.TestData.Path,true),"SystemicRisk:InvalidDatasetValue");

    verifyTrue(test_case,isequaln(load_source(test_case,actual),actual));
    verifyTrue(test_case,isequaln(load_dataset(test_case.TestData.Path,true),actual));

    modified = dataset;
    modified.Assets(4) = NaN;
    modified.Equity(4) = NaN;
    verify_invalid(test_case,modified);

    modified = rmfield(dataset,'Liabilities');
    modified.Assets(:) = NaN;
    verify_invalid(test_case,modified);

end

function test_balance_sheet_tolerance(test_case)

    dataset = test_case.TestData.ReferenceMinimalDataset;
    dataset.Currency = "USD";
    dataset.Assets = 0.3*ones(252,3);
    dataset.Equity = 0.1*ones(252,3);
    dataset.Liabilities = 0.2*ones(252,3);

    % Floating-point representation error is accepted, not overwritten.
    verifyTrue(test_case,isequaln(load_source(test_case,dataset),dataset));

    dataset.Assets(1) = 0.31;
    verify_invalid(test_case,dataset);

    dataset.Assets = ones(252,3);
    dataset.Equity = zeros(252,3);
    dataset.Liabilities = ones(252,3);
    dataset.Liabilities(1) = 1 + 4 * eps(1);

    verifyTrue(test_case,isequaln(load_source(test_case,dataset),dataset));

    dataset.Liabilities(1) = 1 + 16 * eps(1);
    verify_invalid(test_case,dataset);

    dataset.Assets = 1e-20*ones(252,3);
    dataset.Equity = zeros(252,3);
    dataset.Liabilities = 2e-20*ones(252,3);
    verify_invalid(test_case,dataset);

end

function test_compact_identifiers(test_case)

    dataset = test_case.TestData.ReferenceMinimalDataset;
    dataset.FirmNames = ["A_12345678901234","BRK.B","C-3"];
    dataset.IndexName = "INDEX-1234567890";
    dataset.StateVariableNames = ["RATE_12345678901","SPREAD.2"];
    dataset.StateVariables = repmat([0 1; 2 3; -1 0],84,1);
    dataset.Groups = struct('Names',["Commercial Banks";"Long Descriptive Group Name"],'ShortNames',["CB_1234567890123";"INS-2"],'Membership',[1 2 1]);
    dataset.Crises = struct('Type',"events",'Names',"Long Descriptive Crisis Name",'StartDates',dataset.Dates(10),'EndDates',dataset.Dates(10));

    verifyTrue(test_case,isequaln(load_source(test_case,dataset),dataset));

    invalid = ["A..B","A_-B","12345678901234567","A B"];

    for i = 1:numel(invalid)
        modified = dataset;
        modified.FirmNames(1) = invalid(i);
        verify_invalid(test_case,modified);
        modified = dataset;
        modified.IndexName = invalid(i);
        verify_invalid(test_case,modified);
        modified = dataset;
        modified.StateVariableNames(1) = invalid(i);
        verify_invalid(test_case,modified);
        modified = dataset;
        modified.Groups.ShortNames(1) = invalid(i);
        verify_invalid(test_case,modified);
    end

    modified = dataset;
    modified.FirmNames(2) = lower(modified.FirmNames(1));
    verify_invalid(test_case,modified);
    modified = dataset;
    modified.StateVariableNames(2) = lower(modified.StateVariableNames(1));
    verify_invalid(test_case,modified);
    modified = dataset;
    modified.Groups.ShortNames(2) = lower(modified.Groups.ShortNames(1));
    verify_invalid(test_case,modified);

end

function test_crisis_events(test_case)

    dataset = test_case.TestData.ReferenceMinimalDataset;
    dates = dataset.Dates;
    dataset.Crises = struct('Type',"events",'Names',["Event A";"Event B"],'StartDates',dates([1 3]),'EndDates',dates([1 3]));

    verifyTrue(test_case,isequaln(load_source(test_case,dataset),dataset));

    modified = dataset;
    modified.Crises.EndDates(1) = dates(2);
    verify_invalid(test_case,modified);
    modified = dataset;
    modified.Crises.StartDates(1) = dates(1) - days(1);
    modified.Crises.EndDates(1) = modified.Crises.StartDates(1);
    verify_invalid(test_case,modified);
    gap = find(days(diff(dates)) > 1,1);

    assertNotEmpty(test_case,gap);

    modified.Crises.StartDates(1) = dates(gap) + days(1);
    modified.Crises.EndDates(1) = modified.Crises.StartDates(1);
    verify_invalid(test_case,modified);
    modified = dataset;
    modified.Crises.Type = 'events';
    verify_invalid(test_case,modified);
    modified.Crises.Type = "EVENTS";
    verify_invalid(test_case,modified);

end

function test_crisis_ranges(test_case)

    dataset = test_case.TestData.ReferenceMinimalDataset;
    dates = dataset.Dates;
    dataset.Crises = struct('Type',"ranges",'Names',["Range A";"Range B"],'StartDates',[dates(1)-days(5);dates(2)],'EndDates',[dates(2);dates(end)+days(5)]);
    % Overlap, partial out-of-sample ranges and coverage of the full sample
    % are all valid. Preserve the original endpoints.
    verifyTrue(test_case,isequaln(load_source(test_case,dataset),dataset));

    modified = dataset;
    modified.Crises.StartDates(1) = dates(1) - days(5);
    modified.Crises.EndDates(1) = dates(1) - days(1);
    verify_invalid(test_case,modified);
    gap = find(days(diff(dates)) > 1,1);

    assertNotEmpty(test_case,gap);

    modified.Crises.StartDates(1) = dates(gap) + days(1);
    modified.Crises.EndDates(1) = dates(gap+1) - days(1);
    verify_invalid(test_case,modified);
    modified = dataset;
    modified.Crises.StartDates(1) = dates(3);
    verify_invalid(test_case,modified);
    modified = dataset;
    modified.Crises.EndDates(1) = NaT;
    verify_invalid(test_case,modified);
    modified = dataset;
    modified.Crises.Names = ["Range A";"range a"];
    verify_invalid(test_case,modified);

end

function test_currency(test_case)

    dataset = test_case.TestData.ReferenceMinimalDataset;
    monetary = {'Prices','Volumes','Capitalizations','Assets','Equity','Liabilities','SeparateAccounts'};

    for i = 1:numel(monetary)
        modified = dataset;
        modified.(monetary{i}) = ones(252,3);
        verifyError(test_case,@()load_source(test_case,modified),"SystemicRisk:MissingDatasetField",monetary{i});
    end

    dataset.Prices = ones(252,3);
    valid = ["CHF","EUR","USD","DEM"];

    for i = 1:numel(valid)
        dataset.Currency = valid(i);

        actual = load_source(test_case,dataset);
        verifyEqual(test_case,actual.Currency,valid(i));
    end

    invalid = {"usd",'USD',"ZZZ","XXX","XTS","US","USD ",string(missing)};

    for i = 1:numel(invalid)
        dataset.Currency = invalid{i};
        verify_invalid(test_case,dataset);
    end

end

function test_dates(test_case)

    dataset = test_case.TestData.ReferenceMinimalDataset;
    dates = dataset.Dates;
    zoned = dates;
    zoned.TimeZone = 'UTC';
    missing_dates = dates;
    missing_dates(2) = NaT;
    invalid = {dates.',dates([2 1 3:end]),dates([1 1 3:end]),missing_dates,dates + hours(1),zoned,NaT(0,1),(0:numel(dates)-1).'};

    for i = 1:numel(invalid)
        dataset.Dates = invalid{i};
        verify_invalid(test_case,dataset);
    end

end

function test_default_masking(test_case)

    dataset = test_case.TestData.ReferenceFullDataset;
    dataset.DefaultDates(4) = dataset.Dates(61);
    dataset.InsolvencyDates(2) = dataset.Dates(61);

    fields = {'Returns','Prices','Volumes','Capitalizations','CDS','Assets','Equity','Liabilities','SeparateAccounts'};
    expected = dataset;

    for i = 1:numel(fields)
        field = fields{i};
        values = expected.(field);
        values(61:end,4) = NaN;
        expected.(field) = values;
    end

    actual = load_source(test_case,dataset);

    verifyTrue(test_case,isequaln(actual,expected));

    assertError(test_case,@()load_dataset(test_case.TestData.Path,true),"SystemicRisk:InvalidDatasetValue");

    verifyTrue(test_case,isequaln(load_source(test_case,actual),actual));
    verifyTrue(test_case,isequaln(load_dataset(test_case.TestData.Path,true),actual));

    % Partially masked inputs are accepted and normalized as well.
    modified = dataset;
    modified.Returns(62:end,4) = NaN;

    verifyTrue(test_case,isequaln(load_source(test_case,modified),expected));

    % A missing observation before the declared default is invalid even if
    % the input was previously masked against a different distress date.
    modified = actual;
    modified.DefaultDates(4) = modified.Dates(62);
    verify_invalid(test_case,modified);

    % Insolvency alone does not permit missing observations.
    modified = dataset;
    modified.Returns(61,2) = NaN;
    verify_invalid(test_case,modified);

    % Financial domains are validated before applying default masking.
    modified = dataset;
    modified.Prices(61,4) = 0;
    verify_invalid(test_case,modified);
    modified = dataset;
    modified.Returns(61,4) = Inf;
    verify_invalid(test_case,modified);

end

function test_distress_concentration(test_case)

    % Five firms distinguish the approved ceiling rule from a floor rule.
    dataset = test_case.TestData.ReferenceMinimalDataset;
    dataset.FirmNames = [dataset.FirmNames "D" "E"];
    dataset.Returns = [dataset.Returns dataset.Returns(:,1:2)];
    dataset.DefaultDates = [dataset.Dates(61) dataset.Dates(62) NaT(1,3)];
    dataset.InsolvencyDates = [NaT(1,2) dataset.Dates(61) dataset.Dates(62) NaT];
    expected = dataset;
    expected.Returns(61:end,1) = NaN;
    expected.Returns(62:end,2) = NaN;

    verifyTrue(test_case,isequaln(load_source(test_case,dataset),expected));

    modified = dataset;
    modified.DefaultDates(3) = dataset.Dates(63);
    verify_invalid(test_case,modified);
    modified = dataset;
    modified.InsolvencyDates(5) = dataset.Dates(63);
    verify_invalid(test_case,modified);

    dataset = test_case.TestData.ReferenceFullDataset;
    dataset.DefaultDates(1:2) = dataset.Dates(61:62).';
    verify_invalid(test_case,dataset);
    dataset = test_case.TestData.ReferenceFullDataset;
    dataset.InsolvencyDates(1:2) = dataset.Dates(61:62).';
    verify_invalid(test_case,dataset);

end

function test_distress_dates(test_case)

    dataset = test_case.TestData.ReferenceMinimalDataset;
    dataset.DefaultDates(1) = dataset.Dates(61);
    dataset.InsolvencyDates = [NaT,dataset.Dates(61),NaT];
    expected = dataset;
    expected.Returns(61:end,1) = NaN;

    verifyTrue(test_case,isequaln(load_source(test_case,dataset),expected));

    % A date inside the sample but not on the observation calendar is invalid.
    gap = find(days(diff(dataset.Dates)) > 1,1);

    assertNotEmpty(test_case,gap);

    missing_date = dataset.Dates(gap) + days(1);
    invalid = {[dataset.Dates(1) - days(1),NaT,NaT], [dataset.Dates(end) + days(1),NaT,NaT], ...
        [missing_date,NaT,NaT], [dataset.Dates(60),NaT,NaT], ...
        [dataset.Dates(61),dataset.Dates(62),NaT], NaT(3,1), NaT(1,2)};

    for i = 1:numel(invalid)
        modified = dataset;
        modified.DefaultDates = invalid{i};
        verify_invalid(test_case,modified);
        modified = dataset;
        modified.InsolvencyDates = invalid{i};
        verify_invalid(test_case,modified);
    end

end

function test_example_datasets(test_case)

    root = test_case.TestData.Root;
    names = ["example_large","example_small_1","example_small_2","example_small_3"];

    for i = 1:numel(names)
        dataset = load_dataset(fullfile(root,"Datasets",names(i) + ".mat"));
        verifyEqual(test_case,dataset.SchemaVersion,1);
    end

end

function test_file_contract(test_case)

    file = test_case.TestData.Path;
    dataset = test_case.TestData.ReferenceMinimalDataset;

    verifyError(test_case,@()load_dataset(file),"SystemicRisk:InvalidDatasetPath");
    verifyError(test_case,@()load_dataset(file + ".xlsx"),"SystemicRisk:InvalidDatasetPath");
    verifyError(test_case,@()load_dataset(char(file)),"SystemicRisk:InvalidPath");
    verifyError(test_case,@()load_dataset(""),"SystemicRisk:InvalidPath");

    wrong = dataset;
    save(file,'wrong');

    verifyError(test_case,@()load_dataset(file),"SystemicRisk:InvalidDatasetFile");

    extra = 1;
    save(file,'dataset','extra');

    verifyError(test_case,@()load_dataset(file),"SystemicRisk:InvalidDatasetFile");
    verifyError(test_case,@()load_source(test_case,1),"SystemicRisk:InvalidDatasetFile");
    verifyError(test_case,@()load_source(test_case,[dataset dataset]),"SystemicRisk:InvalidDatasetFile");

end

function test_financial_domains(test_case)

    base = test_case.TestData.ReferenceMinimalDataset;
    base.Currency = "USD";
    fields = {'Prices','Volumes','Capitalizations','CDS','Assets','Equity','Liabilities','SeparateAccounts'};

    for i = 1:numel(fields)
        field = fields{i};
        dataset = base;
        values = ones(252,3);
        dataset.(field) = values;
        verifyTrue(test_case,isequaln(load_source(test_case,dataset),dataset),field);
        values(1) = NaN;
        dataset.(field) = values;
        verify_invalid(test_case,dataset);
        values(1) = Inf;
        dataset.(field) = values;
        verify_invalid(test_case,dataset);
        dataset.(field) = [];
        verify_invalid(test_case,dataset);
        dataset.(field) = -ones(252,3);

        if (strcmp(field,'Equity'))
            verifyTrue(test_case,isequaln(load_source(test_case,dataset),dataset));
        else
            verify_invalid(test_case,dataset);
        end

        dataset.(field) = zeros(252,3);

        if (strcmp(field,'Prices'))
            verify_invalid(test_case,dataset);
        else
            verifyTrue(test_case,isequaln(load_source(test_case,dataset),dataset));
        end
    end

    dataset = test_case.TestData.ReferenceMinimalDataset;
    dataset.CDS = zeros(252,3);

    verifyTrue(test_case,isequaln(load_source(test_case,dataset),dataset));

end

function test_firm_names(test_case)

    dataset = test_case.TestData.ReferenceMinimalDataset;
    invalid = {['A';'B';'C'],{'A','B','C'},["A";"B";"C"],["A","a","C"],["A"," B","C"],["A","","C"],["A",string(missing),"C"],strings(1,0)};

    for i = 1:numel(invalid)
        dataset.FirmNames = invalid{i};
        verify_invalid(test_case,dataset);
    end

end

function test_groups(test_case)

    dataset = test_case.TestData.ReferenceMinimalDataset;
    dataset.Groups = struct('Names',["Banks";"Insurance"],'ShortNames',["B";"I"],'Membership',[1 2 1]);

    verifyTrue(test_case,isequaln(load_source(test_case,dataset),dataset));

    invalid = {[1 1 1],[1 2 3],[1 2 0],[1 2 1.5],[1;2;1],[1 NaN 1]};

    for i = 1:numel(invalid)
        modified = dataset;
        modified.Groups.Membership = invalid{i};
        verify_invalid(test_case,modified);
    end

    modified = dataset;
    modified.Groups.Names = ["Banks";"BANKS"];
    verify_invalid(test_case,modified);
    modified = dataset;
    modified.Groups.ShortNames = ["B";"b"];
    verify_invalid(test_case,modified);
    modified = dataset;
    modified.Groups.Extra = 1;

    verifyError(test_case,@()load_source(test_case,modified),"SystemicRisk:UnknownField");

    modified = dataset;
    modified.Groups = rmfield(modified.Groups,'Membership');

    verifyError(test_case,@()load_source(test_case,modified),"SystemicRisk:MissingField");

end

function test_index_fields(test_case)

    dataset = test_case.TestData.ReferenceMinimalDataset;

    verifyError(test_case,@()load_source(test_case,rmfield(dataset,'IndexName')),"SystemicRisk:MissingField");
    verifyError(test_case,@()load_source(test_case,rmfield(dataset,'IndexReturns')),"SystemicRisk:MissingField");
    verifyTrue(test_case,isequaln(load_source(test_case,dataset),dataset));

    modified = dataset;
    modified.IndexName = 'Benchmark';
    verify_invalid(test_case,modified);
    modified = dataset;
    modified.IndexReturns(1) = NaN;
    verify_invalid(test_case,modified);
    modified.IndexReturns = dataset.IndexReturns.';
    verify_invalid(test_case,modified);

end

function test_invalid_balance_sheet_derivation(test_case)

    dataset = test_case.TestData.ReferenceMinimalDataset;
    dataset.Currency = "USD";
    dataset.Assets = ones(252,3);
    dataset.Equity = 2*ones(252,3);
    verify_invalid(test_case,dataset); % Negative derived liabilities.
    dataset = rmfield(dataset,'Assets');
    dataset.Equity = -2*ones(252,3);
    dataset.Liabilities = ones(252,3);
    verify_invalid(test_case,dataset); % Negative derived assets.
    dataset.Equity = realmax*ones(252,3);
    dataset.Liabilities = realmax*ones(252,3);
    verify_invalid(test_case,dataset); % Overflow in derived assets.

end

function test_load_dataset_full(test_case)

    dataset = test_case.TestData.ReferenceFullDataset;

    actual = load_source(test_case,dataset);

    verifyTrue(test_case,isequaln(actual,dataset));
    verifyTrue(test_case,isequaln(load_dataset(test_case.TestData.Path,true),dataset));
    verifyEqual(test_case,numel(fieldnames(actual)),22);
    verifyEqual(test_case,size(actual.Returns),[252 4]);
    verifyEqual(test_case,actual.FirmNames,["AIG" "BAC" "JPM" "LEH"]);
    verifyTrue(test_case,all(isnat(actual.DefaultDates)));
    verifyTrue(test_case,all(isnat(actual.InsolvencyDates)));

end

function test_load_dataset_minimal(test_case)

    dataset = test_case.TestData.ReferenceMinimalDataset;

    actual = load_source(test_case,dataset);

    verifyTrue(test_case,isequaln(actual,dataset));
    verifyEqual(test_case,fieldnames(actual),fieldnames(dataset));
    verifyFalse(test_case,isfield(actual,'T'));
    verifyFalse(test_case,isfield(actual,'N'));
    verifyFalse(test_case,isfield(actual,'StateVariablesCount'));
    verifyEqual(test_case,size(actual.Returns),[252 3]);

end

function test_mat_versions(test_case)

    dataset = test_case.TestData.ReferenceMinimalDataset;
    file = test_case.TestData.Path;
    save(file,'dataset','-v7');

    verifyTrue(test_case,isequaln(load_dataset(file),dataset));
    save(file,'dataset','-v7.3');

    verifyTrue(test_case,isequaln(load_dataset(file),dataset));

end

function test_minimum_dimensions(test_case)

    dataset = test_case.TestData.ReferenceMinimalDataset;
    modified = dataset;
    modified.Dates = modified.Dates(1:251);
    modified.Returns = modified.Returns(1:251,:);
    modified.IndexReturns = modified.IndexReturns(1:251);
    verify_invalid(test_case,modified);

    modified = dataset;
    modified.FirmNames = modified.FirmNames(1:2);
    modified.Returns = modified.Returns(:,1:2);
    modified.DefaultDates = modified.DefaultDates(1:2);
    verify_invalid(test_case,modified);

end

function test_original_validation_stack(test_case)

    dataset = rmfield(test_case.TestData.ReferenceMinimalDataset,'Returns');

    try
        load_source(test_case,dataset);
    catch exception
        verifyEqual(test_case,exception.identifier,'SystemicRisk:MissingField');
        names = {exception.stack.name};
        verifyEqual(test_case,names{1},'validate_fields');
        verifyTrue(test_case,any(contains(names,'validate_dataset')));
        verifyTrue(test_case,any(strcmp(names,'load_dataset')));
        return;
    end

    verifyFail(test_case,'Expected a missing field exception.');

end

function test_required_fields(test_case)

    dataset = test_case.TestData.ReferenceMinimalDataset;
    fields = fieldnames(dataset);

    for i = 1:numel(fields)
        verifyError(test_case,@()load_source(test_case,rmfield(dataset,fields{i})),"SystemicRisk:MissingField",fields{i});
    end

end

function test_returns(test_case)

    dataset = test_case.TestData.ReferenceMinimalDataset;
    values = dataset.Returns;
    invalid = {single(values),sparse(values),values + 1i,Inf(size(values)),zeros(251,3),zeros(252,3,2),[],true(size(values))};

    for i = 1:numel(invalid)
        dataset.Returns = invalid{i};
        verify_invalid(test_case,dataset);
    end

    dataset = test_case.TestData.ReferenceMinimalDataset;
    dataset.Returns(1,1) = NaN;
    verify_invalid(test_case,dataset);
    dataset.Returns(:,1) = NaN;
    verify_invalid(test_case,dataset);

    dataset = test_case.TestData.ReferenceMinimalDataset;
    dataset.Returns(5:end,1) = NaN;
    verify_invalid(test_case,dataset);

end

function test_risk_free_rate(test_case)

    dataset = test_case.TestData.ReferenceMinimalDataset;
    dataset.RiskFreeRate = zeros(252,1);
    dataset.RiskFreeRate(1:3) = [-0.01;0;0.03];

    actual = load_source(test_case,dataset);

    verifyEqual(test_case,actual.RiskFreeRate,dataset.RiskFreeRate);

    dataset.RiskFreeRate(1) = NaN;
    verify_invalid(test_case,dataset);
    dataset.RiskFreeRate(1) = Inf;
    verify_invalid(test_case,dataset);

end

function test_schema_version(test_case)

    dataset = test_case.TestData.ReferenceMinimalDataset;
    invalid = {0,2,1.5,"1",single(1),true,NaN,Inf,sparse(1)};

    for i = 1:numel(invalid)
        dataset.SchemaVersion = invalid{i};
        verify_invalid(test_case,dataset);
    end

end

function test_source_not_modified(test_case)

    dataset = test_case.TestData.ReferenceMinimalDataset;
    dataset.Currency = "USD";
    dataset.Assets = 10*ones(252,3);
    dataset.Equity = 4*ones(252,3);
    dataset.DefaultDates(3) = dataset.Dates(61);

    actual = load_source(test_case,dataset);

    verifyTrue(test_case,isfield(actual,'Liabilities'));
    verifyTrue(test_case,all(isnan(actual.Returns(61:end,3))));

    saved = load(test_case.TestData.Path,'dataset');

    verifyTrue(test_case,isequaln(saved.dataset,dataset));

end

function test_state_variables(test_case)

    dataset = test_case.TestData.ReferenceMinimalDataset;
    dataset.StateVariableNames = ["Rate","Spread"];
    verify_invalid(test_case,dataset);
    dataset.StateVariables = repmat([0 1; 2 3; -1 0],84,1);

    verifyTrue(test_case,isequaln(load_source(test_case,dataset),dataset));
    verify_invalid(test_case,rmfield(dataset,'StateVariableNames'));
    modified = dataset;
    modified.StateVariableNames = ["Rate","RATE"];
    verify_invalid(test_case,modified);
    modified = dataset;
    modified.StateVariables(1) = NaN;
    verify_invalid(test_case,modified);
    modified.StateVariables = zeros(252,1);
    verify_invalid(test_case,modified);
    modified.StateVariableNames = strings(1,0);
    modified.StateVariables = zeros(252,0);
    verify_invalid(test_case,modified);

end

function test_unknown_fields(test_case)

    dataset = test_case.TestData.ReferenceMinimalDataset;
    fields = {'Extra','T','N','K','StateVariablesCount','SupportsComponent','ResultAnalysis'};

    for i = 1:numel(fields)
        modified = dataset;
        modified.(fields{i}) = 1;
        verifyError(test_case,@()load_source(test_case,modified),"SystemicRisk:UnknownField",fields{i});
    end

end

function verify_invalid(test_case,dataset)

    verifyError(test_case,@()load_source(test_case,dataset),"SystemicRisk:InvalidValue");

end
