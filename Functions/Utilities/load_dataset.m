% Loads and validates a SystemicRisk MAT dataset.
%
% [INPUT]
% dataset_path = A string scalar representing the MAT file path.
% require_preprocessed = Require an already preprocessed dataset (optional, default=false).
%
% [OUTPUT]
% dataset = A scalar structure representing a canonical SystemicRisk dataset.
%
% [NOTES]
% Relative paths are resolved against the current directory. Only trusted
% MAT files should be loaded. The source file is not modified. Unavailable
% optional fields remain absent. Accounting reconstruction and default masking
% are applied centrally. No measure-specific checks are performed.

function dataset = load_dataset(dataset_path,require_preprocessed)

    arguments
        dataset_path {must_be_path_text}
        require_preprocessed = false
    end

    validateattributes(require_preprocessed,{'logical'},{'scalar'});

    dataset_path = resolve_path(dataset_path,string(pwd()));

    [~,~,extension] = fileparts(dataset_path);

    if (~strcmpi(extension,'.mat') || ~isfile(dataset_path))
        error('SystemicRisk:InvalidDatasetPath','The dataset path must identify an existing MAT file: "%s".',dataset_path);
    end

    variables = whos('-file',dataset_path);

    if (numel(variables) ~= 1 || ~strcmp(variables.name,'dataset') || ~strcmp(variables.class,'struct') || ~isequal(variables.size,[1 1]))
        error('SystemicRisk:InvalidDatasetFile','The MAT file must contain exactly one variable named "dataset", a scalar structure.');
    end

    contents = load(dataset_path,'-mat','dataset');

    dataset = validate_dataset(contents.dataset);

    if (require_preprocessed && ~isequaln(dataset,contents.dataset))
        error('SystemicRisk:InvalidDatasetValue','The archived dataset must already be preprocessed.');
    end

end

%% DATASET VALIDATION

function dataset = validate_dataset(dataset)

    required = {'SchemaVersion','Dates','FirmNames','Returns','DefaultDates','IndexName','IndexReturns'};
    optional = {
        'Prices' 'Volumes' 'Capitalizations' ...
        'RiskFreeRate' 'CDS' 'Assets' 'Equity' 'Liabilities' 'SeparateAccounts' ...
        'StateVariableNames' 'StateVariables' 'InsolvencyDates' 'Currency' 'Groups' 'Crises'
    };

    validate_fields(dataset,required,'dataset',optional);
    dataset.SchemaVersion = validate_discrete(dataset.SchemaVersion,'dataset.SchemaVersion',1);

    t = size(dataset.Dates,1);
    n = size(dataset.FirmNames,2);

    if (t < 252 || n < 3)
        invalid_value('dataset','at least 252 observations and 3 firms are required');
    end

    dataset.Dates = validate_datetime_array(dataset.Dates,'dataset.Dates',[t 1],false);
    dataset.FirmNames = validate_string_array(dataset.FirmNames,'dataset.FirmNames',[1 n]);

    if (any(dataset.Dates(2:end) <= dataset.Dates(1:end-1)))
        invalid_value('dataset.Dates','observation dates must be strictly increasing');
    end

    if (numel(unique(lower(dataset.FirmNames))) ~= n)
        invalid_value('dataset.FirmNames','firm identifiers must be unique (case-insensitive)');
    end

    dataset.Returns = validate_numeric_array(dataset.Returns,'dataset.Returns',[t n],-Inf,Inf,false,false,false,true);
    dataset.DefaultDates = validate_distress_dates(dataset.DefaultDates,'dataset.DefaultDates',dataset.Dates,n);

    %% OPTIONAL FIELDS

    if (isfield(dataset,'StateVariableNames') ~= isfield(dataset,'StateVariables'))
        invalid_value('dataset','StateVariableNames and StateVariables must be supplied together');
    end

    monetary = {'Prices','Volumes','Capitalizations','Assets','Equity','Liabilities','SeparateAccounts'};

    if (any(isfield(dataset,monetary)) && ~isfield(dataset,'Currency'))
        error('SystemicRisk:MissingDatasetField','Missing field "dataset.Currency" (required for monetary fields).');
    end

    if (isfield(dataset,'Currency'))
        dataset.Currency = validate_currency(dataset.Currency);
    end

    dataset.IndexName = validate_string_array(dataset.IndexName,'dataset.IndexName',[1 1]);
    dataset.IndexReturns = validate_numeric_array(dataset.IndexReturns,'dataset.IndexReturns',[t 1],-Inf,Inf,false,false,false,false);

    if (isfield(dataset,'RiskFreeRate'))
        dataset.RiskFreeRate = validate_numeric_array(dataset.RiskFreeRate,'dataset.RiskFreeRate',[t 1],-Inf,Inf,false,false,false,false);
    end

    % Field name, lower bound, inclusive lower bound. All firm-specific
    % financial matrices permit NaN but not infinities.
    financial = {
        'Prices'           0     false
        'Volumes'          0     true
        'Capitalizations'  0     true
        'CDS'              0     true
        'Assets'           0     true
        'Equity'           -Inf  false
        'Liabilities'      0     true
        'SeparateAccounts' 0     true
    };

    for i = 1:size(financial,1)
        field = financial{i,1};

        if (isfield(dataset,field))
            dataset.(field) = validate_numeric_array(dataset.(field),['dataset.' field],[t n],financial{i,2},Inf,financial{i,3},false,false,true);
        end
    end

    if (isfield(dataset,'StateVariables'))
        k = size(dataset.StateVariableNames,2);
        dataset.StateVariableNames = validate_string_array(dataset.StateVariableNames,'dataset.StateVariableNames',[1 k]);
        dataset.StateVariables = validate_numeric_array(dataset.StateVariables,'dataset.StateVariables',[t k],-Inf,Inf,false,false,false,false);

        if (numel(unique(lower(dataset.StateVariableNames))) ~= k)
            invalid_value('dataset.StateVariableNames','state-variable identifiers must be unique (case-insensitive)');
        end
    end

    if (isfield(dataset,'InsolvencyDates'))
        dataset.InsolvencyDates = validate_distress_dates(dataset.InsolvencyDates,'dataset.InsolvencyDates',dataset.Dates,n);
    end

    if (isfield(dataset,'Groups'))
        dataset.Groups = validate_groups(dataset.Groups,n);
    end

    if (isfield(dataset,'Crises'))
        dataset.Crises = validate_crises(dataset.Crises,dataset.Dates);
    end

    dataset = reconstruct_balance_sheet(dataset,t,n);

    % Every supplied or derived financial series is complete before default.
    % Default masking is inclusive and does not apply to insolvency alone.
    masked = false(t,n);
    [present,offsets] = ismember(dataset.DefaultDates,dataset.Dates);

    for i = find(present)
        masked(offsets(i):end,i) = true;
    end

    fields = [{'Returns'} financial(:,1).'];

    for i = 1:numel(fields)
        field = fields{i};

        if (isfield(dataset,field))
            values = dataset.(field);

            if (any(isnan(values(~masked))))
                invalid_value(['dataset.' field],'observations before default must be complete');
            end

            values(masked) = NaN;
            dataset.(field) = values;
        end
    end

end

function dates = validate_distress_dates(dates,path,observations,n)

    dates = validate_datetime_array(dates,path,[1 n],true);

    observed = dates(~isnat(dates));
    [present,offsets] = ismember(observed,observations);

    if (~all(present))
        invalid_value(path,'non-missing distress dates must match observation dates');
    end

    if (any(offsets < 61))
        invalid_value(path,'at least 60 observations must precede each distress date');
    end

    if (numel(observed) > ceil(n * 0.25))
        invalid_value(path,'the number of distressed firms must not exceed ceil(N * 0.25)');
    end

end

function groups = validate_groups(groups,n)

    validate_fields(groups,{'Names','ShortNames','Membership'},'dataset.Groups');
    g = size(groups.Names,1);
    groups.Names = validate_string_array(groups.Names,'dataset.Groups.Names',[g 1]);
    groups.ShortNames = validate_string_array(groups.ShortNames,'dataset.Groups.ShortNames',[g 1]);
    groups.Membership = validate_numeric_array(groups.Membership,'dataset.Groups.Membership',[1 n],1,g,true,true,true,false);

    if (numel(unique(lower(groups.Names))) ~= g)
        invalid_value('dataset.Groups.Names','group names must be unique (case-insensitive)');
    end

    if (numel(unique(lower(groups.ShortNames))) ~= g)
        invalid_value('dataset.Groups.ShortNames','group abbreviations must be unique (case-insensitive)');
    end

    if (numel(unique(groups.Membership)) ~= g)
        invalid_value('dataset.Groups.Membership','every group must have at least one member');
    end

end

function crises = validate_crises(crises,dates)

    validate_fields(crises,{'Type','Names','StartDates','EndDates'},'dataset.Crises');
    crises.Type = validate_string_array(crises.Type,'dataset.Crises.Type',[1 1]);
    crises.Type = validate_enum(crises.Type,'dataset.Crises.Type',["events","ranges"]);
    c = size(crises.Names,1);
    crises.Names = validate_string_array(crises.Names,'dataset.Crises.Names',[c 1]);
    crises.StartDates = validate_datetime_array(crises.StartDates,'dataset.Crises.StartDates',[c 1],false);
    crises.EndDates = validate_datetime_array(crises.EndDates,'dataset.Crises.EndDates',[c 1],false);

    if (numel(unique(lower(crises.Names))) ~= c)
        invalid_value('dataset.Crises.Names','crisis names must be unique (case-insensitive)');
    end

    if (any(crises.StartDates > crises.EndDates))
        invalid_value('dataset.Crises','start dates must precede or equal end dates');
    end

    if (crises.Type == "events")
        if (any(crises.StartDates ~= crises.EndDates) || ~all(ismember(crises.StartDates,dates)))
            invalid_value('dataset.Crises','event endpoints must be equal and match observation dates');
        end
    else
        for i = 1:c
            if (~any(dates >= crises.StartDates(i) & dates <= crises.EndDates(i)))
                invalid_value('dataset.Crises',sprintf('range %d must include at least one observation date',i));
            end
        end
    end

end

%% BALANCE SHEET

function dataset = reconstruct_balance_sheet(dataset,t,n)

    fields = {'Assets','Equity','Liabilities'};
    supplied = isfield(dataset,fields);

    if (nnz(supplied) < 2)
        return;
    end

    values = cell(1,3);

    for i = 1:3
        if (supplied(i))
            values{i} = dataset.(fields{i});
        else
            values{i} = NaN(t,n);
        end
    end

    assets = values{1};
    equity = values{2};
    liabilities = values{3};

    % Determine the masks from supplied observations, not reconstructed ones.
    complete = ~isnan(assets) & ~isnan(equity) & ~isnan(liabilities);
    missing_assets = isnan(assets) & ~isnan(equity) & ~isnan(liabilities);
    missing_equity = ~isnan(assets) & isnan(equity) & ~isnan(liabilities);
    missing_liabilities = ~isnan(assets) & ~isnan(equity) & isnan(liabilities);

    a = assets(complete);
    e = equity(complete);
    l = liabilities(complete);
    total = e + l;
    scale = max(max(abs(a),abs(e)),abs(l));
    tolerance = 8 * eps(scale);

    if (any(~isfinite(total)) || any(abs(a - total) > tolerance))
        invalid_value('dataset','complete balance-sheet observations must satisfy Assets = Liabilities + Equity within numerical tolerance');
    end

    assets(missing_assets) = liabilities(missing_assets) + equity(missing_assets);
    equity(missing_equity) = assets(missing_equity) - liabilities(missing_equity);
    liabilities(missing_liabilities) = assets(missing_liabilities) - equity(missing_liabilities);

    values = {assets,equity,liabilities};
    lower_bounds = [0 -Inf 0];
    lower_closed = [true false true];

    for i = 1:3
        % Keep supplied fields even when all observations are NaN; omit an
        % entirely unavailable derived field. Never replace known values.
        if (supplied(i) || any(~isnan(values{i}(:))))
            field = fields{i};
            dataset.(field) = validate_numeric_array(values{i},['dataset.' field],[t n],lower_bounds(i),Inf,lower_closed(i),false,false,true);
        end
    end

end

%% CURRENCY

function currency = validate_currency(currency)

    currency = validate_string_array(currency,'dataset.Currency',[1 1]);

    % ISO 4217 Lists One and Three, SIX snapshots published 2026-09-17 and
    % 2026-01-01 respectively. Include historic denominations for research.
    % Source: https://github.com/unitsml/iso4217/tree/main/raw
    % Exclude XXX (no currency) and XTS (testing), not monetary units.
    codes = split(strjoin([
        "AED AFN ALL AMD AOA ARS AUD AWG AZN BAM BBD BDT BHD BIF BMD BND BOB BOV BRL BSD BTN BWP BYN BZD CAD CDF CHE CHF CHW CLF CLP"
        "CNY COP COU CRC CUP CVE CZK DJF DKK DOP DZD EGP ERN ETB EUR FJD FKP GBP GEL GHS GIP GMD GNF GTQ GYD HKD HNL HTG HUF IDR ILS INR IQD IRR ISK"
        "JMD JOD JPY KES KGS KHR KMF KPW KRW KWD KYD KZT LAK LBP LKR LRD LSL LYD MAD MDL MGA MKD MMK MNT MOP MRU MUR MVR MWK MXN MXV MYR MZN"
        "NAD NGN NIO NOK NPR NZD OMR PAB PEN PGK PHP PKR PLN PYG QAR RON RSD RUB RWF SAR SBD SCR SDG SEK SGD SHP SLE SOS SRD SSP STN SVC SYP SZL"
        "THB TJS TMT TND TOP TRY TTD TWD TZS UAH UGX USD USN UYI UYU UYW UZS VED VES VND VUV WST XAD XAF XAG XAU XBA XBB XBC XBD XCD XCG XDR XOF XPD XPF XPT XSU XUA YER ZAR ZMW ZWG"
        "ADP AFA ALK ANG AOK AON AOR ARA ARP ARY ATS AYM AZM BAD BEC BEF BEL BGJ BGK BGL BGN BOP BRB BRC BRE BRN BRR BUK BYB BYR CHC CSD CSJ CSK CUC CYP"
        "DDM DEM ECS ECV EEK ESA ESB ESP EUR FIM FRF GEK GHC GHP GNE GNS GQE GRD GWE GWP HRD HRK IDR IEP ILP ILR ISJ ITL LAJ LSM LTL LTT LUC LUF LUL LVL LVR"
        "MGF MLF MRO MTL MTP MVQ MWK MXP MZE MZM NIC NLG PEH PEI PEN PES PLZ PTE RHD ROK ROL RON RUR SDD SDG SDP SIT SKK SLL SRG STD SUR SZL TJR TMM TPE TRL TRY"
        "UAK UGS UGW USS UYN UYP VEB VEF VNC XEU XFO XFU XRE YDD YUD YUM YUN ZAL ZMK ZRN ZRZ ZWC ZWD ZWL ZWN ZWR"
    ]," ")," ");

    if (~ismember(currency,codes))
        invalid_value('dataset.Currency','an uppercase ISO 4217 monetary code is required');
    end

end
