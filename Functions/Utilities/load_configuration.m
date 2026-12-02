% Loads and validates a SystemicRisk configuration file.
%
% [INPUT]
% project_root = A string scalar representing the absolute project root path.
% configuration_path = A string scalar representing the configuration file path.
%
% [OUTPUT]
% configuration = A scalar structure representing a SystemicRisk configuration.
%
% [NOTES]
% Dataset-dependent and execution-environment checks are performed separately.
% No defaults are assigned and no execution resources are initialized.

function configuration = load_configuration(project_root,configuration_path)

    arguments
        project_root {must_be_path_text}
        configuration_path {must_be_path_text}
    end

    if (~is_absolute_path(project_root) || ~isfolder(project_root))
        error('SystemicRisk:InvalidConfigurationPath','The project root must be an existing absolute directory.');
    end

    configuration_path = resolve_path(configuration_path,project_root);

    source = read_utf8_file(configuration_path);
    [raw,ratio_array] = decode_configuration(source);
    configuration = validate_configuration(raw,ratio_array);

    configuration.Dataset = resolve_path(configuration.Dataset,project_root);
    configuration.OutputDirectory = resolve_path(configuration.OutputDirectory,project_root);

    if (configuration.Analysis.ResultDirectory ~= "latest")
        configuration.Analysis.ResultDirectory = resolve_path(configuration.Analysis.ResultDirectory,project_root);
    end

end

%% JSON DECODING

function [raw,ratio_array] = decode_configuration(source)

    % Inspect member names and array/null tokens before jsondecode can
    % normalize them. Guard strict token syntax and a single complete value.
    % JSON decoding and the remaining syntax checks are handled by MATLAB.
    [starts,ends,tokens] = regexp(source,'"(?:[^"\\]|\\.)*"|[{}\[\]:,]|[^ \t\r\n{}\[\]:,"]+|"','start','end','match');
    scopes = {};
    ratio_array = false;
    invalid_array = false;
    contains_null = false;
    number_pattern = '-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?';
    array_pattern = ['^\[\s*' number_pattern '(?:\s*,\s*' number_pattern ')*\s*\]$'];
    string_pattern = '^"(?:[^"\\\x00-\x1F]|\\(?:["\\/bfnrt]|u[0-9A-Fa-f]{4}))*"$';
    scalar_pattern = ['^(?:true|false|null|' number_pattern ')$'];

    if (isempty(tokens))
        error('SystemicRisk:InvalidConfigurationJSON','The configuration must contain a JSON value.');
    end

    depth = 0;

    for i = 1:numel(tokens)
        token = tokens{i};

        if (i > 1 && depth == 0)
            error('SystemicRisk:InvalidConfigurationJSON','Unexpected content after the JSON value at character %d.',starts(i));
        end

        if (any(strcmp(token,{'{','['})))
            depth = depth + 1;
        elseif (any(strcmp(token,{'}',']'})))
            depth = depth - 1;

            if (depth < 0 || (i > 1 && strcmp(tokens{i - 1},',')))
                error('SystemicRisk:InvalidConfigurationJSON','Invalid JSON delimiter at character %d.',starts(i));
            end
        elseif (~any(strcmp(token,{':',','})) && isempty(regexp(token,string_pattern,'once')) && isempty(regexp(token,scalar_pattern,'once')))
            error('SystemicRisk:InvalidConfigurationJSON','Invalid JSON token at character %d.',starts(i));
        end
    end

    if (depth ~= 0)
        error('SystemicRisk:InvalidConfigurationJSON','The JSON value is incomplete.');
    end

    for i = 1:numel(tokens)
        token = tokens{i};

        switch token
            case '{'
                scopes{end + 1} = {}; %#ok<AGROW>
            case '}'
                if (~isempty(scopes))
                    scopes(end) = [];
                end
            case '['
                % Only the liability-ratio field accepts an array, and it must
                % be flat and numeric. Preserve even a singleton array.
                if (i >= 3 && strcmp(tokens{i - 1},':') && startsWith(tokens{i - 2},'"'))
                    key = jsondecode(tokens{i - 2});
                    closing = find(strcmp(tokens(i + 1:end),']'),1,'first');

                    if (strcmp(key,'long_short_liabilities_ratio') && ~isempty(closing) && ~isempty(regexp(source(starts(i):ends(i + closing)),array_pattern,'once')))
                        ratio_array = true;
                    else
                        invalid_array = true;
                    end
                else
                    invalid_array = true;
                end
            case 'null'
                contains_null = true;
            otherwise
                if (~isempty(scopes) && startsWith(token,'"') && i < numel(tokens) && strcmp(tokens{i + 1},':'))
                    key = jsondecode(token);

                    if (~isvarname(key))
                        error('SystemicRisk:UnknownConfigurationField','Invalid configuration member name "%s".',key);
                    end

                    if (any(strcmp(scopes{end},key)))
                        error('SystemicRisk:DuplicateConfigurationField','Duplicate configuration member "%s".',key);
                    end

                    scopes{end}{end + 1} = key;
                end
        end
    end

    raw = jsondecode(source);

    if (contains_null)
        invalid_configuration_value('configuration','JSON null is invalid');
    end

    if (invalid_array)
        invalid_configuration_value('configuration','only long_short_liabilities_ratio accepts a flat array of numbers');
    end

end

%% CONFIGURATION VALIDATION

% Validates decoded configuration fields and returns a normalized scalar structure.
%
% [NOTES]
% Paths are not resolved here; dataset-dependent and environment checks are separate.

function configuration = validate_configuration(raw,ratio_array)

    validate_fields(raw,{'dataset','output_directory','execution','analysis','comparison','measures'},'configuration');

    configuration = struct();
    configuration.Dataset = validate_text(raw.dataset,'dataset');
    configuration.OutputDirectory = validate_text(raw.output_directory,'output_directory');

    configuration.Execution = validate_configuration_section(raw.execution,'execution',{
        'mode'             'Mode'            @(v,p)validate_enum(v,p,["parallel","serial"])
        'parallel_profile' 'ParallelProfile' @validate_text
        'workers'          'Workers'         @(v,p)validate_configuration_integer_or_auto(v,p,1)
        'random_seed'      'RandomSeed'      @(v,p)validate_number(v,p,0,4294967295,true,true,true)
        'show_progress'    'ShowProgress'    @validate_boolean
    });

    configuration.Analysis = validate_configuration_section(raw.analysis,'analysis',{
        'dataset'          'Dataset'         @validate_boolean
        'result_directory' 'ResultDirectory' @validate_text
        'smoothing_window' 'SmoothingWindow' @validate_configuration_smoothing_window
    });

    common = {
        'enabled' 'Enabled' @validate_boolean
        'analyze' 'Analyze' @validate_boolean
        'compare' 'Compare' @validate_boolean
    };

    family_names = {
        'bubbles_detection' 'BubblesDetection'
        'component' 'Component'
        'connectedness' 'Connectedness'
        'cross_entropy' 'CrossEntropy'
        'cross_quantilogram' 'CrossQuantilogram'
        'cross_sectional' 'CrossSectional'
        'default' 'Default'
        'liquidity' 'Liquidity'
        'regime_switching' 'RegimeSwitching'
        'spillover' 'Spillover'
        'tail_dependence' 'TailDependence'
    };

    validate_fields(raw.measures,family_names(:,1),'measures');
    configuration.Measures = struct();

    configuration.Measures.BubblesDetection = validate_configuration_section(raw.measures.bubbles_detection,'measures.bubbles_detection',[common; {
        'cv_method'           'CVMethod'          @(v,p)validate_enum(v,p,["finite_sample","wild_bootstrap"])
        'cv_quantile'         'CVQuantile'        @(v,p)validate_number(v,p,0.90,0.99,true,true,false)
        'max_lag'             'MaxLag'            @(v,p)validate_number(v,p,0,10,true,true,true)
        'lag_selection'       'LagSelection'      @(v,p)validate_enum(v,p,["aic","bic","fixed","fpe","hqic"])
        'min_bubble_duration' 'MinBubbleDuration' @(v,p)validate_configuration_integer_or_auto(v,p,3)
    }]);

    configuration.Measures.Component = validate_configuration_section(raw.measures.component,'measures.component',[common; {
        'window_length'           'WindowLength'          @(v,p)validate_number(v,p,21,252,true,true,true)
        'catfin_confidence_level' 'CATFINConfidenceLevel' @(v,p)validate_number(v,p,0.90,0.99,true,true,false)
        'catfin_decay_factor'     'CATFINDecayFactor'     @(v,p)validate_number(v,p,0.50,0.99,true,true,false)
        'catfin_gpd_threshold'    'CATFINGPDThreshold'    @(v,p)validate_number(v,p,0.01,0.10,true,true,false)
        'absorption_fraction'     'AbsorptionFraction'    @(v,p)validate_number(v,p,0.2,0.8,true,true,false)
        'surprise_quantile'       'SurpriseQuantile'      @(v,p)validate_number(v,p,0.5,1,false,false,false)
    }]);

    configuration.Measures.Connectedness = validate_configuration_section(raw.measures.connectedness,'measures.connectedness',[common; {
        'window_length'        'WindowLength'        @(v,p)validate_number(v,p,21,252,true,true,true)
        'granger_significance' 'GrangerSignificance' @(v,p)validate_number(v,p,0.00,0.10,false,true,false)
        'robust_p_values'      'RobustPValues'       @validate_boolean
        'dci_threshold'        'DCIThreshold'        @(v,p)validate_number(v,p,0.00,0.20,false,true,false)
    }]);

    configuration.Measures.CrossEntropy = validate_configuration_section(raw.measures.cross_entropy,'measures.cross_entropy',[common; {
        'window_length'         'WindowLength'         @(v,p)validate_number(v,p,21,252,true,true,true)
        'entity_type'           'EntityType'           @(v,p)validate_enum(v,p,["firms","groups"])
        'recovery_rate'         'RecoveryRate'         @(v,p)validate_number(v,p,0,1,false,true,false)
        'probability_weighting' 'ProbabilityWeighting' @(v,p)validate_enum(v,p,["equal","exponential"])
        'distribution'          'Distribution'         @(v,p)validate_enum(v,p,["normal","student_t"])
    }]);

    configuration.Measures.CrossQuantilogram = validate_configuration_section(raw.measures.cross_quantilogram,'measures.cross_quantilogram',[common; {
        'quantile'               'Quantile'             @(v,p)validate_number(v,p,0.01,0.10,true,true,false)
        'max_lag'                'MaxLag'               @(v,p)validate_number(v,p,10,60,true,true,true)
        'confidence_method'      'ConfidenceMethod'     @(v,p)validate_enum(v,p,["stationary_bootstrap","self_normalization"])
        'significance_level_sb'  'SignificanceLevelSB'  @(v,p)validate_number(v,p,0,0.10,false,true,false)
        'bootstrap_iterations'   'BootstrapIterations'  @(v,p)validate_number(v,p,10,1000,true,true,true)
        'significance_level_sn'  'SignificanceLevelSN'  @(v,p)validate_discrete(v,p,[0.005,0.01,0.025,0.05,0.10])
        'min_subsample_fraction' 'MinSubsampleFraction' @(v,p)validate_discrete(v,p,[0.00,0.01,0.03,0.05,0.10,0.15,0.20,0.30])
    }]);

    configuration.Measures.CrossSectional = validate_configuration_section(raw.measures.cross_sectional,'measures.cross_sectional',[common; {
        'confidence_level'           'ConfidenceLevel'          @(v,p)validate_number(v,p,0.90,0.99,true,true,false)
        'market_decline'             'MarketDecline'            @(v,p)validate_number(v,p,0.1,0.6,true,true,false)
        'capital_adequacy_ratio'     'CapitalAdequacyRatio'     @(v,p)validate_number(v,p,0.03,0.20,true,true,false)
        'separate_accounts_fraction' 'SeparateAccountsFraction' @(v,p)validate_number(v,p,0.0,1.0,true,true,false)
        'liability_roll_months'      'LiabilityRollMonths'      @(v,p)validate_number(v,p,0,6,true,true,true)
    }]);

    configuration.Measures.Default = validate_configuration_section(raw.measures.default,'measures.default',[common; {
        'window_length'                 'WindowLength'                @(v,p)validate_number(v,p,21,252,true,true,true)
        'option_pricing_model'          'OptionPricingModel'          @(v,p)validate_enum(v,p,["black_scholes_merton","gram_charlier"])
        'long_short_liabilities_ratio'  'LongShortLiabilitiesRatio'   @(v,p)validate_configuration_ratio(v,p,ratio_array)
        'capital_adequacy_ratio'        'CapitalAdequacyRatio'        @(v,p)validate_number(v,p,0.03,0.20,true,true,false)
        'systematic_factors'            'SystematicFactors'           @(v,p)validate_number(v,p,2,Inf,true,false,true)
        'minimum_uniqueness'            'MinimumUniqueness'            @(v,p)validate_number(v,p,1e-6,1,true,false,false)
        'loss_given_default'            'LossGivenDefault'            @(v,p)validate_number(v,p,0.0,1.0,false,true,false)
        'importance_sampling_threshold' 'ImportanceSamplingThreshold' @(v,p)validate_number(v,p,0.05,0.20,true,true,false)
        'simulation_samples'            'SimulationSamples'           @(v,p)validate_number(v,p,50,1000,true,true,true)
        'simulation_iterations'         'SimulationIterations'        @(v,p)validate_number(v,p,5,100,true,true,true)
        'scca_confidence_level'         'SCCAConfidenceLevel'         @(v,p)validate_number(v,p,0.90,0.99,true,true,false)
    }]);

    configuration.Measures.Liquidity = validate_configuration_section(raw.measures.liquidity,'measures.liquidity',[common; {
        'long_window_length'               'LongWindowLength'              @(v,p)validate_number(v,p,90,252,true,true,true)
        'medium_window_length'             'MediumWindowLength'            @(v,p)validate_number(v,p,21,89,true,true,true)
        'short_window_length'              'ShortWindowLength'             @(v,p)validate_number(v,p,5,20,true,true,true)
        'mem_type'                         'MEMType'                       @(v,p)validate_enum(v,p,["baseline","asymmetric","asymmetric_power","spline"])
        'roll_sweeps'                      'RollSweeps'                    @(v,p)validate_number(v,p,500,Inf,true,false,true)
        'roll_initial_coefficient'         'RollInitialCoefficient'        @(v,p)validate_number(v,p,0.0,Inf,false,false,false)
        'roll_initial_innovation_variance' 'RollInitialInnovationVariance' @(v,p)validate_number(v,p,0.0,Inf,false,false,false)
    }]);

    configuration.Measures.RegimeSwitching = validate_configuration_section(raw.measures.regime_switching,'measures.regime_switching',[common; {
        'two_states'   'TwoStates'   @validate_boolean
        'three_states' 'ThreeStates' @validate_boolean
        'four_states'  'FourStates'  @validate_boolean
    }]);

    configuration.Measures.Spillover = validate_configuration_section(raw.measures.spillover,'measures.spillover',[common; {
        'window_length'    'WindowLength'    @(v,p)validate_number(v,p,21,252,true,true,true)
        'window_step'      'WindowStep'      @(v,p)validate_number(v,p,1,10,true,true,true)
        'fevd_type'        'FEVDType'        @(v,p)validate_enum(v,p,["generalized","orthogonal"])
        'var_lags'         'VARLags'         @(v,p)validate_number(v,p,1,3,true,true,true)
        'forecast_horizon' 'ForecastHorizon' @(v,p)validate_number(v,p,1,10,true,true,true)
    }]);

    configuration.Measures.TailDependence = validate_configuration_section(raw.measures.tail_dependence,'measures.tail_dependence',[common; {
        'window_length'          'WindowLength'         @(v,p)validate_number(v,p,21,252,true,true,true)
        'tail_fraction'          'TailFraction'         @(v,p)validate_number(v,p,0.05,0.20,true,true,false)
        'initial_sample_penalty' 'InitialSamplePenalty' @(v,p)validate_number(v,p,0.0,1.0,true,false,false)
        'frm_quantile'           'FRMQuantile'          @(v,p)validate_number(v,p,0.01,0.10,true,true,false)
        'frm_max_steps'          'FRMMaxSteps'          @(v,p)validate_number(v,p,50,1000,true,true,true)
    }]);

    configuration.Comparison = validate_configuration_section(raw.comparison,'comparison',{
        'enabled'                 'Enabled'               @validate_boolean
        'analyze'                 'Analyze'               @validate_boolean
        'cutoff'                  'Cutoff'                @(v,p)validate_number(v,p,1,Inf,true,false,true)
        'granger_weight'          'GrangerWeight'         @(v,p)validate_number(v,p,0.0,Inf,true,false,false)
        'logistic_weight'         'LogisticWeight'        @(v,p)validate_number(v,p,0.0,Inf,true,false,false)
        'predictive_power_weight' 'PredictivePowerWeight' @(v,p)validate_number(v,p,0.0,Inf,true,false,false)
        'price_discovery_weight'  'PriceDiscoveryWeight'  @(v,p)validate_number(v,p,0.0,Inf,true,false,false)
        'max_lag'                 'MaxLag'                @(v,p)validate_number(v,p,1,Inf,true,false,true)
        'lag_selection'           'LagSelection'          @(v,p)validate_enum(v,p,["aic","bic","fpe","hqic"])
        'granger_significance'    'GrangerSignificance'   @(v,p)validate_number(v,p,0.01,0.10,true,true,false)
        'adjusted_mcfadden_r2'    'AdjustedMcFaddenR2'    @validate_boolean
        'predictive_power_folds'  'PredictivePowerFolds'  @(v,p)validate_number(v,p,2,10,true,true,true)
        'price_discovery_metric'  'PriceDiscoveryMetric'  @(v,p)validate_enum(v,p,["gonzalo_granger","hasbrouck"])
    });

    validate_configuration_dependencies(configuration,family_names);

end

% Validates and maps fields of a configuration section.

function section = validate_configuration_section(raw,path,schema)

    validate_fields(raw,schema(:,1),path);
    section = struct();

    for i = 1:size(schema,1)
        key = schema{i,1};
        name = schema{i,2};
        validator = schema{i,3};
        section.(name) = validator(raw.(key),[path '.' key]);
    end

end

% Validates configuration dependencies and comparison consistency.

function validate_configuration_dependencies(configuration,family_names)

    measures = configuration.Measures;
    comparison = configuration.Comparison;
    compare = false(size(family_names,1),1);

    for i = 1:size(family_names,1)
        family = measures.(family_names{i,2});
        path = ['measures.' family_names{i,1}];
        compare(i) = family.Compare;

        if (family.Compare && ~family.Enabled)
            invalid_configuration_value(path,'compare requires enabled to be true');
        end

        if (family.Compare && ~comparison.Enabled)
            invalid_configuration_value([path '.compare'],'comparison.enabled must be true');
        end
    end

    if (measures.CrossQuantilogram.Compare)
        invalid_configuration_value('measures.cross_quantilogram.compare','comparison is not supported');
    end

    liquidity = measures.Liquidity;

    if (liquidity.LongWindowLength < 2 * liquidity.MediumWindowLength || liquidity.MediumWindowLength < 2 * liquidity.ShortWindowLength)
        invalid_configuration_value('measures.liquidity','long and medium windows must be at least twice the next shorter window');
    end

    regime = measures.RegimeSwitching;

    if (regime.Enabled && ~(regime.TwoStates || regime.ThreeStates || regime.FourStates))
        invalid_configuration_value('measures.regime_switching','at least one state count must be selected');
    end

    if (comparison.Analyze && ~comparison.Enabled)
        invalid_configuration_value('comparison.analyze','comparison.enabled must be true');
    end

    if (~any([comparison.GrangerWeight comparison.LogisticWeight comparison.PredictivePowerWeight comparison.PriceDiscoveryWeight] > 0))
        invalid_configuration_value('comparison','at least one score weight must be positive');
    end

    if (comparison.Enabled && ~any(compare))
        invalid_configuration_value('comparison.enabled','at least one measure family must participate');
    end

    % Compare only fields whose semantic equivalence has been established.
    validate_configuration_equivalence(measures,{
        'Component' 'WindowLength'
        'Connectedness' 'WindowLength'
        'CrossEntropy' 'WindowLength'
        'Default' 'WindowLength'
        'Liquidity' 'LongWindowLength'
        'Spillover' 'WindowLength'
        'TailDependence' 'WindowLength'
    },'primary rolling window length');

    validate_configuration_equivalence(measures,{
        'CrossSectional' 'CapitalAdequacyRatio'
        'Default' 'CapitalAdequacyRatio'
    },'capital adequacy ratio');

end

% Validates equivalent settings among participating measure families.

function validate_configuration_equivalence(measures,fields,description)

    reference = [];
    reference_name = '';

    for i = 1:size(fields,1)
        family = measures.(fields{i,1});

        if (family.Compare)
            value = family.(fields{i,2});

            if (isempty(reference))
                reference = value;
                reference_name = fields{i,1};
            elseif (value ~= reference)
                error('SystemicRisk:InconsistentComparisonConfiguration','%s must match between %s and %s.',description,reference_name,fields{i,1});
            end
        end
    end

end

% Validates a positive odd smoothing window.

function value = validate_configuration_smoothing_window(value,path)

    value = validate_number(value,path,1,Inf,true,false,true);

    if (mod(value,2) ~= 1)
        invalid_configuration_value(path,'a positive odd integer is required');
    end

end

% Validates a bounded-below integer or the literal auto.

function value = validate_configuration_integer_or_auto(value,path,lower)

    if (ischar(value))
        value = validate_enum(value,path,"auto");
    else
        value = validate_number(value,path,lower,Inf,true,false,true);
    end

end

% Validates a positive numeric scalar or vector.

function value = validate_configuration_ratio(value,path,ratio_array)

    if (ratio_array)
        if (~isa(value,'double') || isempty(value) || ~isvector(value))
            invalid_configuration_value(path,'a non-empty array of positive numbers is required');
        end

        value = num2cell(reshape(value,1,[]));

        for i = 1:numel(value)
            value{i} = validate_number(value{i},sprintf('%s[%d]',path,i),0,Inf,false,false,false);
        end
    else
        value = validate_number(value,path,0,Inf,false,false,false);
    end

end

% Raises an invalid configuration value error.

function invalid_configuration_value(path,message)

    error('SystemicRisk:InvalidConfigurationValue','Invalid value for "%s": %s.',path,message);

end
