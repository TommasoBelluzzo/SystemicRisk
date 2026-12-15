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
    [raw,ratio_array,analysis_array] = decode_configuration(source);
    configuration = validate_configuration(raw,ratio_array,analysis_array);

    configuration.Execution.Dataset = resolve_path(configuration.Execution.Dataset,project_root);
    configuration.Execution.OutputDirectory = resolve_path(configuration.Execution.OutputDirectory,project_root);

end

%% JSON DECODING

function [raw,ratio_array,analysis_array] = decode_configuration(source)

    % Inspect member names and array/null tokens before jsondecode can
    % normalize them. Guard strict token syntax and a single complete value.
    % JSON decoding and the remaining syntax checks are handled by MATLAB.
    [starts,ends,tokens] = regexp(source,'"(?:[^"\\]|\\.)*"|[{}\[\]:,]|[^ \t\r\n{}\[\]:,"]+|"','start','end','match');
    scopes = {};
    scope_names = {};
    ratio_array = false;
    analysis_array = false;
    invalid_array = false;
    contains_null = false;
    number_pattern = '-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?';
    array_pattern = ['^\[\s*' number_pattern '(?:\s*,\s*' number_pattern ')*\s*\]$'];
    string_pattern = '^"(?:[^"\\\x00-\x1F]|\\(?:["\\/bfnrt]|u[0-9A-Fa-f]{4}))*"$';
    text_token = string_pattern(2:end-1);
    text_array_pattern = ['^\[\s*(?:' text_token '(?:\s*,\s*' text_token ')*)?\s*\]$'];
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
                scope_name = '';

                if (i >= 3 && strcmp(tokens{i - 1},':') && startsWith(tokens{i - 2},'"'))
                    scope_name = jsondecode(tokens{i - 2});
                end

                scope_names{end + 1} = scope_name; %#ok<AGROW>
            case '}'
                if (~isempty(scopes))
                    scopes(end) = [];
                    scope_names(end) = [];
                end
            case '['
                % Only the liability ratio, ARCH/GARCH orders and analysis
                % measure selection accept arrays. Preserve scalar distinctions.
                if (i >= 3 && strcmp(tokens{i - 1},':') && startsWith(tokens{i - 2},'"'))
                    key = jsondecode(tokens{i - 2});
                    closing = find(strcmp(tokens(i + 1:end),']'),1,'first');

                    if (strcmp(key,'long_short_liabilities_ratio') && ~isempty(closing) && ~isempty(regexp(source(starts(i):ends(i + closing)),array_pattern,'once')))
                        ratio_array = true;
                    elseif (isequal(scope_names,{'','measures','cross_sectional'}) && any(strcmp(key,{'arch_q','garch_p'})))
                        % Reject singleton, nested and nonnumeric arrays before jsondecode.
                        order_pattern = ['^\[\s*' number_pattern '\s*,\s*' number_pattern '\s*\]$'];
                        if (isempty(closing) || isempty(regexp(source(starts(i):ends(i + closing)),order_pattern,'once')))
                            invalid_array = true;
                        end
                    elseif (numel(scope_names) == 2 && strcmp(scope_names{end},'analysis') && strcmp(key,'measures') && ...
                            ~isempty(closing) && ~isempty(regexp(source(starts(i):ends(i + closing)),text_array_pattern,'once')))
                        analysis_array = true;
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
        invalid_configuration_value('configuration','only long_short_liabilities_ratio, cross_sectional.arch_q and cross_sectional.garch_p accept flat numeric arrays and analysis.measures a flat string array');
    end

end

%% CONFIGURATION VALIDATION

% Validates decoded configuration fields and returns a normalized scalar structure.
%
% [NOTES]
% Paths are not resolved here; dataset-dependent and environment checks are separate.

function configuration = validate_configuration(raw,ratio_array,analysis_array)

    validate_fields(raw,{'execution','measures','comparison','analysis'},'configuration');

    configuration = struct();

    configuration.Execution = validate_configuration_section(raw.execution,'execution',{
        'dataset'          'Dataset'         @validate_text
        'output_directory' 'OutputDirectory' @validate_text
        'mode'             'Mode'            @(v,p)validate_enum(v,p,["parallel","serial"])
        'parallel_profile' 'ParallelProfile' @validate_text
        'workers'          'Workers'         @validate_configuration_workers
        'random_seed'      'RandomSeed'      @(v,p)validate_number(v,p,0,4294967295,true,true,true)
        'show_progress'    'ShowProgress'    @validate_boolean
    });

    common = {
        'enabled' 'Enabled' @validate_boolean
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
        'cv_quantile'         'CVQuantile'        @(v,p)validate_number(v,p,0.90,0.99,true,true,false)
        'max_lag'             'MaxLag'            @(v,p)validate_number(v,p,0,10,true,true,true)
        'lag_selection'       'LagSelection'      @(v,p)validate_enum(v,p,["aic","bic","fixed","fpe","hqic"])
        'min_bubble_duration' 'MinBubbleDuration' @(v,p)validate_configuration_integer_or_auto(v,p,10)
        'max_bubble_gap'      'MaxBubbleGap'      @(v,p)validate_number(v,p,5,Inf,true,false,true)
        'iterations'          'Iterations'        @(v,p)validate_number(v,p,100,10000,true,true,true)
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
        'window_length'              'WindowLength'             @(v,p)validate_number(v,p,21,252,true,true,true)
        'granger_significance'       'GrangerSignificance'      @(v,p)validate_number(v,p,0.00,0.10,false,true,false)
        'robust_p_values'            'RobustPValues'            @validate_boolean
        'hac_bw'                     'HacBandwidth'             @(v,p)validate_number(v,p,0.05,0.20,true,true,false)
        'dci_confidence_level'       'DCIConfidenceLevel'       @(v,p)validate_number(v,p,0.90,0.99,true,true,false)
        'dci_simulation_iterations' 'DCISimulationIterations'  @(v,p)validate_number(v,p,100,10000,true,true,true)
    }]);

    configuration.Measures.CrossEntropy = validate_configuration_section(raw.measures.cross_entropy,'measures.cross_entropy',[common; {
        'window_length'         'WindowLength'         @(v,p)validate_number(v,p,21,252,true,true,true)
        'entity_type'           'EntityType'           @(v,p)validate_enum(v,p,["firms","groups"])
        'recovery_rate'         'RecoveryRate'         @(v,p)validate_number(v,p,0,1,false,true,false)
        'probability_weighting' 'ProbabilityWeighting' @(v,p)validate_enum(v,p,["equal","exponential"])
        'distribution'          'Distribution'         @(v,p)validate_enum(v,p,["normal","student_t"])
        'decay_factor'          'DecayFactor'          @(v,p)validate_number(v,p,0,1,false,false,false)
        'full_limit'            'FullLimit'            @(v,p)validate_number(v,p,10,14,true,true,true)
        'reduced_size'          'ReducedSize'          @(v,p)validate_discrete(v,p,[4,6,8])
    }]);

    configuration.Measures.CrossQuantilogram = validate_configuration_section(raw.measures.cross_quantilogram,'measures.cross_quantilogram',[common; {
        'window_length'          'WindowLength'         @(v,p)validate_number(v,p,21,252,true,true,true)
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
        'caviar_shock'              'CAViaRShock'              @(v,p)validate_number(v,p,0.5,5.0,true,true,false)
        'market_decline'             'MarketDecline'            @(v,p)validate_number(v,p,0.1,0.6,true,true,false)
        'capital_adequacy_ratio'     'CapitalAdequacyRatio'     @(v,p)validate_number(v,p,0.03,0.20,true,true,false)
        'separate_accounts_fraction' 'SeparateAccountsFraction' @(v,p)validate_number(v,p,0.0,1.0,true,true,false)
        'liability_roll_months'      'LiabilityRollMonths'      @(v,p)validate_number(v,p,0,6,true,true,true)
        'dcc_q'                      'DCCQ'                     @(v,p)validate_number(v,p,1,Inf,true,false,true)
        'dcc_p'                      'DCCP'                     @(v,p)validate_number(v,p,1,Inf,true,false,true)
        'arch_q'                     'ARCHQ'                    @(v,p)validate_configuration_order(v,p)
        'garch_p'                    'GARCHP'                   @(v,p)validate_configuration_order(v,p)
    }]);

    configuration.Measures.Default = validate_configuration_section(raw.measures.default,'measures.default',[common; {
        'window_length'                 'WindowLength'                @(v,p)validate_number(v,p,21,252,true,true,true)
        'option_pricing_model'          'OptionPricingModel'          @(v,p)validate_enum(v,p,["black_scholes_merton","gram_charlier"])
        'time_to_maturity'              'TimeToMaturity'              @(v,p)validate_number(v,p,0,Inf,false,false,false)
        'long_short_liabilities_ratio'  'LongShortLiabilitiesRatio'   @(v,p)validate_configuration_ratio(v,p,ratio_array)
        'capital_adequacy_ratio'        'CapitalAdequacyRatio'        @(v,p)validate_number(v,p,0.03,0.20,true,true,false)
        'systematic_factors'            'SystematicFactors'           @(v,p)validate_number(v,p,2,Inf,true,false,true)
        'minu'                          'MinU'                        @(v,p)validate_number(v,p,1e-6,1,true,false,false)
        'loss_given_default'            'LossGivenDefault'            @(v,p)validate_number(v,p,0.0,1.0,false,true,false)
        'lgd_samples'                   'LGDSamples'                  @(v,p)validate_number(v,p,500,10000,true,true,true)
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
        'mem_q'                            'MEMQ'                          @(v,p)validate_number(v,p,1,Inf,true,false,true)
        'mem_p'                            'MEMP'                          @(v,p)validate_number(v,p,1,Inf,true,false,true)
        'roll_sweeps'                      'RollSweeps'                    @(v,p)validate_number(v,p,100,1000,true,true,true)
        'roll_initial_innovation_variance' 'RollInitialInnovationVariance' @(v,p)validate_number(v,p,0.0,Inf,false,false,false)
    }]);

    configuration.Measures.RegimeSwitching = validate_configuration_section(raw.measures.regime_switching,'measures.regime_switching',[common; {
        'two_states'   'TwoStates'   @validate_boolean
        'three_states' 'ThreeStates' @validate_boolean
        'four_states'  'FourStates'  @validate_boolean
    }]);

    configuration.Measures.Spillover = validate_configuration_section(raw.measures.spillover,'measures.spillover',[common; {
        'window_length'    'WindowLength'    @(v,p)validate_number(v,p,21,252,true,true,true)
        'fevd_type'        'FEVDType'        @(v,p)validate_enum(v,p,["generalized","orthogonal"])
        'var_lags'         'VARLags'         @(v,p)validate_number(v,p,1,3,true,true,true)
        'forecast_horizon' 'ForecastHorizon' @(v,p)validate_number(v,p,1,10,true,true,true)
    }]);

    configuration.Measures.TailDependence = validate_configuration_section(raw.measures.tail_dependence,'measures.tail_dependence',[common; {
        'window_length'          'WindowLength'         @(v,p)validate_number(v,p,21,252,true,true,true)
        'tail_fraction'          'TailFraction'         @(v,p)validate_number(v,p,0.05,0.20,true,true,false)
        'tail_direction'         'TailDirection'        @(v,p)validate_enum(v,p,["lower","upper"])
        'min_window_fraction'    'MinWindowFraction'    @(v,p)validate_number(v,p,0.10,0.30,true,true,false)
        'initial_sample_penalty' 'InitialSamplePenalty' @(v,p)validate_number(v,p,0.0,1.0,true,false,false)
        'frm_quantile'           'FRMQuantile'          @(v,p)validate_number(v,p,0.01,0.10,true,true,false)
        'frm_max_steps'          'FRMMaxSteps'          @(v,p)validate_number(v,p,50,1000,true,true,true)
    }]);

    configuration.Comparison = validate_configuration_section(raw.comparison,'comparison',{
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

    configuration.Analysis = validate_configuration_section(raw.analysis,'analysis',{
        'smoothing_window' 'SmoothingWindow' @validate_configuration_smoothing_window
        'tests_significance' 'TestsSignificance' @(v,p)validate_number(v,p,0,1,false,false,false)
        'dataset'          'Dataset'         @validate_boolean
        'measures'         'Measures'        @(v,p)validate_analysis_measures(v,p,analysis_array,string(family_names(:,1)))
        'comparison'       'Comparison'      @validate_boolean
    });

    validate_configuration_dependencies(configuration);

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

% Validates a flat array of known measure family identifiers.

function value = validate_analysis_measures(value,path,analysis_array,allowed)

    if (~analysis_array)
        invalid_configuration_value(path,'an array of measure family identifiers is required');
    end

    if (isempty(value))
        value = strings(1,0);
        return;
    end

    value = reshape(string(value),1,[]);

    unknown = find(~ismember(value,allowed),1,'first');

    if (~isempty(unknown))
        invalid_configuration_value(path,sprintf('unknown measure family identifier "%s"',value(unknown)));
    end

end

% Validates configuration dependencies.

function validate_configuration_dependencies(configuration)

    measures = configuration.Measures;
    comparison = configuration.Comparison;

    component = measures.Component;
    t = component.WindowLength;
    a = 1 - component.CATFINConfidenceLevel;
    k = round(t * component.CATFINGPDThreshold,0);

    if (k < 2 || k >= t)
        invalid_configuration_value('measures.component','window_length and catfin_gpd_threshold must provide at least two and fewer than window_length GPD tail observations');
    end

    if (a > (k / t) + eps())
        invalid_configuration_value('measures.component','1 - catfin_confidence_level must not exceed the rounded GPD tail observation fraction');
    end

    cross_quantilogram = measures.CrossQuantilogram;

    if (cross_quantilogram.WindowLength - cross_quantilogram.MaxLag < 2)
        invalid_configuration_value('measures.cross_quantilogram','window_length must exceed max_lag by at least two observations');
    end

    liquidity = measures.Liquidity;

    if (liquidity.LongWindowLength < 2 * liquidity.MediumWindowLength || liquidity.MediumWindowLength < 2 * liquidity.ShortWindowLength)
        invalid_configuration_value('measures.liquidity','long and medium windows must be at least twice the next shorter window');
    end

    regime = measures.RegimeSwitching;

    if (regime.Enabled && ~(regime.TwoStates || regime.ThreeStates || regime.FourStates))
        invalid_configuration_value('measures.regime_switching','at least one state count must be selected');
    end

    if (~any([comparison.GrangerWeight comparison.LogisticWeight comparison.PredictivePowerWeight comparison.PriceDiscoveryWeight] > 0))
        invalid_configuration_value('comparison','at least one score weight must be positive');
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

% Validates a nonzero integer worker request or the literal auto.

function value = validate_configuration_workers(value,path)

    if (ischar(value))
        value = validate_enum(value,path,"auto");
    else
        value = validate_number(value,path,-Inf,Inf,false,false,true);

        if (value == 0)
            invalid_configuration_value(path,'a nonzero integer or auto is required');
        end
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

% Validates a positive integer scalar or a two-element order vector.

function value = validate_configuration_order(value,path)

    if (isa(value,'double') && isvector(value) && numel(value) == 2)
        value = validate_numeric_array(reshape(value,1,2),path,[1 2],1,Inf,true,false,true,false);
    else
        value = validate_number(value,path,1,Inf,true,false,true);
    end

end

% Raises an invalid configuration value error.

function invalid_configuration_value(path,message)

    error('SystemicRisk:InvalidConfigurationValue','Invalid value for "%s": %s.',path,message);

end
