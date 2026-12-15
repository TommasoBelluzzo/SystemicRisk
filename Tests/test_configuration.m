function tests = test_configuration()
% TEST_CONFIGURATION Validate the configuration loader contract.

    tests = functiontests(localfunctions);

end

function setup(test_case)

    fixture = test_case.applyFixture(matlab.unittest.fixtures.TemporaryFolderFixture());
    test_case.TestData.Root = string(fixture.Folder);

end

function setupOnce(test_case)

    test_directory = fileparts(mfilename('fullpath'));
    project_root = fileparts(test_directory);
    test_case.applyFixture(matlab.unittest.fixtures.PathFixture(fullfile(project_root,'Functions','Utilities')));
    test_case.applyFixture(matlab.unittest.fixtures.PathFixture(fullfile(project_root,'Functions','Validation')));
    test_case.TestData.Source = fileread(fullfile(test_directory,'Fixtures','configuration.json'));

end

function configuration = load_source(test_case,source)

    path = fullfile(test_case.TestData.Root,"configuration.json");
    file_id = fopen(path,'wb');
    assert(file_id ~= -1);
    cleanup = onCleanup(@()fclose(file_id));
    fwrite(file_id,unicode2native(char(source),'UTF-8'),'uint8');
    clear cleanup;
    configuration = load_configuration(test_case.TestData.Root,"configuration.json");

end

function source = replace_once(source,original,replacement)

    assert(numel(strfind(source,original)) == 1);
    source = strrep(source,original,replacement);

end

function test_absolute_dataset_path(test_case)

    source = replace_once(test_case.TestData.Source,'"Datasets/PreparedDataset.mat"',jsonencode(fullfile(test_case.TestData.Root,"Example.mat")));

    configuration = load_source(test_case,source);

    verifyEqual(test_case,configuration.Execution.Dataset,fullfile(test_case.TestData.Root,"Example.mat"));

end

function test_analysis_selection(test_case)

    raw = jsondecode(test_case.TestData.Source);
    raw.analysis.dataset = false;
    raw.analysis.comparison = false;
    raw.analysis.measures = [];

    configuration = load_source(test_case,jsonencode(raw));

    verifyFalse(test_case,configuration.Analysis.Dataset);
    verifyFalse(test_case,configuration.Analysis.Comparison);
    verifyEqual(test_case,configuration.Analysis.Measures,strings(1,0));

    raw.analysis.measures = {'component'};

    configuration = load_source(test_case,jsonencode(raw));

    verifyEqual(test_case,configuration.Analysis.Measures,"component");

    raw.analysis.measures = {'spillover','component','spillover'};

    configuration = load_source(test_case,jsonencode(raw));

    verifyEqual(test_case,configuration.Analysis.Measures,["spillover","component","spillover"]);

end

function test_array_structure(test_case)

    invalid_values = {'[]','[[3]]','[3,[4]]','[3,null]','["3"]','[true]','[{}]'};

    for i = 1:numel(invalid_values)
        source = replace_once(test_case.TestData.Source,'"long_short_liabilities_ratio": 3',['"long_short_liabilities_ratio": ' invalid_values{i}]);
        verifyError(test_case,@()load_source(test_case,source),"SystemicRisk:InvalidConfigurationValue");
    end

    source = ['[' test_case.TestData.Source ']'];

    verifyError(test_case,@()load_source(test_case,source),"SystemicRisk:InvalidConfigurationValue");

    source = replace_once(test_case.TestData.Source,'"show_progress": true','"show_progress": [true]');

    verifyError(test_case,@()load_source(test_case,source),"SystemicRisk:InvalidConfigurationValue");

end

function test_bubble_episode_parameters(test_case)

    raw = jsondecode(test_case.TestData.Source);
    configuration = load_source(test_case,jsonencode(raw));

    verifyEqual(test_case,configuration.Measures.BubblesDetection.MinBubbleDuration,"auto");
    verifyEqual(test_case,configuration.Measures.BubblesDetection.MaxBubbleGap,10);

    raw.measures.bubbles_detection.min_bubble_duration = 10;
    raw.measures.bubbles_detection.max_bubble_gap = 5;
    configuration = load_source(test_case,jsonencode(raw));

    verifyEqual(test_case,configuration.Measures.BubblesDetection.MinBubbleDuration,10);
    verifyEqual(test_case,configuration.Measures.BubblesDetection.MaxBubbleGap,5);

    raw.measures.bubbles_detection = rmfield(raw.measures.bubbles_detection,'max_bubble_gap');

    verifyError(test_case,@()load_source(test_case,jsonencode(raw)),"SystemicRisk:MissingField");

end

function test_case_sensitive_key(test_case)

    raw = jsondecode(test_case.TestData.Source);
    raw.execution.Mode = raw.execution.mode;
    raw.execution = rmfield(raw.execution,'mode');

    assertError(test_case,@()load_source(test_case,jsonencode(raw)),"SystemicRisk:MissingField");

end

function test_catfin_configuration_dependencies(test_case)

    raw = jsondecode(test_case.TestData.Source);
    cases = [252 0.99 0.05; 250 0.95 0.05; 252 0.95 0.05; 21 0.99 0.10; 250 0.90 0.10];

    for i = 1:size(cases,1)
        raw.measures.component.window_length = cases(i,1);
        raw.measures.component.catfin_confidence_level = cases(i,2);
        raw.measures.component.catfin_gpd_threshold = cases(i,3);

        configuration = load_source(test_case,jsonencode(raw));
        verifyEqual(test_case,configuration.Measures.Component.WindowLength,cases(i,1));
    end

    cases = [241 0.95 0.05; 21 0.99 0.05; 252 0.90 0.05];

    for i = 1:size(cases,1)
        raw.measures.component.window_length = cases(i,1);
        raw.measures.component.catfin_confidence_level = cases(i,2);
        raw.measures.component.catfin_gpd_threshold = cases(i,3);

        verifyError(test_case,@()load_source(test_case,jsonencode(raw)),"SystemicRisk:InvalidConfigurationValue");
    end

    raw.measures.component.enabled = false;
    verifyError(test_case,@()load_source(test_case,jsonencode(raw)),"SystemicRisk:InvalidConfigurationValue");

end

function test_comparison_enabled_field_rejection(test_case)

    raw = jsondecode(test_case.TestData.Source);
    raw.comparison.enabled = true;

    assertError(test_case,@()load_source(test_case,jsonencode(raw)),"SystemicRisk:UnknownField");

end

function test_comparison_window_consistency_deferred(test_case)

    raw = jsondecode(test_case.TestData.Source);
    raw.measures.connectedness.enabled = true;
    raw.measures.connectedness.window_length = 126;

    configuration = load_source(test_case,jsonencode(raw));

    verifyEqual(test_case,configuration.Measures.Connectedness.WindowLength,126);

end

function test_cross_quantilogram_compare_field_rejection(test_case)

    raw = jsondecode(test_case.TestData.Source);
    raw.measures.cross_quantilogram.enabled = true;
    raw.measures.cross_quantilogram.compare = true;

    assertError(test_case,@()load_source(test_case,jsonencode(raw)),"SystemicRisk:UnknownField");

end

function test_cross_quantilogram_window_length(test_case)

    raw = jsondecode(test_case.TestData.Source);
    raw.measures.cross_quantilogram.window_length = 21;
    raw.measures.cross_quantilogram.max_lag = 19;

    configuration = load_source(test_case,jsonencode(raw));

    verifyEqual(test_case,configuration.Measures.CrossQuantilogram.WindowLength,21);

    raw.measures.cross_quantilogram.max_lag = 20;
    verifyError(test_case,@()load_source(test_case,jsonencode(raw)),"SystemicRisk:InvalidConfigurationValue");

    raw.measures.cross_quantilogram = rmfield(raw.measures.cross_quantilogram,'window_length');
    verifyError(test_case,@()load_source(test_case,jsonencode(raw)),"SystemicRisk:MissingField");

end

function test_cross_sectional_order_arrays(test_case)

    keys = {'arch_q','garch_p'};
    names = {'ARCHQ','GARCHP'};
    invalid_arrays = {'[1]','[]','[1,2,3]','[[1,2]]','[1,true]','[1,"2"]'};
    invalid_values = {'[0,1]','[1,1.5]','[-1,2]'};

    for i = 1:numel(keys)
        original = ['"' keys{i} '": 1'];
        source = replace_once(test_case.TestData.Source,original,['"' keys{i} '": [2, 3]']);
        configuration = load_source(test_case,source);
        verifyEqual(test_case,configuration.Measures.CrossSectional.(names{i}),[2 3]);

        source = replace_once(test_case.TestData.Source,original,['"' keys{i} '": 2']);
        configuration = load_source(test_case,source);
        verifyEqual(test_case,configuration.Measures.CrossSectional.(names{i}),2);

        for j = 1:numel(invalid_arrays)
            source = replace_once(test_case.TestData.Source,original,['"' keys{i} '": ' invalid_arrays{j}]);
            verifyError(test_case,@()load_source(test_case,source),"SystemicRisk:InvalidConfigurationValue");
        end

        for j = 1:numel(invalid_values)
            source = replace_once(test_case.TestData.Source,original,['"' keys{i} '": ' invalid_values{j}]);
            verifyError(test_case,@()load_source(test_case,source),"SystemicRisk:InvalidValue");
        end
    end

end

function test_dataset_required(test_case)

    raw = jsondecode(test_case.TestData.Source);
    raw.execution = rmfield(raw.execution,'dataset');

    verifyError(test_case,@()load_source(test_case,jsonencode(raw)),"SystemicRisk:MissingField");

    raw.execution.dataset = '';

    verifyError(test_case,@()load_source(test_case,jsonencode(raw)),"SystemicRisk:InvalidValue");

end

function test_directory_paths(test_case)

    raw = jsondecode(test_case.TestData.Source);
    raw.execution.output_directory = 'Output/Results';

    configuration = load_source(test_case,jsonencode(raw));

    verifyEqual(test_case,configuration.Execution.OutputDirectory,fullfile(test_case.TestData.Root,"Output","Results"));

    raw.execution.output_directory = fullfile(test_case.TestData.Root,"output");

    configuration = load_source(test_case,jsonencode(raw));

    verifyEqual(test_case,configuration.Execution.OutputDirectory,string(raw.execution.output_directory));

end

function test_duplicate_field(test_case)

    source = replace_once(test_case.TestData.Source,'"random_seed": 22','"random_seed": 22, "random_seed": 22');

    assertError(test_case,@()load_source(test_case,source),"SystemicRisk:DuplicateConfigurationField");

end

function test_escaped_duplicate_field(test_case)

    source = replace_once(test_case.TestData.Source,'"random_seed": 22','"random_seed": 22, "\u0072andom_seed": 22');

    assertError(test_case,@()load_source(test_case,source),"SystemicRisk:DuplicateConfigurationField");

end

function test_invalid_analysis_selection(test_case)

    raw = jsondecode(test_case.TestData.Source);
    invalid = {'component',{'unknown'},{'Component'},{'comparison'},{'dataset'},{''},[1 2],{true},{{'component'}}};

    for i = 1:numel(invalid)
        raw.analysis.measures = invalid{i};
        verifyError(test_case,@()load_source(test_case,jsonencode(raw)),"SystemicRisk:InvalidConfigurationValue");
    end

    raw = jsondecode(test_case.TestData.Source);
    raw.analysis.dataset = 1;

    verifyError(test_case,@()load_source(test_case,jsonencode(raw)),"SystemicRisk:InvalidValue");

    raw.analysis.dataset = true;
    raw.analysis.comparison = 'false';

    verifyError(test_case,@()load_source(test_case,jsonencode(raw)),"SystemicRisk:InvalidValue");

    raw.analysis = rmfield(raw.analysis,'comparison');

    verifyError(test_case,@()load_source(test_case,jsonencode(raw)),"SystemicRisk:MissingField");

    raw = rmfield(raw,'analysis');

    verifyError(test_case,@()load_source(test_case,jsonencode(raw)),"SystemicRisk:MissingField");

end

function test_invalid_disabled_parameter(test_case)

    raw = jsondecode(test_case.TestData.Source);
    raw.measures.cross_quantilogram.significance_level_sn = 0.03;

    assertError(test_case,@()load_source(test_case,jsonencode(raw)),"SystemicRisk:InvalidValue");

end

function test_invalid_json(test_case)

    invalid_sources = {'','{} {}','{"a": 01}','{"a": 1,}','{"a": [1,]}','{"a": "\q"}', ...
                       '{} true','{"a": +1}','{"a": NaN}','{"a": "unterminated}','{"a": 1',sprintf('{"a": "\t"}')};

    for i = 1:numel(invalid_sources)
        diagnostic = sprintf('Invalid JSON case %d: %s',i,invalid_sources{i});
        verifyError(test_case,@()load_source(test_case,invalid_sources{i}),"SystemicRisk:InvalidConfigurationJSON",diagnostic);
    end

end

function test_invalid_model_parameters(test_case)

    values = {
        'bubbles_detection' 'min_bubble_duration' 9
        'bubbles_detection' 'min_bubble_duration' 10.5
        'bubbles_detection' 'max_bubble_gap' 4
        'bubbles_detection' 'max_bubble_gap' 5.5
        'bubbles_detection' 'iterations' 100.5
        'bubbles_detection' 'iterations' 99
        'bubbles_detection' 'iterations' 10001
        'connectedness' 'hac_bw' 0.049
        'connectedness' 'hac_bw' 0.201
        'connectedness' 'dci_confidence_level' 0.899
        'connectedness' 'dci_confidence_level' 0.991
        'connectedness' 'dci_simulation_iterations' 99
        'connectedness' 'dci_simulation_iterations' 10001
        'connectedness' 'dci_simulation_iterations' 500.5
        'cross_entropy' 'decay_factor' 1
        'cross_entropy' 'full_limit' 9
        'cross_entropy' 'full_limit' 15
        'cross_entropy' 'full_limit' 10.5
        'cross_entropy' 'reduced_size' 2
        'cross_entropy' 'reduced_size' 5
        'cross_entropy' 'reduced_size' 10
        'cross_sectional' 'caviar_shock' 0.499
        'cross_sectional' 'caviar_shock' 5.001
        'cross_sectional' 'caviar_shock' true
        'cross_sectional' 'dcc_q' 0
        'cross_sectional' 'dcc_p' 1.5
        'cross_sectional' 'arch_q' '1'
        'cross_sectional' 'garch_p' true
        'default' 'time_to_maturity' 0
        'default' 'lgd_samples' 499
        'default' 'lgd_samples' 10001
        'default' 'lgd_samples' 500.5
        'default' 'lgd_samples' '1000'
        'liquidity' 'mem_q' 0
        'liquidity' 'mem_p' 1.5
        'tail_dependence' 'tail_direction' 'both'
        'tail_dependence' 'min_window_fraction' 0.099
        'tail_dependence' 'min_window_fraction' 0.301
    };

    for i = 1:size(values,1)
        raw = jsondecode(test_case.TestData.Source);
        raw.measures.(values{i,1}).(values{i,2}) = values{i,3};
        verifyError(test_case,@()load_source(test_case,jsonencode(raw)),"SystemicRisk:InvalidValue");
    end

    raw = jsondecode(test_case.TestData.Source);
    raw.analysis.tests_significance = 1;

    verifyError(test_case,@()load_source(test_case,jsonencode(raw)),"SystemicRisk:InvalidValue");

end

function test_invalid_utf8_file(test_case)

    path = fullfile(test_case.TestData.Root,"invalid.txt");

    verifyError(test_case,@()read_utf8_file(path),"SystemicRisk:FileReadFailed");
    write_bytes(path,uint8([255 254]));

    verifyError(test_case,@()read_utf8_file(path),"SystemicRisk:InvalidUTF8");

end

function test_is_absolute_path(test_case)

    verifyTrue(test_case,is_absolute_path(test_case.TestData.Root));
    verifyFalse(test_case,is_absolute_path("relative/example.txt"));

    if (ispc())
        verifyTrue(test_case,is_absolute_path("C:\example"));
        verifyTrue(test_case,is_absolute_path("\\server\share"));
        verifyFalse(test_case,is_absolute_path("C:example"));
        verifyFalse(test_case,is_absolute_path("\example"));
    else
        verifyTrue(test_case,is_absolute_path("/example"));
        verifyFalse(test_case,is_absolute_path("C:\example"));
    end

end

function test_json_string_content(test_case)

    value = 'example {"random_seed": [null]}';
    raw = jsondecode(test_case.TestData.Source);
    raw.execution.output_directory = value;

    configuration = load_source(test_case,jsonencode(raw));

    verifyEqual(test_case,configuration.Execution.OutputDirectory,fullfile(test_case.TestData.Root,string(value)));

end

function test_liquidity_window_dependency(test_case)

    raw = jsondecode(test_case.TestData.Source);
    raw.measures.liquidity.long_window_length = 90;
    raw.measures.liquidity.medium_window_length = 50;

    verifyError(test_case,@()load_source(test_case,jsonencode(raw)),"SystemicRisk:InvalidConfigurationValue");

end

function test_load_configuration_valid(test_case)

    configuration = load_source(test_case,test_case.TestData.Source);

    verifyEqual(test_case,configuration.Execution.Dataset,fullfile(test_case.TestData.Root,"Datasets","PreparedDataset.mat"));
    verifyEqual(test_case,configuration.Execution.OutputDirectory,fullfile(test_case.TestData.Root,"Output"));

    verifyEqual(test_case,configuration.Analysis.SmoothingWindow,21);

    verifyEqual(test_case,fieldnames(configuration),{'Execution';'Measures';'Comparison';'Analysis'});
    verifyFalse(test_case,isfield(configuration,'Output'));

    verifyEqual(test_case,configuration.Execution.Mode,"parallel");
    verifyEqual(test_case,configuration.Execution.Workers,"auto");
    verifyEqual(test_case,configuration.Execution.RandomSeed,22);

    verifyTrue(test_case,configuration.Measures.Component.Enabled);
    verifyFalse(test_case,isfield(configuration.Comparison,'Enabled'));
    verifyFalse(test_case,isfield(configuration.Measures.Component,'Compare'));
    verifyEqual(test_case,numel(fieldnames(configuration.Measures)),11);

    verifyEqual(test_case,configuration.Measures.Default.MinU,0.005);

    verifyEqual(test_case,configuration.Measures.BubblesDetection.Iterations,500);

    verifyEqual(test_case,configuration.Measures.Connectedness.HacBandwidth,0.1);
    verifyEqual(test_case,configuration.Measures.Connectedness.DCIConfidenceLevel,0.95);
    verifyEqual(test_case,configuration.Measures.Connectedness.DCISimulationIterations,500);

    verifyEqual(test_case,configuration.Measures.CrossEntropy.DecayFactor,0.98);
    verifyEqual(test_case,configuration.Measures.CrossEntropy.FullLimit,10);
    verifyEqual(test_case,configuration.Measures.CrossEntropy.ReducedSize,6);

    verifyEqual(test_case,configuration.Measures.CrossSectional.DCCQ,1);
    verifyEqual(test_case,configuration.Measures.CrossSectional.DCCP,1);
    verifyEqual(test_case,configuration.Measures.CrossSectional.ARCHQ,1);
    verifyEqual(test_case,configuration.Measures.CrossSectional.GARCHP,1);

    verifyEqual(test_case,configuration.Measures.Default.TimeToMaturity,1);
    verifyFalse(test_case,isfield(configuration.Measures.Default,'SCCAQuantiles'));

    verifyEqual(test_case,configuration.Measures.Liquidity.MEMQ,1);
    verifyEqual(test_case,configuration.Measures.Liquidity.MEMP,1);

    verifyEqual(test_case,configuration.Measures.TailDependence.TailDirection,"lower");
    verifyEqual(test_case,configuration.Measures.TailDependence.MinWindowFraction,0.3);

    verifyEqual(test_case,configuration.Analysis.TestsSignificance,0.05);
    verifyTrue(test_case,configuration.Analysis.Dataset);
    verifyTrue(test_case,configuration.Analysis.Comparison);
    verifyEqual(test_case,configuration.Analysis.Measures,["bubbles_detection","component","connectedness","cross_entropy", ...
        "cross_quantilogram","cross_sectional","default","liquidity","regime_switching","spillover","tail_dependence"]);

end

function test_minu(test_case)

    raw = jsondecode(test_case.TestData.Source);

    for value = [1e-6 0.005 0.05 0.99]
        raw.measures.default.minu = value;
        configuration = load_source(test_case,jsonencode(raw));
        verifyEqual(test_case,configuration.Measures.Default.MinU,value);
    end

    invalid = {-1,0,1e-7,1,2,true,'0.005'};

    for i = 1:numel(invalid)
        raw.measures.default.minu = invalid{i};
        verifyError(test_case,@()load_source(test_case,jsonencode(raw)),"SystemicRisk:InvalidValue");
    end

    raw.measures.default.minu = [0.005 0.01];

    verifyError(test_case,@()load_source(test_case,jsonencode(raw)),"SystemicRisk:InvalidConfigurationValue");

    raw.measures.default = rmfield(raw.measures.default,'minu');

    verifyError(test_case,@()load_source(test_case,jsonencode(raw)),"SystemicRisk:MissingField");

end

function test_missing_disabled_family(test_case)

    raw = jsondecode(test_case.TestData.Source);
    raw.measures = rmfield(raw.measures,'liquidity');

    assertError(test_case,@()load_source(test_case,jsonencode(raw)),"SystemicRisk:MissingField");

end

function test_missing_field(test_case)

    raw = jsondecode(test_case.TestData.Source);
    raw.execution = rmfield(raw.execution,'workers');

    verifyError(test_case,@()load_source(test_case,jsonencode(raw)),"SystemicRisk:MissingField");
    verifyError(test_case,@()load_source(test_case,'{}'),"SystemicRisk:MissingField");

end

function test_model_parameter_boundaries(test_case)

    raw = jsondecode(test_case.TestData.Source);
    raw.measures.bubbles_detection.iterations = 100;

    raw.measures.connectedness.hac_bw = 0.05;

    raw.measures.cross_entropy.full_limit = 10;
    raw.measures.cross_entropy.reduced_size = 8;

    raw.measures.cross_sectional.caviar_shock = 0.5;

    raw.measures.default.lgd_samples = 500;

    raw.measures.tail_dependence.min_window_fraction = 0.30;

    configuration = load_source(test_case,jsonencode(raw));

    verifyEqual(test_case,configuration.Measures.BubblesDetection.Iterations,100);

    verifyEqual(test_case,configuration.Measures.Connectedness.HacBandwidth,0.05);

    verifyEqual(test_case,configuration.Measures.CrossEntropy.FullLimit,10);
    verifyEqual(test_case,configuration.Measures.CrossEntropy.ReducedSize,8);

    verifyEqual(test_case,configuration.Measures.CrossSectional.CAViaRShock,0.5);

    verifyEqual(test_case,configuration.Measures.Default.LGDSamples,500);

    verifyEqual(test_case,configuration.Measures.TailDependence.MinWindowFraction,0.30);

    for value = 11:13
        raw.measures.cross_entropy.full_limit = value;
        configuration = load_source(test_case,jsonencode(raw));
        verifyEqual(test_case,configuration.Measures.CrossEntropy.FullLimit,value);
    end

end

function test_model_parameters(test_case)

    raw = jsondecode(test_case.TestData.Source);
    raw.measures.bubbles_detection.iterations = 10000;

    raw.measures.connectedness.hac_bw = 0.2;

    raw.measures.cross_entropy.decay_factor = 0.9;
    raw.measures.cross_entropy.full_limit = 14;
    raw.measures.cross_entropy.reduced_size = 4;

    raw.measures.cross_sectional.caviar_shock = 5.0;
    raw.measures.cross_sectional.dcc_q = 2;
    raw.measures.cross_sectional.dcc_p = 2;
    raw.measures.cross_sectional.arch_q = [1 2];
    raw.measures.cross_sectional.garch_p = [2 1];

    raw.measures.default.time_to_maturity = 0.5;
    raw.measures.default.lgd_samples = 10000;

    raw.measures.liquidity.mem_q = 2;
    raw.measures.liquidity.mem_p = 2;

    raw.measures.tail_dependence.tail_direction = 'upper';
    raw.measures.tail_dependence.min_window_fraction = 0.10;

    raw.analysis.tests_significance = 0.01;

    configuration = load_source(test_case,jsonencode(raw));

    verifyEqual(test_case,configuration.Measures.BubblesDetection.Iterations,10000);

    verifyEqual(test_case,configuration.Measures.Connectedness.HacBandwidth,0.2);

    verifyEqual(test_case,configuration.Measures.CrossEntropy.DecayFactor,0.9);
    verifyEqual(test_case,configuration.Measures.CrossEntropy.FullLimit,14);
    verifyEqual(test_case,configuration.Measures.CrossEntropy.ReducedSize,4);

    verifyEqual(test_case,configuration.Measures.CrossSectional.CAViaRShock,5.0);
    verifyEqual(test_case,configuration.Measures.CrossSectional.DCCQ,2);
    verifyEqual(test_case,configuration.Measures.CrossSectional.DCCP,2);
    verifyEqual(test_case,configuration.Measures.CrossSectional.ARCHQ,[1 2]);
    verifyEqual(test_case,configuration.Measures.CrossSectional.GARCHP,[2 1]);

    verifyEqual(test_case,configuration.Measures.Default.TimeToMaturity,0.5);
    verifyEqual(test_case,configuration.Measures.Default.LGDSamples,10000);

    verifyEqual(test_case,configuration.Measures.Liquidity.MEMQ,2);
    verifyEqual(test_case,configuration.Measures.Liquidity.MEMP,2);

    verifyEqual(test_case,configuration.Measures.TailDependence.TailDirection,"upper");
    verifyEqual(test_case,configuration.Measures.TailDependence.MinWindowFraction,0.10);

    verifyEqual(test_case,configuration.Analysis.TestsSignificance,0.01);

end

function test_native_json_exception(test_case)

    source = '{"a" 1}';
    identifier = '';

    try
        jsondecode(source);
    catch exception
        identifier = exception.identifier;
    end

    assertNotEmpty(test_case,identifier);

    try
        load_source(test_case,source);
    catch exception
        verifyEqual(test_case,exception.identifier,identifier);
        verifyTrue(test_case,any(contains({exception.stack.name},'decode_configuration')));
        return;
    end

    verifyFail(test_case,'Expected a native JSON decoding exception.');

end

function test_obsolete_fields(test_case)

    obsolete = {'dataset','output_directory','plot_smoothing_window','output','save','result_prefix','save_mat','save_excel','template_directory','template_prefix','overwrite','result_directory'};

    for i = 1:numel(obsolete)
        raw = jsondecode(test_case.TestData.Source);
        raw.(obsolete{i}) = true;
        verifyError(test_case,@()load_source(test_case,jsonencode(raw)),"SystemicRisk:UnknownField");
    end

    obsolete = {'cv_method','iterations_fs','iterations_wb'};

    for i = 1:numel(obsolete)
        raw = jsondecode(test_case.TestData.Source);
        raw.measures.bubbles_detection.(obsolete{i}) = true;
        verifyError(test_case,@()load_source(test_case,jsonencode(raw)),"SystemicRisk:UnknownField");
    end

    raw = jsondecode(test_case.TestData.Source);
    raw.measures.bubbles_detection = rmfield(raw.measures.bubbles_detection,'iterations');

    verifyError(test_case,@()load_source(test_case,jsonencode(raw)),"SystemicRisk:MissingField");

    raw = jsondecode(test_case.TestData.Source);
    raw.analysis.result_directory = 'latest';

    verifyError(test_case,@()load_source(test_case,jsonencode(raw)),"SystemicRisk:UnknownField");

    raw = jsondecode(test_case.TestData.Source);
    raw.analysis = rmfield(raw.analysis,'smoothing_window');

    verifyError(test_case,@()load_source(test_case,jsonencode(raw)),"SystemicRisk:MissingField");

    raw = jsondecode(test_case.TestData.Source);
    raw.output = struct('output_directory',raw.execution.output_directory,'save',true);
    raw.execution = rmfield(raw.execution,'output_directory');

    verifyError(test_case,@()load_source(test_case,jsonencode(raw)),"SystemicRisk:UnknownField");

end

function test_original_member_names(test_case)

    source = replace_once(test_case.TestData.Source,'"random_seed": 22','" random_seed": 22');

    verifyError(test_case,@()load_source(test_case,source),"SystemicRisk:UnknownConfigurationField");

    source = replace_once(test_case.TestData.Source,'"random_seed": 22','"\u0072andom_seed": 22');

    configuration = load_source(test_case,source);

    verifyEqual(test_case,configuration.Execution.RandomSeed,22);

end

function test_original_validation_stack(test_case)

    raw = jsondecode(test_case.TestData.Source);
    raw.execution = rmfield(raw.execution,'workers');

    try
        load_source(test_case,jsonencode(raw));
    catch exception
        verifyEqual(test_case,exception.identifier,'SystemicRisk:MissingField');
        names = {exception.stack.name};
        verifyEqual(test_case,names{1},'validate_fields');
        verifyTrue(test_case,any(contains(names,'validate_configuration')));
        verifyTrue(test_case,any(strcmp(names,'load_configuration')));
        return;
    end

    verifyFail(test_case,'Expected a missing field exception.');

end

function test_output_directory_required(test_case)

    raw = jsondecode(test_case.TestData.Source);
    raw.execution = rmfield(raw.execution,'output_directory');

    verifyError(test_case,@()load_source(test_case,jsonencode(raw)),"SystemicRisk:MissingField");

    raw.execution.output_directory = '';

    verifyError(test_case,@()load_source(test_case,jsonencode(raw)),"SystemicRisk:InvalidValue");

end

function test_ratio_array_type(test_case)

    source = replace_once(test_case.TestData.Source,'"long_short_liabilities_ratio": 3','"long_short_liabilities_ratio": [3]');

    configuration = load_source(test_case,source);

    verifyEqual(test_case,configuration.Measures.Default.LongShortLiabilitiesRatio,{3});

    source = replace_once(test_case.TestData.Source,'"long_short_liabilities_ratio": 3','"long_short_liabilities_ratio": [3, 4]');

    configuration = load_source(test_case,source);

    verifyEqual(test_case,configuration.Measures.Default.LongShortLiabilitiesRatio,{3,4});

    source = replace_once(test_case.TestData.Source,'"long_short_liabilities_ratio": 3','"long_short_liabilities_ratio": [3, true]');

    assertError(test_case,@()load_source(test_case,source),"SystemicRisk:InvalidConfigurationValue");

end

function test_read_utf8_file(test_case)

    path = fullfile(test_case.TestData.Root,"example.txt");
    text = ['Example ' char(233)];
    bytes = unicode2native(text,'UTF-8');
    write_bytes(path,bytes);

    verifyEqual(test_case,read_utf8_file(path),text);
    write_bytes(path,[uint8([239 187 191]) bytes]);

    verifyEqual(test_case,read_utf8_file(path),text);
    write_bytes(path,uint8([]));

    verifyEmpty(test_case,read_utf8_file(path));

end

function test_regime_switching_state_selection(test_case)

    raw = jsondecode(test_case.TestData.Source);
    raw.measures.component.enabled = false;

    raw.measures.regime_switching.enabled = true;
    raw.measures.regime_switching.two_states = true;
    raw.measures.regime_switching.three_states = false;
    raw.measures.regime_switching.four_states = false;

    configuration = load_source(test_case,jsonencode(raw));

    verifyTrue(test_case,configuration.Measures.RegimeSwitching.TwoStates);

    raw.measures.regime_switching.two_states = false;

    assertError(test_case,@()load_source(test_case,jsonencode(raw)),"SystemicRisk:InvalidConfigurationValue");

end

function test_removed_analysis_fields(test_case)

    raw = jsondecode(test_case.TestData.Source);
    raw.measures.bubbles_detection.analyze = true;

    verifyError(test_case,@()load_source(test_case,jsonencode(raw)),"SystemicRisk:UnknownField");

    raw = jsondecode(test_case.TestData.Source);
    raw.comparison.analyze = true;

    verifyError(test_case,@()load_source(test_case,jsonencode(raw)),"SystemicRisk:UnknownField");

end

function test_removed_scca_quantiles(test_case)

    raw = jsondecode(test_case.TestData.Source);
    raw.measures.default.scca_quantiles = 0.99;

    verifyError(test_case,@()load_source(test_case,jsonencode(raw)),"SystemicRisk:UnknownField");

    raw.measures.default.scca_quantiles = [0.95 0.99];

    verifyError(test_case,@()load_source(test_case,jsonencode(raw)),"SystemicRisk:InvalidConfigurationValue");

end

function test_resolve_path(test_case)

    root = test_case.TestData.Root;
    absolute_path = fullfile(root,"example.txt");

    verifyEqual(test_case,resolve_path("example.txt",root),absolute_path);
    verifyEqual(test_case,resolve_path(absolute_path,root),absolute_path);
    verifyError(test_case,@()resolve_path("example.txt","relative"),"SystemicRisk:InvalidPath");

    if (ispc())
        verifyError(test_case,@()resolve_path("C:example.txt",root),"SystemicRisk:InvalidPath");
        verifyError(test_case,@()resolve_path("\example.txt",root),"SystemicRisk:InvalidPath");
    end

end

function test_scalar_type_and_domain(test_case)

    invalid_values = {'"22"','true','[22]','null','22.5','-1','4294967296'};
    identifiers = {'InvalidValue','InvalidValue','InvalidConfigurationValue','InvalidConfigurationValue','InvalidValue','InvalidValue','InvalidValue'};

    for i = 1:numel(invalid_values)
        source = replace_once(test_case.TestData.Source,'"random_seed": 22',['"random_seed": ' invalid_values{i}]);
        verifyError(test_case,@()load_source(test_case,source),['SystemicRisk:' identifiers{i}]);
    end

end

function test_smoothing_window(test_case)

    raw = jsondecode(test_case.TestData.Source);

    for value = [1 3 21]
        raw.analysis.smoothing_window = value;
        configuration = load_source(test_case,jsonencode(raw));
        verifyEqual(test_case,configuration.Analysis.SmoothingWindow,value);
    end

    for value = [0 -1 3.5]
        raw.analysis.smoothing_window = value;
        assertError(test_case,@()load_source(test_case,jsonencode(raw)),"SystemicRisk:InvalidValue");
    end

    for value = [2 20]
        raw.analysis.smoothing_window = value;
        assertError(test_case,@()load_source(test_case,jsonencode(raw)),"SystemicRisk:InvalidConfigurationValue");
    end

end

function test_unknown_field(test_case)

    raw = jsondecode(test_case.TestData.Source);
    raw.extra = true;

    assertError(test_case,@()load_source(test_case,jsonencode(raw)),"SystemicRisk:UnknownField");

    raw = jsondecode(test_case.TestData.Source);
    raw.measures.spillover.window_step = 10;

    assertError(test_case,@()load_source(test_case,jsonencode(raw)),"SystemicRisk:UnknownField");

end

function test_validate_analysis_smoothing(test_case)

    raw = jsondecode(test_case.TestData.Source);
    dataset = struct('Returns',zeros(252,3));
    raw.analysis.smoothing_window = 251;

    configuration = load_source(test_case,jsonencode(raw));
    validate_analysis_smoothing(configuration,dataset);
    raw.analysis.smoothing_window = 253;

    configuration = load_source(test_case,jsonencode(raw));

    assertError(test_case,@()validate_analysis_smoothing(configuration,dataset),"SystemicRisk:InvalidSmoothingWindow");

end

function write_bytes(path,bytes)

    file_id = fopen(path,'wb');
    assert(file_id ~= -1);
    cleanup = onCleanup(@()fclose(file_id));
    fwrite(file_id,bytes,'uint8');
    clear cleanup;

end
