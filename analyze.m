initialize();

configuration_path = "configuration.json";
configuration = load_configuration(project_root,configuration_path);

if (configuration.Comparison.Analyze)
    error('SystemicRisk:UnsupportedAnalysis','Comparison analysis has not yet been migrated.');
end

[execution,dataset,archived_configuration,results,result_directory] = load_execution(project_root,configuration.Analysis.ResultDirectory,configuration.OutputDirectory);

families = get_measure_families();
requested = arrayfun(@(family)configuration.Measures.(family.Name).Analyze,families);
families = families(requested);
missing = ~isfield(results,{families.Name});

if (any(missing))
    warning('SystemicRisk:MissingResult','The selected execution does not contain the requested results: %s. These families will be skipped.',strjoin({families(missing).Name},', '));
end

analysis_configuration = configuration;

for i = find(missing)
    analysis_configuration.Measures.(families(i).Name).Analyze = false;
end

families = families(~missing);
validate_analysis_smoothing(analysis_configuration,dataset);
smoothing_window = configuration.Analysis.SmoothingWindow;

if (configuration.Analysis.Dataset)
    analyze_dataset(dataset,smoothing_window);
end

for i = 1:numel(families)
    family = families(i);
    family.Analyze(results.(family.Name),dataset,archived_configuration.Measures.(family.Name),smoothing_window);
end

clear families requested missing analysis_configuration family i smoothing_window;
