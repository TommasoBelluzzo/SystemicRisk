initialize();

configuration_path = "configuration.json";
configuration = load_configuration(project_root,configuration_path);
dataset = load_dataset(configuration.Dataset);

[results,results_directory] = execute_measures(configuration,dataset,project_root,configuration_path);