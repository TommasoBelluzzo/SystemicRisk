% Executes enabled measure families and persists the execution.
%
% [INPUT]
% configuration = A canonical configuration returned by load_configuration.
% dataset = A canonical dataset returned by load_dataset.
% project_root = The absolute project root used to load the configuration.
% configuration_path = The path to the original configuration JSON file.
%
% [OUTPUT]
% results = A scalar structure containing completed family results.
% results_directory = The directory containing the execution results.
%
% [NOTES]
% Migrated families execute sequentially with a shared execution identity and pool.
% Each saved execution owns a new directory; existing directories are never reused.
% The configuration is archived and checked; the preprocessed dataset is saved directly.
% Cancellation preserves earlier completed family results; failure is rethrown.

function [results,results_directory] = execute_measures(configuration,dataset,project_root,configuration_path)

    arguments
        configuration
        dataset
        project_root {must_be_path_text}
        configuration_path {must_be_path_text}
    end

    validateattributes(configuration,{'struct'},{'scalar'});
    validateattributes(dataset,{'struct'},{'scalar'});

    family_names = fieldnames(configuration.Measures);
    enabled = false(size(family_names));

    for i = 1:numel(family_names)
        enabled(i) = configuration.Measures.(family_names{i}).Enabled;
    end

    families = get_measure_families();

    if (~any(enabled) || ~all(ismember(family_names(enabled),{families.Name})))
        error('SystemicRisk:UnsupportedExecution','Enable at least one migrated family and disable all unmigrated families.');
    end

    families = families(ismember({families.Name},family_names(enabled)));

    if (configuration.Comparison.Enabled)
        error('SystemicRisk:UnsupportedExecution','Comparison has not yet been migrated to the canonical workflow.');
    end

    settings = configuration.Execution;
    execution = struct();
    execution.SchemaVersion = 1;
    execution.ExecutionSerial = create_execution_serial();
    execution.ExecutionDate = datetime('now','TimeZone','local');
    execution.ExecutionEndDate = NaT('TimeZone',execution.ExecutionDate.TimeZone);
    execution.Status = "running";
    execution.ExpectedFamilies = [families.Identifier];
    execution.CompletedFamilies = strings(1,0);
    execution.MATLABRelease = string(version('-release'));
    execution.LibraryVersion = string(strtrim(read_utf8_file(fullfile(project_root,'VERSION'))));

    if (strlength(execution.LibraryVersion) == 0 || ~isempty(regexp(char(execution.LibraryVersion),'[\s\x00-\x1F\x7F]','once')))
        error('SystemicRisk:InvalidLibraryVersion','VERSION must contain one non-empty version identifier without whitespace.');
    end

    configuration_path = resolve_path(configuration_path,project_root);

    results = struct();
    results_directory = create_result_directory(configuration.OutputDirectory,execution);

    try
        copy_input(configuration_path,fullfile(results_directory,'configuration.json'));
        archived_configuration = load_configuration(project_root,fullfile(results_directory,'configuration.json'));

        if (~isequaln(configuration,archived_configuration))
            error('SystemicRisk:ExecutionInputChanged','The archived configuration does not match the configuration loaded for execution.');
        end

        dataset_path = fullfile(results_directory,'dataset.mat');
        save(dataset_path,'dataset','-v7.3');
        contents = load(dataset_path,'-mat','dataset');
        archived_dataset = contents.dataset;

        if (~isequaln(dataset,archived_dataset))
            error('SystemicRisk:ExecutionInputChanged','The archived dataset does not match the dataset loaded for execution.');
        end

        % Compute from the preserved inputs, not from the mutable sources.
        configuration = archived_configuration;
        dataset = archived_dataset;
        write_manifest(results_directory,execution);
    catch exception
        % No family result has been published yet. Remove only our new folder.
        [removed,message] = rmdir(results_directory,'s');

        if (~removed)
            warning('SystemicRisk:OutputCleanupFailed','Cannot remove the incomplete input snapshot: %s',message);
        end

        rethrow(exception);
    end

    original_stream = RandStream.getGlobalStream();
    cleanup_rng = onCleanup(@()RandStream.setGlobalStream(original_stream));
    RandStream.setGlobalStream(RandStream('mt19937ar','Seed',settings.RandomSeed));

    try
        pool = [];

        if (settings.Mode == "parallel")
            pool = prepare_parallel_pool(settings.ParallelProfile,settings.Workers);

            execution.ParallelProfile = string(pool.Cluster.Profile);
            execution.Workers = pool.NumWorkers;
        else
            execution.Workers = 0;
        end

        write_manifest(results_directory,execution);

        for i = 1:numel(families)
            family = families(i);
            [family_result,stopped] = family.Run(dataset,configuration,pool);

            if (stopped)
                execution.Status = "cancelled";
                execution.ExecutionEndDate = datetime('now','TimeZone',execution.ExecutionDate.TimeZone);

                write_manifest(results_directory,execution);

                warning('MATLAB:SystemicRisk','%s Measures execution was cancelled.',family.Name);
                return;
            end

            result = struct();
            result.SchemaVersion = 1;
            result.Family = family.Identifier;
            result.ExecutionSerial = execution.ExecutionSerial;
            result.ExecutionDate = execution.ExecutionDate;
            result.ResultDate = datetime('now','TimeZone',execution.ExecutionDate.TimeZone);

            fields = fieldnames(family_result);

            for j = 1:numel(fields)
                if (isfield(result,fields{j}))
                    error('SystemicRisk:InvalidResult','A measure family must not supply common result metadata.');
                end

                result.(fields{j}) = family_result.(fields{j});
            end

            family.Validate(result,dataset,configuration.Measures.(family.Name));

            result_path = fullfile(results_directory,family.Identifier + ".mat");

            if (isfile(result_path) || isfolder(result_path))
                error('SystemicRisk:OutputExists','The result file already exists in the new result directory.');
            end

            stage_path = string(tempname(results_directory)) + ".mat";
            cleanup_result = onCleanup(@()remove_file(stage_path));
            save(stage_path,'result','-v7.3');
            [moved,message] = movefile(stage_path,result_path);

            if (~moved)
                error('SystemicRisk:OutputWriteFailed','Cannot publish the %s result: %s',family.Name,message);
            end

            clear cleanup_result;

            results.(family.Name) = result;
            execution.CompletedFamilies(end+1) = family.Identifier;

            write_manifest(results_directory,execution);
        end

        execution.Status = "completed";
        execution.ExecutionEndDate = datetime('now','TimeZone',execution.ExecutionDate.TimeZone);

        write_manifest(results_directory,execution);
    catch exception
        execution.Status = "failed";
        execution.ExecutionEndDate = datetime('now','TimeZone',execution.ExecutionDate.TimeZone);
        execution.ErrorIdentifier = string(exception.identifier);
        execution.ErrorMessage = string(exception.message);

        try
            write_manifest(results_directory,execution);
        catch manifest_exception
            warning('SystemicRisk:OutputWriteFailed','Cannot update the failed execution manifest: %s',manifest_exception.message);
        end

        rethrow(exception);
    end

end

function serial = create_execution_serial()

    if (~usejava('jvm'))
        error('SystemicRisk:ExecutionSerialUnavailable','Execution identifier generation requires the MATLAB JVM.');
    end

    serial = lower(erase(string(char(java.util.UUID.randomUUID())),"-"));

end

function directory = create_result_directory(output_directory,execution)

    if (~isfolder(output_directory))
        [created,message] = mkdir(output_directory);

        if (~created)
            error('SystemicRisk:InvalidOutputPath','Cannot create the output directory: %s',message);
        end
    end

    timestamp = string(execution.ExecutionDate,"yyyyMMdd_HHmmss_SSS");
    directory = fullfile(output_directory,timestamp + "_" + execution.ExecutionSerial);

    if (isfolder(directory) || isfile(directory))
        error('SystemicRisk:OutputExists','The new result directory already exists.');
    end

    [created,message,message_id] = mkdir(directory);

    if (~created || ~isempty(message_id))
        error('SystemicRisk:InvalidOutputPath','Cannot exclusively create the execution directory: %s',message);
    end

end

function copy_input(source,destination)

    if (~isfile(source) || isfile(destination) || isfolder(destination))
        error('SystemicRisk:InvalidOutputPath','Cannot archive input "%s".',source);
    end

    [copied,message] = copyfile(source,destination);

    if (~copied)
        error('SystemicRisk:OutputWriteFailed','Cannot archive "%s": %s',source,message);
    end

end

function write_manifest(directory,execution)

    stage_path = string(tempname(directory)) + ".mat";
    cleanup = onCleanup(@()remove_file(stage_path));
    save(stage_path,'execution','-v7');
    [moved,message] = movefile(stage_path,fullfile(directory,'execution.mat'),'f');

    if (~moved)
        error('SystemicRisk:OutputWriteFailed','Cannot write the execution manifest: %s',message);
    end

end

function remove_file(path)

    if (isfile(path))
        delete(path);
    end

end
