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
% Enabled families execute sequentially with a shared execution identity and pool.
% Each saved execution owns a new directory; existing directories are never reused.
% The configuration is archived and checked; the preprocessed dataset is saved directly.
% Requested dataset analysis precedes computation; selected completed families are analyzed immediately.
% Comparison runs last if at least two eligible families completed.
% Recoverable failures are recorded; cancellation stops the execution.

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
        error('SystemicRisk:UnsupportedExecution','At least one measure family must be enabled and all enabled families must be registered.');
    end

    families = families(ismember({families.Name},family_names(enabled)));

    [~,order] = sort([families.Identifier]);
    families = families(order);
    analysis = configuration.Analysis;
    identifiers = [families.Identifier];
    expected_analysis_families = reshape(identifiers(ismember(identifiers,analysis.Measures)),1,[]);


    settings = configuration.Execution;
    execution = struct();
    execution.SchemaVersion = 5;
    execution.ExecutionSerial = create_execution_serial();
    execution.ExecutionDate = datetime('now','TimeZone','local');
    execution.ExecutionEndDate = NaT('TimeZone',execution.ExecutionDate.TimeZone);
    execution.Status = "running";
    execution.ExpectedFamilies = [families.Identifier];
    execution.CompletedFamilies = strings(1,0);
    execution.SkippedFamilies = struct('Family',{},'Identifier',{},'Reason',{});
    execution.ExpectedAnalysisFamilies = expected_analysis_families;
    execution.AnalyzedFamilies = strings(1,0);
    execution.DatasetAnalysisRequested = analysis.Dataset;
    execution.ComparisonAnalysisRequested = analysis.Comparison;
    execution.DatasetAnalyzed = false;
    execution.PlotCounts = struct('Family',{},'Saved',{},'Failed',{});
    execution.Errors = struct('Family',{},'Stage',{},'Identifier',{},'Message',{},'Stack',{},'Causes',{},'Report',{});
    execution.MATLABRelease = string(version('-release'));
    execution.LibraryVersion = string(strtrim(read_utf8_file(fullfile(project_root,'VERSION'))));

    if (strlength(execution.LibraryVersion) == 0 || ~isempty(regexp(char(execution.LibraryVersion),'[\s\x00-\x1F\x7F]','once')))
        error('SystemicRisk:InvalidLibraryVersion','VERSION must contain one non-empty version identifier without whitespace.');
    end

    configuration_path = resolve_path(configuration_path,project_root);

    results = struct();
    results_directory = create_result_directory(configuration.Execution.OutputDirectory,execution);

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
        analysis_directory = fullfile(results_directory,'analysis');
        [created,message] = mkdir(analysis_directory);

        if (~created)
            error('SystemicRisk:InvalidOutputPath','Cannot create the analysis directory: %s',message);
        end

        write_manifest(results_directory,execution);
    catch exception
        % No family result has been published yet. Remove only our new folder.
        try
            [removed,message,message_id] = rmdir(results_directory,'s');

            if (~removed)
                cleanup_exception = MException('SystemicRisk:OutputCleanupFailed', ...
                    'Cannot remove the incomplete input snapshot: %s [%s]',message,message_id);
                exception = addCause(exception,cleanup_exception);
            end
        catch cleanup_exception
            exception = addCause(exception,cleanup_exception);
        end

        rethrow(exception);
    end

    cleanup_rng = initialize_random_stream('mt19937ar',settings.RandomSeed); %#ok<NASGU>

    try
        analysis_eligible = true;

        if (analysis.Dataset || ~isempty(expected_analysis_families) || ...
                (analysis.Comparison && nnz([families.Identifier] ~= "cross_quantilogram") >= 2))
            try
                validate_analysis_smoothing(configuration,dataset);
            catch exception
                analysis_eligible = false;
                execution.Errors(end+1) = record_error("","analysis",exception);

                try
                    write_manifest(results_directory,execution);
                catch manifest_exception
                    rethrow(addCause(manifest_exception,exception));
                end
            end
        end

        if (analysis.Dataset && analysis_eligible)
            [counts,errors] = execute_analysis("dataset",analysis_directory, ...
                @(plotter)analyze_dataset(dataset,configuration.Analysis.SmoothingWindow,configuration.Analysis.TestsSignificance,plotter));
            execution.PlotCounts(end+1) = counts;
            execution.Errors = [execution.Errors errors];
            execution.DatasetAnalyzed = counts.Saved > 0;
            write_manifest(results_directory,execution);
        end

        pool = [];

        if (settings.Mode == "parallel")
            pool = prepare_parallel_pool(settings.ParallelProfile,settings.Workers);
        end

        if (isempty(pool) || pool.NumWorkers == 1)
            pool = [];
            settings.Mode = "serial";
            configuration.Execution.Mode = settings.Mode;
            execution.Workers = 0;
        else
            execution.ParallelProfile = string(pool.Cluster.Profile);
            execution.Workers = pool.NumWorkers;
        end

        write_manifest(results_directory,execution);

        for i = 1:numel(families)+1
            comparison = i > numel(families);

            if (comparison)
                if (nnz(execution.CompletedFamilies ~= "cross_quantilogram") < 2)
                    break;
                end

                family = struct('Name','Comparison','Identifier',"comparison", ...
                    'Run',@run_comparison,'Validate',@validate_comparison_result,'Analyze',@analyze_comparison_result);
                family_settings = configuration.Comparison;
                execution.ExpectedFamilies(end+1) = family.Identifier;

                if (analysis.Comparison)
                    execution.ExpectedAnalysisFamilies(end+1) = family.Identifier;
                end

                write_manifest(results_directory,execution);
            else
                family = families(i);
                family_settings = configuration.Measures.(family.Name);
            end

            if (~comparison)
                try
                    decision = family.Preflight(dataset,family_settings);
                catch exception
                    execution.Errors(end+1) = record_error(family.Identifier,"preflight",exception);

                    try
                        write_manifest(results_directory,execution);
                    catch manifest_exception
                        rethrow(addCause(manifest_exception,exception));
                    end

                    continue;
                end

                if (~decision.Eligible)
                    execution.SkippedFamilies(end+1) = struct('Family',family.Identifier, ...
                        'Identifier',decision.Identifier,'Reason',decision.Message);
                    fprintf(2,'%s (skipped): %s\n',family.Identifier,decision.Message);
                    write_manifest(results_directory,execution);
                    continue;
                end
            end

            % Task recovery or idle timeout can invalidate the previous pool.
            if (settings.Mode == "parallel" && (isempty(pool) || ~isvalid(pool) || ~pool.Connected || pool.Busy))
                try
                    pool = prepare_parallel_pool(execution.ParallelProfile,execution.Workers,true);
                catch exception
                    execution.Errors(end+1) = record_error(family.Identifier,"computation",exception);

                    try
                        write_manifest(results_directory,execution);
                    catch manifest_exception
                        rethrow(addCause(manifest_exception,exception));
                    end

                    continue;
                end

                write_manifest(results_directory,execution);
            end

            try
                if (comparison)
                    [family_result,stopped] = family.Run(dataset,configuration,pool,results);
                else
                    [family_result,stopped] = family.Run(dataset,configuration,pool);
                end

                if (~stopped)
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

                    if (comparison)
                        family.Validate(result,dataset,family_settings,results);
                    else
                        family.Validate(result,dataset,family_settings);
                    end
                end
            catch exception
                execution.Errors(end+1) = record_error(family.Identifier,"computation",exception);

                try
                    write_manifest(results_directory,execution);
                catch manifest_exception
                    rethrow(addCause(manifest_exception,exception));
                end

                continue;
            end

            if (stopped)
                execution.Status = "cancelled";
                execution.ExecutionEndDate = datetime('now','TimeZone',execution.ExecutionDate.TimeZone);
                write_manifest(results_directory,execution);
                fprintf(2,'%s Measures execution was cancelled.\n',family.Name);
                return;
            end

            % Persistence failures are fatal infrastructure failures.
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

            if (analysis_eligible && ismember(family.Identifier,execution.ExpectedAnalysisFamilies))
                [counts,errors] = execute_analysis(family.Identifier,analysis_directory, ...
                    @(plotter)family.Analyze(result,dataset,family_settings,configuration.Analysis.SmoothingWindow,plotter));
                execution.PlotCounts(end+1) = counts;
                execution.Errors = [execution.Errors errors];

                if (counts.Saved > 0)
                    execution.AnalyzedFamilies(end+1) = family.Identifier;
                end

                write_manifest(results_directory,execution);
            end
        end

        if (isempty(execution.CompletedFamilies))
            execution.Status = "failed";
        elseif ((execution.DatasetAnalysisRequested && ~execution.DatasetAnalyzed) || ...
                ~isequal(execution.ExpectedFamilies,execution.CompletedFamilies) || ...
                ~isequal(execution.ExpectedAnalysisFamilies,execution.AnalyzedFamilies))
            execution.Status = "partial";
        else
            execution.Status = "completed";
        end

        execution.ExecutionEndDate = datetime('now','TimeZone',execution.ExecutionDate.TimeZone);

        write_manifest(results_directory,execution);
    catch exception
        execution.Status = "failed";
        execution.ExecutionEndDate = datetime('now','TimeZone',execution.ExecutionDate.TimeZone);
        execution.ErrorIdentifier = string(exception.identifier);
        execution.ErrorMessage = string(exception.message);
        execution.Errors(end+1) = record_error("","execution",exception,false);

        try
            write_manifest(results_directory,execution);
        catch manifest_exception
            exception = addCause(exception,manifest_exception);
        end

        rethrow(exception);
    end

end

function [counts,errors] = execute_analysis(identifier,directory,analyzer)

    counts = struct('Family',identifier,'Saved',0,'Failed',0);
    errors = struct('Family',{},'Stage',{},'Identifier',{},'Message',{},'Stack',{},'Causes',{},'Report',{});
    rng_state = rng();
    cleanup_rng = onCleanup(@()rng(rng_state));

    try
        analyzer(@plot_one);
    catch exception
        errors(end+1) = record_error(identifier,"analysis",exception);
    end

    if (counts.Saved == 0 && isempty(errors))
        exception = MException('SystemicRisk:AnalysisFailed','The analysis did not produce any saved figures.');
        errors(end+1) = record_error(identifier,"analysis",exception);
    end

    function plot_one(handle)

        [saved,failed,exceptions] = safe_plot(handle,directory);
        counts.Saved = counts.Saved + saved;
        counts.Failed = counts.Failed + failed;

        if (~isempty(exceptions))
            diagnostics = cellfun(@(x)record_error(identifier,"analysis",x,false),exceptions);
            errors = [errors diagnostics];
        end

    end

end

function diagnostic = record_error(identifier,stage,exception,report)

    if (nargin < 4)
        report = true;
    end

    causes = cellfun(@describe_exception,exception.cause,'UniformOutput',false);
    diagnostic = struct('Family',identifier,'Stage',stage,'Identifier',string(exception.identifier), ...
        'Message',string(exception.message),'Stack',exception.stack,'Causes',{causes}, ...
        'Report',string(getReport(exception,'extended','hyperlinks','off')));

    if (report)
        fprintf(2,'%s (%s): [%s]\n%s\n',identifier,stage,diagnostic.Identifier, ...
            getReport(exception,'extended','hyperlinks','on'));
    end

end

function diagnostic = describe_exception(exception)

    causes = cellfun(@describe_exception,exception.cause,'UniformOutput',false);
    diagnostic = struct('Identifier',string(exception.identifier),'Message',string(exception.message), ...
        'Stack',exception.stack,'Causes',{causes});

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

    try
        if (isfile(path))
            delete(path);
        end
    catch exception
        warning('SystemicRisk:TemporaryFileCleanupFailed', ...
            'Cannot remove the temporary file "%s" [%s]:\n%s', ...
            path,exception.identifier,getReport(exception,'extended','hyperlinks','off'));
    end

end
