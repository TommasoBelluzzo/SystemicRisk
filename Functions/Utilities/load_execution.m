% Loads one completed saved execution and its preserved inputs.
%
% [INPUT]
% project_root = The absolute project root for configuration path resolution.
% selector = A result directory path, or "latest".
% output_directory = The parent directory containing result directories.
%
% [OUTPUT]
% execution = The execution manifest.
% dataset = The canonical archived dataset.
% configuration = The archived canonical configuration.
% results = A scalar structure containing the available family results.
% result_directory = The selected result directory.
%
% [NOTES]
% The archived dataset is used regardless of the original dataset path.
% No parallel computing resources are initialized or adjusted.

function [execution,dataset,configuration,results,result_directory] = load_execution(project_root,selector,output_directory)

    arguments
        project_root {must_be_path_text}
        selector {must_be_path_text}
        output_directory {must_be_path_text}
    end

    selector = string(selector);

    if (selector == "latest")
        output_directory = resolve_path(output_directory,project_root);
        [result_directory,execution] = select_latest(output_directory);
    else
        result_directory = resolve_path(selector,project_root);
        execution = read_manifest(result_directory);
    end

    if (execution.Status ~= "completed")
        error('SystemicRisk:IncompleteExecution','The selected execution has not completed successfully.');
    end

    families = get_measure_families();

    if (~all(ismember(execution.ExpectedFamilies,[families.Identifier])))
        error('SystemicRisk:UnsupportedAnalysis','The selected execution contains an unmigrated measure family.');
    end

    dataset = load_dataset(fullfile(result_directory,'dataset.mat'),true);
    configuration = load_configuration(project_root,fullfile(result_directory,'configuration.json'));

    names = fieldnames(configuration.Measures);
    enabled = false(size(names));

    for i = 1:numel(names)
        enabled(i) = configuration.Measures.(names{i}).Enabled;
    end

    if (~all(ismember(names(enabled),{families.Name})) || configuration.Comparison.Enabled)
        error('SystemicRisk:InvalidExecution','The archived configuration does not match the execution manifest.');
    end

    families = families(ismember({families.Name},names(enabled)));

    if (~isequal([families.Identifier],execution.ExpectedFamilies))
        error('SystemicRisk:InvalidExecution','The archived configuration does not match the execution manifest.');
    end

    if ((configuration.Execution.Mode == "serial" && execution.Workers ~= 0) || ...
        (configuration.Execution.Mode == "parallel" && execution.Workers < 1))
        error('SystemicRisk:InvalidExecution','The effective worker count does not match the archived execution mode.');
    end

    if (configuration.Execution.Mode == "parallel")
        settings = configuration.Execution;

        if ((settings.ParallelProfile ~= "auto" && settings.ParallelProfile ~= execution.ParallelProfile) || ...
            (~isstring(settings.Workers) && settings.Workers ~= execution.Workers))
            error('SystemicRisk:InvalidExecution','The effective parallel settings do not match the archived configuration.');
        end
    end

    results = struct();

    for i = 1:numel(families)
        family = families(i);
        result = read_container(fullfile(result_directory,family.Identifier + ".mat"),'result');

        if (~all(isfield(result,{'SchemaVersion','Family','ExecutionSerial','ExecutionDate','ResultDate'})) || ...
            ~isequal(result.SchemaVersion,1) || ~isequal(result.Family,family.Identifier) || ...
            ~isequal(result.ExecutionSerial,execution.ExecutionSerial) || ~is_zoned_date(result.ExecutionDate,false) || ...
            ~isequal(result.ExecutionDate,execution.ExecutionDate) || ...
            ~strcmp(result.ExecutionDate.TimeZone,execution.ExecutionDate.TimeZone) || ...
            ~is_zoned_date(result.ResultDate,false) || ~strcmp(result.ResultDate.TimeZone,execution.ExecutionDate.TimeZone) || ...
            result.ResultDate < execution.ExecutionDate || result.ResultDate > execution.ExecutionEndDate)
            error('SystemicRisk:InvalidExecution','The %s result does not match the selected execution manifest.',family.Name);
        end

        family.Validate(result,dataset,configuration.Measures.(family.Name));
        results.(family.Name) = result;
    end

end

function [directory,execution] = select_latest(output_directory)

    directory = "";
    execution = [];

    if (isfolder(output_directory))
        entries = dir(output_directory);
        entries = entries([entries.isdir]);

        for i = 1:numel(entries)
            if (ismember(entries(i).name,{'.','..'}))
                continue;
            end

            candidate_directory = fullfile(string(entries(i).folder),string(entries(i).name));

            if (~isfile(fullfile(candidate_directory,'execution.mat')))
                continue;
            end

            try
                candidate = read_manifest(candidate_directory);
            catch exception
                warning('SystemicRisk:InvalidExecution','Cannot inspect execution "%s": %s',candidate_directory,exception.message);
                continue;
            end

            if (candidate.Status == "completed" && (isempty(execution) || candidate.ExecutionDate > execution.ExecutionDate))
                execution = candidate;
                directory = candidate_directory;
            end
        end
    end

    if (isempty(execution))
        error('SystemicRisk:NoCompletedExecution','No completed execution was found in "%s".',output_directory);
    end

end

function execution = read_manifest(directory)

    execution = read_container(fullfile(directory,'execution.mat'),'execution');
    required = {'SchemaVersion','ExecutionSerial','ExecutionDate','ExecutionEndDate','Status', ...
        'ExpectedFamilies','CompletedFamilies','MATLABRelease'};
    optional = {'Workers','ParallelProfile','ErrorIdentifier','ErrorMessage','LibraryVersion'};

    if (~all(isfield(execution,required)) || ~all(ismember(fieldnames(execution),[required optional])) || ...
        ~isequal(execution.SchemaVersion,1) || ~is_string_scalar(execution.ExecutionSerial) || ...
        isempty(regexp(char(execution.ExecutionSerial),'^[0-9a-f]{32}$','once')) || ...
        ~is_zoned_date(execution.ExecutionDate,false) || ~is_zoned_date(execution.ExecutionEndDate,true) || ...
        ~strcmp(execution.ExecutionDate.TimeZone,execution.ExecutionEndDate.TimeZone) || ...
        ~is_string_scalar(execution.Status) || ~ismember(execution.Status,["running","completed","cancelled","failed"]) || ...
        ~is_string_scalar(execution.MATLABRelease) || ~is_family_list(execution.ExpectedFamilies,false) || ...
        ~is_family_list(execution.CompletedFamilies,true) || ~all(ismember(execution.CompletedFamilies,execution.ExpectedFamilies)))
        error('SystemicRisk:InvalidExecution','The execution manifest is invalid.');
    end

    if (isfield(execution,'LibraryVersion'))
        if (~is_string_scalar(execution.LibraryVersion) || ~isempty(regexp(char(execution.LibraryVersion),'[\s\x00-\x1F\x7F]','once')))
            error('SystemicRisk:InvalidExecution','The execution library version is invalid.');
        end
    else
        execution.LibraryVersion = string(missing);
    end

    if (execution.Status == "running")
        valid = isnat(execution.ExecutionEndDate);
    else
        valid = ~isnat(execution.ExecutionEndDate) && execution.ExecutionEndDate >= execution.ExecutionDate;
    end

    if (~isempty(execution.CompletedFamilies))
        valid = valid && isequal(execution.CompletedFamilies,execution.ExpectedFamilies(1:numel(execution.CompletedFamilies)));
    end

    if (execution.Status == "completed")
        valid = valid && isequal(execution.ExpectedFamilies,execution.CompletedFamilies) && isfield(execution,'Workers');
    end

    if (isfield(execution,'Workers'))
        workers = execution.Workers;
        valid = valid && isa(workers,'double') && isreal(workers) && isscalar(workers) && ...
            isfinite(workers) && workers == fix(workers) && workers >= 0;

        if (valid && workers > 0)
            valid = isfield(execution,'ParallelProfile') && is_string_scalar(execution.ParallelProfile);
        end
    end

    if (isfield(execution,'ParallelProfile'))
        valid = valid && is_string_scalar(execution.ParallelProfile) && isfield(execution,'Workers') && execution.Workers > 0;
    end

    if (execution.Status == "failed")
        valid = valid && all(isfield(execution,{'ErrorIdentifier','ErrorMessage'})) && ...
            isstring(execution.ErrorIdentifier) && isscalar(execution.ErrorIdentifier) && ~ismissing(execution.ErrorIdentifier) && ...
            isstring(execution.ErrorMessage) && isscalar(execution.ErrorMessage) && ~ismissing(execution.ErrorMessage);
    else
        valid = valid && ~any(isfield(execution,{'ErrorIdentifier','ErrorMessage'}));
    end

    if (~valid)
        error('SystemicRisk:InvalidExecution','The execution manifest contains inconsistent status or timestamps.');
    end

end

function value = read_container(path,name)

    if (~isfile(path))
        error('SystemicRisk:InvalidExecution','The required execution file "%s" does not exist.',path);
    end

    variables = whos('-file',path);

    if (numel(variables) ~= 1 || ~strcmp(variables.name,name) || ~strcmp(variables.class,'struct') || ~isequal(variables.size,[1 1]))
        error('SystemicRisk:InvalidExecution','The file "%s" must contain exactly one scalar structure named "%s".',path,name);
    end

    contents = load(path,'-mat',name);
    value = contents.(name);

end

function valid = is_zoned_date(value,allow_nat)

    valid = isdatetime(value) && isscalar(value) && ~isempty(value.TimeZone) && (allow_nat || ~isnat(value));

end

function valid = is_string_scalar(value)

    valid = isstring(value) && isscalar(value) && ~ismissing(value) && strlength(value) > 0 && value == strip(value);

end

function valid = is_family_list(value,allow_empty)

    allowed = ["bubbles_detection","component","connectedness","cross_entropy","cross_quantilogram", ...
        "cross_sectional","default","liquidity","regime_switching","spillover","tail_dependence","comparison"];
    valid = isstring(value) && size(value,1) == 1 && (allow_empty || ~isempty(value)) && ...
        all(ismember(value,allowed)) && numel(unique(value)) == numel(value);

end
