% Compares two computational implementations over explicit synthetic input cases.
%
% [INPUT]
% reference = A function handle representing the frozen implementation.
% candidate = A function handle representing the implementation under review.
% parameter_space = A cell matrix with one case per row and one argument per column.
% options.Outputs = The number of outputs (default=1).
% options.Tolerances = An outputs-by-2 matrix of absolute and relative tolerances (default=[]).
% options.Repetitions = The number of paired timeit measurements (default=3).
% options.StreamFactory = A function handle returning a fresh identically seeded RandStream.
% options.ProfileMemory = Whether to measure native process memory snapshots (default=true).
% options.MeasureTime = Whether to measure execution time (default=true).
%
% [OUTPUT]
% results = A structure array containing regression, timing and memory measurements.
%
% [NOTES]
% Nonzero tolerances apply to real floating-point leaves of numeric, cell and struct outputs.
% Memory snapshots are separate from timing, Windows-only, and do not measure peak memory.

function results = compare_benchmark(reference,candidate,parameter_space,options)

    arguments
        reference (1,1) function_handle
        candidate (1,1) function_handle
        parameter_space cell
        options.Outputs (1,1) double {mustBeInteger,mustBePositive} = 1
        options.Tolerances double {mustBeReal,mustBeFinite,mustBeNonnegative} = []
        options.Repetitions (1,1) double {mustBeInteger,mustBePositive} = 3
        options.StreamFactory (1,1) function_handle = @()RandStream('mt19937ar','Seed',22)
        options.ProfileMemory (1,1) logical = true
        options.MeasureTime (1,1) logical = true
    end

    outputs = options.Outputs;
    tolerances = options.Tolerances;

    if (isempty(tolerances))
        tolerances = zeros(outputs,2);
    elseif (~isequal(size(tolerances),[outputs 2]))
        error('SystemicRisk:InvalidBenchmarkTolerances','Supply one absolute and relative tolerance per output.');
    end

    if (ndims(parameter_space) ~= 2 || size(parameter_space,1) == 0)
        error('SystemicRisk:InvalidBenchmarkCases','Supply a cell matrix with at least one case.');
    end

    if (options.MeasureTime)
        status = profile('status');

        if (strcmp(status.ProfilerStatus,'on'))
            error('SystemicRisk:BenchmarkProfilerActive','Stop the active profiler before benchmarking.');
        end
    end

    previous_stream = RandStream.getGlobalStream();
    cleanup_rng = onCleanup(@()RandStream.setGlobalStream(previous_stream)); %#ok<NASGU>

    results = struct([]);

    for i = 1:size(parameter_space,1)
        inputs = parameter_space(i,:);
        result = compare_case(reference,candidate,inputs,outputs,tolerances,options);
        result.Case = i;
        results = [results; result]; %#ok<AGROW>
    end

end

function result = compare_case(reference,candidate,inputs,outputs,tolerances,options)

    factory = options.StreamFactory;
    RandStream.setGlobalStream(factory());
    initial_state = stream_state();
    original = cell(1,outputs);
    [original{:}] = reference(inputs{:});
    original_state = stream_state();

    RandStream.setGlobalStream(factory());
    proposed_initial_state = stream_state();
    proposed = cell(1,outputs);
    [proposed{:}] = candidate(inputs{:});
    proposed_state = stream_state();

    equivalent = false(1,outputs);
    exact = false(1,outputs);
    errors = NaN(1,outputs);

    for i = 1:outputs
        [equivalent(i),exact(i),errors(i)] = compare_output(original{i},proposed{i},tolerances(i,:));
    end

    original_info = whos('original');
    proposed_info = whos('proposed');

    result = struct();
    result.Equivalent = all(equivalent);
    result.ExactEquivalent = all(exact);
    result.OutputEquivalent = equivalent;
    result.MaxAbsoluteErrors = errors;
    result.RandomEquivalent = isequaln(initial_state,proposed_initial_state) && isequaln(original_state,proposed_state);
    result.ReferenceOutputBytes = original_info.bytes;
    result.CandidateOutputBytes = proposed_info.bytes;
    result.ReferenceTimes = [];
    result.CandidateTimes = [];
    result.ReferenceTime = NaN;
    result.CandidateTime = NaN;
    result.Speedup = NaN;
    result.TimingIncludesRNGReset = ~isequaln(initial_state,original_state);
    result.ReferenceMemoryBeforeBytes = NaN;
    result.CandidateMemoryBeforeBytes = NaN;
    result.ReferenceMemoryAfterBytes = NaN;
    result.CandidateMemoryAfterBytes = NaN;
    result.ReferenceMemoryChangeBytes = NaN;
    result.CandidateMemoryChangeBytes = NaN;
    result.MemoryStatus = "not measured";

    clear original proposed;

    if (~result.Equivalent || ~result.RandomEquivalent)
        return;
    end

    if (options.MeasureTime)
        result.ReferenceTimes = zeros(options.Repetitions,1);
        result.CandidateTimes = zeros(options.Repetitions,1);

        for i = 1:options.Repetitions
            if (mod(i,2) == 1)
                result.ReferenceTimes(i) = measure_time(reference,inputs,outputs,factory,result.TimingIncludesRNGReset);
                result.CandidateTimes(i) = measure_time(candidate,inputs,outputs,factory,result.TimingIncludesRNGReset);
            else
                result.CandidateTimes(i) = measure_time(candidate,inputs,outputs,factory,result.TimingIncludesRNGReset);
                result.ReferenceTimes(i) = measure_time(reference,inputs,outputs,factory,result.TimingIncludesRNGReset);
            end
        end

        result.ReferenceTime = median(result.ReferenceTimes);
        result.CandidateTime = median(result.CandidateTimes);
        result.Speedup = result.ReferenceTime / result.CandidateTime;
    end

    if (options.ProfileMemory)
        [result.ReferenceMemoryBeforeBytes,result.ReferenceMemoryAfterBytes,original_status] = measure_memory(reference,inputs,outputs,factory);
        [result.CandidateMemoryBeforeBytes,result.CandidateMemoryAfterBytes,proposed_status] = measure_memory(candidate,inputs,outputs,factory);
        result.ReferenceMemoryChangeBytes = result.ReferenceMemoryAfterBytes - result.ReferenceMemoryBeforeBytes;
        result.CandidateMemoryChangeBytes = result.CandidateMemoryAfterBytes - result.CandidateMemoryBeforeBytes;
        result.MemoryStatus = "reference: " + original_status + "; candidate: " + proposed_status;
    else
        result.MemoryStatus = "disabled";
    end

end

function [equivalent,exact,max_error] = compare_output(reference,candidate,tolerance)

    exact = false;
    equivalent = false;
    max_error = NaN;

    if (~strcmp(class(reference),class(candidate)) || ~isequal(size(reference),size(candidate)))
        return;
    end

    if (iscell(reference) || isstruct(reference))
        exact = true;
        equivalent = true;

        if (isstruct(reference))
            names = sort(fieldnames(reference));

            if (~isequal(names,sort(fieldnames(candidate))))
                exact = false;
                equivalent = false;
                return;
            end

            reference = struct2cell(orderfields(reference));
            candidate = struct2cell(orderfields(candidate));
        end

        for i = 1:numel(reference)
            [equal_i,exact_i,error_i] = compare_output(reference{i},candidate{i},tolerance);
            equivalent = equivalent && equal_i;
            exact = exact && exact_i;
            max_error = max([max_error error_i],[],'omitnan');
        end

        return;
    end

    if (isnumeric(reference) || islogical(reference))
        if (issparse(reference) ~= issparse(candidate) || isreal(reference) ~= isreal(candidate))
            return;
        end
    end

    exact = isequaln(reference,candidate);
    equivalent = exact;

    if (~isfloat(reference) || ~isreal(reference))
        return;
    end

    finite = isfinite(reference);

    if (~isequal(finite,isfinite(candidate)) || ~isequaln(reference(~finite),candidate(~finite)))
        equivalent = false;
        return;
    end

    if (~any(finite,'all'))
        return;
    end

    original = double(reference(finite));
    proposed = double(candidate(finite));
    delta = abs(proposed - original);
    max_error = max(delta,[],'all');

    if (any(tolerance > 0))
        bound = tolerance(1) + tolerance(2) .* abs(original);
        accepted = delta <= bound;
        overflow = ~isfinite(delta) | ~isfinite(bound);
        scale = max(abs(original(overflow)),abs(proposed(overflow)));
        scale(scale == 0) = 1;
        accepted(overflow) = abs(proposed(overflow) ./ scale - original(overflow) ./ scale) <= ...
            tolerance(1) ./ scale + tolerance(2) .* (abs(original(overflow)) ./ scale);
        equivalent = all(accepted,'all');
    end

end

function [before,after,status] = measure_memory(computation,inputs,outputs,factory)

    before = NaN;
    after = NaN;
    status = "unavailable on this platform";

    if (~ispc)
        return;
    end

    RandStream.setGlobalStream(factory());
    values = cell(1,outputs);

    try
        info = memory();
        before = info.MemUsedMATLAB;
    catch exception
        status = "unavailable: " + string(exception.identifier);
        return;
    end

    [values{:}] = computation(inputs{:}); %#ok<NASGU>

    try
        info = memory();
        after = info.MemUsedMATLAB;
        status = "MATLAB memory snapshots";
    catch exception
        status = "unavailable: " + string(exception.identifier);
    end

end

function elapsed = measure_time(computation,inputs,outputs,factory,reset_rng)

    RandStream.setGlobalStream(factory());

    if (reset_rng)
        elapsed = timeit(@invoke_seeded,outputs);
    else
        elapsed = timeit(@()computation(inputs{:}),outputs);
    end

    function varargout = invoke_seeded()

        RandStream.setGlobalStream(factory());
        [varargout{1:outputs}] = computation(inputs{:});

    end

end

function state = stream_state()

    stream = RandStream.getGlobalStream();
    state = {stream.Type stream.Seed stream.State stream.NormalTransform stream.Antithetic stream.FullPrecision};

    % Not all generators support indexed substreams.
    if (stream.NumStreams > 1 || any(strcmp(stream.Type,{'threefry4x64_20' 'philox4x32_10' 'mrg32k3a' 'mlfg6331_64'})))
        state{end+1} = stream.Substream;
    end

end
