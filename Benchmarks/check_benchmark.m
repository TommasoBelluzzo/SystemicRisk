% Checks the comparison mechanism independently of production algorithms.

function check_benchmark()

    previous_path = path();
    cleanup_path = onCleanup(@()path(previous_path));
    previous_stream = RandStream.getGlobalStream();
    previous_state = previous_stream.State;

    x = [1 2 NaN Inf -Inf];
    y = x;
    y(1) = 1.001;
    cases = {x};
    reference = @(v)v;

    result = compare_benchmark(reference,reference,cases,MeasureTime=false,ProfileMemory=false);
    assert(result.Equivalent && result.ExactEquivalent && result.RandomEquivalent);
    result = compare_benchmark(reference,@(~)y,cases,MeasureTime=false,ProfileMemory=false);
    assert(~result.Equivalent && ~result.ExactEquivalent && isnan(result.Speedup));
    result = compare_benchmark(reference,@(~)y,cases,Tolerances=[0.002 0],MeasureTime=false,ProfileMemory=false);
    assert(result.Equivalent && ~result.ExactEquivalent && result.MaxAbsoluteErrors > 0);
    result = compare_benchmark(reference,@(~)y,cases,Tolerances=[0 0.002],MeasureTime=false,ProfileMemory=false);
    assert(result.Equivalent && ~result.ExactEquivalent);
    result = compare_benchmark(reference,@(~)y,cases,Tolerances=[0.0001 0],MeasureTime=false,ProfileMemory=false);
    assert(~result.Equivalent);

    nested = @(v)struct('Data',{{v,int32(1)}});
    result = compare_benchmark(nested,@(~)nested(y),cases,Tolerances=[0.002 0],MeasureTime=false,ProfileMemory=false);
    assert(result.Equivalent && ~result.ExactEquivalent);
    result = compare_benchmark(nested,@(v)struct('Data',{{v,1}}),cases,MeasureTime=false,ProfileMemory=false);
    assert(~result.Equivalent);
    result = compare_benchmark(reference,@(v)v([1 3 2 4 5]),cases,Tolerances=[1 1],MeasureTime=false,ProfileMemory=false);
    assert(~result.Equivalent);
    result = compare_benchmark(reference,@(v)v([1 2 3 5 4]),cases,Tolerances=[1 1],MeasureTime=false,ProfileMemory=false);
    assert(~result.Equivalent);
    result = compare_benchmark(reference,@(v)v.',cases,MeasureTime=false,ProfileMemory=false);
    assert(~result.Equivalent);

    result = compare_benchmark(@two_outputs,@changed_outputs,cases,Outputs=2,Tolerances=[0.002 0; 0 0],MeasureTime=false,ProfileMemory=false);
    assert(isequal(result.OutputEquivalent,[true false]) && ~result.Equivalent);
    result = compare_benchmark(reference,@consume_random,cases,MeasureTime=false,ProfileMemory=false);
    assert(result.Equivalent && ~result.RandomEquivalent && isnan(result.Speedup));
    assert(isequal(previous_stream,RandStream.getGlobalStream()) && isequal(previous_state,previous_stream.State));

    fprintf('Benchmark comparison self-check passed.\n');

end

function [a,b] = two_outputs(v)

    a = v(1);
    b = v(2);

end

function [a,b] = changed_outputs(v)

    a = v(1) + 0.001;
    b = v(2) + 0.001;

end

function value = consume_random(value)

    rand();

end
