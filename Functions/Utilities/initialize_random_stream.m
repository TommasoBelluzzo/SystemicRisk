% [INPUT]
% generator = A character vector representing the random number generator.
% seed = An integer [0,4294967295] representing the random seed.
% substream = A positive integer representing the random substream index (optional, default=[]).
%
% [OUTPUT]
% cleanup = An onCleanup object restoring the previous global random stream.
%
% [NOTES]
% The cleanup object must be retained by the caller for the duration of the computation.

function cleanup = initialize_random_stream(generator,seed,substream)

    arguments
        generator
        seed
        substream = []
    end

    previous_stream = RandStream.getGlobalStream();

    stream = RandStream(generator,'Seed',seed);

    if (~isempty(substream))
        stream.Substream = substream;
    end

    cleanup = onCleanup(@()RandStream.setGlobalStream(previous_stream));

    RandStream.setGlobalStream(stream);

end
