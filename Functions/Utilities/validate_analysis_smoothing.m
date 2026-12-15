% Validates the configured smoothing window against the observation count.
%
% [INPUT]
% configuration = A canonical configuration returned by load_configuration.
% dataset = A canonical dataset returned by load_dataset.

function validate_analysis_smoothing(configuration,dataset)

    if (configuration.Analysis.SmoothingWindow > size(dataset.Returns,1))
        error('SystemicRisk:InvalidSmoothingWindow','The smoothing window must not exceed the number of observations.');
    end

end
