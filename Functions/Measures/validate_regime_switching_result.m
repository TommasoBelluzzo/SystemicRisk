% Validates the structural contract of a persisted Regime Switching result.
%
% [INPUT]
% result = A scalar Regime Switching result structure.
% dataset = The corresponding canonical dataset.
% settings = The corresponding canonical Regime Switching configuration section.
%
% [NOTES]
% The structural contract does not certify optimizer convergence or economic validity.
% Infinite expected durations are permitted for unit self-transition probabilities.

function validate_regime_switching_result(result,dataset,settings)

    common = {'SchemaVersion','Family','ExecutionSerial','ExecutionDate','ResultDate'};
    detail = {'MeanParams','ConditionalMeans','VarianceParams','ConditionalVariances', ...
        'TransitionMatrices','SmoothedProbabilities','Durations'};
    fields = [common {'StateCounts'} detail {'AverageProbabilities','JointProbabilities','ObservationIndices'}];
    require(isstruct(result) && isscalar(result) && all(isfield(result,fields)) && numel(fieldnames(result)) == numel(fields),'Unexpected or missing Regime Switching result fields.');

    [t,n] = size(dataset.Returns);
    states = 2:4;
    states = states([settings.TwoStates settings.ThreeStates settings.FourStates]);
    m = numel(states);
    require(isequal(result.StateCounts,states),'StateCounts');
    require(iscell(result.ObservationIndices) && isequal(size(result.ObservationIndices),[n 1]),'ObservationIndices');

    for j = 1:numel(detail)
        value = result.(detail{j});
        require(iscell(value) && isequal(size(value),[m n]),detail{j});
    end

    require(is_numeric(result.AverageProbabilities,[t m]),'AverageProbabilities');
    require(is_numeric(result.JointProbabilities,[t m]),'JointProbabilities');

    offsets = get_distress_offsets(dataset.Dates,dataset.DefaultDates);
    sample_lengths = repmat(t,1,n);
    present = ~isnan(offsets);
    sample_lengths(present) = offsets(present) - 1;

    for i = 1:n
        offset = sample_lengths(i);
        indices = (1:offset).';
        r = dataset.Returns(indices,i);
        require(isequal(result.ObservationIndices{i},indices),'ObservationIndices');
        require(var(r) > 0,'Invalid pre-default sample');

        for j = 1:m
            k = states(j);
            require(is_numeric(result.MeanParams{j,i},[1 k]),'MeanParams');
            require(is_numeric(result.VarianceParams{j,i},[1 k]),'VarianceParams');
            require(is_numeric(result.TransitionMatrices{j,i},[k k]),'TransitionMatrices');
            require(is_numeric(result.Durations{j,i},[1 k]),'Durations');
            require(isequaln(result.Durations{j,i},round(1 ./ (1 - diag(result.TransitionMatrices{j,i}).'),0)),'Durations');

            cmu = result.ConditionalMeans{j,i};
            cs2 = result.ConditionalVariances{j,i};
            sprob = result.SmoothedProbabilities{j,i};
            require(is_numeric(cmu,[t 1]) && all(isnan(cmu(offset+1:end))),'ConditionalMeans');
            require(is_numeric(cs2,[t 1]) && all(isnan(cs2(offset+1:end))),'ConditionalVariances');
            require(is_numeric(sprob,[t k]) && all(isnan(sprob(offset+1:end,:)),'all'),'SmoothedProbabilities');
        end
    end

end

function valid = is_numeric(value,expected_size)

    valid = isa(value,'double') && isreal(value) && ~issparse(value) && isequal(size(value),expected_size);

end

function require(valid,message)

    if (~valid)
        error('SystemicRisk:InvalidRegimeSwitchingResult','Invalid Regime Switching result: %s.',message);
    end

end
