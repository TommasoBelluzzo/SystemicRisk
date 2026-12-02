% Validates the structural contract of a persisted Spillover result.
%
% [INPUT]
% result = A scalar Spillover result structure.
% dataset = The corresponding canonical dataset.
% settings = The corresponding canonical Spillover configuration section.
%
% [NOTES]
% Interpolated decompositions may contain negative entries under the legacy
% spline method. Scientific estimation domains remain subject to review.

function validate_spillover_result(result,dataset,settings)

    common = {'SchemaVersion','Family','ExecutionSerial','ExecutionDate','ResultDate'};
    detail = {'SpilloversFrom','SpilloversTo','SpilloversNet'};
    fields = [common detail {'SpilloverIndex','VarianceDecompositions','WindowsIndices','ObservationIndices'}];

    require(isstruct(result) && isscalar(result) && all(isfield(result,fields)) && numel(fieldnames(result)) == numel(fields),'Unexpected or missing Spillover result fields.');

    [t,n] = size(dataset.Returns);
    require(t > settings.WindowLength,'Invalid dataset dimensions for the rolling windows.');

    indices = unique([1:settings.WindowStep:t t]);
    require(isequal(result.WindowsIndices,indices),'WindowsIndices');
    observation_indices = extract_rolling_windows((1:t).',settings.WindowLength);
    observation_indices = observation_indices(indices);
    require(isequal(result.ObservationIndices,observation_indices(:)),'ObservationIndices');

    require(is_numeric(result.SpilloverIndex,[t 1]) && all(isfinite(result.SpilloverIndex)),'SpilloverIndex');
    offsets = get_distress_offsets(dataset.Dates,dataset.DefaultDates);
    mask = ~isnan(distress_data(zeros(t,n),offsets));

    for i = 1:numel(detail)
        value = result.(detail{i});
        require(is_numeric(value,[t n]),detail{i});
        require(all(isfinite(value(mask))) && all(isnan(value(~mask))),detail{i});
    end

    require(iscell(result.VarianceDecompositions) && isequal(size(result.VarianceDecompositions),[t 1]),'VarianceDecompositions');

    for i = 1:t
        vd = result.VarianceDecompositions{i};
        require(is_numeric(vd,[n n]) && all(isfinite(vd),'all'),'VarianceDecompositions');
        % Reuse the legacy metric's row-normalization tolerance.
        tol = 1e4 * eps(max(abs(vd(:))));
        require(all(abs(sum(vd,2) - 1) <= tol),'VarianceDecompositions');
    end

end

function valid = is_numeric(value,expected_size)

    valid = isa(value,'double') && isreal(value) && ~issparse(value) && isequal(size(value),expected_size);

end

function require(valid,message)

    if (~valid)
        error('SystemicRisk:InvalidSpilloverResult','Invalid Spillover result: %s.',message);
    end

end
