% Validates the structural contract of a Spillover result.
%
% [INPUT]
% result = A scalar Spillover result structure.
% dataset = The corresponding canonical dataset.
% settings = The corresponding canonical Spillover configuration section.

function validate_spillover_result(result,dataset,settings)

    common = {'SchemaVersion','Family','ExecutionSerial','ExecutionDate','ResultDate'};
    detail = {'SpilloversFrom','SpilloversTo','SpilloversNet'};
    fields = [common detail {'SpilloverIndex','VarianceDecompositions','ObservationIndices'}];

    require(isstruct(result) && isscalar(result) && all(isfield(result,fields)) && numel(fieldnames(result)) == numel(fields),'Unexpected or missing Spillover result fields.');

    [t,n] = size(dataset.Returns);
    require(t > settings.WindowLength,'Invalid dataset dimensions for the rolling windows.');

    windows = extract_rolling_windows(dataset.Returns,settings.WindowLength);
    mask = cellfun(@active_return_series,windows,'UniformOutput',false);
    mask = vertcat(mask{:});
    observation_indices = extract_rolling_windows((1:t).',settings.WindowLength);
    require(isequal(result.ObservationIndices,observation_indices(:)),'ObservationIndices');

    require(is_numeric(result.SpilloverIndex,[t 1]) && all(isfinite(result.SpilloverIndex)) && all(result.SpilloverIndex >= 0 & result.SpilloverIndex <= 1),'SpilloverIndex');

    for i = 1:numel(detail)
        value = result.(detail{i});
        require(is_numeric(value,[t n]),detail{i});
        require(all(isfinite(value(mask))) && all(isnan(value(~mask))),detail{i});
    end

    require(iscell(result.VarianceDecompositions) && isequal(size(result.VarianceDecompositions),[t 1]),'VarianceDecompositions');

    for i = 1:t
        vd = result.VarianceDecompositions{i};
        require(is_numeric(vd,[n n]),'VarianceDecompositions');
        active = mask(i,:);
        require(nnz(active) >= 2 && all(isnan(vd(~active,:)),'all') && all(isnan(vd(:,~active)),'all'),'VarianceDecompositions');
        vd = vd(active,active);
        require(all(isfinite(vd),'all') && all(vd >= 0,'all'),'VarianceDecompositions');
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
