% Validates the structural contract of a Connectedness result.
%
% [INPUT]
% result = A scalar Connectedness result structure.
% dataset = The corresponding canonical dataset.
% settings = The corresponding canonical Connectedness configuration section.
%
% [NOTES]
% Centralities may be undefined for degenerate networks.

function validate_connectedness_result(result,dataset,settings)

    common = {'SchemaVersion','Family','ExecutionSerial','ExecutionDate','ResultDate'};
    series = {'DCI','ConnectionsInOut','ConnectionsInOutOther'};
    detail = {'BetweennessCentralities','ClosenessCentralities','DegreeCentralities', ...
        'EigenvectorCentralities','KatzCentralities','ClusteringCoefficients','Degrees','DegreesIn','DegreesOut'};
    average = strcat('Average',detail);
    fields = [common series detail average {'DCIThreshold','AdjacencyMatrices','AverageAdjacencyMatrix','ObservationIndices'}];

    require(isstruct(result) && isscalar(result) && all(isfield(result,fields)) && numel(fieldnames(result)) == numel(fields),'Unexpected or missing Connectedness result fields.');

    [t,n] = size(dataset.Returns);
    require(t > settings.WindowLength,'Invalid dataset dimensions for the rolling windows.');

    require(isequal(result.ObservationIndices,extract_rolling_windows((1:t).',settings.WindowLength)),'ObservationIndices');
    available = ~cellfun(@isempty,result.ObservationIndices);

    for i = 1:numel(series)
        require(is_numeric(result.(series{i}),[t 1]),series{i});
        require(all(isnan(result.(series{i})(~available))),series{i});
    end

    require(is_numeric(result.DCIThreshold,[1 1]) && isfinite(result.DCIThreshold) && result.DCIThreshold >= 0 && result.DCIThreshold <= 1,'DCIThreshold');

    if (~isfield(dataset,'Groups'))
        require(all(isnan(result.ConnectionsInOutOther)),'ConnectionsInOutOther');
    elseif (numel(dataset.Groups.Names) == 1)
        require(all(result.ConnectionsInOutOther(available) == 0),'ConnectionsInOutOther');
    end

    for i = 1:numel(detail)
        require(is_numeric(result.(detail{i}),[t n]),detail{i});
        require(all(isnan(result.(detail{i})(~available,:)),'all'),detail{i});
        require(is_numeric(result.(average{i}),[1 n]),average{i});
    end

    require(iscell(result.AdjacencyMatrices) && isequal(size(result.AdjacencyMatrices),[t 1]),'AdjacencyMatrices');
    require(is_binary_matrix(result.AverageAdjacencyMatrix,n) && all(diag(result.AverageAdjacencyMatrix) == 0),'AverageAdjacencyMatrix');

    for i = 1:t
        am = result.AdjacencyMatrices{i};

        if (available(i))
            require(is_binary_matrix(am,n) && all(diag(am) == 0),'AdjacencyMatrices');
        else
            require(isempty(am),'AdjacencyMatrices');
        end
    end

end

function valid = is_numeric(value,expected_size)

    valid = isa(value,'double') && isreal(value) && ~issparse(value) && isequal(size(value),expected_size);

end

function valid = is_binary_matrix(value,n)

    valid = is_numeric(value,[n n]) && all(value(:) == 0 | value(:) == 1);

end

function require(valid,message)

    if (~valid)
        error('SystemicRisk:InvalidConnectednessResult','Invalid Connectedness result: %s.',message);
    end

end
