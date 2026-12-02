% Validates the structural contract of a persisted Bubbles Detection result.
%
% [INPUT]
% result = A scalar Bubbles Detection result structure.
% dataset = The corresponding canonical dataset.
% settings = The corresponding canonical Bubbles Detection configuration section.

function validate_bubbles_detection_result(result,dataset,settings)

    common = {'SchemaVersion','Family','ExecutionSerial','ExecutionDate','ResultDate'};
    detail = {'BSADFS','CVS','BUB','BMPH','BRPH'};
    fields = [common detail {'Breakdowns','BubbleCapitalization','BubbleCapitalizationFraction','ObservationIndices'}];
    require(isstruct(result) && isscalar(result) && all(isfield(result,fields)) && numel(fieldnames(result)) == numel(fields),'Unexpected or missing Bubbles Detection result fields');

    [t,n] = size(dataset.Returns);
    require(isfield(dataset,'Prices') && isfield(dataset,'Capitalizations'),'Missing prices or capitalizations');
    require(iscell(result.ObservationIndices) && isequal(size(result.ObservationIndices),[n 1]),'ObservationIndices');
    require(iscell(result.Breakdowns) && isequal(size(result.Breakdowns),[1 n]),'Breakdowns');

    for j = 1:numel(detail)
        require(is_numeric(result.(detail{j}),[t n]),detail{j});
    end

    require(is_numeric(result.BubbleCapitalization,[t 1]),'BubbleCapitalization');
    require(is_numeric(result.BubbleCapitalizationFraction,[t 1]),'BubbleCapitalizationFraction');

    offsets = get_distress_offsets(dataset.Dates,dataset.DefaultDates);
    sample_lengths = repmat(t,1,n);
    present = ~isnan(offsets);
    sample_lengths(present) = offsets(present) - 1;

    for i = 1:n
        len = sample_lengths(i);
        w = floor((0.01 + (1.8 / sqrt(max(len,1)))) * len);
        require(w > 2 * settings.MaxLag + 3,'Insufficient pre-default sample');
        require(isstring(settings.MinBubbleDuration) || settings.MinBubbleDuration <= ceil(0.2 * len),'Minimum bubble duration');
        indices = (1:len).';
        require(isequal(result.ObservationIndices{i},indices),'ObservationIndices');
        p = dataset.Prices(indices,i);
        require(any(p ~= p(1)),'Invalid pre-default prices');

        for j = 1:numel(detail)
            value = result.(detail{j});
            require(all(isnan(value(len+1:end,i))),detail{j});
        end

        require(all(isnan(result.BSADFS(1:w-1,i))) && all(isnan(result.CVS(1:w-1,i))),'Initial PSY window');
        detection = [result.BUB(indices,i) result.BMPH(indices,i) result.BRPH(indices,i)];
        require(all(ismember(detection(:),[0 1])),'Detection flags');
        require(all(detection(:,1) == detection(:,2) + detection(:,3)),'Bubble phase alignment');

        bd = result.Breakdowns{i};
        require(isa(bd,'double') && isreal(bd) && ~issparse(bd) && ismatrix(bd) && size(bd,2) == 6 && all(isfinite(bd(:))) && all(bd(:) == floor(bd(:))),'Breakdowns');
        require(all(bd(:,1) >= 1 & bd(:,1) < bd(:,2) & bd(:,2) <= bd(:,3) & bd(:,3) <= len),'Breakdown indices');
        require(all(bd(:,4) == bd(:,3) - bd(:,1) + 1 & bd(:,5) == bd(:,2) - bd(:,1) + 1 & bd(:,6) == bd(:,3) - bd(:,2)),'Breakdown durations');
        require(all(bd(2:end,1) > bd(1:end-1,3)),'Overlapping breakdowns');

        expected = zeros(len,3);

        for j = 1:size(bd,1)
            expected(bd(j,1):bd(j,3),1) = 1;
            expected(bd(j,1):bd(j,2),2) = 1;
            expected(bd(j,2)+1:bd(j,3),3) = 1;
        end

        require(isequal(detection,expected),'Breakdown detection alignment');
    end

end

function valid = is_numeric(value,dimensions)

    valid = isa(value,'double') && isreal(value) && ~issparse(value) && isequal(size(value),dimensions);

end

function require(valid,message)

    if (~valid)
        error('SystemicRisk:InvalidBubblesDetectionResult','Invalid Bubbles Detection result: %s.',message);
    end

end
