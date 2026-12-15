% Validates the structural contract of a Bubbles Detection result.
%
% [INPUT]
% result = A scalar Bubbles Detection result structure.
% dataset = The corresponding canonical dataset.
% settings = The corresponding canonical Bubbles Detection configuration section.

function validate_bubbles_detection_result(result,dataset,settings)

    common = {'SchemaVersion','Family','ExecutionSerial','ExecutionDate','ResultDate'};
    detail = {'BSADFS','CVS','BUB','NBUB','BOM','COL','BMPH','BRPH'};
    fields = [common detail {'Breakdowns','MBSADF','ABSADF','DBSADF','ObservationIndices'}];
    require(isstruct(result) && isscalar(result) && all(isfield(result,fields)) && numel(fieldnames(result)) == numel(fields),'Unexpected or missing Bubbles Detection result fields');

    [t,n] = size(dataset.Returns);
    require(isfield(dataset,'Prices'),'Missing prices');
    require(iscell(result.ObservationIndices) && isequal(size(result.ObservationIndices),[n 1]),'ObservationIndices');
    require(iscell(result.Breakdowns) && isequal(size(result.Breakdowns),[1 n]),'Breakdowns');

    for j = 1:numel(detail)
        require(is_numeric(result.(detail{j}),[t n]),detail{j});
    end

    require(is_numeric(result.MBSADF,[t 1]),'MBSADF');
    require(is_numeric(result.ABSADF,[t 1]),'ABSADF');
    require(is_numeric(result.DBSADF,[t 1]),'DBSADF');

    offsets = get_distress_offsets(dataset.Dates,dataset.DefaultDates);
    sample_lengths = repmat(t,1,n);
    present = ~isnan(offsets);
    sample_lengths(present) = offsets(present) - 1;

    for i = 1:n
        len = sample_lengths(i);
        r0 = 0.01 + (1.8 / sqrt(max(len,1)));
        w = floor(r0 * len);
        require(w > 2 * settings.MaxLag + 3 && len >= w,'Insufficient pre-default sample');
        w_min = min(w,max([round(nthroot(w,1.81),0),5,2 * settings.MaxLag + 4]));
        require(isstring(settings.MinBubbleDuration) || settings.MinBubbleDuration <= ceil(0.2 * len),'Minimum bubble duration');
        indices = (1:len).';
        require(isequal(result.ObservationIndices{i},indices),'ObservationIndices');
        p = dataset.Prices(indices,i);
        require(any(p ~= p(1)),'Invalid pre-default prices');

        for j = 1:numel(detail)
            value = result.(detail{j});
            require(all(isnan(value(1:w_min-1,i))) && all(isnan(value(len+1:end,i))),detail{j});
        end

        detection = [result.BUB(indices,i) result.BMPH(indices,i) result.BRPH(indices,i) ...
            result.NBUB(indices,i) result.BOM(indices,i) result.COL(indices,i)];
        available = detection(w_min:end,:);
        require(all(ismember(available(:),[0 1])),'Detection flags');
        require(all(sum(available(:,[1 4 5 6]),2) <= 1),'Classification overlap');
        require(all(sum(available(:,2:3),2) <= 1),'Phase overlap');
        require(all(sum(available(:,[1 4 5 6]),2) == sum(available(:,2:3),2)),'Episode phase alignment');

        bd = result.Breakdowns{i};
        require(isa(bd,'double') && isreal(bd) && ~issparse(bd) && ismatrix(bd) && size(bd,2) == 4,'Breakdowns');
        endpoints = bd(:,[1 3]);
        require(all(isfinite(endpoints(:))) && all(endpoints(:) == floor(endpoints(:))),'Breakdown indices');
        require(all(bd(:,1) >= w_min & bd(:,1) <= bd(:,3) & bd(:,3) <= len),'Breakdown indices');
        require(all(ismember(bd(:,4),0:4)),'Breakdown classification');
        require(all(bd(2:end,1) > bd(1:end-1,3)),'Overlapping breakdowns');
        two_phases = ismember(bd(:,4),[1 2]);
        turning_points = bd(two_phases,2);
        require(all(isfinite(turning_points)) && all(turning_points == floor(turning_points)) && ...
            all(turning_points > bd(two_phases,1) & turning_points < bd(two_phases,3)),'Breakdown turning points');
        require(all(isnan(bd(~two_phases,2))),'Unexpected turning points');

        expected = zeros(len,6);
        expected(1:w_min-1,:) = NaN;

        for j = 1:size(bd,1)
            a = bd(j,1);
            b = bd(j,3);
            k = bd(j,2);

            switch (bd(j,4))
                case 1
                    expected(a:b,1) = 1;
                    expected(a:k,2) = 1;
                    expected(k+1:b,3) = 1;
                case 2
                    expected(a:b,4) = 1;
                    expected(a:k,3) = 1;
                    expected(k+1:b,2) = 1;
                case 3
                    expected(a:b,5) = 1;
                    expected(a:b,2) = 1;
                case 4
                    expected(a:b,6) = 1;
                    expected(a:b,3) = 1;
            end
        end

        require(isequaln(detection,expected),'Breakdown detection alignment');
    end

    [mbsadf,absadf,dbsadf] = bsadf_indicators(result.BSADFS,result.BMPH,result.BRPH);
    expected = [mbsadf absadf dbsadf];
    indicators = [result.MBSADF result.ABSADF result.DBSADF];
    available = ~isnan(mbsadf);
    require(isequal(isnan(indicators),isnan(expected)),'BSADF indicator availability');
    require(all(isfinite(indicators(available,:)),'all') && all(indicators(available,:) >= 0,'all'),'BSADF indicator values');
    require(all(sum(indicators(available,2:3),2) <= indicators(available,1) + 1e-12 .* max(1,indicators(available,1))),'BSADF indicator phase alignment');
    require(all(abs(indicators(available,:) - expected(available,:)) <= 1e-12 .* max(1,abs(expected(available,:))),'all'),'BSADF indicator aggregation');

end

function valid = is_numeric(value,dimensions)

    valid = isa(value,'double') && isreal(value) && ~issparse(value) && isequal(size(value),dimensions);

end

function require(valid,message)

    if (~valid)
        error('SystemicRisk:InvalidBubblesDetectionResult','Invalid Bubbles Detection result: %s.',message);
    end

end
