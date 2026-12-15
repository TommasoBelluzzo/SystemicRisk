% Validates the structural contract of a Tail Dependence result.
%
% [INPUT]
% result = A scalar Tail Dependence result structure.
% dataset = The corresponding canonical dataset.
% settings = The corresponding canonical Tail Dependence configuration section.

function validate_tail_dependence_result(result,dataset,settings)

    common = {'SchemaVersion','Family','ExecutionSerial','ExecutionDate','ResultDate'};
    detail = {'AverageChi','AsymptoticDependenceRate'};
    fields = [common detail {'FRMLambdas','FinancialRiskMeter','EffectiveTailWindowLength'}];

    require(isstruct(result) && isscalar(result) && all(isfield(result,fields)) && numel(fieldnames(result)) == numel(fields),'Unexpected or missing Tail Dependence result fields.');

    [t,n] = size(dataset.Returns);
    bw = settings.WindowLength;
    effective_bw = expand_rolling_window(t,bw,settings.MinWindowFraction);
    require(t > effective_bw,'Invalid dataset dimensions for the rolling windows.');
    require(isequal(result.EffectiveTailWindowLength,effective_bw),'EffectiveTailWindowLength');

    for i = 1:numel(detail)
        value = result.(detail{i});
        require(is_numeric(value,[t 1]) && all(isnan(value) | (value >= 0 & value <= 1)),detail{i});
    end

    require(isequal(isnan(result.AverageChi),isnan(result.AsymptoticDependenceRate)),'Asymptotic indicator availability');

    offsets = get_distress_offsets(dataset.Dates,dataset.DefaultDates);
    mask = ~isnan(distress_data(zeros(t,n),offsets));
    require(all(sum(mask,1) > bw),'Insufficient pre-default FRM observations.');
    require(is_numeric(result.FRMLambdas,[t n]),'FRMLambdas');
    require(all(isfinite(result.FRMLambdas(mask)) & result.FRMLambdas(mask) >= 0) && all(isnan(result.FRMLambdas(~mask))),'FRMLambdas');
    require(is_numeric(result.FinancialRiskMeter,[t 1]) && all(isnan(result.FinancialRiskMeter) | (isfinite(result.FinancialRiskMeter) & result.FinancialRiskMeter >= 0)),'FinancialRiskMeter');

end

function valid = is_numeric(value,expected_size)

    valid = isa(value,'double') && isreal(value) && ~issparse(value) && isequal(size(value),expected_size);

end

function require(valid,message)

    if (~valid)
        error('SystemicRisk:InvalidTailDependenceResult','Invalid Tail Dependence result: %s.',message);
    end

end
