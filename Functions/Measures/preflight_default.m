function decision = preflight_default(dataset,settings)

    decision = preflight_decision(true,"","");
    [t,n] = size(dataset.Returns);

    if (~all(isfield(dataset,{'Capitalizations','CDS','Liabilities','RiskFreeRate'})))
        decision = preflight_decision(false,"SystemicRisk:InvalidDefaultDataset","Default requires capitalizations, CDS spreads, liabilities and risk-free rates.");
        return;
    end

    if (t <= settings.WindowLength)
        decision = preflight_decision(false,"SystemicRisk:InvalidDefaultDataset","Default requires more observations than its rolling window length.");
        return;
    end

    ratio = settings.LongShortLiabilitiesRatio;

    if (iscell(ratio))
        ratio = cell2mat(ratio);
    end

    if (~isscalar(ratio) && numel(ratio) ~= n || settings.SystematicFactors > min(n,settings.WindowLength - 1))
        decision = preflight_decision(false,"SystemicRisk:InvalidDefaultDataset","The liabilities ratio must be scalar or contain one value per firm, and the number of factors must not exceed the smaller of the number of firms and the rolling window length minus one.");
    end

end
