function decision = preflight_connectedness(dataset,settings)

    decision = preflight_decision(true,"","");

    if (size(dataset.Returns,1) <= settings.WindowLength)
        decision = preflight_decision(false,"SystemicRisk:InvalidConnectednessDataset","The connectedness measures require more observations than their rolling window length.");
    end

end
