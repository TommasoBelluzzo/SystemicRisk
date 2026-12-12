function decision = preflight_spillover(dataset,settings)

    decision = preflight_decision(true,"","");
    t = size(dataset.Returns,1);

    if (t <= settings.WindowLength)
        decision = preflight_decision(false,"SystemicRisk:InvalidSpilloverDataset","The spillover measures require more observations than their rolling window length.");
        return;
    end

    windows = extract_rolling_windows(dataset.Returns,settings.WindowLength);

    for i = 1:t
        window = windows{i};

        if (nnz(active_return_series(window)) < 2)
            decision = preflight_decision(false,"SystemicRisk:InvalidSpilloverDataset",sprintf('Spillover window %d has insufficient active firm series.',i));
            return;
        end

        if (sum(isnan(window),'all') / numel(window) > 0.25)
            decision = preflight_decision(false,"SystemicRisk:InvalidSpilloverDataset",sprintf('Spillover window %d exceeds the variance decomposition limit of 25%% missing observations.',i));
            return;
        end
    end

end
