function decision = preflight_component(dataset,settings)

    decision = preflight_decision(true,"","");
    [t,n] = size(dataset.Returns);

    if (t <= settings.WindowLength)
        decision = preflight_decision(false,"SystemicRisk:InvalidComponentDataset","The component measures require more observations than their rolling window length.");
        return;
    end

    r = dataset.Returns;
    rw = 1 ./ (repmat(n,t,1) - sum(isnan(r),2));
    rp = sum(r .* repmat(rw,1,n),2,'omitnan');
    windows_rf = extract_rolling_windows(r,settings.WindowLength);
    windows_rp = extract_rolling_windows(rp,settings.WindowLength);
    a = 1 - settings.CATFINConfidenceLevel;

    for i = 1:t
        if (isempty(windows_rf{i}))
            continue;
        end

        if (sum(all(isfinite(windows_rf{i}),1)) < 3)
            decision = preflight_decision(false,"SystemicRisk:InvalidComponentDataset",sprintf('Component window %d has insufficient complete firm series.',i));
            return;
        end

        % Ineligible expanding CATFIN windows are allowed during warm-up only.
        if (i < settings.WindowLength)
            continue;
        end

        x_neg = -windows_rp{i};
        len = numel(x_neg);
        k = round(len * settings.CATFINGPDThreshold,0);

        x_neg_sorted = sort(x_neg);
        threshold = x_neg_sorted(len - k);
        excess = x_neg(x_neg > threshold) - threshold;

        if (numel(excess) < 2 || any(~isfinite(excess)) || all(excess == excess(1)))
            decision = preflight_decision(false,"SystemicRisk:InvalidComponentDataset",sprintf('Component window %d requires at least two distinct finite GPD exceedances.',i));
            return;
        end

        if (a > (numel(excess) / len) + eps())
            decision = preflight_decision(false,"SystemicRisk:InvalidComponentDataset",sprintf('Component window %d has a CATFIN tail probability above the empirical GPD exceedance probability.',i));
            return;
        end
    end

end
