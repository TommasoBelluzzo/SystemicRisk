function decision = preflight_cross_entropy(dataset,settings)

    decision = preflight_decision(true,"","");
    t = size(dataset.Returns,1);

    if (~isfield(dataset,'CDS') || t <= settings.WindowLength)
        decision = preflight_decision(false,"SystemicRisk:InvalidCrossEntropyDataset","Cross Entropy requires CDS spreads and more observations than its rolling window length.");
        return;
    end

    cds = dataset.CDS;

    if (settings.EntityType == "groups")
        if (~isfield(dataset,'Groups') || numel(dataset.Groups.Names) < 2)
            decision = preflight_decision(false,"SystemicRisk:InvalidCrossEntropyDataset","Grouped Cross Entropy requires at least two defined groups.");
            return;
        end

        membership = dataset.Groups.Membership;
        grouped = NaN(size(cds,1),max(membership));

        for i = 1:size(grouped,2)
            grouped(:,i) = mean(cds(:,membership == i),2,'omitnan');
        end

        cds = grouped;
    end

    pods = cds ./ settings.RecoveryRate;
    nonmissing = pods(~isnan(pods));

    if (any(nonmissing < 0 | nonmissing > 1 | ~isfinite(nonmissing)))
        decision = preflight_decision(false,"SystemicRisk:InvalidCrossEntropyDataset","The CDS/recovery-rate transformation must produce probabilities in range [0,1].");
    end

end
