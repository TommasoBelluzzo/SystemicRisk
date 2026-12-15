function decision = preflight_cross_quantilogram(dataset,settings)

    decision = preflight_decision(true,"","");
    [t,n] = size(dataset.Returns);

    if (settings.WindowLength > t || settings.WindowLength - settings.MaxLag < 2)
        decision = preflight_decision(false,"SystemicRisk:InvalidCrossQuantilogramDataset",'The rolling window must fit the sample and retain at least two lag-adjusted observations.');
        return;
    end

    offsets = get_distress_offsets(dataset.Dates,dataset.DefaultDates);
    lengths = repmat(t,1,n);
    present = ~isnan(offsets);
    lengths(present) = offsets(present) - 1;

    for i = 1:n
        len = lengths(i) - settings.MaxLag;

        if (len < 2)
            decision = preflight_decision(false,"SystemicRisk:InvalidCrossQuantilogramDataset",sprintf('Firm %d has insufficient pre-default observations for the maximum lag.',i));
            return;
        end

        if (settings.ConfidenceMethod == "stationary_bootstrap")
            m_max = ceil(sqrt(len)) + max(sqrt(log10(len)),5);

            if (len - m_max < 2)
                decision = preflight_decision(false,"SystemicRisk:InvalidCrossQuantilogramDataset",sprintf('Firm %d has insufficient lag-adjusted observations for stationary bootstrap block-length estimation.',i));
                return;
            end
        end
    end

end
