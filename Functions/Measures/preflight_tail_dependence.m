function decision = preflight_tail_dependence(dataset,settings)

    decision = preflight_decision(true,"","");
    [t,n] = size(dataset.Returns);
    bw = settings.WindowLength;
    effective_bw = expand_rolling_window(t,bw,settings.MinWindowFraction);

    if (t <= effective_bw)
        decision = preflight_decision(false,"SystemicRisk:InvalidTailDependenceDataset","Tail Dependence requires more observations than the effective rolling window length.");
        return;
    end

    if (any(sum(isnan(dataset.Returns),1) > round(t * 0.70,0)))
        decision = preflight_decision(false,"SystemicRisk:InvalidTailDependenceDataset","Tail Dependence requires no more than 70% missing observations in each return series.");
        return;
    end

    offsets = get_distress_offsets(dataset.Dates,dataset.DefaultDates);
    lengths = repmat(t,1,n);
    present = ~isnan(offsets);
    lengths(present) = offsets(present) - 1;

    if (any(lengths <= bw))
        decision = preflight_decision(false,"SystemicRisk:InvalidTailDependenceDataset","Each firm must have more pre-default observations than the configured FRM window length.");
    end

end
